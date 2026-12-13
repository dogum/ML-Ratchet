"""Batched shift-and-stack on Apple GPUs. NumPy inputs and outputs, float32 sums in time order.

The per-path kernel is constant for the equal-duration exposures. Summation and convolution
commute. Sum with a halo and zero padding first, then correlate with K and K². A 1x1 kernel
means that the caller already filtered the frames (the Run 2 reference).
"""
from functools import lru_cache

import numpy as np


@lru_cache
def kernels():
    import mlx.core as mx

    shift = mx.fast.metal_kernel(
        name="blink_shift", input_names=["psi", "phi", "offsets", "params"], output_names=["sums"],
        source="""
        int x = thread_position_in_grid.x, y = thread_position_in_grid.y;
        int path = thread_position_in_grid.z;
        int N = params[0], H = params[1], W = params[2], Y = params[3], R = params[4];
        float2 total(0.0f);
        for (int t=0; t<N; ++t) {
            int j = 2*(path*N+t);
            int u = x-R+offsets[j], v = y+Y-R+offsets[j+1];
            if (uint(u) < uint(W) && uint(v) < uint(H)) {
                int i = (t*H+v)*W+u;
                total += float2(psi[i], phi[i]);
            }
        }
        int out = 2*((path*int(threads_per_grid.y)+y)*(W+2*R)+x);
        sums[out] = total.x;
        sums[out+1] = total.y;
        """)
    winner = mx.fast.metal_kernel(
        name="blink_winner", input_names=["sums", "weights", "floorw", "params", "prev"],
        output_names=["best"],
        source="""
        int x = thread_position_in_grid.x, y = thread_position_in_grid.y;
        int W = params[2], R = params[4], L = params[5], n = params[6], start = params[7];
        int j = 4*(y*W+x);
        float score=prev[j], p=prev[j+1], q=prev[j+2], idx=prev[j+3];
        for (int b=0; b<n; ++b) {
            float2 acc(0.0f);
            int base=(b*(L+2*R)+y)*(W+2*R)+x;
            int side=2*R+1;
            for (int dy=0; dy<side; ++dy) {
                for (int dx=0; dx<side; ++dx) {
                    float k=weights[(b*side+dy)*side+dx];
                    int a=2*(base+dy*(W+2*R)+dx);
                    acc += float2(k,k*k)*float2(sums[a],sums[a+1]);
                }
            }
            if (acc.y > floorw[b]) {
                float s = acc.x / precise::sqrt(acc.y);
                if (s > score) {score=s; p=acc.x; q=acc.y; idx=float(start+b);}
            }
        }
        best[j]=score; best[j+1]=p; best[j+2]=q; best[j+3]=idx;
        """)
    return shift, winner


def stack(psi, phi, shifts, oy, rows, min_weight, filters=None, batch=12):
    import mlx.core as mx

    n, height, width = psi.shape
    count = len(shifts)
    if filters is None:
        filters = np.ones((count, 1, 1), np.float32)
    if (filters.shape[0] != count or filters.shape[1] != filters.shape[2] or
            filters.shape[1] % 2 != 1 or shifts.shape != (count, n, 2) or psi.shape != phi.shape):
        raise ValueError("Invalid filter bank, shifts or frame shape")
    r = filters.shape[1] // 2
    minimum = np.broadcast_to(np.float32(min_weight), (count,))
    shift, winner = kernels()
    inputs = [mx.array(psi, dtype=mx.float32), mx.array(phi, dtype=mx.float32)]
    prev = mx.broadcast_to(mx.array([-np.inf, 0., 0., 0.]), (rows, width, 4))
    for i in range(0, count, batch):
        j = min(count, i + batch)
        args = mx.array([n, height, width, oy, r, rows, j-i, i], dtype=mx.int32)
        grid = (width+2*r, rows+2*r, j-i)
        sums, = shift(inputs=inputs + [mx.array(shifts[i:j], dtype=mx.int32), args],
                      grid=grid, threadgroup=(32, 8, 1),
                      output_shapes=[(j-i, rows+2*r, width+2*r, 2)], output_dtypes=[mx.float32])
        prev, = winner(inputs=[sums, mx.array(filters[i:j], dtype=mx.float32),
                               mx.array(minimum[i:j].copy()), args, prev],
                       grid=(width, rows, 1), threadgroup=(32, 8, 1),
                       output_shapes=[(rows, width, 4)], output_dtypes=[mx.float32])
        mx.eval(prev)
    _, p, q, idx = np.asarray(prev).transpose(2, 0, 1)
    # Finalise scores on the host so the CPU and GPU use identical rounding for the catalogue.
    good = q > 0
    return (np.divide(p, np.sqrt(q), where=good, out=np.full_like(p, -np.inf)),
            idx.astype(np.int16), np.divide(p, q, where=good, out=np.zeros_like(p)))
