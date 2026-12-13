"""CuPy equivalent of the MLX shift-and-stack. The WFI07 comparison runs on the same host."""
from functools import lru_cache

import numpy as np

SOURCE = r"""
extern "C" __global__ void shift(
    const float *psi, const float *phi, const int2 *offsets, float2 *sums,
    int N, int H, int W, int Y, int R, int L) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int path = blockIdx.z;
    if (x >= W+2*R || y >= L+2*R) return;
    float p=0, q=0;
    for (int t=0; t<N; ++t) {
        const int2 d = offsets[path*N+t];
        int u = x-R+d.x, v = y+Y-R+d.y;
        if ((unsigned)u < (unsigned)W && (unsigned)v < (unsigned)H) {
            int i = (t*H+v)*W+u;
            p += psi[i];
            q += phi[i];
        }
    }
    sums[(path*(L+2*R)+y)*(W+2*R)+x] = make_float2(p,q);
}

extern "C" __global__ void winner(
    const float2 *sums, const float *weights, const float *floorw, float4 *best,
    int W, int R, int L, int n, int start) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= L) return;
    float4 prev = best[y*W+x];
    const int side=2*R+1;
    for (int b=0; b<n; ++b) {
        float p=0, q=0;
        int base=(b*(L+2*R)+y)*(W+2*R)+x;
        for (int dy=0; dy<side; ++dy) {
            for (int dx=0; dx<side; ++dx) {
                float k=weights[(b*side+dy)*side+dx];
                float2 a=sums[base+dy*(W+2*R)+dx];
                p += k*a.x;
                q += k*k*a.y;
            }
        }
        if (q > floorw[b]) {
            float score=p/sqrtf(q);
            if (score > prev.x) prev=make_float4(score,p,q,float(start+b));
        }
    }
    best[y*W+x]=prev;
}
"""


@lru_cache
def kernels():
    import cupy as cp

    module = cp.RawModule(code=SOURCE, options=("--fmad=false", "--prec-div=true", "--prec-sqrt=true"))
    return module.get_function("shift"), module.get_function("winner")


def stack(psi, phi, shifts, oy, rows, min_weight, filters=None, batch=12):
    import cupy as cp

    n, height, width = psi.shape
    count = len(shifts)
    if filters is None:
        filters = np.ones((count, 1, 1), np.float32)
    if (filters.shape[0] != count or filters.shape[1] != filters.shape[2] or
            filters.shape[1] % 2 != 1 or shifts.shape != (count, n, 2) or psi.shape != phi.shape):
        raise ValueError("Invalid filter bank, shifts or frame shape")
    r = filters.shape[1] // 2
    shift, winner = kernels()
    offsets = cp.asarray(np.ascontiguousarray(shifts, dtype=np.int32))
    psi, phi, weights = [cp.asarray(np.ascontiguousarray(a, dtype=np.float32)) for a in (psi, phi, filters)]
    floors = cp.asarray(np.broadcast_to(np.float32(min_weight), (count,)).copy())
    best = cp.zeros((rows, width, 4), dtype=cp.float32)
    best[..., 0] = -cp.inf
    sums = cp.empty((min(batch, count), rows+2*r, width+2*r, 2), dtype=cp.float32)
    block = (32, 8, 1)
    dims = tuple(map(np.int32, (n, height, width, oy, r, rows)))
    for i in range(0, count, batch):
        size = min(batch, count-i)
        shift(((width+2*r+31)//32, (rows+2*r+7)//8, size), block,
              (psi, phi, offsets[i:], sums, *dims))
        winner(((width+31)//32, (rows+7)//8, 1), block,
               (sums, weights[i:], floors[i:], best, *map(np.int32, (width, r, rows, size, i))))
    _, p, q, idx = cp.asnumpy(best).transpose(2, 0, 1)
    good = q > 0
    return (np.divide(p, np.sqrt(q), where=good, out=np.full_like(p, -np.inf)),
            idx.astype(np.int16), np.divide(p, q, where=good, out=np.zeros_like(p)))
