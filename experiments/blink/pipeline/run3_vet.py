"""Re-evaluate every peak on the Run 3 difference planes. No top-N cut."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run3_physics import kernel
from run3_search import load_planes, read, save


def vet(c, psi, phi, level, psf, seconds, t, scale):
    # Walk the same ±1 px, ±1.2 px/h refinement as Run 2. Apply the correct trail
    # at each refined velocity, also when a step crosses the 12 px/h boundary.
    dv = np.arange(-6, 7)*.2
    speeds = np.array([[c["vx"]+dx, c["vy"]+dy] for dx in dv for dy in dv])
    kernels = np.stack([np.pad(k, (13-len(k))//2) for k in
                        (kernel(psf, v, seconds) for v in speeds)]).astype("f")
    offsets = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    origin = np.array([c["x"], c["y"]])
    n, h, w = psi.shape
    p = np.zeros((len(speeds), len(offsets), n))
    q = np.zeros_like(p)
    for i, dt in enumerate(t):
        xy = np.rint(origin + offsets[None, :, :] + speeds[:, None, :]*dt).astype(int)
        x, y = xy.transpose(2, 0, 1)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if not valid.any():
            continue
        x0, y0 = max(0, x.min()-6), max(0, y.min()-6)
        x1, y1 = min(w, x.max()+7), min(h, y.max()+7)
        for plane, filt, dest in ((psi, kernels, p), (phi, kernels**2, q)):
            box = np.pad(plane[i, y0:y1, x0:x1], 6)
            blocks = np.lib.stride_tricks.sliding_window_view(box, (13, 13))
            data = blocks[(y-y0).clip(0, y1-y0-1), (x-x0).clip(0, x1-x0-1)]
            dest[:, :, i] = np.einsum("ijhw,ihw->ij", data, filt) * valid
    nu = p.sum(-1)/np.sqrt(np.maximum(q.sum(-1), 1e-12))/scale
    j, k = np.unravel_index(np.argmax(nu), nu.shape)
    x, y = origin + offsets[k]
    p, q = p[j, k], q[j, k]
    single = p/np.sqrt(np.maximum(q, 1e-12))/scale
    first = np.argsort(t)[:n//2]
    halves = np.isin(np.arange(n), first)

    def score(mask):
        return float(p[mask].sum()/np.sqrt(max(q[mask].sum(), 1e-12))/scale)

    a = score(halves)
    b = score(~halves)
    drop = score(np.arange(n) != np.argmax(single))
    tmpl = float(level[y, x])
    return dict(x=int(x), y=int(y), vx=float(speeds[j, 0]), vy=float(speeds[j, 1]),
                nu=float(nu[j, k]), nu_first_half=a, nu_second_half=b, nu_drop_strongest=drop,
                template_sigma=tmpl if np.isfinite(tmpl) else None,
                passed=bool(a >= 2.5 and b >= 2.5 and drop >= 6 and tmpl < 30),
                per_frame=np.round(single, 3).tolist())


def run(root, mode, direction):
    folder = root/"frames"
    out = root/mode/direction
    if mode not in ("real", "shuffle"):
        raise ValueError("Completeness is measured at the candidate stage")
    info, grid = read(folder/"ready.json"), read(out/"grid.json")
    psf = np.load(folder/"psf.npy")
    t = np.array(info["t_hours"])[grid["permutation"]]
    planes = load_planes(folder)
    vetted = [vet(c, *planes, psf, info["seconds"][0], t, grid["nu_scale"])
              for c in read(out/"candidates.json")]
    save(out/"vetted.json", vetted)
    print(out, sum(q["passed"] for q in vetted), "of", len(vetted), "pass", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("real", "shuffle"))
    p.add_argument("direction", choices=("west", "east"))
    a = p.parse_args()
    run(a.root, a.mode, a.direction)
