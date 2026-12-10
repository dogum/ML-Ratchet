"""Noise-free test: how much of a planted mover's flux the search's readout returns, before any noise or template.

Usage (from experiments/blink): python -I pipeline/plant_readout_sim.py work/prep/f146_wfi07/psf_avg.npy

Plants are placed as search.py's add_mover places them (the average star shape, shifted by linear interpolation),
on 23 frames over 1.9 hours, at a drift near the field's typical one with a random offset inside one grid cell. The
readout is search.py's: matched filter with a Gaussian of sigma 0.70 px, whole-pixel shifts along the nearest grid
paths (0.8 px/hr apart), the best pixel and path, divided by the filter's response to the average star (CFLUX).
Also: a static plant read at its own pixel. No template, no noise, no clipping.
"""
import math, sys

import numpy as np
from scipy import ndimage as ndi

P = np.load(sys.argv[1])


def kern(sig, r=3):
    g = np.array([0.5 * (math.erf((i + 0.5) / (sig * math.sqrt(2))) - math.erf((i - 0.5) / (sig * math.sqrt(2)))) for i in range(-r, r + 1)])
    return g / g.sum()


SIG = 0.70; g = kern(SIG); G = np.outer(g, g); k13 = np.outer(kern(SIG, 6), kern(SIG, 6))
CFLUX = float((P * k13).sum() / (k13 * k13).sum())
N = 23; t = np.linspace(-0.95, 0.95, N); DV = 0.8
rng = np.random.default_rng(3)
static = []
for _ in range(400):
    fx, fy = rng.uniform(-0.5, 0.5, 2); img = np.zeros((41, 41)); img[14:27, 14:27] += ndi.shift(P, (fy, fx), order=1, mode="constant")
    static.append(float((G * img[17:24, 17:24]).sum() / (G * G).sum() / CFLUX))


def moving(v, x0, y0, W=120, H=60):
    img = np.zeros((N, H, W))
    for i in range(N):
        x, y = x0 + v[0] * t[i], y0 + v[1] * t[i]; ix, iy = int(round(x)), int(round(y))
        img[i, iy - 6:iy + 7, ix - 6:ix + 7] += ndi.shift(P, (y - iy, x - ix), order=1, mode="constant")
    psi = np.array([ndi.correlate(img[i], G, mode="constant") for i in range(N)]); best = -1.0
    for cx in np.arange(np.round(v[0] / DV) - 1, np.round(v[0] / DV) + 2) * DV:
        for cy in np.arange(np.round(v[1] / DV) - 1, np.round(v[1] / DV) + 2) * DV:
            sh = np.rint(np.outer(t, [cx, cy])).astype(int); S = np.zeros((H, W))
            for i in range(N):
                S += np.roll(np.roll(psi[i], -sh[i, 1], 0), -sh[i, 0], 1)
            best = max(best, float(S[20:40, 40:80].max()))
    return best / N / (G * G).sum() / CFLUX


mov = [moving(np.array([-7.83, 1.24]) + rng.uniform(-0.4, 0.4, 2), 60 + rng.uniform(-.5, .5), 30 + rng.uniform(-.5, .5)) for _ in range(60)]
print(f"CFLUX {CFLUX:.4f}")
print(f"static plant read at its own pixel: {np.mean(static):.3f} of its flux")
print(f"moving plant, best pixel and path: {np.mean(mov):.3f} of its flux ({-2.5 * math.log10(np.mean(mov)):.2f} mag)")
