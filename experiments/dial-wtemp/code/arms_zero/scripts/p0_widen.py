"""Widen-only factor for P0's bands, fitted on dev (recipe step 6): the smallest f >= 1 (grid 0.01) such that the
pooled 5-95 % coverage over all dev labelled days is >= 0.90; also reported per-basin median. Writes widen_factor into
p0_physics/p0_bands.json."""
import json, sys
sys.path.insert(0, '/home/claude/wtemp/harness')
import numpy as np
z = np.load('/home/claude/wtemp/arms_zero/p0_physics/work/eval/r0_preds.npz', allow_pickle=True)
P = json.load(open('/home/claude/wtemp/arms_zero/p0_physics/p0_bands.json'))
O = P['offsets_degC']; c = O['q50']
ms, ys = [], []
for k in z.keys():
    a = np.asarray(z[k], float)          # columns: obs, mean, q05..q95 (harness evaluate.py --save-preds)
    ms.append(a[:, 1]); ys.append(a[:, 0])
def cov(f):
    tot = hit = 0; per = []
    for m, y in zip(ms, ys):
        ok = np.isfinite(y)
        lo = np.maximum(m + c + f * (O['q05'] - c), 0); hi = np.maximum(m + c + f * (O['q95'] - c), 0)
        h = ((y >= lo) & (y <= hi))[ok]; hit += h.sum(); tot += ok.sum(); per.append(h.mean())
    return hit / tot, float(np.median(per))
f = 1.0
while cov(f)[0] < 0.90 and f < 5:
    f = round(f + 0.01, 2)
print('pooled/median cov90 at f=1:', cov(1.0), ' chosen f', f, cov(f))
P['widen_factor'] = f
P['widen_note'] = ('widen-only factor on dev (pooled 5-95 % coverage over dev labelled days >= 0.90; f >= 1). '
                   f'cov90 at f = 1: pooled {cov(1.0)[0]:.3f}, per-basin median {cov(1.0)[1]:.3f}')
json.dump(P, open('/home/claude/wtemp/arms_zero/p0_physics/p0_bands.json', 'w'), indent=1)
