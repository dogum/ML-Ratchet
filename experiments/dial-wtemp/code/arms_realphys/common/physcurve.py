"""R1 information only (agent Rb): what pooled calibration ALONE buys on dev, member by member (no learner).

For every R1 member: StreamHeat (physics_shared, observed Q) with the member's pooled-calibrated thermal parameters on
the 10 dev basins' train years (the dev gate's batches); RMSE per basin over labelled days; median over basins.
k0 = the StreamHeat defaults (= P0). Not used for any decision.

usage: python3 physcurve.py      -> r1_calib_discrepancy/work/eval/physics_only_curve.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_lib as T  # noqa: E402
from rp import PS  # noqa: E402


def main():
    import bake
    d = T.arm_dir('r1')
    cal = os.path.join(d, 'calib')
    mem = [T.K0] + bake.curve_members()
    gids = bake.dev_basins()
    B = {g: bake.dev_batch(g, 'ungauged', None) for g in gids}
    O = {g: np.asarray(bake.dev_obs(g), float) for g in gids}
    out = {'what': __doc__.strip().splitlines()[0], 'members': {}, 'curve': {}}
    for m in mem:
        p = json.load(open(os.path.join(cal, f'{m["id"]}.json')))['params'] or None
        r = {}
        for g in gids:
            o = O[g]
            mm = PS.p0_mean(B[g], p)
            ok = np.isfinite(o)
            r[g] = float(np.sqrt(np.mean((mm[ok] - o[ok]) ** 2)))
        out['members'][m['id']] = {'k': m['k'], 'rep': m['rep'], 'dev_median_rmse': float(np.median(list(r.values()))),
                                   'per_basin': {g: round(v, 3) for g, v in r.items()}}
        print(m['id'], round(out['members'][m['id']]['dev_median_rmse'], 3), flush=True)
    for k in sorted({m['k'] for m in mem}):
        v = [x['dev_median_rmse'] for x in out['members'].values() if x['k'] == k]
        out['curve'][str(k)] = {'n_repeats': len(v), 'rmse_median_mean': float(np.mean(v)),
                                'rmse_median_sd': float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
    os.makedirs(os.path.join(d, 'work', 'eval'), exist_ok=True)
    json.dump(out, open(os.path.join(d, 'work', 'eval', 'physics_only_curve.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
