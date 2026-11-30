"""Test arms_shared/physics.py on the 10 dev batches (+ 3 std-bank sims). Writes arms_zero/work/arms_shared_test/test.json"""
import json, sys, time, hashlib
sys.path.insert(0, '/home/claude/wtemp/arms_shared'); sys.path.insert(0, '/home/claude/wtemp/harness')
import numpy as np
import physics as PH, physics_shared as PS, bake, banks
import streamheat as sh
out = {'sha256_physics_py': hashlib.sha256(open('/home/claude/wtemp/arms_shared/physics.py', 'rb').read()).hexdigest(),
       'sha256_physics_shared_py': hashlib.sha256(open('/home/claude/wtemp/arms_common/physics_shared.py', 'rb').read()).hexdigest(),
       'basins': {}}
t0 = time.process_time()
rm_def, rm_dev = [], []
for b in bake.dev_batches():
    y = bake.dev_obs(b)
    a = PH.run_physics(b)
    PS.clear_cache(); c = PS.physics_channels(b)
    same = all(np.array_equal(a[k], c[k]) for k in PH.CHANNELS)
    T = len(b['dates']); fin = all(np.isfinite(a[k]).all() and len(a[k]) == T for k in PH.CHANNELS)
    tg = PH.run_physics(b, rows='target')
    p0 = PS.p0_mean(b)
    m = np.isfinite(y)
    r_def = float(np.sqrt(np.mean((tg['tw_phys'][m] - y[m]) ** 2)))
    d = PH.run_physics(b, params=sh.dev_defaults(), rows='target')['tw_phys']
    r_dev = float(np.sqrt(np.mean((d[m] - y[m]) ** 2)))
    rm_def.append(r_def); rm_dev.append(r_dev)
    spec = PH.spec_from_batch(b)
    out['basins'][str(b['uid'])] = {'identical_to_physics_shared': same, 'finite_all_rows': fin,
        'target_slice_eq_p0_mean': bool(np.array_equal(tg['tw_phys'], p0)), 'rmse_defaults': r_def,
        'rmse_dev_defaults': r_dev, 'T': T, 'area_km2': spec['area_km2']}
    print(b['uid'], same, fin, round(r_def, 3), round(r_dev, 3), flush=True)
V = banks.Bank('std')
sims = []
for i in (0, 1, 2):
    b = V.batch(i); a = PH.run_physics(b)
    sims.append(bool(all(np.isfinite(a[k]).all() for k in PH.CHANNELS)))
out['bank_batches_finite'] = sims
out['dev_median_rmse_defaults'] = float(np.median(rm_def))
out['dev_median_rmse_dev_defaults'] = float(np.median(rm_dev))
out['all_identical'] = all(v['identical_to_physics_shared'] for v in out['basins'].values())
out['cpu_s'] = round(time.process_time() - t0, 1)
json.dump(out, open('/home/claude/wtemp/arms_zero/work/arms_shared_test/test.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'basins'}))
