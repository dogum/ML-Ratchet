"""P0 bands, zero real labels: empirical quantiles of (Tw_obs - physics) on the TRAINING std bank (sims 0..599; not
the frozen val set), where physics = physics_shared.p0_mean(batch) exactly as P0 predicts on a real batch (spec from the
batch, the sim's discharge as 'observed' discharge, StreamHeat defaults). Pooled over every target day.
Writes p0_physics/p0_bands.json (offsets q05..q95 in degC; the widen factor is fitted on dev later by p0_widen.py)."""
import json, os, sys, time
sys.path.insert(0, '/home/claude/wtemp/arms_common'); sys.path.insert(0, '/home/claude/wtemp/harness')
import numpy as np
import banks, physics_shared as PS
B = banks.Bank('std')
res = []
t = time.process_time()
for i in range(600):
    b = B.batch(i)
    res.append(B.target(i) - PS.p0_mean(b))
r = np.concatenate(res)
r = r[np.isfinite(r)]
qs = [0.05, 0.25, 0.5, 0.75, 0.95]
off = {f'q{int(q * 100):02d}': float(np.quantile(r, q)) for q in qs}
out = {'what': __doc__, 'n_sims': 600, 'n_days': int(r.size), 'offsets_degC': off, 'resid_mean': float(r.mean()),
       'resid_rmse': float(np.sqrt((r ** 2).mean())), 'physics_shared_sha256': banks.sha256_file(PS.__file__),
       'cpu_s': round(time.process_time() - t, 1)}
os.makedirs('/home/claude/wtemp/arms_zero/work/p0', exist_ok=True)
json.dump(out, open('/home/claude/wtemp/arms_zero/work/p0/p0_bands_sim.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'what'}, indent=1))
