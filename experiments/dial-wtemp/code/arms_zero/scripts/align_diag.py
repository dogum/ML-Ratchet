"""Diagnostic (not a gate): hidden-state moment mismatch (CORAL parts) between sim (std) and unlabelled real windows
for given checkpoints, on the SAME 20 draws of 24 sim + 8 real windows (eval mode). Also the mean predicted water
temperature on the real windows' target days (no labels involved)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/wtemp/arms_common'); sys.path.insert(0, '/home/claude/wtemp/arms_zero/scripts')
import learner as L, unlab, losses, torch
torch.set_num_threads(1)
cks = dict(a.split('=') for a in sys.argv[1:])
src_s = L.BankSource('std'); src_r = unlab.pool_source(log=lambda s: None)
rng = np.random.default_rng(7); draws = [(src_s.sample(rng, 24), src_r.sample(rng, 8)) for _ in range(20)]
out = {}
for name, ck in cks.items():
    net, cfg = L.load_torch(ck); r = []
    for a, b in draws:
        x = torch.from_numpy(np.concatenate([a['x'], b['x']]))
        with torch.no_grad():
            mean, q, h = net(x)
            pm, pc = losses.coral_parts(h, ['std'] * 24 + ['real_unlab'] * 8)
        r.append([float(pm), float(pc), float(mean[:24, 365:].mean()), float(mean[24:, 365:].mean())])
    r = np.array(r).mean(0)
    out[name] = {'mean_term': r[0], 'cov_term': r[1], 'pred_mean_sim_C': r[2], 'pred_mean_real_C': r[3]}
    print(name, json.dumps(out[name]))
json.dump(out, open('/home/claude/wtemp/arms_zero/work/align_diag.json', 'w'), indent=1)
