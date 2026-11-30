"""Size the S3 alignment term a priori: hidden-state statistics of the S1 base model (pretrained s1_r0_seed0.pt) on
24 sim + 8 unlabelled real windows per step, 20 draws."""
import sys, numpy as np, time
sys.path.insert(0, '/home/claude/wtemp/arms_common'); sys.path.insert(0, '/home/claude/wtemp/arms_zero/scripts')
import learner as L, unlab, torch
torch.set_num_threads(1)
net, cfg = L.load_torch('/home/claude/wtemp/arms_common/pretrained/s1_r0_seed0.pt')
src_s = L.BankSource('std'); t = time.time(); src_r = unlab.pool_source(); print('pool', time.time() - t)
rng = np.random.default_rng(0)
import losses
res = []
for k in range(20):
    a = src_s.sample(rng, 24); b = src_r.sample(rng, 8)
    x = torch.from_numpy(np.concatenate([a['x'], b['x']])); y = torch.from_numpy(np.concatenate([a['y'], b['y']]))
    with torch.no_grad():
        mean, q, h = net(x)
        bl = L.base_loss(cfg, mean, q, y)[0].item()
        src = ['std'] * 24 + ['real_unlab'] * 8
        parts = losses.coral_parts(h, src)
    res.append([bl] + [float(p) for p in parts])
r = np.array(res); print('base_loss, mean_term, cov_term: mean', r.mean(0), 'sd', r.std(0))
