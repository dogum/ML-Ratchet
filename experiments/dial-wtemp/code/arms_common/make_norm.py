"""Write norm.json (FROZEN input standardisation of the shared learner) from the std bank. Run once after the std
bank is assembled; arms never recompute it. dyn: the 16 learner channels over every row of the first 2000 sims;
static: all 6000 sims; channels: every bank channel (for extras). The missing-discharge flag keeps (0, 1). Static
channels with sd < 1e-6 in the bank get sd 1 and are listed in zero_init_cols (their input weights start at 0)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import banks, learner as L
B = banks.Bank('std')
n = min(2000, B.n)
acc = []
for i in range(n):
    X = np.asarray(B.X[i, :-1], np.float32)
    acc.append(L.dyn_features(X[:, :11], X[:, 11], B.doy(i)[:-1])[::3])
D = np.concatenate(acc).astype(np.float64)
dmu, dsd = D.mean(0), D.std(0)
dmu[13], dsd[13] = 0.0, 1.0
st = B.static.astype(np.float64)
smu, ssd = st.mean(0), st.std(0)
zero = [int(16 + j) for j in np.flatnonzero(ssd < 1e-6)]
ssd = np.where(ssd < 1e-6, 1.0, ssd)
ch = {}
for k, nm in enumerate(banks.XCH):
    v = np.asarray(B.X[:n, :-1, k], np.float64); ch[nm] = [float(np.nanmean(v)), float(np.nanstd(v))]
for k, nm in enumerate(banks.YCH):
    v = np.asarray(B.Y[:n, :-1, k], np.float64); ch[nm] = [float(np.nanmean(v)), float(np.nanstd(v))]
out = {'what': 'FROZEN input standardisation of the shared learner (from the std bank; see make_norm.py)',
       'dyn_names': L.DYN_NAMES, 'dyn_mu': dmu.tolist(), 'dyn_sd': dsd.tolist(),
       'static_names': __import__('config').STATIC_NAMES, 'static_mu': smu.tolist(), 'static_sd': ssd.tolist(),
       'zero_init_cols': zero, 'channels': ch, 'bank_sha256_X': json.load(open(os.path.join(HERE, 'MANIFEST.json')))['banks']['std']['sha256']['X.npy'] if os.path.exists(os.path.join(HERE, 'MANIFEST.json')) else None}
json.dump(out, open(os.path.join(HERE, 'norm.json'), 'w'), indent=1)
print('zero-init static columns:', [out['static_names'][j - 16] for j in zero])
print('dyn mu', np.round(dmu, 2)); print('dyn sd', np.round(dsd, 2))
print('static mu', np.round(smu, 2)); print('static sd', np.round(ssd, 3))
