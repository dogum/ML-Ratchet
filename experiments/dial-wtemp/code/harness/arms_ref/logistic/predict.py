"""Air-to-water logistic arm (Mohseni et al. 1998), pooled over the member's real-train labels. numpy only.
predict(batch, member) -> {'mean', 'q05'..'q95'} degC."""
import json
import os
import numpy as np

_P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')))
_QB = np.array([-1e9, 4.0, 10.0, 18.0, 1e9])
_KEYS = ['q05', 'q25', 'q50', 'q75', 'q95']
_ITC = 1          # T_mean column of batch['forcing'] (config.DYN)


def _trailing(x, w):
    c = np.cumsum(np.concatenate([[0.0], x]))
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(i - w, 0)
    return (c[i] - c[lo]) / (i - lo)


def predict(batch, member):
    p = _P[member]
    w, mu, al, ga, be = p['p']
    nw, nt = batch['n_warm'], batch['n_target']
    ta = _trailing(np.asarray(batch['forcing'][:, _ITC], float), int(w))[nw:nw + nt]
    m = mu + (al - mu) / (1 + np.exp(np.clip(ga * (be - ta), -50, 50)))
    k = np.clip(np.searchsorted(_QB, m, side='right') - 1, 0, 3)
    Q = np.maximum(np.sort(m[:, None] + np.asarray(p['bands'])[k], 1), 0.0)
    out = {'mean': m}
    out.update({kk: Q[:, i] for i, kk in enumerate(_KEYS)})
    return out
