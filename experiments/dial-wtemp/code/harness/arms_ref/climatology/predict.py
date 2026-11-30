"""Climatology arm (dumb baseline): pooled day-of-year mean water temperature of the member's real-train labels.
numpy only. predict(batch, member) -> {'mean', 'q05'..'q95'} degC."""
import json
import os
import numpy as np

_P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')))
_QB = np.array([-1e9, 4.0, 10.0, 18.0, 1e9])
_KEYS = ['q05', 'q25', 'q50', 'q75', 'q95']


def predict(batch, member):
    p = _P[member]
    nw, nt = batch['n_warm'], batch['n_target']
    m = np.asarray(p['table'])[np.asarray(batch['doy'][nw:nw + nt]) - 1]
    k = np.clip(np.searchsorted(_QB, m, side='right') - 1, 0, 3)
    Q = np.maximum(np.sort(m[:, None] + np.asarray(p['bands'])[k], 1), 0.0)
    out = {'mean': m}
    out.update({kk: Q[:, i] for i, kk in enumerate(_KEYS)})
    return out
