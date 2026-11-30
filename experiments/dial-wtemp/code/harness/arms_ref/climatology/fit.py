"""Fit the climatology arm for every learning-curve member: a pooled day-of-year mean of the member's real-train
labels (31-day circular smoothing) + residual quantile bands. Labels come only through tempdata.LabelBudget, which
writes labels_used.json (audited by register.py). usage: python3 fit.py   (~1 min, one thread)"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
import bake  # noqa: E402
import refs as R  # noqa: E402
import tempdata as td  # noqa: E402
import numpy as np  # noqa: E402

meta = json.load(open(os.path.join(HERE, 'ratchet.json')))
params = {}
batches = {}
for m in meta['members']:
    lb = td.LabelBudget(m['subset'], ledger=os.path.join(HERE, 'labels_used.json'), member=m['id'])
    lab = lb.labels()
    items = []
    for g, s in lab.items():
        if g not in batches:
            batches[g] = bake.real_train_batch(g)
        items.append((batches[g], bake.align(s, batches[g])))
    tab = R.clim_fit(items)
    pred = np.concatenate([R.clim_predict(tab, b) for b, _ in items])
    bands = R.band_fit(pred, np.concatenate([y for _, y in items]))
    params[m['id']] = {'table': tab, 'bands': bands, 'k': lb.k}
    print(m['id'], lb.k, 'labels', int(sum(np.isfinite(y).sum() for _, y in items)), flush=True)
json.dump(params, open(os.path.join(HERE, 'params.json'), 'w'))
