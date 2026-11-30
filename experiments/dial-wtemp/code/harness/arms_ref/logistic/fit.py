"""Fit the air-to-water logistic arm (Mohseni, Stefan & Erickson 1998, WRR 34(10), 2685-2692) for every learning-curve
member: Tw = mu + (alpha - mu) / (1 + exp(gamma (beta - Ta_w))), Ta_w = trailing w-day mean of ERA5-Land T_mean,
one parameter set pooled over the member's real-train labels (w chosen by least squares on the same labels).
Bands: residual quantiles in 4 bins of the prediction. Labels only via tempdata.LabelBudget.
usage: python3 fit.py   (~2 min, one thread)"""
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
params, batches = {}, {}
for m in meta['members']:
    lb = td.LabelBudget(m['subset'], ledger=os.path.join(HERE, 'labels_used.json'), member=m['id'])
    lab = lb.labels()
    items = []
    for g, s in lab.items():
        if g not in batches:
            batches[g] = bake.real_train_batch(g)
        items.append((batches[g], bake.align(s, batches[g])))
    p = R.fit_logistic(items)
    pred = np.concatenate([R.logistic_predict(p, b) for b, _ in items])
    y = np.concatenate([y for _, y in items])
    params[m['id']] = {'p': [float(x) for x in p], 'bands': R.band_fit(pred, y), 'k': lb.k,
                       'train_rmse': float(np.sqrt(np.nanmean((pred - y) ** 2)))}
    print(m['id'], lb.k, [round(x, 3) for x in p], round(params[m['id']]['train_rmse'], 3), flush=True)
json.dump(params, open(os.path.join(HERE, 'params.json'), 'w'), indent=0)
