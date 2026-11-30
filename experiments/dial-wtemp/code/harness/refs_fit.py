"""Fit the pooled harness reference rows once (a2s_pooled: air2stream, one parameter set over every real-train
station-year). Labels via tempdata.LabelBudget('kall'); ledger results/refs_labels_used.json.
Writes results/refs_params.json. usage: python3 refs_fit.py   (~10-20 min, one thread, numba)"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import numpy as np  # noqa: E402
import bake  # noqa: E402
import refs as R  # noqa: E402
import tempdata as td  # noqa: E402

t0 = time.process_time()
lb = td.LabelBudget('kall', ledger=os.path.join(C.RESULTS, 'refs_labels_used.json'), member='a2s_pooled')
lab = lb.labels()
items = []
for g, s in lab.items():
    b = bake.real_train_batch(g)
    items.append((b, bake.align(s, b)))
p = R.fit_a2s(items)
pred = np.concatenate([R.a2s_predict(p, b) for b, _ in items])
y = np.concatenate([y for _, y in items])
P = R.load_params()
P['a2s_pooled'] = {'p': [float(x) for x in p], 'bands': R.band_fit(pred, y), 'k': lb.k,
                   'train_rmse': float(np.sqrt(np.nanmean((pred - y) ** 2))),
                   'cpu_s': round(time.process_time() - t0, 1)}
json.dump(P, open(R.REF_FILE, 'w'), indent=1)
print(P['a2s_pooled'])
