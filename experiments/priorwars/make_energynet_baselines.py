"""Rebuild EnergyNet's exam baselines file (data/exam_ved.parquet) for Prior Wars round 2 (ROUND2_PREREG.md 7.5).

Round 1 took it from v1.0's exam.py, which also scores EnergyNet on the exam. This writes only what
adapters/energynet.baselines_exam reads: trip_id and the four baseline estimates, one row per real_ved_exam trip, in
its order. b_label, b_vsp and b_class are columns of real_ved_exam_meta.parquet; E_phys is the physics estimate the
features carry (E x vr, as v1.0's evaluate.predict_real computes it). No truth column is read or written.
Usage (with $PW_WORK_ENERGYNET set): python make_energynet_baselines.py"""
import numpy as np
import pandas as pd
from adapters import energynet as A

X, _, Es, M = A._real('ved_exam')
out = pd.DataFrame({'trip_id': M['trip_id'].values, 'b_label': M['b_label'].values, 'b_vsp': M['b_vsp'].values,
                    'b_class': M['b_class'].values, 'E_phys': Es})
assert np.isfinite(out['E_phys']).all()
out.to_parquet(f'{A.EN}/data/exam_ved.parquet', index=False)
print('wrote', len(out), 'trips to', f'{A.EN}/data/exam_ved.parquet')
