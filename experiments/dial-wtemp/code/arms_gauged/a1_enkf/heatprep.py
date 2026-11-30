"""A1 physics preparation: StreamHeat on a harness batch, unpacked into the kernel inputs the filter steps.

`prep(batch)` runs the physics ONCE per batch (deterministic, label-free: forcing, discharge, attributes only) and
returns the arrays the EnKF needs on the batch rows 0..T-1:
    Q (m3/s, observed where finite, WaterSim elsewhere, floored as StreamHeat does), Tin, Tgw (inflow and groundwater
    temperatures with default thermal parameters), met (kernel meteorology), P (kernel parameter vector, core.KP),
    state0 (the heat state at row 0 after StreamHeat's cyclic one-year warm-up), tw_phys (the open-loop StreamHeat
    daily mean, i.e. P0-style physics), frac_base (baseflow share of the inflow).
The spec and the simulate() call come from the shared physics module (arms_common/physics_shared.py, agent Z), so A1
runs the same physics as P0/R1/R2/R3. `check_openloop(batch)` verifies that re-stepping the unpacked kernel
inputs reproduces the shared physics' Tw.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WTEMP = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(WTEMP, 'streamheat'), os.path.join(WTEMP, 'arms_common')):
    if p not in sys.path:
        sys.path.append(p)

from streamheat import core  # noqa: E402
from streamheat.simulate import met_for  # noqa: E402


def _shared():
    import physics_shared as PS
    return PS


def prep(b, PS=None):
    PS = PS or _shared()
    out = PS.run(b)                                       # physics_shared: the one StreamHeat run on the batch
    fr = (PS.forcing_frame(b), dict(PS.META))
    ts = out['ts']
    T = len(b['dates'])
    idx = pd.DatetimeIndex(b['dates'])
    ts = ts.reindex(idx)
    hout = out['hydro']
    met_all = met_for(hout, fr)
    hidx = hout['ts'].index
    j = hidx.get_indexer(idx)
    if (j < 0).any():
        raise ValueError('physics run does not cover the batch rows')
    met = {k: np.ascontiguousarray(np.asarray(v, float)[j]) for k, v in met_all.items()}
    P = np.array([out['params']['kernel'][k] for k in core.KP], float)
    Q = np.ascontiguousarray(ts['Q_m3s'].values.astype(float))
    Tin = np.ascontiguousarray(ts['T_in'].values.astype(float))
    Tgw = np.ascontiguousarray(ts['T_gw'].values.astype(float))
    # heat state at row 0: StreamHeat's warm-up (cyclic first year when the forcing does not reach back)
    n1 = min(365, T)
    r0 = core.run(Q[:n1], Tin[:n1], Tgw[:n1], {k: met[k][:n1] for k in met}, P)
    state0 = r0['state'][0].copy()
    return {'Q': Q, 'Tin': Tin, 'Tgw': Tgw, 'met': met, 'P': P, 'state0': state0,
            'tw_phys': ts['Tw'].values.astype(float), 'frac_base': ts['frac_base'].values.astype(float),
            'frac_gw': ts['frac_gw'].values.astype(float)}


def check_openloop(b, PS=None):
    """max |re-stepped kernel - physics_shared tw_phys| over every batch row (should be 0)."""
    PS = PS or _shared()
    pp = prep(b, PS)
    r = core.run(pp['Q'], pp['Tin'], pp['Tgw'], pp['met'], pp['P'], state=pp['state0'][None].copy())
    return float(np.nanmax(np.abs(r['Tmean'][0] - PS.physics_channels(b)['tw_phys'])))
