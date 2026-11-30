"""arms_realphys (agent Rb): shared code of the three real-label + physics arms R1, R2, R3.

Predict-time code (imported by every arm's predict.py; hashed through ratchet.json "extra_files"):
    extras_for(batch, arm_cfg, member, arm_dir)  ->  (T, k) extra learner channels from the batch ONLY
    make_predict(arm_dir)                        ->  predict(batch, member), predict_many(batches, member)

Each arm folder (and each rung candidate under <arm>/work/cand/<rung>/) holds `arm.json`:
    {"kind": "r1"|"r2"|"r3", "extras": ["tw_phys", "te", ...], "params": "default"|"calib"}
  - "default": StreamHeat default thermal parameters (P0's physics, physics_shared.physics_channels(b)).
  - "calib":   the member's pooled calibration, <arm_dir>/calib/<member>.json {"params": {...}} (R1).
  Channel names: tw_phys (StreamHeat Tw), te (equilibrium temperature), tin (inflow temperature), logbeta
  (log10 of the exchange number). For R1 the residual channel is called tw_cal (= tw_phys under calibrated params).

Physics comes only from arms_common/physics_shared.py (agent Z), so P0, R1, R2, R3 and A1 run one definition.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP = os.path.dirname(HERE)
WTEMP = os.path.dirname(GROUP)
for _p in (os.path.join(WTEMP, 'arms_common'), os.path.join(WTEMP, 'harness'), os.path.join(WTEMP, 'streamheat')):
    if _p not in sys.path:
        sys.path.append(_p)

import learner as L  # noqa: E402
import physics_shared as PS  # noqa: E402

PS_NAME = {'tw_phys': 'tw_phys', 'tw_cal': 'tw_phys', 'te': 'te', 'tin': 'tin', 'logbeta': 'logbeta'}


def __getattr__(name):
    """EXTRA_NORM (training only): input normalisation of the physics channels = the frozen norm.json statistics of
    their bank analogues. Lazy, so predict time never reads norm.json (the exported weights carry the normalisation)."""
    if name == 'EXTRA_NORM':
        n = L.norm()['channels']
        return {'tw_phys': n['tw_p0'], 'tw_cal': n['tw_p0'], 'te': n['te'], 'tin': n['tin'], 'logbeta': n['logbeta']}
    raise AttributeError(name)


def read_cfg(arm_dir):
    return json.load(open(os.path.join(arm_dir, 'arm.json')))


_CAL = {}


def calib_params(arm_dir, member):
    """The member's pooled-calibration thermal parameters (R1), from the arm folder (hashed artefact)."""
    k = (arm_dir, member)
    if k not in _CAL:
        _CAL[k] = json.load(open(os.path.join(arm_dir, 'calib', f'{member}.json')))['params']
    return dict(_CAL[k]) or None      # {} (the k0 member: no labels) -> StreamHeat defaults


def params_for(cfg, arm_dir, member):
    return calib_params(arm_dir, member) if cfg.get('params') == 'calib' else None


def extras_for(batch, cfg, member=None, arm_dir=None, params=None):
    """(T, k) float64 learner extras from the batch only, or None when the arm has no extra inputs."""
    names = cfg.get('extras') or []
    if not names:
        return None
    p = params if params is not None else params_for(cfg, arm_dir, member)
    ch = PS.physics_channels(batch, p)
    return np.stack([ch[PS_NAME[n]] for n in names], 1)


def make_predict(arm_dir):
    """predict / predict_many for an arm folder holding arm.json + weights/<member>.npz (+ calib/ for R1)."""
    arm_dir = os.path.abspath(arm_dir)
    cfg = read_cfg(arm_dir)
    models = {}

    def model(member):
        if member not in models:
            models[member] = L.Model(os.path.join(arm_dir, 'weights', f'{member}.npz'))
        return models[member]

    def predict(batch, member):
        return model(member).predict(batch, extras_for(batch, cfg, member, arm_dir))

    def predict_many(batches, member):
        ex = [extras_for(b, cfg, member, arm_dir) for b in batches]
        return model(member).predict_many(batches, None if ex[0] is None else ex)

    return predict, predict_many
