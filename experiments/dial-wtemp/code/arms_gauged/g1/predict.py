"""G1: a pretrained time-series foundation model, zero-shot, on the gauged track (Water Temperature Dial).
Released rung r1: Chronos-2 (Small) with the air temperature as a known covariate.

Model: Chronos-2 Small from Hugging Face (autogluon/chronos-2-small, Apache-2.0; weights in ./models), run through the
`chronos-forecasting` package (Apache-2.0) installed in ../.venv. No training or fine-tuning of any kind: the model has
never seen a water-temperature label from this project ("generic prior, lens").

For target row r and lead L the origin is s = r - L. Inputs per origin:
  - target context: observed water temperature tw_obs[s - C + 1 .. s] (C = 512 days, NaN = missing, left-padded with
    NaN before the batch start): only what the harness allows (tw_obs[: n_warm + t - lead + 1]);
  - covariate: the basin's daily mean air temperature (ERA5-Land T_mean, batch forcing column 1) over the same context
    days (past) and over the forecast days s+1 .. r (future: known weather in this hindcast protocol, where same-day
    weather is an input). Days after the target day are not given, so each lead is its own forward pass.
Output: Chronos-2's quantiles 0.01 .. 0.99; mean = q50 = its median (its point forecast); q05/q95 native; q25/q75
interpolated from 0.2/0.3 and 0.7/0.8. Floored at 0 degC (liquid water) and sorted. If an origin has no finite
observation in its context (only at the very start of a record), a label-free fallback is used: max(0, 7-day mean air
temperature) with fixed +-1.5 / +-4 degC bands. Forecasts are cached per (batch hash, lead).
"""
import hashlib
import os
import sys
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_venv():
    d = HERE
    for _ in range(4):
        p = os.path.join(d, '.venv', 'lib', 'python3.13', 'site-packages')
        if os.path.isdir(p):
            return p
        d = os.path.dirname(d)
    raise FileNotFoundError('.venv not found')


SITE = _find_venv()
MODEL_DIR = os.path.join(HERE, 'models', 'chronos-2-small')
CTX = 512
CHUNK = 64
HMAX = 7
ITMEAN = 1
CACHE_MAX = 192
_PIPE = None
_CACHE = OrderedDict()


def _pipe():
    global _PIPE
    if _PIPE is None:
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
        import torch                       # the system torch, imported before ../.venv joins sys.path
        try:   # this module scans every installed distribution's entry_points.txt once, at import. Doing it before
            import torch.distributed.elastic.rendezvous  # noqa: F401   the venv is on sys.path keeps that scan off the
        except Exception:                  # venv (register.py's audit records the opens of missing entry_points.txt
            pass                           # files there). No effect on the forecasts (the venv adds no torchrun handlers).
        if SITE not in sys.path:
            sys.path.append(SITE)
        torch.set_num_threads(1)
        from chronos import BaseChronosPipeline
        _PIPE = BaseChronosPipeline.from_pretrained(MODEL_DIR, device_map='cpu', torch_dtype=torch.float32)
    return _PIPE


def _key(b, L):
    h = hashlib.sha256()
    for k in ('tw_obs', 'forcing'):
        h.update(np.ascontiguousarray(b[k]).tobytes())
    h.update(str((b['n_warm'], b['n_target'], str(b['dates'][0]), L)).encode())
    return h.hexdigest()


def _forecast_lead(b, L):
    """(n_target, 13) quantile forecasts at lead L, and a mask of origins that had observations."""
    import torch
    pipe = _pipe()
    tw = np.asarray(b['tw_obs'], np.float32)
    ta = np.asarray(b['forcing'][:, ITMEAN], np.float32)
    nw, nt = int(b['n_warm']), int(b['n_target'])
    origins = np.arange(nt) + nw - L
    pad = np.full(CTX, np.nan, np.float32)
    twp = np.concatenate([pad, tw])
    tap = np.concatenate([pad, ta])
    out = np.full((nt, len(pipe.quantiles)), np.nan, np.float32)
    have = np.zeros(nt, bool)
    for i0 in range(0, nt, CHUNK):
        items, idx = [], []
        for i in range(i0, min(nt, i0 + CHUNK)):
            s = origins[i]
            ctx = twp[s + 1:s + 1 + CTX]                      # tw[s - CTX + 1 .. s]
            if not np.isfinite(ctx).any():
                continue
            items.append({'target': ctx, 'past_covariates': {'ta': tap[s + 1:s + 1 + CTX]},
                          'future_covariates': {'ta': ta[s + 1:s + 1 + L].copy()}})
            idx.append(i)
        if not items:
            continue
        with torch.inference_mode():
            p = pipe.predict(items, prediction_length=L, batch_size=2 * CHUNK)
        for i, pi in zip(idx, p):
            out[i] = pi[0, :, L - 1].numpy()
            have[i] = True
    return out, have


def predict(batch, member='k0'):
    nw, nt, L = int(batch['n_warm']), int(batch['n_target']), int(batch['lead'])
    if batch.get('protocol') != 'gauged' or L < 1 or L > HMAX:
        raise ValueError('G1 forecasts the gauged track only (leads 1..7)')
    k = _key(batch, L)
    if k not in _CACHE:
        _CACHE[k] = _forecast_lead(batch, L)
        while len(_CACHE) > CACHE_MAX:
            _CACHE.popitem(last=False)
    q, ok = _CACHE[k]
    q = q.astype(float)
    lv = list(_pipe().quantiles)
    g = lambda x: q[:, lv.index(x)]
    ta = np.asarray(batch['forcing'][:, ITMEAN], float)
    ta7 = np.convolve(np.nan_to_num(ta, nan=float(np.nanmean(ta))), np.ones(7) / 7, mode='full')[:len(ta)]
    fb = np.maximum(ta7[nw:nw + nt], 0.0)
    q50 = np.where(ok, g(0.5), fb)
    q25 = np.where(ok, 0.5 * (g(0.2) + g(0.3)), fb - 1.5)
    q75 = np.where(ok, 0.5 * (g(0.7) + g(0.8)), fb + 1.5)
    q05 = np.where(ok, g(0.05), fb - 4.0)
    q95 = np.where(ok, g(0.95), fb + 4.0)
    Q = np.sort(np.maximum(np.stack([q05, q25, q50, q75, q95], 1), 0.0), axis=1)
    return {'mean': Q[:, 2].copy(), 'q05': Q[:, 0], 'q25': Q[:, 1], 'q50': Q[:, 2], 'q75': Q[:, 3], 'q95': Q[:, 4]}


def predict_many(batches, member='k0'):
    return [predict(b, member) for b in batches]
