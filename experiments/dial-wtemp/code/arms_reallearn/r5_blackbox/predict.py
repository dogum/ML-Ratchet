"""predict.py template for an arm built on the shared learner (copy into your arm folder and adapt).
Weights: one exported .npz per member in weights/<member>.npz (learner.export). Add the shared learner to
ratchet.json "extra_files" (relative path to /home/claude/wtemp/arms_common/learner.py) so it is hashed.
If the model has extra input channels, compute them from the batch ONLY (e.g. a StreamHeat run) in extras(batch)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
d = HERE
while not os.path.exists(os.path.join(d, 'arms_common', 'learner.py')):
    d = os.path.dirname(d)
    if d == '/':
        raise ImportError('arms_common/learner.py not found above ' + HERE)
sys.path.insert(0, os.path.join(d, 'arms_common'))
import learner  # noqa: E402

_M = {}


def _model(member):
    if member not in _M:
        _M[member] = learner.Model(os.path.join(HERE, 'weights', f'{member}.npz'))
    return _M[member]


def extras(batch):
    """(T, k) extra channels for this batch, or None (no extras). Must use the batch only."""
    return None


def predict(batch, member):
    e = extras(batch)
    return _model(member).predict(batch, e)


def predict_many(batches, member):
    ex = [extras(b) for b in batches]
    return _model(member).predict_many(batches, None if ex[0] is None else ex)


# ---- arm extras: trailing 7- and 30-day mean air temperature from the batch forcing (no physics; = rl.air_memory)
import numpy as _np  # noqa: E402


def extras(batch):  # noqa: F811
    t = _np.asarray(batch['forcing'], _np.float64)[:, 1]
    t = _np.where(_np.isfinite(t), t, _np.nanmean(t))
    c = _np.concatenate([[0.0], _np.cumsum(t)])
    out = []
    for w in (7, 30):
        i = _np.arange(1, len(t) + 1)
        lo = _np.maximum(i - w, 0)
        out.append((c[i] - c[lo]) / (i - lo))
    return _np.stack(out, -1).astype(_np.float32)


def predict(batch, member):  # noqa: F811   (models without extra channels, e.g. k0, get none)
    M = _model(member)
    return M.predict(batch, extras(batch) if M.k_extras else None)


def predict_many(batches, member):  # noqa: F811
    M = _model(member)
    return M.predict_many(batches, [extras(b) for b in batches] if M.k_extras else None)
