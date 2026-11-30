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
