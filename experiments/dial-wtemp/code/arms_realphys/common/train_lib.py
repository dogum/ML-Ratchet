"""arms_realphys training code (agent Rb). NOT used at predict time.

Rung table, label-free physics caches for real-train basins, R3's energy-balance penalty, candidate folders.

Folders:
  <GROUP>/<arm>/                    the released arm (registered): arm.json, predict.py, weights/, calib/ (R1), ...
  <GROUP>/<arm>/labels_used.json    THE ledger: every training run of every rung reads labels through
                                    tempdata.LabelBudget with this ledger (same subset -> same entry)
  <GROUP>/<arm>/work/cand/<rung>/   rung candidates (arm-like folders evaluate_dev.py can score; ignored by exam.py)
  <GROUP>/work/cache/               label-free physics channels of real-train basins (default params: p0/; R1's
                                    member-calibrated params: cal_<member>/)
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rp  # noqa: E402
from rp import GROUP, L, PS  # noqa: E402

WARM = L.WARM
ARMS = {'r1': 'r1_calib_discrepancy', 'r2': 'r2_phys_residual', 'r3': 'r3_phys_penalty'}
import hashlib  # noqa: E402
PS_SHA = hashlib.sha256(open(PS.__file__, 'rb').read()).hexdigest()
# caches are keyed by the physics_shared.py version, so an edit to it can never feed stale physics
CACHE = os.path.join(GROUP, 'work', 'cache', PS_SHA[:12])

# --------------------------------------------------------------------------------------------- the rung table
# hooks: learner hooks; arm: arm.json content (predict-time physics); loss: R3 penalty; unlab: share of windows
# drawn from unlabelled real-train basins (R3 collocation windows)
RUNGS = {
    'r1': {
        'r0': {'change': 'base: pooled calibration (one thermal set per member, DE on the member labels) + residual '
                         'learner on obs - calibrated physics',
               'arm': {'kind': 'r1', 'extras': ['tw_cal'], 'params': 'calib'},
               'hooks': {'extras': ['tw_cal'], 'target': 'residual', 'residual_of': 'tw_cal'}},
        'r1': {'change': '+ calibrated physics states T_e, T_in, log10 beta as extra inputs',
               'arm': {'kind': 'r1', 'extras': ['tw_cal', 'te', 'tin', 'logbeta'], 'params': 'calib'},
               'hooks': {'extras': ['tw_cal', 'te', 'tin', 'logbeta'], 'target': 'residual', 'residual_of': 'tw_cal'}},
    },
    'r2': {
        'r0': {'change': 'base: P0 physics Tw as an input + residual target (obs - P0)',
               'arm': {'kind': 'r2', 'extras': ['tw_phys'], 'params': 'default'},
               'hooks': {'extras': ['tw_phys'], 'target': 'residual', 'residual_of': 'tw_phys'}},
        'r1': {'change': '+ P0 physics states T_e, T_in, log10 beta as extra inputs',
               'arm': {'kind': 'r2', 'extras': ['tw_phys', 'te', 'tin', 'logbeta'], 'params': 'default'},
               'hooks': {'extras': ['tw_phys', 'te', 'tin', 'logbeta'], 'target': 'residual',
                         'residual_of': 'tw_phys'}},
    },
    'r3': {
        'r0': {'change': 'base: real labels + heat-budget penalty (lambda 0.25, no tolerance) on every target day of '
                         'labelled windows and of 8/32 unlabelled real-train collocation windows',
               'arm': {'kind': 'r3', 'extras': [], 'params': 'default'},
               'hooks': {}, 'loss': {'lam': 0.25, 'delta': 0.0}, 'unlab': 0.25},
        'r1': {'change': 'penalty made epsilon-insensitive: only departures beyond delta = 1.5 degC from the heat '
                         'budget count (P0 parameters are ~2 degC off on dev, so smaller departures are not evidence '
                         'against the physics); lambda 0.25 and the windows unchanged',
               'arm': {'kind': 'r3', 'extras': [], 'params': 'default'},
               'hooks': {}, 'loss': {'lam': 0.25, 'delta': 1.5}, 'unlab': 0.25},
    },
}


def rung(arm, r):
    return RUNGS[arm][r]


def arm_dir(arm):
    return os.path.join(GROUP, ARMS[arm])


def cand_dir(arm, r):
    return os.path.join(arm_dir(arm), 'work', 'cand', r)


def ledger_dir(arm):
    return arm_dir(arm)


# --------------------------------------------------------------------------------------------- physics caches
def _cache_path(sub, uid):
    return os.path.join(CACHE, sub, f'{uid}.npz')


def phys_cached(b, params=None, sub='p0'):
    """All physics channels of a (real-train) batch, cached on disk under GROUP/work/cache/<sub>/ (label-free).
    Returns dict tw_phys, te, tin, logbeta, tau_d (T,) float64."""
    p = _cache_path(sub, b['uid'])
    if os.path.exists(p):
        z = np.load(p)
        if len(z['tw_phys']) == len(b['dates']):
            return {k: z[k] for k in z.files}
    out = PS.run(b, params)
    import pandas as pd
    ts = out['ts'].reindex(pd.DatetimeIndex(np.asarray(b['dates']).astype('datetime64[D]')))
    ch = {'tw_phys': ts['Tw'].values.astype(float), 'te': ts['T_e'].values.astype(float),
          'tin': ts['T_in'].values.astype(float),
          'logbeta': np.log10(np.maximum(ts['beta'].values.astype(float), 1e-6)),
          'tau_d': ts['tau_d'].values.astype(float)}
    # identical to the predict-time channels (physics_shared.physics_channels) by construction; checked in tests
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p + '.tmp.npz', **ch)
    os.replace(p + '.tmp.npz', p)
    return ch


def extras_fn_for(spec_arm, params=None, sub='p0'):
    names = spec_arm.get('extras') or []
    if not names:
        return None

    def fn(b):
        ch = phys_cached(b, params, sub)
        return np.stack([ch[rp.PS_NAME[n]] for n in names], 1)
    return fn


def r3_aux(b, params=None, sub='p0'):
    """R3 aux channels (T, 3): [T_ss+, s, w].
    T_ss = (T_in + beta T_e) / (1 + beta): steady state of the channel heat budget (StreamHeat README section 1),
    floored at 0 degC (ice). s = tau / (1 + beta) (days): the storage coefficient of the linearised budget
        tau dT/dt = (T_in - T) + beta (T_e - T)   <=>   T + tau/(1+beta) dT/dt = T_ss.
    w = exp(-|d ln Q| / 0.2): steady-flow weight (down-weights flood rises/recessions where Q_in != Q)."""
    return r3_aux_from(phys_cached(b, params, sub), np.asarray(b['q_mm'], float))


def r3_aux_from(ch, q):
    """r3_aux from physics channels (dict: te, tin, logbeta, tau_d) and the daily discharge q (mm/d, NaN allowed)."""
    beta = 10.0 ** ch['logbeta']
    tss = np.maximum((ch['tin'] + beta * ch['te']) / (1.0 + beta), 0.0)
    s = ch['tau_d'] / (1.0 + beta)
    lq = np.log(np.maximum(np.where(np.isfinite(q), q, np.nan), 1e-3))
    d = np.abs(np.diff(lq, prepend=lq[0]))
    w = np.exp(-np.where(np.isfinite(d), d, 0.0) / 0.2)
    return np.stack([tss, s, w], 1)


def r3_loss(lam, delta=0.0):
    """extra_loss for R3: lam x weighted mean over target days 2..364 of the window of
        e_t = relu(|m_t + s_t (m_{t+1} - m_{t-1}) / 2 - T_ss_t| - delta),   penalty = sum w e^2 / sum w / 8^2
    where m is the network's predicted mean (degC): the daily heat-budget residual of the predicted series, in degC,
    under StreamHeat's linearised budget with P0 (default) parameters. Same /8^2 scale as the MSE part of the loss.
    Acts on every window day, labelled or not (that is where it adds information)."""
    import torch

    def f(ctx):
        a = ctx['aux']
        m = ctx['mean'][:, WARM:]
        a = a[:, WARM:]
        tss, s, w = a[..., 0], a[..., 1], a[..., 2]
        dm = (m[:, 2:] - m[:, :-2]) * 0.5
        e = m[:, 1:-1] + s[:, 1:-1] * dm - tss[:, 1:-1]
        if delta > 0:
            e = torch.relu(e.abs() - delta)
        ww = w[:, 1:-1]
        return lam * (ww * e ** 2).sum() / ww.sum().clamp_min(1e-6) / 64.0
    return f


K0 = {'id': 'k0', 'k': 0, 'subset': 'none', 'rep': 0}


def k0_sources(arm, r):
    """Sources of the zero-real-label member k0 of rung r: the rung's recipe with SIM labels in place of real ones.
    std-bank sims 0..1999 (tw_obs targets), physics channels = physics_shared on the sim batch (simphys cache; the
    same function the arm runs at predict time), R1: no labels -> nothing to calibrate -> default parameters.
    R3 keeps its 25 % unlabelled real-train collocation windows (inputs only). No LabelBudget, no real labels."""
    import simphys
    R = rung(arm, r)
    names = R['arm'].get('extras') or []
    idx = np.arange(simphys.N_SIM)
    ex = simphys.extras_fn(names) if names else None
    aux = simphys.r3_aux_fn if 'loss' in R else None
    src = L.BankSource('std', extras_fn=ex, aux_fn=aux, idx=idx)
    sources = [(src, 1.0 - R.get('unlab', 0.0))]
    if R.get('unlab'):
        sources.append((unlabelled_source(lambda b: r3_aux(b), extras_fn_for(R['arm'])), R['unlab']))
    return sources


def unlabelled_source(aux_fn, extras_fn=None):
    """Unlabelled real-train windows (inputs only; inputs are free, HARNESS section 7) of all 66 real-train basins."""
    import bake
    items = []
    for g in bake.real_train_basins():
        b = bake.real_train_batch(g)
        items.append({'batch': b, 'y': None, 'aux': aux_fn(b), 'extras': None if extras_fn is None else extras_fn(b)})
    return L.BatchSource(items, name='real_unlab')


# --------------------------------------------------------------------------------------------- candidate folders
PREDICT_PY = '''"""{arm_id}: predict.py (agent Rb). Physics extras from the batch only (arms_common/physics_shared.py);
the shared learner (arms_common/learner.py) in numpy. All logic in arms_realphys/common/rp.py."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
d = HERE
while not os.path.exists(os.path.join(d, 'arms_realphys', 'common', 'rp.py')):
    d = os.path.dirname(d)
    if d == '/':
        raise ImportError('arms_realphys/common/rp.py not found above ' + HERE)
sys.path.insert(0, os.path.join(d, 'arms_realphys', 'common'))


def _numba_memory_only():
    """Compile StreamHeat/WaterSim kernels in memory (numba cache=False), so predict time reads no on-disk numba cache
    (register.py audits every file opened at predict time; compiled caches are not part of the hashed artefact). Same
    workaround as arms_zero/p0_physics/predict.py. Numerics are unchanged (same kernels); costs one compile per process."""
    if 'watersim' in sys.modules or 'streamheat' in sys.modules:
        return
    try:
        import numba
    except ImportError:
        return
    if getattr(numba.njit, '_memory_only', False):
        return
    _orig = numba.njit

    def njit(*a, **kw):
        kw['cache'] = False
        return _orig(*a, **kw)
    njit._memory_only = True
    numba.njit = njit


_numba_memory_only()
import rp  # noqa: E402

predict, predict_many = rp.make_predict(HERE)
'''


def extra_files(dirpath):
    """ratchet.json extra_files relative to dirpath: the shared learner, physics_shared, StreamHeat, our common/."""
    w = os.path.dirname(GROUP)
    tgt = [os.path.join(w, 'arms_common', 'learner.py'), os.path.join(w, 'arms_common', 'physics_shared.py'),
           os.path.join(w, 'streamheat', 'streamheat'), os.path.join(w, 'streamheat', 'vendor'),
           os.path.join(w, 'streamheat', 'vendor', 'watersim', '__pycache__', 'watersim_src.sha1'),
           os.path.join(GROUP, 'common', 'rp.py')]
    return [os.path.relpath(t, dirpath) for t in tgt]


def write_cand(arm, r, members):
    d = cand_dir(arm, r)
    os.makedirs(os.path.join(d, 'weights'), exist_ok=True)
    json.dump(rung(arm, r)['arm'], open(os.path.join(d, 'arm.json'), 'w'), indent=1)
    open(os.path.join(d, 'predict.py'), 'w').write(PREDICT_PY.format(arm_id=f'{ARMS[arm]} candidate {r}'))
    meta = {'arm_id': f'{ARMS[arm]}_cand_{r}', 'label': f'{ARMS[arm]} rung {r} candidate (work/, not an arm)',
            'approach': arm.upper(), 'family': 'lstm', 'family_label': 'LSTM (shared learner)', 'group': 'realphys',
            'protocols': ['ungauged'], 'numpy_only': True, 'numpy_only_reason': '',
            'compute': {'train_cpu_hours': 0.0, 'notes': 'candidate'},
            'feature_engineering': 'see arm.json', 'real_labels': {'dev_use': ['gate'], 'notes': 'candidate'},
            'members': members, 'headline': 'kall', 'extra_files': extra_files(d), 'margin': 0.01,
            'rule': 'candidate', 'rungs': [{'id': r, 'change': rung(arm, r)['change'], 'decision': 'released',
                                            'why': 'candidate'}], 'released': r}
    json.dump(meta, open(os.path.join(d, 'ratchet.json'), 'w'), indent=1)
    open(os.path.join(d, 'card.md'), 'w').write(f'# {ARMS[arm]} rung {r} candidate\n\n{rung(arm, r)["change"]}\n')
    return d


def copy_release(arm, r, members):
    """Copy the released rung's weights (+ calib for R1) and arm.json into the arm folder."""
    src, dst = cand_dir(arm, r), arm_dir(arm)
    os.makedirs(os.path.join(dst, 'weights'), exist_ok=True)
    for m in members:
        shutil.copy2(os.path.join(src, 'weights', f'{m["id"]}.npz'), os.path.join(dst, 'weights', f'{m["id"]}.npz'))
    shutil.copy2(os.path.join(src, 'arm.json'), os.path.join(dst, 'arm.json'))
    open(os.path.join(dst, 'predict.py'), 'w').write(PREDICT_PY.format(arm_id=ARMS[arm]))
