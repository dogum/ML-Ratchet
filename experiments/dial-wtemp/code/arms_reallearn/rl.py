"""arms_reallearn (agent Ra): recipes for R4 (sim pretrain + real fine-tune) and R5 (black box, real labels only).

Only shared-learner hooks are used (arms_common/learner.py, frozen): init_from, freeze, sources/weights, extras.
A rung spec is a dict:
  init      True -> init_from arms_common/pretrained/s1_r0_seed0.pt (R4)
  mix       share of the 32 windows per step drawn from the std sim bank (0 = real labels only)
  freeze    parameter-name prefixes kept fixed (e.g. ['lstm.'] = head-only fine-tune)
  basin_uniform  True -> windows sample a basin uniformly, then a labelled day in it (default: a station-year uniformly)
  extras    None or 'airmem' (trailing 7- and 30-day mean air temperature from the batch forcing; no physics)
"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np

ROOT = '/home/claude/wtemp/arms_reallearn'
COMMON = '/home/claude/wtemp/arms_common'
PRE = os.path.join(COMMON, 'pretrained', 's1_r0_seed0.pt')
PRE_NPZ = os.path.join(COMMON, 'pretrained', 's1_r0_seed0.npz')
for p in (COMMON, '/home/claude/wtemp/harness', '/home/claude/wtemp'):
    if p not in sys.path:
        sys.path.insert(0, p)

ARMS = {
    'r4': {'arm_id': 'r4_pretrain_finetune', 'approach': 'R4',
           'label': 'Shared LSTM pretrained on StreamHeat sims (S1 recipe), fine-tuned on real labels'},
    'r5': {'arm_id': 'r5_blackbox', 'approach': 'R5',
           'label': 'Shared LSTM on real labels only (black box: no sims, no physics)'},
}
BASE = {'r4': {'init': True, 'mix': 0.0, 'freeze': [], 'basin_uniform': False, 'extras': None},
        'r5': {'init': False, 'mix': 0.0, 'freeze': [], 'basin_uniform': False, 'extras': None}}
# one change per rung (applied on top of the incumbent)
CHANGES = {
    ('r4', 'r1'): ({'mix': 0.25}, 'mix the std sim bank into fine-tuning: 8 of 32 windows per step are sims'),
    ('r4', 'r2'): ({'freeze': ['lstm.']}, 'freeze the LSTM (pretrained on sims): fine-tune the head only'),
    ('r5', 'r1'): ({'basin_uniform': True}, 'sample windows basin-uniformly (not station-year-uniformly)'),
    ('r5', 'r2'): ({'extras': 'airmem'}, 'extra inputs: trailing 7- and 30-day mean air temperature (no physics)'),
}

AIRMEM = ['airmem7', 'airmem30']


def air_memory(batch):
    """(T, 2) trailing 7- and 30-day means of T_mean (degC) from the batch forcing (causal; expanding at the start).
    Identical copy in the predict.py of any arm that uses it."""
    t = np.asarray(batch['forcing'], np.float64)[:, 1]
    t = np.where(np.isfinite(t), t, np.nanmean(t))
    c = np.concatenate([[0.0], np.cumsum(t)])
    out = []
    for w in (7, 30):
        i = np.arange(1, len(t) + 1)
        lo = np.maximum(i - w, 0)
        out.append((c[i] - c[lo]) / (i - lo))
    return np.stack(out, -1).astype(np.float32)


def airmem_norm():
    n = json.load(open(os.path.join(COMMON, 'norm.json')))
    mu, sd = n['dyn_mu'][2] * 10.0, n['dyn_sd'][2] * 10.0      # T_mean/10 channel, back in degC
    return {k: [float(mu), float(sd)] for k in AIRMEM}


def spec_for(arm, rung, on=None):
    """The full spec of a rung. r1 builds on r0; r2 builds on `on` (the incumbent after r1's decision)."""
    s = dict(BASE[arm]); s['freeze'] = list(s['freeze'])
    chain = []
    if rung == 'r1':
        chain = ['r1']
    elif rung == 'r2':
        chain = (['r1'] if on == 'r1' else []) + ['r2']
    for r in chain:
        s.update(CHANGES[(arm, r)][0])
    return s


def hooks_for(arm, spec, member_id, note=''):
    h = {'arm': ARMS[arm]['arm_id'], 'note': note}
    if spec['init']:
        h['init_from'] = PRE
    if spec['freeze']:
        h['freeze'] = list(spec['freeze'])
    if spec['extras'] == 'airmem':
        h['extras'] = list(AIRMEM)
        h['extra_norm'] = airmem_norm()
    return h


def real_source(arm_dir, m, spec):
    import learner as L
    ex = air_memory if spec['extras'] == 'airmem' else None
    if not spec['basin_uniform']:
        return L.member_source(arm_dir, m, extras_fn=ex)
    import bake
    import tempdata as td
    lb = td.LabelBudget(m['subset'], ledger=os.path.join(os.path.abspath(arm_dir), 'labels_used.json'),
                        member=m['id'])
    if m['subset'] == 'none':
        return None, lb
    lab = lb.labels()
    items = []
    for gid in sorted(lab):
        s = lab[gid]
        if s.notna().sum() == 0:
            continue
        b = bake.real_train_batch(gid)
        items.append({'batch': b, 'y': bake.align(s, b), 'extras': None if ex is None else ex(b),
                      'sy': np.zeros(int(b['n_target']), int)})          # one group per basin -> basin-uniform
    return L.BatchSource(items, 'real'), lb


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def members16():
    import bake
    return bake.curve_members(k0=True) + bake.curve_members()


PREDICT_EXTRA = '''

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
'''


def write_predict(arm_dir, spec):
    src = open(os.path.join(COMMON, 'templates', 'predict_learner.py')).read()
    if spec['extras'] == 'airmem':
        src += PREDICT_EXTRA
    open(os.path.join(arm_dir, 'predict.py'), 'w').write(src)


def write_meta(arm_dir, arm, rung_entries, released, compute_h, notes, extra=None):
    depth = os.path.relpath(os.path.join(COMMON, 'learner.py'), arm_dir)
    a = ARMS[arm]
    meta = {'arm_id': a['arm_id'], 'label': a['label'], 'approach': a['approach'], 'family': 'lstm',
            'family_label': 'LSTM (shared learner)', 'group': 'real', 'protocols': ['ungauged'],
            'numpy_only': True, 'numpy_only_reason': '',
            'compute': {'train_cpu_hours': round(compute_h, 3), 'notes': notes},
            'feature_engineering': 'shared learner inputs (16 daily + 18 static from the batch)',
            'real_labels': {'dev_use': ['gate'],
                            'notes': 'real-train labels via tempdata.LabelBudget, all 15 curve subsets; k0 uses none'},
            'members': members16(), 'headline': 'kall', 'extra_files': [depth], 'margin': 0.01,
            'rule': 'ARMS_GUIDE section 6 (real-label arms): keep a rung if the kall dev median RMSE falls by > 0.10 '
                    'degC AND the frozen sim val skill (median NSE, 600 sims) does not fall by more than 0.01',
            'rungs': rung_entries, 'released': released}
    if extra:
        meta.update(extra)
    json.dump(meta, open(os.path.join(arm_dir, 'ratchet.json'), 'w'), indent=1)
    return meta


def export_k0(arm_dir, arm):
    """k = 0 member. R4: the pretrained S1 sanity model itself (byte copy of pretrained/s1_r0_seed0.npz).
    R5: the untrained shared learner (torch default init, seed 0, zero steps): no labels, no sims."""
    import learner as L
    os.makedirs(os.path.join(arm_dir, 'weights'), exist_ok=True)
    out = os.path.join(arm_dir, 'weights', 'k0.npz')
    if arm == 'r4':
        shutil.copyfile(PRE_NPZ, out)
    else:
        torch = L._torch()
        cfg = L.make_cfg(seed=0, arm=ARMS[arm]['arm_id'], member='k0',
                         note='k = 0 fallback: the untrained shared learner (seed-0 init, zero steps)')
        torch.manual_seed(0)
        net = L.build_net(cfg)
        net.eval()
        L.export(net, cfg, out)
    return out
