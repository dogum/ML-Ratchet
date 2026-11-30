"""Water Temperature Dial, arms_common: THE shared learner (one small sequence model for every arm with a learner).

Fixed (PREREG.md section 6; identical for every arm and member):
  core      one LSTM layer, H = 64 units, dropout 0.1 before the head (the River Bake-off control / FlowCast recipe)
  inputs    16 daily channels from the batch (dyn_features: forcing C.DYN, log discharge + a missing-discharge flag,
            day of year) + the batch's 18-value static vector repeated every day = 34 channels, standardised with the
            FROZEN constants in norm.json (computed once from the std bank); + optional arm extra channels
  window    730 days = 365 warm-up + 365 target days; the loss sees target days with a label only; inference in
            365-day target blocks, each with its own 365-day warm-up (as the River Bake-off seqlib)
  head      Linear(H -> 6): mean = 10 + 8 o0; q05 = 10 + 8 o1, q25..q95 = q05 + cumulative 8 softplus(o2..o5)
            (monotone quantiles), degC. Residual mode: the centre 10 is replaced by an extra channel (e.g. physics Tw)
  loss      MSE(mean)/8^2 + mean pinball(q05..q95)/8 on labelled target days (+ an optional arm loss term)
  init      torch default (seeded), except: input columns that are constant in the std bank (static channels the
            generator never varies, e.g. reservoir fraction) start at zero weight, so a sim-only model ignores them
            instead of carrying random weights onto real basins; real-label training can still learn them
  sims      discharge-gap augmentation on bank windows (10 %: a 10-120 day gap), so the missing flag is trained
  budget    STEPS = 4000 Adam steps x 32 windows, lr 2e-3 cosine to 1e-4, grad clip 1.0, no weight decay, no early
            stopping (the last step is used); seed = repeat index (torch init, dropout and the window draws)
  predict   numpy only (float64); outputs floored at 0 degC (water under ice); deterministic

Hooks (the ONLY things an arm may set; everything else is fixed):
  extras       list of extra input channel names (e.g. ['tw_p0'] or ['te', 'tin']): for sims, bank channels
               (banks.YCH) or an arm callable; for real batches the arm supplies a (T, k) array per batch
  extra_norm   {name: [mu, sd]} for extras that are not bank channels (bank channels use norm.json)
  target       'direct' (default) or 'residual': the head's centre is the raw extra channel `residual_of` (degC),
               so the network predicts obs - physics (R2)
  residual_of  the extra channel used as the residual base
  init_from    a checkpoint (.pt from train()) or exported weights (.npz) to start from (R4 fine-tuning). New extra
               input columns start at zero weight, so the initial network equals the checkpoint.
  extra_loss   train(..., extra_loss=fn): fn(ctx) -> scalar torch tensor added to the loss (R3's energy-balance term,
               S3's domain loss). ctx holds the window inputs, aux channels, outputs, hidden states, mask, source ids.
  freeze       parameter-name prefixes kept fixed while training (e.g. ['lstm.'] = fine-tune the head only; R4)
  seed         = repeat index of the member (k = 0 members: 0)

    import sys; sys.path.insert(0, '/home/claude/wtemp/arms_common'); import learner as L, banks
    cfg = L.make_cfg(seed=0)                                          # S1 base recipe
    net, rec = L.train(cfg, [(L.BankSource('std'), 1.0)], ckpt='work/s1.pt')
    L.export(net, cfg, 'weights.npz'); M = L.Model('weights.npz'); out = M.predict(batch)   # numpy
"""
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NORM_JSON = os.path.join(HERE, 'norm.json')
WARM = 365
WIN = 730
QKEYS = ['q05', 'q25', 'q50', 'q75', 'q95']
QLEVELS = [0.05, 0.25, 0.50, 0.75, 0.95]
STEPS = 4000
FIXED = {'arch': 'lstm', 'H': 64, 'dropout': 0.1, 'batch': 32, 'steps': STEPS, 'lr': 2e-3, 'lr_min': 1e-4,
         'clip': 1.0, 'wd': 0.0, 'win': WIN, 'warm': WARM, 'out_mu': 10.0, 'out_sc': 8.0, 'w_mse': 1.0, 'w_pin': 1.0,
         'n_dyn': 16, 'n_static': 18}
HOOKS = {'extras': [], 'extra_norm': {}, 'target': 'direct', 'residual_of': None, 'init_from': None, 'freeze': [],
         'seed': 0, 'arm': '', 'member': '', 'note': ''}
DYN_NAMES = ['P/10', 'log1p_P', 'T_mean/10', 'T_min/10', 'T_max/10', 'SRAD_net/150', 'LRAD_net/50', 'vp/1000',
             'wind/3', 'PET/5', '(pressure-85)/10', 'log1p_SWE/3', 'log1p_q_mm', 'q_missing', 'sin_doy', 'cos_doy']


def make_cfg(**hooks):
    """The learner config: FIXED + hooks. Raises if a fixed hyperparameter is overridden (same learner for all)."""
    bad = [k for k in hooks if k not in HOOKS]
    if bad:
        raise KeyError(f'{bad} are fixed by the shared learner (PREREG.md section 6); hooks: {sorted(HOOKS)}')
    cfg = dict(FIXED)
    cfg.update({k: (list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v))
                for k, v in HOOKS.items()})
    cfg.update(hooks)
    cfg['extras'] = list(cfg['extras'])
    if cfg['target'] not in ('direct', 'residual'):
        raise ValueError("target must be 'direct' or 'residual'")
    if cfg['target'] == 'residual' and cfg['residual_of'] not in cfg['extras']:
        raise ValueError('residual target: residual_of must be one of the extras')
    return cfg


# ============================================================================ shared input pipeline (numpy)
def dyn_features(F, qmm, doy):
    """16 daily channels. F (..., T, 11) forcing in C.DYN order, qmm (..., T) discharge mm/day (NaN = missing),
    doy (..., T). Returns float32 (..., T, 16), before standardisation."""
    F = np.asarray(F, np.float32)
    q = np.asarray(qmm, np.float32)
    P = np.maximum(F[..., 0], 0)
    out = np.empty(F.shape[:-1] + (16,), np.float32)
    out[..., 0] = P / 10.0
    out[..., 1] = np.log1p(P)
    out[..., 2] = F[..., 1] / 10.0
    out[..., 3] = F[..., 2] / 10.0
    out[..., 4] = F[..., 3] / 10.0
    out[..., 5] = F[..., 4] / 150.0
    out[..., 6] = F[..., 5] / 50.0
    out[..., 7] = F[..., 6] / 1000.0
    out[..., 8] = F[..., 7] / 3.0
    out[..., 9] = F[..., 8] / 5.0
    out[..., 10] = (F[..., 9] - 85.0) / 10.0
    out[..., 11] = np.log1p(np.maximum(F[..., 10], 0)) / 3.0
    ok = np.isfinite(q) & (q >= 0)
    out[..., 12] = np.where(ok, np.log1p(np.where(ok, q, 0.0)), 0.0)
    out[..., 13] = (~ok).astype(np.float32)
    w = 2 * np.pi * np.asarray(doy, np.float32) / 365.25
    out[..., 14] = np.sin(w)
    out[..., 15] = np.cos(w)
    return out


_NORM = None


def norm():
    """FROZEN standardisation constants (norm.json, from the std bank; never recomputed per arm)."""
    global _NORM
    if _NORM is None:
        _NORM = json.load(open(NORM_JSON))
    return _NORM


def input_norm(cfg):
    """(mu, sd) over the 34 + k input channels."""
    n = norm()
    mu = list(n['dyn_mu']) + list(n['static_mu'])
    sd = list(n['dyn_sd']) + list(n['static_sd'])
    for e in cfg['extras']:
        if e in cfg.get('extra_norm', {}):
            m, s = cfg['extra_norm'][e]
        elif e in n['channels']:
            m, s = n['channels'][e]
        else:
            raise KeyError(f'extra channel {e}: give extra_norm={{"{e}": [mu, sd]}}')
        mu.append(m); sd.append(s)
    return np.asarray(mu, np.float64), np.asarray(sd, np.float64)


def compose(dyn, static, extras=None):
    """dyn (n, T, 16), static (n, 18), extras (n, T, k) or None -> raw inputs (n, T, 34 + k) float32."""
    n, T = dyn.shape[:2]
    parts = [dyn, np.broadcast_to(np.asarray(static, np.float32)[:, None, :], (n, T, static.shape[-1]))]
    if extras is not None and np.asarray(extras).shape[-1]:
        parts.append(np.asarray(extras, np.float32))
    return np.concatenate(parts, -1)


def blocks_of(batch, extras=None):
    """A harness batch -> raw inputs X (nb, 730, 34 + k), blocks [(a, b)] of target indices, base (nb, 730) or None.
    Each block = 365 target days with its own 365-day warm-up (the last block may be shorter; padded at the END by
    repeating the last row, which cannot change earlier outputs of a causal LSTM)."""
    F = np.asarray(batch['forcing'], np.float32)
    q = np.asarray(batch['q_mm'], np.float32)
    doy = np.asarray(batch['doy'])
    nt, nw = int(batch['n_target']), int(batch['n_warm'])
    if nw != WARM:
        raise ValueError('the shared learner expects n_warm = 365')
    E = None if extras is None else np.asarray(extras, np.float32)
    if E is not None:
        if E.ndim == 1:
            E = E[:, None]
        if len(E) != len(F):
            raise ValueError(f'extras have {len(E)} rows, the batch has {len(F)}')
    D = dyn_features(F, q, doy)
    st = np.asarray(batch['static'], np.float32)
    Xs, Es, blocks, a = [], [], [], 0
    while a < nt:
        b = min(a + 365, nt)
        blocks.append((a, b))
        sl = slice(a, a + WARM + (b - a))
        d = D[sl]; e = E[sl] if E is not None else None
        if len(d) < WIN:
            pad = WIN - len(d)
            d = np.concatenate([d, np.repeat(d[-1:], pad, 0)])
            e = None if e is None else np.concatenate([e, np.repeat(e[-1:], pad, 0)])
        Xs.append(d); Es.append(e)
        a = b
    dyn = np.stack(Xs)
    ex = np.stack(Es) if E is not None else None
    return compose(dyn, np.repeat(st[None], len(blocks), 0), ex), blocks, ex


# ============================================================================ numpy inference
def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.logaddexp(0.0, x)


def forward_np(W, cfg, X, base=None):
    """X (B, T, n_in) raw inputs (float64), base (B, T) degC or None -> mean (B, T), q (B, T, 5), h (B, T, H)."""
    z = (np.asarray(X, np.float64) - W['in_mu']) / W['in_sd']
    Wih, Whh = W['lstm.weight_ih_l0'], W['lstm.weight_hh_l0']
    H = Whh.shape[1]
    xs = z @ Wih.T + (W['lstm.bias_ih_l0'] + W['lstm.bias_hh_l0'])
    WhT = Whh.T
    Bn, T = z.shape[:2]
    h = np.zeros((Bn, H)); c = np.zeros((Bn, H)); hs = np.empty((Bn, T, H))
    for t in range(T):
        g = xs[:, t] + h @ WhT
        i, f, gg, o = _sig(g[:, :H]), _sig(g[:, H:2 * H]), np.tanh(g[:, 2 * H:3 * H]), _sig(g[:, 3 * H:])
        c = f * c + i * gg
        h = o * np.tanh(c)
        hs[:, t] = h
    out = hs @ W['head.weight'].T + W['head.bias']
    sc = cfg['out_sc']
    ctr = cfg['out_mu'] if base is None else np.asarray(base, np.float64)
    mean = ctr + sc * out[..., 0]
    q = (ctr + sc * out[..., 1])[..., None] + np.concatenate(
        [np.zeros(out.shape[:-1] + (1,)), np.cumsum(sc * _softplus(out[..., 2:]), -1)], -1)
    return mean, q, hs


class Model:
    """Exported weights (.npz from export()) -> numpy predictions in the harness format.
        M = Model(path); M.predict(batch) or M.predict(batch, extras=(T, k) array); M.predict_many(batches, [extras])"""

    def __init__(self, path, chunk=64):
        z = np.load(path, allow_pickle=False)
        self.cfg = json.loads(str(z['cfg_json']))
        self.W = {k: z[k].astype(np.float64) for k in z.files if k != 'cfg_json'}
        self.chunk = chunk

    @property
    def k_extras(self):
        return len(self.cfg['extras'])

    def _base_index(self):
        if self.cfg['target'] != 'residual':
            return None
        return 34 + self.cfg['extras'].index(self.cfg['residual_of'])

    def predict_many(self, batches, extras_list=None):
        if self.k_extras and extras_list is None:
            raise ValueError(f'this model needs extra channels {self.cfg["extras"]} for every batch')
        extras_list = extras_list or [None] * len(batches)
        Xs, owner = [], []
        for b, e in zip(batches, extras_list):
            X, blocks, _ = blocks_of(b, e)
            Xs.append(X); owner.append(blocks)
        X = np.concatenate(Xs)
        bi = self._base_index()
        ms, qs = [], []
        for a in range(0, len(X), self.chunk):
            xx = X[a:a + self.chunk].astype(np.float64)
            m, q, _ = forward_np(self.W, self.cfg, xx, None if bi is None else xx[..., bi])
            ms.append(m[:, WARM:]); qs.append(q[:, WARM:])
        m = np.concatenate(ms); q = np.concatenate(qs)
        outs, k = [], 0
        for blocks in owner:
            mm = np.concatenate([m[k + i, :bb - aa] for i, (aa, bb) in enumerate(blocks)])
            qq = np.concatenate([q[k + i, :bb - aa] for i, (aa, bb) in enumerate(blocks)])
            k += len(blocks)
            o = {'mean': np.maximum(mm, 0.0)}
            qq = np.maximum(qq, 0.0)
            for j, key in enumerate(QKEYS):
                o[key] = qq[:, j]
            outs.append(o)
        return outs

    def predict(self, batch, extras=None):
        return self.predict_many([batch], None if extras is None else [extras])[0]


# ============================================================================ training data sources
class BankSource:
    """Labelled windows from a StreamHeat bank (banks.Bank). target: a bank Y channel (default 'tw_obs').
    extras: bank channel names (banks.YCH / banks.XCH) or extras_fn(bank, i) -> (T, k) float array.
    aux: channel names given to extra_loss only (not network inputs), or aux_fn(bank, i) -> (T, m)."""

    GAP_P, GAP_MIN, GAP_MAX = 0.1, 10, 120       # discharge-gap augmentation (real records have gaps; sims do not)

    def __init__(self, name='std', target='tw_obs', extras=(), extras_fn=None, aux=(), aux_fn=None, idx=None):
        import banks
        self.B = banks.Bank(name) if isinstance(name, str) else name
        self.name = self.B.name
        self.YCH, self.XCH = banks.YCH, banks.XCH
        self.target = target
        self.extras, self.extras_fn = list(extras), extras_fn
        self.aux, self.aux_fn = list(aux), aux_fn
        self.idx = np.arange(self.B.n) if idx is None else np.asarray(idx)
        self.maxo = self.B.T - 1 - WIN

    def _ch(self, i, o, names):
        out = []
        for nm in names:
            if nm in self.YCH:
                out.append(np.asarray(self.B.Y[i, o:o + WIN, self.YCH.index(nm)], np.float32))
            else:
                out.append(np.asarray(self.B.X[i, o:o + WIN, self.XCH.index(nm)], np.float32))
        return np.stack(out, -1) if out else np.zeros((WIN, 0), np.float32)

    def sample(self, rng, n):
        ii = self.idx[rng.integers(0, len(self.idx), n)]
        oo = rng.integers(0, self.maxo + 1, n)
        X = np.stack([np.asarray(self.B.X[i, o:o + WIN], np.float32) for i, o in zip(ii, oo)])
        doy = np.stack([self.B.doy(i)[o:o + WIN] for i, o in zip(ii, oo)])
        q = X[..., 11].copy()
        gap = rng.random(n) < self.GAP_P
        glen = rng.integers(self.GAP_MIN, self.GAP_MAX + 1, n)
        gpos = rng.integers(0, WIN, n)
        for j in np.flatnonzero(gap):
            q[j, gpos[j]:gpos[j] + glen[j]] = np.nan
        dyn = dyn_features(X[..., :11], q, doy)
        if self.extras_fn is not None:
            ex = np.stack([np.asarray(self.extras_fn(self.B, i), np.float32)[o:o + WIN] for i, o in zip(ii, oo)])
        else:
            ex = np.stack([self._ch(i, o, self.extras) for i, o in zip(ii, oo)])
        if self.aux_fn is not None:
            aux = np.stack([np.asarray(self.aux_fn(self.B, i), np.float32)[o:o + WIN] for i, o in zip(ii, oo)])
        else:
            aux = np.stack([self._ch(i, o, self.aux) for i, o in zip(ii, oo)])
        y = np.stack([np.asarray(self.B.Y[i, o:o + WIN, self.YCH.index(self.target)], np.float32)
                      for i, o in zip(ii, oo)])
        y[:, :WARM] = np.nan
        return {'x': compose(dyn, self.B.static[ii], ex), 'y': y, 'aux': aux, 'src': self.name,
                'ids': [f'{self.name}:{i}:{o}' for i, o in zip(ii, oo)]}


class BatchSource:
    """Windows from a list of harness batches with daily targets: items = [{'batch': b, 'y': (n_target,) degC with
    NaN = no label (or None for unlabelled inputs, e.g. S3), 'extras': (T, k) or None, 'aux': (T, m) or None,
    'sy': optional list of label groups (e.g. water years) for uniform sampling}]. Labelled sources sample a group
    uniformly, then a labelled day in it, then place that day uniformly inside the window's 365 target days.
    Unlabelled sources sample basins and offsets uniformly."""

    def __init__(self, items, name='real'):
        self.name = name
        self.items = []
        for it in items:
            b = it['batch']
            T, nw, nt = len(b['forcing']), int(b['n_warm']), int(b['n_target'])
            if nw != WARM or T < WIN + 1:
                raise ValueError('batches need n_warm = 365 and at least 365 target days')
            yfull = np.full(T, np.nan, np.float32)
            if it.get('y') is not None:
                yfull[nw:nw + nt] = np.asarray(it['y'], np.float32)
            dyn = dyn_features(b['forcing'], b['q_mm'], b['doy'])
            ex = it.get('extras')
            ex = np.zeros((T, 0), np.float32) if ex is None else np.asarray(ex, np.float32).reshape(T, -1)
            aux = it.get('aux')
            aux = np.zeros((T, 0), np.float32) if aux is None else np.asarray(aux, np.float32).reshape(T, -1)
            lab = np.flatnonzero(np.isfinite(yfull))
            groups = None
            if len(lab):
                g = np.asarray(it['sy'])[lab - nw] if it.get('sy') is not None else \
                    np.asarray(_wy(b['dates'][lab]))
                groups = [lab[g == u] for u in np.unique(g)]
            self.items.append({'dyn': dyn, 'static': np.asarray(b['static'], np.float32), 'ex': ex, 'aux': aux,
                               'y': yfull, 'groups': groups, 'T': T, 'uid': b['uid']})
        self.labelled = [j for j, it in enumerate(self.items) if it['groups']]
        self.pool = [(j, gi) for j in self.labelled for gi in range(len(self.items[j]['groups']))]
        self.n_labels = int(sum(np.isfinite(it['y']).sum() for it in self.items))

    def _window(self, rng):
        if self.pool:
            j, gi = self.pool[int(rng.integers(len(self.pool)))]
            it = self.items[j]
            g = it['groups'][gi]
            r = int(g[rng.integers(len(g))])
            o = r - WARM - int(rng.integers(0, 365))
        else:
            j = int(rng.integers(len(self.items)))
            it = self.items[j]
            o = int(rng.integers(0, it['T'] - WIN))
        o = int(min(max(o, 0), it['T'] - 1 - WIN))
        return it, o

    def sample(self, rng, n):
        dyn, st, ex, aux, y, ids = [], [], [], [], [], []
        for _ in range(n):
            it, o = self._window(rng)
            sl = slice(o, o + WIN)
            dyn.append(it['dyn'][sl]); st.append(it['static']); ex.append(it['ex'][sl]); aux.append(it['aux'][sl])
            yy = it['y'][sl].copy(); yy[:WARM] = np.nan
            y.append(yy); ids.append(f'{it["uid"]}:{o}')
        return {'x': compose(np.stack(dyn), np.stack(st), np.stack(ex)), 'y': np.stack(y), 'aux': np.stack(aux),
                'src': self.name, 'ids': ids}


def _wy(dates):
    d = np.asarray(dates).astype('datetime64[D]')
    y = d.astype('datetime64[Y]').astype(int) + 1970
    m = d.astype('datetime64[M]').astype(int) % 12 + 1
    return y + (m >= 10)


def real_label_source(labels, extras_fn=None, aux_fn=None, name='real'):
    """A BatchSource of real-train labelled windows from LabelBudget labels ({gid: Series}). Inputs come from
    bake.real_train_batch(gid) (free); labels are aligned with bake.align and grouped by water year (station-years).
    extras_fn(batch) -> (T, k) and aux_fn(batch) -> (T, m) are called once per basin (e.g. a StreamHeat run)."""
    import bake
    items = []
    for gid in sorted(labels):
        s = labels[gid]
        if s.notna().sum() == 0:
            continue
        b = bake.real_train_batch(gid)
        y = bake.align(s, b)
        items.append({'batch': b, 'y': y, 'extras': None if extras_fn is None else extras_fn(b),
                      'aux': None if aux_fn is None else aux_fn(b)})
    return BatchSource(items, name)


def member_source(arm_dir, member, extras_fn=None, aux_fn=None, name='real'):
    """The real-label source of one curve member, read through tempdata.LabelBudget (ledger written to
    <arm_dir>/labels_used.json under the member id). member: a ratchet.json member dict {'id', 'k', 'subset', 'rep'}.
    Returns (BatchSource or None for k = 0, LabelBudget)."""
    import tempdata as td
    lb = td.LabelBudget(member['subset'], ledger=os.path.join(os.path.abspath(arm_dir), 'labels_used.json'),
                        member=member['id'])
    if member['subset'] == 'none':
        return None, lb
    return real_label_source(lb.labels(), extras_fn, aux_fn, name), lb


def train_member(arm_dir, member, sources, extra_loss=None, log=print, **hooks):
    """Train + export one member the standard way: seed = member['rep'], the fixed budget, checkpoint
    <arm_dir>/work/ckpt/<id>.pt (resumable), weights <arm_dir>/weights/<id>.npz (what templates/predict_learner.py
    loads), record <arm_dir>/work/train/<id>.json. sources: [(source, weight), ...] (e.g. from member_source)."""
    cfg = make_cfg(seed=int(member.get('rep', 0)), member=member['id'], **hooks)
    ck = os.path.join(arm_dir, 'work', 'ckpt', f'{member["id"]}.pt')
    if os.path.exists(ck):
        net, cfg = load_torch(ck)
        rec = _torch().load(ck, weights_only=False)['rec']
    else:
        net, rec = train(cfg, sources, ck, extra_loss=extra_loss, log=log)
    os.makedirs(os.path.join(arm_dir, 'weights'), exist_ok=True)
    export(net, cfg, os.path.join(arm_dir, 'weights', f'{member["id"]}.npz'))
    os.makedirs(os.path.join(arm_dir, 'work', 'train'), exist_ok=True)
    json.dump({k: v for k, v in rec.items()}, open(os.path.join(arm_dir, 'work', 'train', f'{member["id"]}.json'), 'w'),
              indent=1, default=float)
    return net, cfg, rec


# ============================================================================ torch (training only; lazy import)
def _torch():
    import torch
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)      # denormal gradients made the LSTM backward 4x slower (0.42 -> 0.10 s/step)
    return torch


def build_net(cfg):
    torch = _torch()
    nn = torch.nn
    Fn = torch.nn.functional
    n_in = 34 + len(cfg['extras'])
    mu, sd = input_norm(cfg)
    bi = None if cfg['target'] != 'residual' else 34 + cfg['extras'].index(cfg['residual_of'])

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, cfg['H'], batch_first=True)
            self.drop = nn.Dropout(cfg['dropout'])
            self.head = nn.Linear(cfg['H'], 6)
            self.register_buffer('in_mu', torch.tensor(mu, dtype=torch.float32))
            self.register_buffer('in_sd', torch.tensor(sd, dtype=torch.float32))
            with torch.no_grad():           # inputs constant in the std bank start with zero weight (all arms alike)
                for j in norm().get('zero_init_cols', []):
                    self.lstm.weight_ih_l0[:, j] = 0.0

        def forward(self, x):
            """x (B, T, n_in) raw inputs -> mean (B, T), q (B, T, 5), h (B, T, H)."""
            z = (x - self.in_mu) / self.in_sd
            h = self.lstm(z)[0]
            o = self.head(self.drop(h))
            sc = cfg['out_sc']
            ctr = cfg['out_mu'] if bi is None else x[..., bi]
            mean = ctr + sc * o[..., 0]
            q0 = ctr + sc * o[..., 1]
            inc = torch.cumsum(sc * Fn.softplus(o[..., 2:]), -1)
            q = torch.cat([q0[..., None], q0[..., None] + inc], -1)
            return mean, q, h
    return Net()


def n_params(net):
    return int(sum(p.numel() for p in net.parameters()))


def base_loss(cfg, mean, q, y):
    """MSE/sc^2 + mean pinball/sc over labelled target days. Returns (loss, mse_part, pinball_part, n_labels)."""
    torch = _torch()
    mask = torch.isfinite(y)
    nl = mask.sum()
    if int(nl) == 0:
        z = mean.sum() * 0.0
        return z, z, z, 0
    yy = torch.where(mask, y, torch.zeros_like(y))
    sc = cfg['out_sc']
    e = (mean - yy)
    mse = (e ** 2 * mask).sum() / nl / sc ** 2
    taus = torch.tensor(QLEVELS, dtype=q.dtype)
    d = yy[..., None] - q
    pin = (torch.maximum(taus * d, (taus - 1) * d) * mask[..., None]).sum() / (nl * len(QLEVELS)) / sc
    return cfg['w_mse'] * mse + cfg['w_pin'] * pin, mse, pin, int(nl)


def load_init(net, path):
    """Initialise from a .pt (train() checkpoint) or .npz (export()). Extra input columns the source lacks start at
    zero weight and take this net's own input norm, so the initial predictions equal the source model's."""
    torch = _torch()
    if path.endswith('.npz'):
        z = np.load(path, allow_pickle=False)
        sd = {k: torch.tensor(z[k]) for k in z.files if k != 'cfg_json'}
    else:
        sd = torch.load(path, weights_only=False, map_location='cpu')['state']
    own = net.state_dict()
    for k, v in sd.items():
        v = v.float()
        if k not in own:
            continue
        if own[k].shape == v.shape:
            own[k] = v.clone()
        elif k == 'lstm.weight_ih_l0' and own[k].shape[0] == v.shape[0] and own[k].shape[1] > v.shape[1]:
            w = torch.zeros_like(own[k]); w[:, :v.shape[1]] = v; own[k] = w
        elif k in ('in_mu', 'in_sd') and own[k].shape[0] > v.shape[0]:
            w = own[k].clone(); w[:v.shape[0]] = v; own[k] = w
        else:
            raise ValueError(f'init_from: {k} has shape {tuple(v.shape)}, this net {tuple(own[k].shape)}')
    net.load_state_dict(own)


def train(cfg, sources, ckpt, extra_loss=None, log=print, steps=None):
    """Train the shared learner. sources: [(source, weight), ...] (BankSource / BatchSource); each step draws
    round(weight share x 32) windows per source (fixed composition, deterministic). ckpt: path of the final .pt;
    resumable from ckpt + '.resume' (every 250 steps; RNG states saved, so a resumed run equals an uninterrupted
    one). extra_loss(ctx) -> scalar tensor, ctx = {'cfg', 'net', 'x', 'y', 'aux', 'mean', 'q', 'h', 'src' (per
    window), 'step'} (torch tensors). Returns (net, record)."""
    torch = _torch()
    steps = int(steps or cfg['steps'])
    if steps != cfg['steps'] and not cfg.get('_allow_short'):
        raise ValueError(f'the budget is fixed at {cfg["steps"]} steps')
    seed = int(cfg['seed'])
    torch.manual_seed(seed)
    net = build_net(cfg)
    if cfg.get('init_from'):
        load_init(net, cfg['init_from'])
        log(f'init from {cfg["init_from"]}')
    for nm, p in net.named_parameters():
        if any(nm.startswith(f) for f in cfg.get('freeze') or []):
            p.requires_grad_(False)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=cfg['lr'], weight_decay=cfg['wd'])
    rng = np.random.default_rng([seed, 20261128])
    w = np.asarray([s[1] for s in sources], float)
    nb = np.floor(w / w.sum() * cfg['batch']).astype(int)
    nb[0] += cfg['batch'] - nb.sum()
    rp = ckpt + '.resume'
    step, hist, cpu, run = 0, [], 0.0, []
    if os.path.exists(rp):
        r = torch.load(rp, weights_only=False)
        net.load_state_dict(r['state']); opt.load_state_dict(r['opt'])
        step, hist, cpu = r['step'], r['hist'], r['cpu']
        rng.bit_generator.state = r['rng']
        torch.set_rng_state(r['torch_rng'])
        log(f'resumed at step {step}')
    os.makedirs(os.path.dirname(os.path.abspath(ckpt)), exist_ok=True)
    c0, t0 = time.process_time(), time.time()
    net.train()
    while step < steps:
        lr = cfg['lr_min'] + 0.5 * (cfg['lr'] - cfg['lr_min']) * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g['lr'] = lr
        parts = [s.sample(rng, int(k)) for (s, _), k in zip(sources, nb) if k > 0]
        x = torch.from_numpy(np.concatenate([p['x'] for p in parts]))
        y = torch.from_numpy(np.concatenate([p['y'] for p in parts]))
        aux = torch.from_numpy(np.concatenate([p['aux'] for p in parts])) if all(
            p['aux'].shape[-1] == parts[0]['aux'].shape[-1] for p in parts) else None
        src = sum([[p['src']] * len(p['y']) for p in parts], [])
        mean, q, h = net(x)
        loss, mse, pin, nl = base_loss(cfg, mean, q, y)
        xl = torch.zeros(())
        if extra_loss is not None:
            xl = extra_loss({'cfg': cfg, 'net': net, 'x': x, 'y': y, 'aux': aux, 'mean': mean, 'q': q, 'h': h,
                             'src': src, 'step': step})
            loss = loss + xl
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite loss at step {step}')
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], cfg['clip'])
        opt.step()
        step += 1
        run.append([loss.item(), math.sqrt(max(mse.item(), 0)) * cfg['out_sc'], pin.item() * cfg['out_sc'],
                    float(xl.item()), nl])
        if step % 100 == 0 or step == steps:
            a = np.mean(run, 0); run = []
            hist.append({'step': step, 'loss': round(a[0], 5), 'rmse_c': round(a[1], 4), 'pinball_c': round(a[2], 4),
                         'extra': round(a[3], 5), 'labels_per_step': int(a[4]), 'lr': lr})
            log(f'step {step} loss {a[0]:.4f} rmse {a[1]:.3f}C pin {a[2]:.3f}C extra {a[3]:.4f} labels/step {a[4]:.0f} '
                f'lr {lr:.2e} cpu {cpu + time.process_time() - c0:.0f}s wall {time.time() - t0:.0f}s')
        if step % 250 == 0 or step == steps:
            torch.save({'state': net.state_dict(), 'opt': opt.state_dict(), 'step': step, 'hist': hist,
                        'cpu': cpu + time.process_time() - c0, 'rng': rng.bit_generator.state,
                        'torch_rng': torch.get_rng_state()}, rp + '.tmp')
            os.replace(rp + '.tmp', rp)
    cpu = cpu + time.process_time() - c0
    rec = {'cfg': cfg, 'steps': steps, 'n_params': n_params(net), 'train_cpu_s': round(cpu, 1),
           'train_cpu_h': round(cpu / 3600, 4), 'hist': hist, 'sources': [(s.name, float(wt)) for s, wt in sources],
           'windows_per_source_per_step': nb.tolist(), 'finished': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    torch.save({'state': net.state_dict(), 'cfg': cfg, 'rec': rec}, ckpt + '.tmp')
    os.replace(ckpt + '.tmp', ckpt)
    if os.path.exists(rp):
        os.remove(rp)
    net.eval()
    return net, rec


def load_torch(ckpt):
    """A trained net from a final .pt (eval mode) and its cfg."""
    torch = _torch()
    r = torch.load(ckpt, weights_only=False)
    net = build_net(r['cfg'])
    net.load_state_dict(r['state'])
    net.eval()
    return net, r['cfg']


def export(net, cfg, path):
    """Weights + cfg -> .npz for the numpy Model (float32 weights)."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    c = {k: v for k, v in cfg.items() if not k.startswith('_')}
    np.savez(path, cfg_json=json.dumps(c), **sd)
    return path


def np_check(net, cfg, npz, batches, extras_list=None):
    """numpy Model vs torch on whole harness batches (same blocks): max |diff| in degC, torch float32 and float64."""
    torch = _torch()
    M = Model(npz)
    outs = M.predict_many(batches, extras_list)
    res = {}
    for dt in ('float32', 'float64'):
        n2 = build_net(cfg)
        n2.load_state_dict(net.state_dict())
        n2.eval()
        if dt == 'float64':
            n2 = n2.double()
        worst = 0.0
        for j, b in enumerate(batches):
            X, blocks, _ = blocks_of(b, None if extras_list is None else extras_list[j])
            with torch.no_grad():
                xt = torch.from_numpy(X.astype(dt))
                m, q, _ = n2(xt)
            m = m.numpy()[:, WARM:]; q = q.numpy()[:, WARM:]
            mm = np.maximum(np.concatenate([m[i, :bb - aa] for i, (aa, bb) in enumerate(blocks)]), 0)
            qq = np.maximum(np.concatenate([q[i, :bb - aa] for i, (aa, bb) in enumerate(blocks)]), 0)
            o = outs[j]
            d = max(np.max(np.abs(mm - o['mean'])), max(np.max(np.abs(qq[:, k] - o[key])) for k, key in enumerate(QKEYS)))
            worst = max(worst, float(d))
        res[f'max_abs_diff_degC_torch_{dt}'] = worst
    res['batches'] = len(batches)
    return res


# ============================================================================ scoring on the frozen sim val set
def eval_val(predict_many, idx=None, chunk=50, extras_fn=None):
    """Score a predict_many(batches[, extras_list]) function on the FROZEN sim val set (banks.val_pairs) with the
    harness metrics (score.score vs Tw_obs). Returns (per-sim DataFrame, summary dict with 'skill' = median NSE)."""
    import pandas as pd
    import banks
    import score as S
    V = banks.val_bank()
    idx = list(range(V.n)) if idx is None else list(idx)
    rows = []
    for a in range(0, len(idx), chunk):
        ii = idx[a:a + chunk]
        bs = [V.batch(i) for i in ii]
        outs = predict_many(bs) if extras_fn is None else predict_many(bs, [extras_fn(V, i) for i in ii])
        for i, b, o in zip(ii, bs, outs):
            m, Q, nc = S.check_output(o, b['n_target'])
            r = S.score(V.target(i), m, Q, nc)
            r['sim'] = i
            rows.append(r)
    df = pd.DataFrame(rows).set_index('sim')
    return df, val_summary(df)


def val_summary(df):
    import score as S
    s = S.summarize(df)
    s['skill'] = s['nse']             # sim val skill (the ratchet margin 0.01 applies to it)
    s['n_sims'] = int(len(df))
    return s
