"""Classical reference rows scored by the harness itself (the pooled climatology and logistic baselines are arms in
arms_ref/, so they run through the full arm pipeline and the learning curve).

  a2s_pooled    air2stream, 8 parameters (Toffolon & Piccolroaz 2015, ERL 10, 114011), ONE parameter set fitted on
                every real-train station-year (train years); runs on any basin from air temperature + discharge.
  clim_own      the basin's own day-of-year mean (31-day circular smoothing) from its own train-year labels
  logistic_own  Mohseni et al. (1998, WRR 34, 2685) logistic fitted on the basin's own train-year labels
  a2s_own       air2stream fitted on the basin's own train-year labels
  persistence   gauged: the last observed water temperature at or before day t - lead (carried up to 30 days;
                older or none -> clim_pooled from arms_ref/climatology)
Own-basin rows exist only where the basin has its own train-year labels: the temporal board (real-train basins);
on dev they are computed by a 2-fold split over water years (odd / even) for information.
Every row returns (mean, Q) with bands from its own training residual quantiles (binned by predicted temperature).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

try:
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]

ITC = C.DYN.index('T_mean')
REF_FILE = os.path.join(C.RESULTS, 'refs_params.json')
A2S_LO = np.array([-5.0, 0.0, 0.0, -1.0, -5.0, 0.0, 0.0, 0.0])
A2S_HI = np.array([15.0, 1.5, 1.5, 2.0, 15.0, 10.0, 1.0, 1.5])
A2S_X0 = np.array([0.5, 0.15, 0.12, 0.3, 0.5, 1.0, 0.6, 0.05])
QB = np.array([-1e9, 4.0, 10.0, 18.0, 1e9])           # predicted-temperature bins for the residual bands


# ------------------------------------------------------------------ air2stream
@njit(cache=True)
def a2s_run(p, ta, theta, doy, tw0):
    n = ta.shape[0]
    out = np.empty(n)
    tw = tw0
    for i in range(n):
        th = theta[i]
        d = th ** p[3]
        if d < 1e-3:
            d = 1e-3
        src = p[0] + p[1] * ta[i] + th * (p[4] + p[5] * np.cos(2 * np.pi * (doy[i] / 365.25 - p[6])))
        sink = p[2] + th * p[7]
        tw = (tw + src / d) / (1.0 + sink / d)            # semi-implicit daily step (stable for any sink >= 0)
        if tw < 0.0:
            tw = 0.0
        out[i] = tw
    return out


def theta_of(q_mm, qmean=None):
    q = np.asarray(q_mm, float)
    qm = np.nanmean(q) if qmean is None else qmean
    th = q / qm if qm and np.isfinite(qm) and qm > 0 else np.ones_like(q)
    s = pd.Series(th).interpolate(limit_direction='both').values
    s = np.where(np.isfinite(s), s, 1.0)
    return np.clip(s, 0.02, 50.0)


def a2s_predict(p, b):
    ta = b['forcing'][:, ITC].astype(float)
    th = theta_of(b['q_mm'])
    tw = a2s_run(np.asarray(p, float), ta, th, b['doy'].astype(float), max(float(ta[:30].mean()), 0.0))
    return tw[b['n_warm']:b['n_warm'] + b['n_target']]


def fit_a2s(items, x0=A2S_X0):
    """items: list of (batch, y (n_target,)). Least squares over all labelled days."""
    pre = [(b['forcing'][:, ITC].astype(float), theta_of(b['q_mm']), b['doy'].astype(float), b['n_warm'],
            b['n_target'], y) for b, y in items]

    def res(p):
        r = []
        for ta, th, doy, nw, nt, y in pre:
            tw = a2s_run(p, ta, th, doy, max(float(ta[:30].mean()), 0.0))[nw:nw + nt]
            v = np.isfinite(y)
            r.append(tw[v] - y[v])
        return np.concatenate(r)
    best = None
    for start in (x0, np.array([1.0, 0.3, 0.25, 0.0, 0.0, 2.0, 0.6, 0.1])):
        f = least_squares(res, start, bounds=(A2S_LO, A2S_HI), max_nfev=400, x_scale='jac')
        if best is None or f.cost < best.cost:
            best = f
    return best.x


# ------------------------------------------------------------------ logistic (Mohseni 1998) and climatology
LOG_W = (1, 3, 5, 7, 10, 14)


def trailing(x, w):
    return pd.Series(x).rolling(w, min_periods=1).mean().values


def logistic(ta, p):
    mu, al, ga, be = p
    return mu + (al - mu) / (1 + np.exp(np.clip(ga * (be - ta), -50, 50)))


def fit_logistic(items):
    best = None
    for w in LOG_W:
        X, Y = [], []
        for b, y in items:
            ta = trailing(b['forcing'][:, ITC], w)[b['n_warm']:b['n_warm'] + b['n_target']]
            v = np.isfinite(y)
            X.append(ta[v]); Y.append(y[v])
        X, Y = np.concatenate(X), np.concatenate(Y)
        f = least_squares(lambda p: logistic(X, p) - Y, [0.5, 25.0, 0.2, 13.0],
                          bounds=([0, 5, 0.01, -10], [10, 40, 2.0, 40]))
        if best is None or f.cost < best[1]:
            best = ((w, *f.x), f.cost)
    return list(best[0])


def logistic_predict(p, b):
    w, prm = int(p[0]), p[1:]
    ta = trailing(b['forcing'][:, ITC], w)[b['n_warm']:b['n_warm'] + b['n_target']]
    return logistic(ta, prm)


def clim_fit(items):
    s = np.zeros(366); n = np.zeros(366)
    for b, y in items:
        d = b['doy'][b['n_warm']:b['n_warm'] + b['n_target']] - 1
        v = np.isfinite(y)
        np.add.at(s, d[v], y[v]); np.add.at(n, d[v], 1)
    m = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    m = pd.Series(np.concatenate([m[-31:], m, m[:31]])).rolling(31, center=True, min_periods=5).mean().values[31:-31]
    m = pd.Series(m).interpolate(limit_direction='both').values
    return list(np.round(m, 4))


def clim_predict(table, b):
    d = b['doy'][b['n_warm']:b['n_warm'] + b['n_target']] - 1
    return np.asarray(table)[d]


# ------------------------------------------------------------------ bands
def band_fit(pred, y):
    """Residual quantiles (y - pred) at C.QLEVELS in 4 bins of the prediction."""
    v = np.isfinite(y) & np.isfinite(pred)
    p, r = pred[v], y[v] - pred[v]
    out = []
    for lo, hi in zip(QB[:-1], QB[1:]):
        m = (p >= lo) & (p < hi)
        rr = r[m] if m.sum() >= 50 else r
        out.append([float(x) for x in np.quantile(rr, C.QLEVELS)])
    return out


def band_apply(pred, bands):
    k = np.clip(np.searchsorted(QB, pred, side='right') - 1, 0, len(bands) - 1)
    Q = pred[:, None] + np.asarray(bands)[k]
    return np.maximum(np.sort(Q, 1), 0.0)


# ------------------------------------------------------------------ persistence
def persistence(b, fallback):
    nw, nt, L = b['n_warm'], b['n_target'], int(b['lead'])
    tw = pd.Series(b['tw_obs'].astype(float))
    last = tw.ffill(limit=30).values                     # last observation within 30 days
    out = np.empty(nt)
    for t in range(nt):
        r = nw + t - L
        v = last[r] if r >= 0 else np.nan
        out[t] = v if np.isfinite(v) else fallback[t]
    return out


# ------------------------------------------------------------------ fitting the harness references
def items_for(gids, label_fn, window_fn):
    import bake
    out = []
    for g in gids:
        b = window_fn(g)
        out.append((g, b, bake.align(label_fn(g), b)))
    return out


def load_params():
    return json.load(open(REF_FILE)) if os.path.exists(REF_FILE) else {}


def predict_row(name, b, params, fallback=None):
    """(mean, Q) of a reference row for batch b. params: refs_params.json (+ per-basin own params for *_own)."""
    if name == 'a2s_pooled':
        P = params['a2s_pooled']
        m = a2s_predict(P['p'], b)
        return m, band_apply(m, P['bands'])
    if name.endswith('_own'):
        P = params
        if name == 'clim_own':
            m = clim_predict(P['p'], b)
        elif name == 'logistic_own':
            m = logistic_predict(P['p'], b)
        else:
            m = a2s_predict(P['p'], b)
        return m, band_apply(m, P['bands'])
    if name == 'persistence':
        m = persistence(b, fallback)
        return m, None
    raise KeyError(name)


def fit_own(kind, items):
    """items: [(batch, y)] of ONE basin's training labels."""
    if kind == 'clim_own':
        p = clim_fit(items)
        pr = [clim_predict(p, b) for b, _ in items]
    elif kind == 'logistic_own':
        p = fit_logistic(items)
        pr = [logistic_predict(p, b) for b, _ in items]
    else:
        p = list(fit_a2s(items))
        pr = [a2s_predict(p, b) for b, _ in items]
    bands = band_fit(np.concatenate(pr), np.concatenate([y for _, y in items]))
    return {'p': [float(x) for x in p], 'bands': bands}
