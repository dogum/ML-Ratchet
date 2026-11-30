"""Scoring for the Water Temperature Dial (every arm and every reference row goes through these functions).

Per basin-period (days with a QC'd label only):
  rmse, mae (degC); bias = mean(pred - obs) (degC); nse; kge (2009; r, alpha, beta)
  cov50, cov90   share of labelled days inside the 25-75 % and 5-95 % bands
  crps           mean over days of 2 x the mean pinball loss at the 5 quantile levels (degC; = MAE for a point forecast)
  width90        mean q95 - q05 (degC); n_days; n_cross (days where quantiles crossed; sorted before scoring)
Per basin-period on an extremes subset (a list of days): rmse, mae, bias, cov90, crps, n_days (>= 5 days to score).
Summaries: median over basins, plus pooled rmse over all labelled basin-days; fraction of basins with nse < 0.
Comparisons: paired bootstrap over basins of the difference in medians (10,000 resamples, default_rng(20261127));
'win'/'loss' only when the 95 % interval excludes 0.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT_KEYS = C.OUT_KEYS
BETTER = {'rmse': 'lower', 'mae': 'lower', 'crps': 'lower', 'nse': 'higher', 'kge': 'higher', 'bias': 'abs'}


class OutputError(ValueError):
    pass


def check_output(out, n_target):
    """Validate an arm's output; return float64 mean (n,), Q (n, 5) sorted, n_cross."""
    if not isinstance(out, dict):
        raise OutputError('predict must return a dict')
    miss = [k for k in OUT_KEYS if k not in out]
    if miss:
        raise OutputError(f'missing keys {miss}')
    arr = {}
    for k in OUT_KEYS:
        a = np.asarray(out[k], np.float64).reshape(-1)
        if a.shape != (n_target,):
            raise OutputError(f'{k} has shape {a.shape}, expected ({n_target},)')
        if not np.isfinite(a).all():
            raise OutputError(f'{k} has {int((~np.isfinite(a)).sum())} non-finite values')
        arr[k] = a
    Q = np.stack([arr[k] for k in C.QKEYS], 1)
    n_cross = int((np.diff(Q, axis=1) < -1e-9).any(1).sum())
    if n_cross:
        Q = np.sort(Q, 1)
    return arr['mean'], Q, n_cross


def pinball(y, Q, taus=C.QLEVELS):
    e = y[:, None] - Q
    t = np.asarray(taus)[None, :]
    return np.maximum(t * e, (t - 1) * e)


def crps_q(y, Q):
    """5-quantile CRPS approximation per day: 2 x mean pinball loss (degC)."""
    return 2.0 * pinball(y, Q).mean(1)


def nse(o, s):
    if o.size < 2 or np.var(o) == 0:
        return np.nan
    return float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def kge_parts(o, s):
    if o.size < 2 or o.std() == 0 or o.mean() == 0:
        return np.nan, np.nan, np.nan, np.nan
    r = float(np.corrcoef(o, s)[0, 1]) if s.std() > 0 else 0.0
    a = float(s.std() / o.std()); b = float(s.mean() / o.mean())
    return float(1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)), r, a, b


def score(obs, mean, Q=None, n_cross=0, point=None):
    """obs, mean: arrays over the target days (obs NaN = no label). Q (n, 5) or None for a point prediction."""
    y = np.asarray(obs, np.float64); m = np.asarray(mean, np.float64)
    point = Q is None if point is None else point
    if Q is None:
        Q = np.repeat(m[:, None], 5, 1)
    v = np.isfinite(y) & np.isfinite(m)
    r = {'n_days': int(v.sum()), 'n_cross': int(n_cross)}
    if v.sum() < 2:
        r.update({k: np.nan for k in ('rmse', 'mae', 'bias', 'nse', 'kge', 'r', 'alpha', 'beta', 'cov50', 'cov90',
                                      'crps', 'width90', 'obs_mean')})
        return r
    o, s, q = y[v], m[v], Q[v]
    e = s - o
    k, rr, a, b = kge_parts(o, s)
    r.update({'rmse': float(np.sqrt(np.mean(e ** 2))), 'mae': float(np.mean(np.abs(e))), 'bias': float(np.mean(e)),
              'nse': nse(o, s), 'kge': k, 'r': rr, 'alpha': a, 'beta': b, 'obs_mean': float(o.mean()),
              'sse': float(np.sum(e ** 2)),
              'crps': float(np.mean(crps_q(o, q)))})
    if point:
        r.update({'cov50': np.nan, 'cov90': np.nan, 'width90': np.nan})
    else:
        r.update({'cov50': float(np.mean((o >= q[:, 1]) & (o <= q[:, 3]))),
                  'cov90': float(np.mean((o >= q[:, 0]) & (o <= q[:, 4]))),
                  'width90': float(np.mean(q[:, 4] - q[:, 0]))})
    return r


def score_subset(obs, mean, Q, mask, point=False):
    """Extremes: the same metrics on the days where mask is True (needs >= C.MIN_EXT_DAYS labelled days)."""
    y = np.where(mask, np.asarray(obs, float), np.nan)
    r = score(y, mean, Q, point=point)
    keep = ('n_days', 'rmse', 'mae', 'bias', 'crps', 'cov50', 'cov90', 'width90', 'sse')
    r = {k: r.get(k, np.nan) for k in keep}
    if r['n_days'] < C.MIN_EXT_DAYS:
        r.update({k: np.nan for k in keep if k != 'n_days'})
    return r


# ------------------------------------------------------------------ summaries
def summarize(df, cols=('rmse', 'mae', 'bias', 'nse', 'kge', 'cov50', 'cov90', 'crps', 'width90')):
    df = df[df['n_days'] > 0] if 'n_days' in df else df
    out = {'n': int(len(df))}
    for c in cols:
        if c in df:
            v = df[c].astype(float).values
            out[c] = float(np.nanmedian(v)) if np.isfinite(v).any() else None
    if 'bias' in df:
        out['bias_abs'] = float(np.nanmedian(np.abs(df['bias'].astype(float)))) if len(df) else None
    if 'sse' in df and 'n_days' in df and df['n_days'].sum() > 0:
        ok = np.isfinite(df['sse'].astype(float))
        out['rmse_pooled'] = float(np.sqrt(df.loc[ok, 'sse'].sum() / df.loc[ok, 'n_days'].sum()))
        out['n_days'] = int(df.loc[ok, 'n_days'].sum())
    if 'nse' in df and len(df):
        out['frac_nse_lt0'] = float(np.mean(df['nse'].astype(float) < 0))
    if 'cov90' in df and df['cov90'].notna().any():
        out['cov90_mean'] = float(df['cov90'].mean()); out['cov50_mean'] = float(df['cov50'].mean())
    return out


def by_class(df, classes, col='rmse'):
    out = {}
    for c in C.CLASSES:
        ids = [u for u in df.index if c in classes.get(u, [])]
        out[c] = {'n': len(ids), col: float(np.nanmedian(df.loc[ids, col])) if ids else None}
    return out


def med(x, axis=None):
    return np.nanmedian(x, axis=axis)


def medabs(x, axis=None):
    return np.nanmedian(np.abs(x), axis=axis)


def paired_bootstrap(a, b, stat=med, nboot=C.NBOOT, rng=None):
    rng = rng if rng is not None else np.random.default_rng(C.SEED)
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5:
        return {'n': int(len(a)), 'diff': None, 'ci95': None}
    d = float(stat(a) - stat(b))
    ds = np.empty(nboot)
    for s in range(0, nboot, 1000):
        i = rng.integers(0, len(a), (min(1000, nboot - s), len(a)))
        ds[s:s + len(i)] = stat(a[i], axis=1) - stat(b[i], axis=1)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return {'n': int(len(a)), 'a': float(stat(a)), 'b': float(stat(b)), 'diff': d, 'ci95': [float(lo), float(hi)]}


def verdict(res, better='higher'):
    if res.get('ci95') is None:
        return 'n/a'
    lo, hi = res['ci95']
    if better == 'higher':
        return 'win' if lo > 0 else 'loss' if hi < 0 else 'tie'
    return 'win' if hi < 0 else 'loss' if lo > 0 else 'tie'


def compare(dfa, dfb, metrics=(('rmse', 'lower', med), ('nse', 'higher', med), ('crps', 'lower', med),
                               ('bias', 'lower', medabs)), rng=None, classes=None):
    """Paired comparison of two per-basin score tables (index = basin) on their common basins."""
    rng = rng if rng is not None else np.random.default_rng(C.SEED)
    common = dfa.index.intersection(dfb.index)
    out = {'n_common': int(len(common))}
    for col, better, stat in metrics:
        if col not in dfa or col not in dfb:
            continue
        r = paired_bootstrap(dfa.loc[common, col].values, dfb.loc[common, col].values, stat, rng=rng)
        r['verdict'] = verdict(r, better)
        out[col] = r
    if 'rmse' in dfa and 'rmse' in dfb and len(common):
        out['share_basins_a_lower_rmse'] = float(np.mean(dfa.loc[common, 'rmse'].values < dfb.loc[common, 'rmse'].values))
    if classes is not None and 'rmse' in dfa:
        out['by_class_rmse'] = {}
        for c in C.CLASSES:
            ids = [u for u in common if c in classes.get(u, [])]
            r = paired_bootstrap(dfa.loc[ids, 'rmse'].values, dfb.loc[ids, 'rmse'].values, med, rng=rng)
            r['verdict'] = verdict(r, 'lower')
            out['by_class_rmse'][c] = r
    return out
