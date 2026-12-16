"""Water-forcing analysis: "the gap is forcing" vs "the gap is method" (PREREG.md section 7, frozen 12 Dec 2026).

For every row of PREREG section 5 and each of its baselines b, under every tag X (four forcing arms x two baseline
modes) against arm E:
  G_E = stat(model, E) - stat(b, E), G_X likewise, oriented so that higher is better (errors negated, FHV by the
  median of |FHV|); delta = G_X - G_E; s = delta / |G_E|; own change = stat(model, X) - stat(model, E).
  stat is the row's own statistic: the median over basins (FlowCast), Spearman rho, median |error| or AUC
  (BasinDetective). One paired bootstrap per pair over the basins where every value it needs is finite in E and in
  X: 10,000 index draws numpy default_rng(20261118).integers(0, n, (10000, n)), the same draws for E and X; 95 %
  percentile intervals (non-finite resample values dropped, as rescore.py's boot does).
Classes for a pair that is a loss under E (G_E's interval below 0): forcing, partly forcing, method, widened,
inconclusive (PREREG section 7). Other pairs: 'n/a', flagged when the verdict changes. A row's class is its binding
baseline's class. Headline per model from D-PT-refit; N-PT-refit is the replicate.

  python analysis.py           -> results/analysis.json, results/pairs.csv, RESULTS.md (once)
  python analysis.py --dev     -> the same from the runner check's dev outputs, under work/water-forcing-dev/_out/
"""
import argparse
import concurrent.futures as cfut
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(HERE, 'results')
SEED, NBOOT = 20261118, 10000
FORCING_TAGS = ['D-PT-refit', 'D-PT-frozen', 'N-PT-refit', 'N-PT-frozen', 'D-all-refit', 'D-all-frozen',
                'D-lvl-refit', 'D-lvl-frozen']
HEADLINE_TAG, REPLICATE_TAG = 'D-PT-refit', 'N-PT-refit'
DELTA_T = ['d_logq', 'd_rr', 'd_bfi', 'd_logq5', 'd_logq95', 'd_hfd']
LEVEL = {'d_logq': 'q_mean', 'd_rr': 'runoff_ratio', 'd_bfi': 'bfi_lh', 'd_logq5': 'q5', 'd_logq95': 'q95',
         'd_hfd': 'hfd_mean'}
LOGT = {'d_logq', 'd_logq5', 'd_logq95'}
EPSQ = 0.01                     # BasinDetective's common.EPSQ, mm/day (the tests check it against common.py)
CHANGE_NAMES = {'d_logq': 'mean flow', 'd_rr': 'runoff ratio', 'd_bfi': 'BFI', 'd_logq5': 'Q5', 'd_logq95': 'Q95',
                'd_hfd': 'half-flow date'}
BD_STRATA = ['snow (frac_snow>=0.15)', 'rain (frac_snow<0.15)', 'arid (PET/P>1)', 'humid (PET/P<=1)',
             'regulated (dor>0.1)', 'runoff ratio > 1 in cal']


# ------------------------------------------------------------------------------------------------- the rows
def rows():
    """PREREG section 5: 16 FlowCast rows and 29 BasinDetective rows. baselines: (key, label, 'F' or 'I')."""
    U = [('nn_k12', 'U-k12', 'F'), ('nn_dev', 'U-dev', 'F'), ('clim', 'climatology', 'I')]
    R = []

    def fc(i, label, verdict, kind, baselines, binding=None, **kw):
        R.append(dict(id=f'F{i}', model='FlowCast', label=label, verdict=verdict, kind=kind, baselines=baselines,
                      binding=binding, **kw))

    fc(1, 'Main exam, ungauged, median daily NSE', 'loss', 'fc', U, 'nn_k12', col='nse', stat='median', sign=1)
    fc(2, 'Main exam vs gauged and operational references, median NSE', 'loss', 'fc',
       [('nwm', 'NWM v3.0', 'I'), ('persist1', 'persistence 1 d', 'I'), ('gr4j', 'GR4J calibrated', 'F')], 'nwm',
       col='nse', stat='median', sign=1)
    fc(3, 'Main exam, median KGE', 'loss', 'fc', U, 'nn_k12', col='kge', stat='median', sign=1)
    fc(4, 'Main exam, FHV (top 2 %), median |FHV|', 'loss', 'fc', U, 'nn_k12', col='fhv', stat='medabs', sign=-1)
    fc(5, 'Main exam, annual daily peaks, median abs. error %', 'loss', 'fc', U, 'nn_k12',
       col='peak_abs_err_pct_median', stat='median', sign=-1)
    fc(6, 'Flood peaks (instantaneous; daily max x 1.38), median abs. error %', 'loss', 'fcpeak',
       [('cal_median', 'own-record median', 'I'), ('nwm_ratio', 'NWM x 1.38', 'I'),
        ('gr4j_ratio', 'GR4J x 1.38', 'F')], 'cal_median', stat='median', sign=-1)
    fc(7, 'CAMELS-531 subset, median NSE', 'loss', 'fc',
       [('nn_dev', 'U-dev', 'F'), ('nn_k12', 'U-k12', 'F'), ('clim', 'climatology', 'I')], 'nn_dev', col='nse',
       stat='median', sign=1, subset='in_531')
    fc(8, 'Share of exam days in the 90 % band (median basin)', 'info', 'fc', [], None, col='cov90', stat='median',
       sign=1)
    S3 = [('nn_dev', 'U-dev', 'F'), ('gr4j', 'GR4J calibrated', 'F'), ('nwm', 'NWM v3.0', 'I')]
    for i, (sub, lab) in enumerate([('snow', 'snowy (snow share > 0.3)'), ('arid', 'arid (aridity > 1)'),
                                    ('humid', 'humid (aridity < 0.6)'), ('regulated', 'regulated (mid/high)'),
                                    ('large', 'large (> 2,000 km2)')]):
        fc(9 + i, f'Stratum {lab}, median NSE', 'info', 'fc', S3, None, col='nse', stat='median', sign=1, subset=sub)
    for i, (L, v, b) in enumerate([(1, 'tie', None), (3, 'loss', 'nwm'), (7, 'loss', 'nwm')]):
        fc(14 + i, f'Nowcast lead {L} d, main exam, median NSE', v, 'fcnow',
           [('nwm', 'NWM v3.0', 'I'), ('gr4j', 'GR4J calibrated', 'F'), ('persist', f'persistence {L} d', 'I')], b,
           lead=L, stat='median', sign=1)

    def bd(i, label, verdict, kind, baselines, binding=None, **kw):
        R.append(dict(id=f'B{i}', model='BasinDetective', label=label, verdict=verdict, kind=kind,
                      baselines=baselines, binding=binding, **kw))

    rho_v = ['tie', 'loss', 'tie', 'tie', 'tie', 'tie']
    mae_v = ['loss', 'tie', 'tie', 'tie', 'tie', 'tie']
    for j, t in enumerate(DELTA_T):
        bl = [('GR4J model-implied', 'GR4J calibrated, model-implied', 'F'),
              ('GR4J vs own record', 'GR4J simulated minus observed', 'F')]
        if t in ('d_logq', 'd_rr'):
            bl.append(('Budyko-Fu', 'Budyko-Fu', 'F'))
        bd(1 + j, f'Change of {CHANGE_NAMES[t]}, Spearman rho', rho_v[j], 'bdchange', bl,
           'GR4J model-implied' if t == 'd_rr' else None, t=t, stat='rho', sign=1)
    for j, t in enumerate(DELTA_T):
        bl = [('GR4J model-implied', 'GR4J calibrated, model-implied', 'F'),
              ('GR4J vs own record', 'GR4J simulated minus observed', 'F'), ('no change', 'no change', 'I')]
        if t in ('d_logq', 'd_rr'):
            bl.append(('Budyko-Fu', 'Budyko-Fu', 'F'))
        bd(7 + j, f'Change of {CHANGE_NAMES[t]}, median abs. error', mae_v[j], 'bdchange', bl,
           'Budyko-Fu' if t == 'd_logq' else None, t=t, stat='mae', sign=-1)
    lvl_v = ['win', 'win', 'tie', 'win', 'win', 'tie']
    for j, t in enumerate(DELTA_T):
        lv = LEVEL[t]
        bd(13 + j, f'Level of {lv} in 1989-99, Spearman rho', lvl_v[j], 'bdlevel',
           [('own 1999-2008 value', 'own 1999-2008 value', 'F' if lv == 'runoff_ratio' else 'I'),
            ('GR4J sim (gauged)', 'GR4J sim (gauged)', 'F')], None, t=t, stat='rho', sign=1, knn=lv)
    for j, (name, lab) in enumerate([('dor>0.1 (mid+high)', 'storage > 10 %'), ('dor>0.5 (high)', 'storage > 50 %'),
                                     ('dor>0 (any)', 'any reservoir'),
                                     ('NWIS peak code 5/6 in >=1/3 of WY1990-2008 peaks', 'peak codes 5/6')]):
        bd(19 + j, f'Regulated: {lab}, AUC', 'tie', 'bdreg',
           [('seasonal damping index', 'seasonal damping index', 'I*'),
            ('GR4J misfit (1-NSE_cal)', 'GR4J misfit (1 - NSE_cal)', 'F'), ('chance (AUC 0.5)', 'chance', 'I')],
           None, truth=name, stat='auc', sign=1)
    bd(23, 'log storage among basins with a reservoir, Spearman rho', 'info', 'bdlogdor', [], None, stat='rho',
       sign=1)
    for j, sn in enumerate(BD_STRATA):
        bd(24 + j, f'Stratum {sn} (ERA5-Land membership), rho of the six changes', 'info', 'bdstrata',
           [(t, f'GR4J model-implied, {CHANGE_NAMES[t]}', 'F') for t in DELTA_T], None, stratum=sn, stat='rho',
           sign=1)
    return R


# --------------------------------------------------------------------------------------------- per-tag data
def load(out):
    d = {'fc': pd.read_csv(f'{out}/flowcast_basins.csv').set_index('basin'),
         'now': pd.read_csv(f'{out}/flowcast_nowcast_basins.csv'),
         'bl': pd.read_csv(f'{out}/baselines_flow_val.csv'),
         'blp': pd.read_csv(f'{out}/baselines_peaks_val.csv'),
         'pb': pd.read_csv(f'{out}/bd_basins.csv').set_index('basin'),
         'ds': json.load(open(f'{out}/detective_summary.json'))}
    p = pd.read_csv(f'{out}/flowcast_peaks_basins.csv')
    d['fcp'] = p[p.estimate == 'mean'].set_index('basin')
    return d


def attributes():
    root = os.path.abspath(os.environ.get('ML_RATCHET_WATER') or os.path.join(REPO, 'shared', 'water'))
    return pd.read_parquet(os.path.join(root, 'data', 'proc', 'attributes', 'camels.parquet')).set_index('gauge_id')


def fc_subset(a, sub):
    if sub is None:
        return None
    return {'in_531': a.in_531.astype(bool), 'snow': a.frac_snow > 0.3, 'arid': a.aridity_FAO_PM > 1,
            'humid': a.aridity_FAO_PM < 0.6, 'regulated': a.reg_class.isin(['mid', 'high']),
            'large': a['area'] > 2000}[sub]


def bd_strata(pb):
    """exam.py's strata, from one tag's per-basin table."""
    fs, ar, dor = pb.c_fsnow, pb.c_arid, pb.dor
    return {'snow (frac_snow>=0.15)': fs >= 0.15, 'rain (frac_snow<0.15)': fs < 0.15, 'arid (PET/P>1)': ar > 1,
            'humid (PET/P<=1)': ar <= 1, 'regulated (dor>0.1)': dor > 0.1,
            'runoff ratio > 1 in cal': pb.cal_runoff_ratio > 1}


def bd_truth(pb, name):
    dor = pb.dor
    return {'dor>0.1 (mid+high)': dor > 0.1, 'dor>0.5 (high)': dor > 0.5, 'dor>0 (any)': dor > 0,
            'NWIS peak code 5/6 in >=1/3 of WY1990-2008 peaks': pb.peak_reg_frac >= 1 / 3}[name].astype(float)


def series(d, row, key, a, strata_E=None):
    """(model, baseline, truth) per basin for one tag; baseline/truth None where the row has none."""
    k = row['kind']
    if k == 'fc':
        m = d['fc'][row['col']]
        b = None
        if key is not None:
            g = d['bl'][d['bl'].method == key].set_index('basin')
            b = g[row['col']]
        sub = fc_subset(a, row.get('subset'))
        if sub is not None:
            keep = sub[sub].index
            m = m[m.index.isin(keep)]
            b = None if b is None else b[b.index.isin(keep)]
        return m, b, None
    if k == 'fcnow':
        g = d['now'][d['now'].lead == row['lead']].set_index('basin')
        if key == 'persist':
            return g.nse, g.nse_persist, None
        bb = d['bl'][d['bl'].method == key].set_index('basin')
        return g.nse, bb.nse, None
    if k == 'fcpeak':
        g = d['blp'][d['blp'].method == key].set_index('basin')
        return d['fcp']['abs'], g['abs'], None
    pb = d['pb']
    if k == 'bdchange':
        t = row['t']
        y = pb[f'true_{t}']
        b = pd.Series(0.0, index=pb.index) if key == 'no change' else pb[{'GR4J model-implied': f'gr4j_{t}',
                                                                          'GR4J vs own record': f'gr4jown_{t}',
                                                                          'Budyko-Fu': f'budyko_{t}'}[key]]
        return pb[f'mu_{t}'], b, y
    if k == 'bdlevel':
        t = row['t']
        lv = LEVEL[t]
        cal = pb[f'cal_{lv}']
        m = np.exp(np.log(cal + EPSQ) + pb[f'mu_{t}']) - EPSQ if t in LOGT else cal + pb[f'mu_{t}']
        b = pb[f'cal_{lv}'] if key == 'own 1999-2008 value' else pb[f'gr4jlvl_{lv}']
        return m, b, pb[f'tgtobs_{lv}']
    if k == 'bdreg':
        y = bd_truth(pb, row['truth'])
        b = {'seasonal damping index': -pb.seasdamp, 'GR4J misfit (1-NSE_cal)': 1 - pb.gr4j_nse_cal,
             'chance (AUC 0.5)': None}[key]
        return pb.p_regulated, b, y
    if k == 'bdlogdor':
        rg = pb.dor > 0
        return pb.mu_log_dor[rg], None, np.log10(pb.dor[rg])
    if k == 'bdstrata':
        t = key
        keep = strata_E[row['stratum']]
        keep = keep[keep].index
        sel = pb.index.isin(keep)
        return pb[f'mu_{t}'][sel], pb[f'gr4j_{t}'][sel], pb[f'true_{t}'][sel]
    raise ValueError(k)


# -------------------------------------------------------------------------------------------- statistics
def _rows_pearson(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (a * b).sum(axis=1) / den


def stat_rows(stat, x, y, ix):
    """The statistic on every resample (rows of ix). x None = the chance baseline (AUC 0.5)."""
    if stat == 'median':
        return np.median(x[ix], axis=1)
    if stat == 'medabs':
        return np.median(np.abs(x[ix]), axis=1)
    if stat == 'mae':
        return np.median(np.abs(x[ix] - y[ix]), axis=1)
    if stat == 'rho':
        return _rows_pearson(rankdata(x[ix], axis=1), rankdata(y[ix], axis=1))
    if stat == 'auc':
        if x is None:
            return np.full(ix.shape[0], 0.5)
        yy = y[ix] > 0.5
        r = rankdata(x[ix], axis=1)
        n1 = yy.sum(axis=1).astype(float)
        n0 = ix.shape[1] - n1
        with np.errstate(invalid='ignore', divide='ignore'):
            out = ((r * yy).sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
        out[(n1 == 0) | (n0 == 0)] = np.nan
        return out
    raise ValueError(stat)


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [float('nan'), float('nan')]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [float(lo), float(hi)]


def verdict(c):
    if not np.isfinite(c[0]):
        return 'n/a'
    return 'win' if c[0] > 0 else 'loss' if c[1] < 0 else 'tie'


def classify(g_e, g_e_ci, g_x_ci, d_ci):
    """PREREG section 7, for a pair that is a loss under E."""
    if verdict(g_e_ci) != 'loss':
        return 'n/a'
    if d_ci[0] > 0:
        return 'forcing' if g_x_ci[1] >= 0 else 'partly forcing'
    if d_ci[1] < 0:
        return 'widened'
    if d_ci[0] <= 0 <= d_ci[1] and d_ci[1] < 0.5 * abs(g_e) and g_x_ci[1] < 0:
        return 'method'
    return 'inconclusive'


def flag(v_e, v_x):
    if v_e == v_x or 'n/a' in (v_e, v_x):
        return ''
    if v_x == 'loss':
        return 'new loss'
    if v_x == 'win':
        return 'new win'
    return f'{v_e} -> {v_x}'


def _align(parts):
    """Common basins where every given series is finite; arrays in that order (None stays None)."""
    idx = None
    for s in parts:
        if s is None:
            continue
        ok = s[np.isfinite(s.to_numpy(float))].index
        idx = ok if idx is None else idx.intersection(ok)
    idx = idx.sort_values()
    return idx, [None if s is None else s.reindex(idx).to_numpy(float) for s in parts]


def pair(row, key, dE, dX, a, strata_E):
    """G_E, G_X, delta, s and own change with intervals for one row and baseline (key None = the model alone)."""
    mE, bE, yE = series(dE, row, key, a, strata_E)
    mX, bX, yX = series(dX, row, key, a, strata_E)
    const = row['stat'] == 'auc' and key == 'chance (AUC 0.5)'
    idx, (mE, bE, yE, mX, bX, yX) = _align([mE, None if const else bE, yE, mX, None if const else bX, yX])
    n = len(idx)
    out = {'baseline': key, 'n': int(n)}
    if n < 3:
        out['note'] = 'fewer than 3 basins'
        return out
    st, sg = row['stat'], row['sign']
    ix = np.random.default_rng(SEED).integers(0, n, (NBOOT, n))
    full = np.arange(n)[None, :]
    has_b = key is not None
    yE_, yX_ = (yE, yX) if yE is not None else (None, None)
    smE, smX = stat_rows(st, mE, yE_, ix), stat_rows(st, mX, yX_, ix)
    pmE, pmX = float(stat_rows(st, mE, yE_, full)[0]), float(stat_rows(st, mX, yX_, full)[0])
    own = sg * (smX - smE)
    out.update({'model_E': pmE, 'model_X': pmX, 'own': [sg * (pmX - pmE)] + ci(own)})
    if not has_b:
        return out
    sbE, sbX = stat_rows(st, bE, yE_, ix), stat_rows(st, bX, yX_, ix)
    pbE, pbX = float(stat_rows(st, bE, yE_, full)[0]), float(stat_rows(st, bX, yX_, full)[0])
    gE, gX = sg * (smE - sbE), sg * (smX - sbX)
    pgE, pgX = sg * (pmE - pbE), sg * (pmX - pbX)
    dd = gX - gE
    with np.errstate(invalid='ignore', divide='ignore'):
        ss = dd / np.abs(gE)
    out.update({'base_E': pbE, 'base_X': pbX, 'G_E': [pgE] + ci(gE), 'G_X': [pgX] + ci(gX),
                'delta': [pgX - pgE] + ci(dd),
                's': [(pgX - pgE) / abs(pgE) if pgE != 0 else float('nan')] + ci(ss)})
    out['verdict_E'], out['verdict_X'] = verdict(out['G_E'][1:]), verdict(out['G_X'][1:])
    out['class'] = classify(pgE, out['G_E'][1:], out['G_X'][1:], out['delta'][1:])
    out['flag'] = flag(out['verdict_E'], out['verdict_X']) if out['class'] == 'n/a' else ''
    return out


def row_verdict(vs):
    vv = [v for v in vs if v != 'n/a']
    if 'loss' in vv:
        return 'loss'
    return 'win' if vv and all(v == 'win' for v in vv) else 'tie'


def analyse_tag(args):
    tag, outE, outX = args
    a = attributes()
    dE, dX = load(outE), load(outX)
    strata_E = bd_strata(dE['pb'])
    strata_X = bd_strata(dX['pb'])
    res = {}
    for row in rows():
        r = {'pairs': {}}
        keys = [k for k, _, _ in row['baselines']] or [None]
        for k in keys:
            r['pairs'][k or 'model'] = pair(row, k, dE, dX, a, strata_E)
        if row['baselines']:
            r['verdict_E'] = row_verdict([p.get('verdict_E', 'n/a') for p in r['pairs'].values()])
            r['verdict_X'] = row_verdict([p.get('verdict_X', 'n/a') for p in r['pairs'].values()])
        if row['binding']:
            r['class'] = r['pairs'][row['binding']].get('class', 'n/a')
            r['s'] = r['pairs'][row['binding']].get('s')
        if row['kind'] == 'bdstrata':
            r['n_E_membership'] = int(strata_E[row['stratum']].sum())
            r['n_own_membership'] = int(strata_X[row['stratum']].sum())
        if row.get('knn'):
            kk = f'{row["knn"]}/knn_attr'
            r['knn_rho'] = {'E': dE['ds'].get(kk, {}).get('spearman'), 'X': dX['ds'].get(kk, {}).get('spearman'),
                            'note': 'run_baselines_detective.py point value (unpaired; not in rescore.py\'s bootstrap)'}
        res[row['id']] = r
    return tag, res


def headline(classes, loss_rows):
    """PREREG section 7 headline from one tag's row classes ({row: (class, s)})."""
    n = len(loss_rows)
    forcing = [r for r in loss_rows if classes[r][0] == 'forcing' or
               (classes[r][0] == 'partly forcing' and classes[r][1] is not None and classes[r][1] >= 0.5)]
    method = [r for r in loss_rows if classes[r][0] in ('method', 'widened')]
    both = len(forcing) * 2 >= n and len(method) * 2 >= n
    if len(forcing) * 2 >= n:
        h = 'mostly forcing'
    elif len(method) * 2 >= n:
        h = 'mostly method'
    else:
        h = 'mixed'
    return {'headline': h, 'n_loss_rows': n, 'forcing_rows': forcing, 'method_rows': method,
            'both_rules_met': both}


# ---------------------------------------------------------------------------------------------- write-up
def f3(v):
    if v is None or not np.isfinite(v):
        return '–'
    return f'{v:+.1f}' if abs(v) >= 10 else f'{v:+.3f}'


def fv(v):
    if v is None or not np.isfinite(v):
        return '–'
    return f'{v:.1f}' if abs(v) >= 10 else f'{v:.3f}'


def fci(x):
    if not x or len(x) < 3:
        return '–'
    return f'{f3(x[0])} [{f3(x[1])}, {f3(x[2])}]'


def write_md(A, path):
    R = {r['id']: r for r in rows()}
    L = ['# Water forcing: results', '',
         f'Generated by `analysis.py` on {A["generated"]} from `results/<tag>/` (PREREG.md frozen 12 Dec 2026, '
         f'sha256 `{A["prereg_sha256"][:16]}…`). Evaluation-only and supplementary: the ERA5-Land rows in each '
         '`model.yaml` stay the exam. Plain write-up: `docs/experiments/water-forcing.md`.', '',
         'How to read: G = model minus baseline on the row\'s statistic, oriented so that higher is better (errors '
         'and |FHV| negated). G_E under ERA5-Land, G_X under the arm. Δ = G_X − G_E (positive: the gap closes). '
         's = Δ / |G_E|. Own = the model\'s own change. Brackets: 95 % paired bootstrap interval (10,000 draws, '
         'seed 20261118, the same draws for E and X). Classes (section 7) only for pairs that are losses under E; '
         'other pairs show a flag if the verdict changes. (F) the baseline uses forcing; (I) it does not '
         '(I*: labelled (I) in the prereg, but the seasonal damping index reads the calibration-period P and PET).',
         '', '## Headline (D-PT, B-refit; N-PT replicate)', '']
    for m, h in A['headline'].items():
        L.append(f'- **{m}: {h["headline"]}** ({len(h["forcing_rows"])} of {h["n_loss_rows"]} loss rows forcing or '
                 f'partly forcing with s ≥ 0.5: {", ".join(h["forcing_rows"]) or "none"}; method or widened: '
                 f'{", ".join(h["method_rows"]) or "none"}).' + (' Both rules were met; the first listed rule '
                                                                 'applies.' if h['both_rules_met'] else ''))
        for r in h['rows']:
            pdp = ' **product-dependent**' if r['product_dependent'] else ''
            L.append(f'  - {r["row"]}: D-PT {r["D-PT"]}, N-PT {r["N-PT"]}{pdp}')
    L += ['', '## Primary rows: class of the binding baseline', '',
          '| Row | Binding baseline | G_E | ' + ' | '.join(FORCING_TAGS) + ' |',
          '|---|---|---|' + '---|' * len(FORCING_TAGS)]
    for rid in A['loss_rows']:
        row = R[rid]
        lab = dict((k, l) for k, l, _ in row['baselines'])[row['binding']]
        first = A['tags'][FORCING_TAGS[0]][rid]['pairs'][row['binding']]
        cells = []
        for t in FORCING_TAGS:
            p = A['tags'][t][rid]['pairs'][row['binding']]
            s = p.get('s', [None])[0]
            cells.append(f'{p.get("class", "–")} (s {f3(s)})')
        L.append(f'| {rid} {row["label"]} | {lab} | {fci(first.get("G_E"))} | ' + ' | '.join(cells) + ' |')
    for t in FORCING_TAGS:
        L += ['', f'## {t}', '']
        cov = A['coverage'].get(t, {})
        if cov:
            L.append(f'Coverage: {cov.get("n_basins")} basins, {cov.get("n_days")} days each; missing P/T_mean/PET in '
                     f'{len(cov.get("basins_with_missing_P_Tmean_PET", {}))} basins.' +
                     (f' D-lvl factor k_b median {cov["dlvl_factor_median"]:.3f} (10th-90th percentile '
                      f'{cov["dlvl_factor_p10_p90"][0]:.3f}-{cov["dlvl_factor_p10_p90"][1]:.3f}).'
                      if 'dlvl_factor_median' in cov else ''))
            L.append('')
        L += ['| Row | Baseline | n | model E → X | baseline E → X | G_E | G_X | Δ | s | own change | class / flag |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        for row in rows():
            res = A['tags'][t][row['id']]
            fi = {k: f for k, _, f in row['baselines']}
            lab = {k: l for k, l, _ in row['baselines']}
            for k, p in res['pairs'].items():
                if 'model_E' not in p:
                    L.append(f'| {row["id"]} | {lab.get(k, "model")} | {p["n"]} | – | – | – | – | – | – | – | '
                             f'{p.get("note", "")} |')
                    continue
                mod = f'{fv(p["model_E"])} → {fv(p["model_X"])}'
                if 'G_E' not in p:
                    L.append(f'| {row["id"]} {row["label"]} | (model only) | {p["n"]} | {mod} | – | – | – | – | – | '
                             f'{fci(p["own"])} | – |')
                    continue
                bind = ' **binding**' if row['binding'] == k else ''
                cls = p['class'] if p['class'] != 'n/a' else (p['flag'] or 'n/a')
                L.append(f'| {row["id"]} {row["label"]} | {lab[k]} ({fi[k]}){bind} | {p["n"]} | {mod} | '
                         f'{fv(p["base_E"])} → {fv(p["base_X"])} | {fci(p["G_E"])} | {fci(p["G_X"])} | '
                         f'{fci(p["delta"])} | {f3(p["s"][0])} | {fci(p["own"])} | {cls} |')
            extra = []
            if 'n_E_membership' in res:
                extra.append(f'stratum: {res["n_E_membership"]} basins by ERA5-Land membership (used), '
                             f'{res["n_own_membership"]} by this arm\'s own features')
            if 'knn_rho' in res:
                kr = res['knn_rho']
                extra.append(f'kNN on attributes ρ {fv(kr["E"])} → {fv(kr["X"])} (point values)')
            if extra:
                L.append(f'| {row["id"]} | note | | {"; ".join(extra)} | | | | | | | |')
    with open(path, 'w', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


def pairs_csv(A, path):
    out = []
    R = {r['id']: r for r in rows()}
    for t, res in A['tags'].items():
        for rid, r in res.items():
            for k, p in r['pairs'].items():
                d = {'tag': t, 'row': rid, 'model': R[rid]['model'], 'baseline': k, 'binding': R[rid]['binding'] == k,
                     'n': p['n']}
                for f in ('model_E', 'model_X', 'base_E', 'base_X'):
                    d[f] = p.get(f)
                for f in ('G_E', 'G_X', 'delta', 's', 'own'):
                    v = p.get(f) or [None, None, None]
                    d[f], d[f + '_lo'], d[f + '_hi'] = v
                for f in ('verdict_E', 'verdict_X', 'class', 'flag'):
                    d[f] = p.get(f)
                out.append(d)
    pd.DataFrame(out).to_csv(path, index=False, float_format='%.6g', lineterminator='\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    import run_arm
    base = os.path.join(run_arm.work_root(True), '_out') if a.dev else RESULTS
    outs = {t: run_arm.out_dir(t, a.dev) for t in ['E'] + FORCING_TAGS}
    missing = [t for t, o in outs.items() if not os.path.exists(o)]
    if missing:
        raise SystemExit(f'missing results for {missing}')
    jpath, cpath = os.path.join(base, 'analysis.json'), os.path.join(base, 'pairs.csv')
    mpath = os.path.join(base, 'RESULTS.md') if a.dev else os.path.join(HERE, 'RESULTS.md')
    if not a.dev and any(os.path.exists(p) for p in (jpath, cpath, mpath)):
        raise SystemExit('analysis outputs exist; the analysis is run once')
    if not a.dev:
        run_arm.check_frozen(False)
    run_arm.runlog(f'{run_arm.utcnow()} {"dev" if a.dev else "exam"} analysis: start; {run_arm.stamp()}')
    jobs = [(t, outs['E'], outs[t]) for t in FORCING_TAGS]
    with cfut.ProcessPoolExecutor(a.workers) as ex:
        res = dict(ex.map(analyse_tag, jobs))
    A = {'generated': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
         'prereg_sha256': run_arm.sha256(run_arm.PREREG), 'dev': a.dev, 'method': __doc__.split('\n\n')[1],
         'loss_rows': [r['id'] for r in rows() if r['binding']], 'tags': {t: res[t] for t in FORCING_TAGS},
         'coverage': {t: json.load(open(f'{outs[t]}/coverage.json')) for t in FORCING_TAGS}, 'headline': {}}
    for m in ('FlowCast', 'BasinDetective'):
        loss = [r['id'] for r in rows() if r['binding'] and r['model'] == m]
        cl = {t: {r: (A['tags'][t][r].get('class', 'n/a'), (A['tags'][t][r].get('s') or [None])[0]) for r in loss}
              for t in (HEADLINE_TAG, REPLICATE_TAG)}
        h = headline(cl[HEADLINE_TAG], loss)
        h['replicate'] = headline(cl[REPLICATE_TAG], loss)['headline']
        h['rows'] = [{'row': r, 'D-PT': cl[HEADLINE_TAG][r][0], 'N-PT': cl[REPLICATE_TAG][r][0],
                      'product_dependent': cl[HEADLINE_TAG][r][0] != cl[REPLICATE_TAG][r][0]} for r in loss]
        A['headline'][m] = h
    A['class_counts'] = {t: pd.Series([A['tags'][t][r].get('class', 'n/a') for r in A['loss_rows']]).value_counts()
                         .to_dict() for t in FORCING_TAGS}
    with open(jpath, 'w', newline='\n') as f:
        json.dump(A, f, indent=1, default=float)
    pairs_csv(A, cpath)
    write_md(A, mpath)
    run_arm.runlog(f'{run_arm.utcnow()} {"dev" if a.dev else "exam"} analysis: finished; '
                   + '; '.join(f'{m} {h["headline"]}' for m, h in A['headline'].items()))
    print(json.dumps({m: {k: h[k] for k in ('headline', 'replicate', 'forcing_rows', 'method_rows')}
                      for m, h in A['headline'].items()}, indent=1))


if __name__ == '__main__':
    main()
