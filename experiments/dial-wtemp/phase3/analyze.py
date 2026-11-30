"""Phase 3 analysis of the Water Temperature Dial exam. Reads ONLY the exam outputs (results/exam_<id>.json,
results/exam_<id>/scores.parquet, the registry) and PREREG.md; writes phase3/results/analysis.json + tables.md.

Tests follow PREREG.md section 5 exactly. Paired bootstrap = harness score.paired_bootstrap (10,000 resamples over
basins, difference in medians); each test uses a fresh default_rng(20261127). Win/loss only when the 95 % interval
excludes 0.

usage: python3 analyze.py [run_id]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

DIAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))                                     # experiments/dial-wtemp (cloud: /home/claude/wtemp)
H = os.path.join(DIAL, 'code', 'harness')
sys.path.insert(0, H)
import config as C  # noqa: E402
import score as S  # noqa: E402

OUT = os.path.join(DIAL, 'work', 'phase3')                      # cloud: phase3/results; shipped copy in results/
os.makedirs(OUT, exist_ok=True)

PROV = '--provisional' in sys.argv
if PROV:   # development only: rows written so far (finished workers), boards recomputed below; never published
    RID = json.load(open(f'{H}/results/EXAM_RUNNING.json'))['run_id']
    SC = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{H}/results/exam_{RID}/rows/*/*.parquet'))
                    if not f.endswith('.tmp.parquet')], ignore_index=True)
    EX = None
    OUT = OUT + '/provisional'
    os.makedirs(OUT, exist_ok=True)
else:
    RES = os.path.join(DIAL, 'results')                         # repo layout (cloud: harness/results)
    RID = json.load(open(f'{RES}/EXAM_DONE.json'))['run_id']
    EX = json.load(open(f'{RES}/exam_{RID}.json'))
    SC = pd.read_parquet(f'{RES}/exam_{RID}/scores.parquet')
if 'error' in SC:
    ERR = SC[SC['error'].notna()]
    SC = SC[SC['error'].isna()]
else:
    ERR = SC.iloc[:0]

R_ARMS = ['r1_calib_discrepancy', 'r2_phys_residual', 'r3_phys_penalty', 'r4_pretrain_finetune', 'r5_blackbox']
ZERO = ['p0_physics', 's1_simonly', 's2_domrand', 's3_domadapt']
GAUGED = ['a1_enkf_streamheat', 'g1_chronos']
REFS = ['climatology', 'logistic']
SHORT = {'p0_physics': 'P0', 's1_simonly': 'S1', 's2_domrand': 'S2', 's3_domadapt': 'S3', 'g1_chronos': 'G1',
         'r1_calib_discrepancy': 'R1', 'r2_phys_residual': 'R2', 'r3_phys_penalty': 'R3',
         'r4_pretrain_finetune': 'R4', 'r5_blackbox': 'R5', 'a1_enkf_streamheat': 'A1', 'climatology': 'Clim',
         'logistic': 'Logistic', 'a2s_pooled': 'air2stream (pooled)', 'persistence': 'Persistence',
         'clim_own': 'own DOY mean', 'logistic_own': 'own logistic', 'a2s_own': 'own air2stream'}


def rng():
    return np.random.default_rng(C.SEED)


def head(row, per, proto='ungauged', lead=0, member=None):
    g = SC[(SC.row == row) & (SC.period == per) & (SC.protocol == proto) & (SC.lead == lead)]
    g = g[g.member == member] if member else g[g.headline.astype(bool)]
    return g.set_index('basin')


def pb(a, b, col, stat=S.med, better='lower'):
    """paired bootstrap of stat(a[col]) - stat(b[col]) on common basins with finite values."""
    common = a.index.intersection(b.index)
    r = S.paired_bootstrap(a.loc[common, col].values, b.loc[common, col].values, stat, rng=rng())
    r['verdict'] = S.verdict(r, better)
    return r


def fmt(r):
    if r.get('diff') is None:
        return 'n/a'
    return f"{r['diff']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] {r['verdict']}"


A = {'run_id': RID, 'n_score_rows': int(len(SC)), 'n_error_rows': int(len(ERR)),
     'error_rows_by_arm': ERR.groupby('row').size().to_dict() if len(ERR) else {}, 'hypotheses': {}}
present = set(SC.row.unique())

# ------------------------------------------------------------------ H1
h1 = {'text': 'On main/ungauged, each real-label arm (R1-R5) at kall has a lower median RMSE than S1.', 'tests': {}}
if 's1_simonly' in present:
    s1 = head('s1_simonly', 'main')
    for r in R_ARMS:
        if r not in present:
            h1['tests'][SHORT[r]] = 'not run'
            continue
        h1['tests'][SHORT[r]] = pb(head(r, 'main'), s1, 'rmse')
    v = [t['verdict'] for t in h1['tests'].values() if isinstance(t, dict)]
    h1['n_win'] = v.count('win'); h1['n_tie'] = v.count('tie'); h1['n_loss'] = v.count('loss')
    h1['verdict'] = ('SUPPORTED' if v and all(x == 'win' for x in v) else
                     'NOT SUPPORTED' if not any(x == 'win' for x in v) else 'MIXED')
else:
    h1['verdict'] = 'not run (S1 missing)'
A['hypotheses']['H1'] = h1

# ------------------------------------------------------------------ H2
h2 = {'text': 'On main/ungauged hot and heatwave, R5 (kall) has a higher median RMSE than each of R2, R3, R4 (kall) '
              'and a larger median |bias|. Also reported on temporal and region.', 'by_period': {}}
for per in ('main', 'temporal', 'region'):
    if 'r5_blackbox' not in present:
        break
    r5 = head('r5_blackbox', per)
    res = {}
    for r in ('r2_phys_residual', 'r3_phys_penalty', 'r4_pretrain_finetune'):
        if r not in present:
            res[SHORT[r]] = 'not run'
            continue
        x = head(r, per)
        res[SHORT[r]] = {}
        for kind in ('hot', 'heatwave'):
            # R5 - Rx: H2 predicts > 0, so 'loss' for R5 (interval above 0) supports H2
            rr = pb(r5, x, f'{kind}_rmse')
            rb = pb(r5, x, f'{kind}_bias', stat=S.medabs)
            res[SHORT[r]][kind] = {'rmse_R5_minus_arm': rr, 'absbias_R5_minus_arm': rb,
                                   'supports': rr['verdict'] == 'loss' and rb['verdict'] == 'loss',
                                   'contradicts': rr['verdict'] == 'win'}
    h2['by_period'][per] = res
if h2['by_period'].get('main'):
    m = h2['by_period']['main']
    cells = [m[a][k] for a in m if isinstance(m[a], dict) for k in m[a]]
    ns = sum(c['supports'] for c in cells); nc = sum(c['contradicts'] for c in cells)
    nr = sum(c['rmse_R5_minus_arm']['verdict'] == 'loss' for c in cells)
    h2['main_cells'] = len(cells); h2['main_supporting'] = ns; h2['main_rmse_only_supporting'] = nr
    h2['main_contradicting'] = nc
    h2['verdict'] = ('SUPPORTED' if ns == len(cells) else 'NOT SUPPORTED' if nr == 0 else 'MIXED')
else:
    h2['verdict'] = 'not run'
A['hypotheses']['H2'] = h2

# ------------------------------------------------------------------ H3
h3 = {'text': 'On region/ungauged the RMSE gap R5 minus (R2, R4) is larger than on main/ungauged (gap difference, '
              'bootstrap over basins).', 'tests': {}}


def gap_boot(x5m, xm, x5r, xr, nboot=C.NBOOT):
    """gap = median(R5) - median(Rx) per period (paired within period); diff = gap_region - gap_main.
    Basins resampled independently in each period (different basin sets)."""
    cm = x5m.index.intersection(xm.index); cr = x5r.index.intersection(xr.index)
    am, bm = x5m.loc[cm, 'rmse'].values, xm.loc[cm, 'rmse'].values
    ar, br = x5r.loc[cr, 'rmse'].values, xr.loc[cr, 'rmse'].values
    gm = np.median(am) - np.median(bm); gr = np.median(ar) - np.median(br)
    g = rng()
    im = g.integers(0, len(am), (nboot, len(am))); ir = g.integers(0, len(ar), (nboot, len(ar)))
    ds = (np.median(ar[ir], 1) - np.median(br[ir], 1)) - (np.median(am[im], 1) - np.median(bm[im], 1))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return {'gap_main': float(gm), 'gap_region': float(gr), 'diff': float(gr - gm), 'ci95': [float(lo), float(hi)],
            'n_main': int(len(am)), 'n_region': int(len(ar)),
            'verdict': 'supported' if lo > 0 else 'opposite' if hi < 0 else 'tie'}


if 'r5_blackbox' in present:
    for r in ('r2_phys_residual', 'r4_pretrain_finetune'):
        if r not in present:
            h3['tests'][SHORT[r]] = 'not run'
            continue
        h3['tests'][SHORT[r]] = gap_boot(head('r5_blackbox', 'main'), head(r, 'main'),
                                         head('r5_blackbox', 'region'), head(r, 'region'))
    v = [t['verdict'] for t in h3['tests'].values() if isinstance(t, dict)]
    h3['verdict'] = ('SUPPORTED' if v and all(x == 'supported' for x in v) else
                     'NOT SUPPORTED' if not any(x == 'supported' for x in v) else 'MIXED')
else:
    h3['verdict'] = 'not run'
A['hypotheses']['H3'] = h3

# ------------------------------------------------------------------ curves + k* (H4)
KGRID = [0, 10, 30, 100, 300, 526]


def curve(row, per):
    g = SC[(SC.row == row) & (SC.period == per) & (SC.protocol == 'ungauged')]
    out = {}
    for k, gk in g.groupby('k'):
        med = gk.groupby('member').rmse.median()
        hot = gk.groupby('member').hot_rmse.median()
        hw = gk.groupby('member').heatwave_rmse.median()
        pooled = gk.groupby('member').apply(lambda d: float(np.sqrt(d.sse.sum() / d.n_days.sum())))
        cov = gk.groupby('member').cov90.median()
        out[int(k)] = {'n': int(len(med)), 'mean': float(med.mean()), 'sd': float(med.std(ddof=0)),
                       'min': float(med.min()), 'max': float(med.max()),
                       'hot_mean': float(hot.mean()), 'hot_sd': float(hot.std(ddof=0)),
                       'heatwave_mean': float(hw.mean()), 'pooled_mean': float(pooled.mean()),
                       'cov90_mean': float(cov.mean()),
                       'members': {m: round(float(v), 4) for m, v in med.items()}}
    return out


curves = {}
for per in ('main', 'temporal', 'region'):
    curves[per] = {}
    for row in R_ARMS + ZERO + REFS + ['a2s_pooled']:
        if row in present:
            curves[per][SHORT[row]] = curve(row, per)
A['curves'] = curves


def kstar(cv, target, key='mean'):
    for k in KGRID:
        if k in cv and cv[k][key] <= target:
            return k
    return None


h4 = {'text': "On the main learning curves, the smallest k at which R2 and R4 reach R5's k = 526 median RMSE "
              "(+0.10 degC) is smaller than R5's. k* per arm (no test).", 'by_period': {}}
for per in ('main', 'temporal', 'region'):
    c = curves[per]
    if 'R5' not in c or 526 not in c['R5']:
        continue
    tgt = c['R5'][526]['mean'] + 0.10
    ks = {}
    for a, cv in c.items():
        ks[a] = {'kstar_mean': kstar(cv, tgt), 'kstar_every_repeat': kstar(cv, tgt, 'max')}
    h4['by_period'][per] = {'target': tgt, 'r5_kall': c['R5'][526]['mean'], 'kstar': ks}
if 'main' in h4['by_period']:
    ks = h4['by_period']['main']['kstar']
    k5 = ks['R5']['kstar_mean']
    def lt(a):
        k = ks.get(a, {}).get('kstar_mean')
        return k is not None and (k5 is None or k < k5)
    res = {a: lt(a) for a in ('R2', 'R4')}
    h4['main_result'] = res
    h4['verdict'] = ('SUPPORTED' if all(res.values()) else 'NOT SUPPORTED' if not any(res.values()) else
                     'MIXED')
else:
    h4['verdict'] = 'not run'
A['hypotheses']['H4'] = h4

# not a hypothesis: what the zero-label simulator learner is worth in real labels. k_S1 = smallest k at which a
# real-label arm's mean-over-repeats median RMSE is at or below S1's (k = 0, sims only); plus paired tests at kall.
ks1 = {}
for per in ('main', 'temporal', 'region'):
    c = curves[per]
    if 'S1' not in c:
        continue
    t = c['S1'][0]['mean']
    ks1[per] = {'s1': t, 'k_to_match_s1': {a: kstar({k: v for k, v in c[a].items() if k > 0}, t)
                                          for a in ('R1', 'R2', 'R3', 'R4', 'R5') if a in c},
                'kall_vs_s1': {SHORT[r]: pb(head(r, per), head('s1_simonly', per), 'rmse')
                               for r in R_ARMS if r in present},
                'k10_vs_s1': {SHORT[r]: {m: pb(head(r, per, member=m), head('s1_simonly', per), 'rmse')['verdict']
                                         for m in sorted(SC[(SC.row == r) & (SC.k == 10)].member.unique())}
                              for r in R_ARMS if r in present}}
A['s1_label_value'] = ks1

# ------------------------------------------------------------------ H5
h5 = {'text': 'On main/gauged_L3 and main/gauged_L7, A1 has a lower median RMSE than persistence.', 'tests': {}}
if 'a1_enkf_streamheat' in present:
    for L in (3, 7):
        h5['tests'][f'L{L}'] = pb(head('a1_enkf_streamheat', 'main', 'gauged', L), head('persistence', 'main', 'gauged', L),
                                  'rmse')
    for L in (1,):
        h5.setdefault('info', {})[f'L{L}'] = pb(head('a1_enkf_streamheat', 'main', 'gauged', L),
                                                head('persistence', 'main', 'gauged', L), 'rmse')
    v = [t['verdict'] for t in h5['tests'].values()]
    h5['verdict'] = ('SUPPORTED' if all(x == 'win' for x in v) else 'NOT SUPPORTED' if not any(x == 'win' for x in v)
                     else 'MIXED')
else:
    h5['verdict'] = 'not run'
A['hypotheses']['H5'] = h5

# G1 (no hypothesis): G1 vs persistence and vs A1 on each lead, + extremes
gx = {}
if 'g1_chronos' in present:
    for L in (1, 3, 7):
        g1 = head('g1_chronos', 'main', 'gauged', L)
        gx[f'L{L}'] = {'g1_vs_persistence': pb(g1, head('persistence', 'main', 'gauged', L), 'rmse'),
                       'g1_vs_a1': pb(g1, head('a1_enkf_streamheat', 'main', 'gauged', L), 'rmse'),
                       'g1_vs_a1_hot': pb(g1, head('a1_enkf_streamheat', 'main', 'gauged', L), 'hot_rmse'),
                       'g1_vs_a1_heatwave': pb(g1, head('a1_enkf_streamheat', 'main', 'gauged', L), 'heatwave_rmse')}
A['g1_info'] = gx

# sanity: every arm beats climatology on main/ungauged
san = {}
clim = head('climatology', 'main')
for row in R_ARMS + ZERO + ['logistic']:
    if row in present:
        san[SHORT[row]] = pb(head(row, 'main'), clim, 'rmse')
A['sanity_vs_climatology'] = san

# ------------------------------------------------------------------ arm-vs-arm extras (not hypotheses)
ex = {}
for per in ('main', 'temporal', 'region'):
    e = {}
    for a, b in [('r4_pretrain_finetune', 'r5_blackbox'), ('r2_phys_residual', 'r5_blackbox'),
                 ('r1_calib_discrepancy', 'r5_blackbox'), ('r3_phys_penalty', 'r5_blackbox'),
                 ('s3_domadapt', 's1_simonly'), ('s2_domrand', 's1_simonly'), ('s1_simonly', 'p0_physics'),
                 ('r4_pretrain_finetune', 's1_simonly'), ('r2_phys_residual', 'r4_pretrain_finetune'),
                 ('s1_simonly', 'a2s_pooled'), ('r5_blackbox', 'a2s_pooled'), ('r4_pretrain_finetune', 'a2s_pooled'),
                 ('r2_phys_residual', 'a2s_pooled')]:
        if a in present and b in present:
            x, y = head(a, per), head(b, per)
            e[f'{SHORT[a]} vs {SHORT[b]}'] = {'rmse': pb(x, y, 'rmse'), 'hot_rmse': pb(x, y, 'hot_rmse'),
                                              'heatwave_rmse': pb(x, y, 'heatwave_rmse')}
    if per == 'temporal':
        for a in R_ARMS + ['s1_simonly']:
            if a in present:
                e[f'{SHORT[a]} vs own air2stream'] = {'rmse': pb(head(a, per), head('a2s_own', per), 'rmse')}
    ex[per] = e
A['pairs'] = ex
# stop effects against the std-bank sim-only learner: R4's k0 member IS the S1 base recipe on the std bank
# (arms_common/pretrained/s1_r0_seed0, byte copy), so it separates the bank (stop 1) from the domain loss (stop 3)
se = {}
for per in ('main', 'temporal', 'region'):
    base = head('r4_pretrain_finetune', per, member='k0')
    se[per] = {'S1 r0 std bank (R4 k0)': float(base.rmse.median()),
               'S1 (devp bank) vs S1 r0 std': pb(head('s1_simonly', per), base, 'rmse'),
               'S2 (wide bank) vs S1 r0 std': pb(head('s2_domrand', per), base, 'rmse'),
               'S3 (std + CORAL) vs S1 r0 std': pb(head('s3_domadapt', per), base, 'rmse')}
A['stop_effects'] = se

# every headline row vs the anchors used on the page (rmse, paired bootstrap)
vs = {}
for per in ('main', 'temporal', 'region'):
    vs[per] = {}
    rows = [r for r in R_ARMS + ZERO + REFS + ['a2s_pooled'] + (['clim_own', 'logistic_own', 'a2s_own'] if per == 'temporal' else []) if r in present]
    for r in rows:
        vs[per][SHORT[r]] = {SHORT[b]: pb(head(r, per), head(b, per), 'rmse') for b in ('s1_simonly', 'logistic', 'a2s_pooled')
                             if b != r and b in present}
for L_ in C.LEADS:
    vs[f'gauged_L{L_}'] = {}
    for r in GAUGED + ['persistence']:
        if r in present:
            vs[f'gauged_L{L_}'][SHORT[r]] = {SHORT[b]: pb(head(r, 'main', 'gauged', L_), head(b, 'main', 'gauged', L_), 'rmse')
                                            for b in ('persistence', 'a1_enkf_streamheat') if b != r and b in present}
A['vs'] = vs

# ------------------------------------------------------------------ boards (headline numbers)
def mirror_boards():
    """the exam's board summaries recomputed from scores.parquet (exam.aggregate's rules), for a cross-check."""
    cls = {b: c.split(',') for b, c in SC.groupby('basin').classes.first().items()}
    bo, xt = {}, {}
    for per in ('main', 'temporal', 'region'):
        spec = {'ungauged': (None, sorted(SC[(SC.period == per) & (SC.protocol == 'ungauged')].row.unique()))}
        if per == 'main':
            for L_ in C.LEADS:
                spec[f'gauged_L{L_}'] = (L_, sorted(SC[(SC.period == per) & (SC.protocol == 'gauged')].row.unique()))
        for bn, (L_, rows) in spec.items():
            tab = {}
            for row in rows:
                g = head(row, per, 'ungauged' if L_ is None else 'gauged', L_ or 0)
                sm = S.summarize(g); sm['by_class'] = S.by_class(g, cls) if len(g) else {}
                tab[row] = sm
                for kind in ('hot', 'heatwave', 'pnw2021'):
                    sub = g[[c for c in g.columns if c.startswith(kind + '_')]].rename(columns=lambda c: c[len(kind) + 1:])
                    if len(sub.columns) and sub['n_days'].fillna(0).sum() > 0:
                        sub = sub[sub['n_days'] >= C.MIN_EXT_DAYS]
                        xt.setdefault(f'{per}/{bn}/{kind}', {})[row] = S.summarize(sub, cols=('rmse', 'mae', 'bias', 'crps', 'cov90'))
            bo[f'{per}/{bn}'] = {'rows': tab}
    return bo, xt


MB, MX = mirror_boards()
if EX is None:
    EX = {'boards': MB, 'extremes': MX, 'arms': {}}
else:
    bad = [(b, r) for b in MB for r in MB[b]['rows'] if b in EX['boards'] and r in EX['boards'][b]['rows'] and
           abs((MB[b]['rows'][r]['rmse'] or 0) - (EX['boards'][b]['rows'][r]['rmse'] or 0)) > 1e-9]
    A['crosscheck_boards_vs_exam_json'] = 'identical medians' if not bad else f'MISMATCH {bad[:5]}'
boards = {}
for bname, b in EX['boards'].items():
    boards[bname] = {SHORT.get(r, r): {k: b['rows'][r].get(k) for k in ('n', 'rmse', 'rmse_pooled', 'nse', 'kge', 'bias',
                                                                         'bias_abs', 'crps', 'cov50', 'cov90', 'width90',
                                                                         'frac_nse_lt0', 'n_errors')}
                     for r in b['rows']}
A['boards'] = boards
A['extremes'] = {k: {SHORT.get(r, r): v for r, v in d.items()} for k, d in EX['extremes'].items()}

# ------------------------------------------------------------------ where each approach fails (PREREG s7 rule)
fails = {}
classes = SC.groupby('basin').classes.first().to_dict()
for per in ('main', 'region'):
    fails[per] = {}
    for row in R_ARMS + ZERO + REFS + ['a2s_pooled']:
        if row not in present:
            continue
        g = head(row, per)
        w = g.sort_values('rmse', ascending=False).head(5)
        fails[per][SHORT[row]] = {
            'worst5': [{'basin': i, 'rmse': round(float(r.rmse), 2), 'bias': round(float(r.bias), 2),
                        'classes': classes.get(i, '')} for i, r in w.iterrows()],
            'by_class': EX['boards'][f'{per}/ungauged']['rows'][row].get('by_class', {})}
    if per == 'main':
        for row in GAUGED + ['persistence']:
            if row in present:
                g = head(row, per, 'gauged', 3)
                w = g.sort_values('rmse', ascending=False).head(5)
                fails[per][SHORT[row] + ' L3'] = {
                    'worst5': [{'basin': i, 'rmse': round(float(r.rmse), 2), 'bias': round(float(r.bias), 2),
                                'classes': classes.get(i, '')} for i, r in w.iterrows()],
                    'by_class': EX['boards']['main/gauged_L3']['rows'][row].get('by_class', {})}
# how often the same basins are worst
for per in fails:
    cnt = {}
    for a, d in fails[per].items():
        if a.endswith(' L3'):
            continue                      # shared-worst counts: the 12 ungauged rows only
        for w in d['worst5']:
            cnt[w['basin']] = cnt.get(w['basin'], 0) + 1
    fails[per]['_shared_worst'] = dict(sorted(cnt.items(), key=lambda x: -x[1])[:8])
A['failures'] = fails

# cross-arm error correlation on main (per-basin RMSE rank correlation)
ar = [r for r in R_ARMS + ZERO if r in present]
M = pd.DataFrame({SHORT[r]: head(r, 'main').rmse for r in ar})
A['basin_rmse_spearman_main'] = M.corr(method='spearman').round(2).to_dict()

# ------------------------------------------------------------------ compute
comp = {}
for k, v in EX['arms'].items():
    cpu = v.get('exam_cpu', {})
    comp[SHORT.get(k, k)] = {'train_cpu_h': (v.get('compute') or {}).get('train_cpu_hours'),
                             'exam_predict_cpu_min': round(sum(x.get('predict_cpu_s', 0) for x in cpu.values()) / 60, 1),
                             'n_members': len(v.get('members', [])), 'numpy_only': v.get('numpy_only')}
# G1: the container restart at 14:45 killed the worker process; its DONE.json was written by the resumed process and
# records only that process's CPU (main_gauged_L7, the last 14 basins: 18.5 min). L1, L3 and the first 30 L7 basins
# ran in the killed process; their single-thread times are taken from the exam log / row-file times (worker start
# 12:54:2x, L1 13:35:58, L3 14:18:25, L7 checkpoint 30/44 at 14:42:52, killed ~14:45).
if 'G1' in comp:
    comp['G1']['exam_predict_cpu_min_recorded'] = comp['G1']['exam_predict_cpu_min']
    comp['G1']['exam_predict_cpu_min'] = round(41.5 + 42.5 + 24.5 + comp['G1']['exam_predict_cpu_min_recorded'], 1)
    comp['G1']['note'] = 'approx.: L1 41.5 + L3 42.5 + L7 (24.5 killed process + 18.5 resumed) min; DONE.json records only the resumed part'
A['compute'] = comp

json.dump(A, open(f'{OUT}/analysis.json', 'w'), indent=1, default=float)

# ------------------------------------------------------------------ tables.md
L = [f'# Water Temperature Dial exam {RID}: tables\n']
for bname in ['main/ungauged', 'temporal/ungauged', 'region/ungauged', 'main/gauged_L1', 'main/gauged_L3',
              'main/gauged_L7']:
    if bname not in boards:
        continue
    L.append(f'\n## {bname}\n\n| row | n | median RMSE | pooled | NSE | KGE | bias | CRPS | cov90 | NSE<0 |\n|---|---|---|---|---|---|---|---|---|---|')
    for r, s in sorted(boards[bname].items(), key=lambda x: x[1]['rmse'] if x[1]['rmse'] is not None else 99):
        f = lambda x, d=2: '' if x is None else f'{x:.{d}f}'
        L.append(f"| {r} | {s['n']} | {f(s['rmse'])} | {f(s['rmse_pooled'])} | {f(s['nse'])} | {f(s['kge'])} | "
                 f"{f(s['bias'])} | {f(s['crps'])} | {f(s['cov90'])} | {f(s['frac_nse_lt0'])} |")
for k in sorted(A['extremes']):
    L.append(f'\n## extremes {k}\n\n| row | n | RMSE | bias | CRPS | cov90 |\n|---|---|---|---|---|---|')
    for r, s in sorted(A['extremes'][k].items(), key=lambda x: x[1].get('rmse') or 99):
        f = lambda x: '' if x is None else f'{x:.2f}'
        L.append(f"| {r} | {s.get('n')} | {f(s.get('rmse'))} | {f(s.get('bias'))} | {f(s.get('crps'))} | {f(s.get('cov90'))} |")
L.append('\n## Hypotheses\n')
for h, d in A['hypotheses'].items():
    L.append(f"- **{h}: {d['verdict']}** {d['text']}")
    for k, t in d.get('tests', {}).items():
        L.append(f'  - {k}: ' + (fmt(t) if isinstance(t, dict) and 'ci95' in t and 'gap_main' not in t else
                                  json.dumps(t, default=float)))
L.append('\n## Learning curves (median RMSE over basins; mean (sd) over repeats)\n')
for per in curves:
    L.append(f'\n### {per}\n\n| arm | ' + ' | '.join(f'k={k}' for k in KGRID) + ' |\n|---|' + '---|' * len(KGRID))
    for a, cv in curves[per].items():
        L.append(f'| {a} | ' + ' | '.join(f"{cv[k]['mean']:.2f} ({cv[k]['sd']:.2f})" if k in cv else '' for k in KGRID) + ' |')
L.append('\n## Calibration: coverage and CRPS per arm (median over basins; nominal 0.50 / 0.90)\n')
for bname in ['main/ungauged', 'temporal/ungauged', 'region/ungauged', 'main/gauged_L1', 'main/gauged_L3', 'main/gauged_L7']:
    if bname not in boards:
        continue
    L.append(f'\n### {bname}\n\n| row | cov50 | cov90 | 90 % width °C | CRPS °C | median RMSE |\n|---|---|---|---|---|---|')
    for r_, s_ in sorted(boards[bname].items(), key=lambda x: x[1]['crps'] if x[1].get('crps') is not None else 99):
        f = lambda x: '' if x is None else f'{x:.2f}'
        L.append(f"| {r_} | {f(s_.get('cov50'))} | {f(s_.get('cov90'))} | {f(s_.get('width90'))} | {f(s_.get('crps'))} | {f(s_.get('rmse'))} |")
L.append('\n## Where each arm fails (PREREG s7): median RMSE by basin class, and the 5 worst basins\n')
for per in fails:
    rows_ = {a: d for a, d in fails[per].items() if not a.startswith('_')}
    cl = sorted({c for d in rows_.values() for c in d.get('by_class', {})})
    L.append(f'\n### {per}: per-class medians (n basins in brackets)\n\n| row | ' + ' | '.join(cl) + ' |\n|---|' + '---|' * len(cl))
    for a, d in rows_.items():
        bc = d.get('by_class', {})
        L.append(f'| {a} | ' + ' | '.join((f"{bc[c]['rmse']:.2f} ({bc[c]['n']})" if c in bc and bc[c].get('rmse') is not None else '') for c in cl) + ' |')
    L.append(f'\n### {per}: the 5 worst basins per arm (RMSE °C, bias °C)\n\n| row | worst 5 |\n|---|---|')
    for a, d in rows_.items():
        L.append(f'| {a} | ' + '; '.join(f"{w['basin'].replace('camels_', '')} {w['rmse']:.2f} ({w['bias']:+.2f})" for w in d['worst5']) + ' |')
    L.append(f"\nShared worst (count of ungauged rows with the basin in their worst 5): {fails[per]['_shared_worst']}")
open(f'{OUT}/tables.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
