"""Freeze the Water Temperature Dial splits ONCE (seed 20261127). Refuses to run if splits.json exists.

Writes data/proc/: splits.json, SPLITS_SHA256, curves.json, extremes.parquet, split_balance.json, dev/<gid>.parquet.
Design (HARNESS.md section 3 explains it in plain words):
  station-year = (gauge, water year) with >= 100 QC'd daily labels.
  1. region-shift exam: every usable gauge in HUC2 03 (South Atlantic-Gulf) and HUC2 10 (Missouri). Never seen by any
     arm (no labels, no forcing); scored on every labelled year WY1981-2023.
  2. dev: 10 gauges with >= 3 train-year station-years, systematic sample (seeded start) over gauges sorted by snow
     class (frac_snow < 0.1 / 0.1-0.3 / >= 0.3), then aridity. Labels in the train years only.
  3. main exam (spatial): every gauge whose labels are all in the exam years (no train-year station-year), plus a
     systematic 25 % sample (seeded start) of the gauges that have both, sorted by HUC2 then frac_snow.
  4. real-train: the rest with >= 1 train-year station-year. Their exam-year labels are the temporal exam.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

D = '/home/claude/wtemp/data'
P = f'{D}/proc'
sys.path.insert(0, '/home/claude/wtemp/tempdata/vendor')
os.environ.setdefault('ML_RATCHET_WATER', '/home/claude/water')
import waterdata as wd  # noqa: E402

SEED = 20261127
TRAIN = ('1980-10-01', '2015-09-30')
EXAM = ('2015-10-01', '2023-09-30')
REGION_WIN = ('1980-10-01', '2023-09-30')
REGION_HUC2 = ['03', '10']
N_DEV = 10
EXAM_FRAC = 0.25
SY_MIN = 100
K_GRID = [10, 30, 100, 300]
REPEATS = {10: 5, 30: 4, 100: 3, 300: 2}
HOT_Q = 0.95
HEAT_Q = 0.99
HEAT_LAG = 3
PNW = ('2021-06-25', '2021-07-10')


def wy(ix):
    return ix.year + (ix.month >= 10).astype(int)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def systematic(ids, n, rng):
    if n <= 0:
        return []
    step = len(ids) / n
    start = rng.uniform(0, step)
    return [ids[int(start + i * step)] for i in range(n)]


def main():
    if os.path.exists(f'{P}/splits.json'):
        sys.exit('splits.json already frozen; refusing to overwrite')
    rng = np.random.default_rng(SEED)
    st = pd.read_parquet(f'{P}/stations.parquet').set_index('gauge_id')
    st = st[st.n_raw > 0]
    A = wd.attributes('camels')
    sy = {}
    for g in st.index:
        w = pd.read_parquet(f'{P}/wt/{g}.parquet').tw
        c = w.groupby(wy(w.index)).count()
        sy[g] = c[c >= SY_MIN]
    ntr = {g: int(((s.index >= 1981) & (s.index <= 2015)).sum()) for g, s in sy.items()}
    nex = {g: int(((s.index >= 2016) & (s.index <= 2023)).sum()) for g, s in sy.items()}
    usable = [g for g in st.index if ntr[g] + nex[g] > 0]
    unused = sorted(set(st.index) - set(usable))
    huc2 = A.loc[usable, 'huc2'].astype(str).str.zfill(2)

    region = sorted(g for g in usable if huc2[g] in REGION_HUC2)
    rest = [g for g in usable if g not in region]
    # dev
    elig = [g for g in rest if ntr[g] >= 3]
    a = A.loc[elig]
    sc = np.digitize(a.frac_snow, [0.1, 0.3])
    order = sorted(elig, key=lambda g: (int(sc[elig.index(g)]), float(A.loc[g, 'aridity_FAO_PM'])))
    dev = sorted(systematic(order, N_DEV, rng))
    rest = [g for g in rest if g not in dev]
    # exam (spatial)
    only_exam = sorted(g for g in rest if ntr[g] == 0)
    both = [g for g in rest if ntr[g] > 0 and nex[g] > 0]
    both_sorted = sorted(both, key=lambda g: (huc2[g], float(A.loc[g, 'frac_snow'])))
    exam = sorted(only_exam + systematic(both_sorted, int(round(EXAM_FRAC * len(both))), rng))
    real_train = sorted(g for g in rest if g not in exam)
    assert all(ntr[g] > 0 for g in real_train)
    temporal = sorted(g for g in real_train if nex[g] > 0)

    # station-year pools (train years)
    def pool(ids):
        return [[g, int(y), int(sy[g][y])] for g in ids for y in sy[g].index if 1981 <= y <= 2015]
    pool_rt, pool_dev = pool(real_train), pool(dev)
    N = len(pool_rt)

    # learning curves: nested random subsets of the real-train station-year pool, one permutation per repeat
    subsets, required = {}, []
    keys = [(g, y) for g, y, _ in pool_rt]
    for k in K_GRID:
        if k >= N:
            continue
        for r in range(REPEATS[k]):
            perm = np.random.default_rng([SEED, r]).permutation(N)
            sid = f'k{k:04d}_r{r}'
            subsets[sid] = sorted([list(keys[i]) for i in perm[:k]])
            required.append(sid)
    subsets['kall'] = sorted([list(x) for x in keys])
    required.append('kall')
    curves = {'seed': SEED, 'unit': f'station-year = (gauge, water year) with >= {SY_MIN} QC\'d labels, train years '
              f'WY1981-2015, real-train gauges only', 'pool_size': N,
              'k_grid': [0] + [k for k in K_GRID if k < N] + [N],
              'repeats': {str(k): REPEATS[k] for k in K_GRID if k < N} | {'all': 1},
              'nesting': 'repeat r uses permutation default_rng([20261127, r]) of the pool (sorted by gauge, wy); '
                         'subset k_r = its first k station-years, so k=10 r is inside k=30 r inside k=100 r ...',
              'required': required, 'subsets': subsets}
    json.dump(curves, open(f'{P}/curves.json', 'w'), indent=0)

    # extremes (frozen days per basin-period)
    rows = []
    sets = {'dev': (dev, TRAIN), 'main': (exam, EXAM), 'temporal': (temporal, EXAM), 'region': (region, REGION_WIN)}
    for per, (ids, (s0, s1)) in sets.items():
        for g in ids:
            w = pd.read_parquet(f'{P}/wt/{g}.parquet').tw.loc[s0:s1].dropna()
            if per == 'dev':
                w = w.loc[TRAIN[0]:TRAIN[1]]
            if len(w) < 100:
                continue
            thr = float(w.quantile(HOT_Q))
            for d in w.index[w >= thr]:
                rows.append((g, per, d, 'hot'))
            f = wd.forcing(g, '1951-01-01', '2023-12-30').T_max
            t3 = f.rolling(3, min_periods=3).mean()
            base = t3.loc['1981-01-01':'2010-12-31']
            hthr = float(base.quantile(HEAT_Q))
            hw = t3.index[(t3 >= hthr)]
            hd = set()
            for d in hw:
                for j in range(HEAT_LAG + 1):
                    hd.add(d + pd.Timedelta(days=j))
            for d in sorted(hd):
                if pd.Timestamp(s0) <= d <= pd.Timestamp(s1) and d in w.index:
                    rows.append((g, per, d, 'heatwave'))
            if huc2.get(g) == '17' or A.loc[g, 'huc2'] == '17':
                for d in pd.date_range(*PNW):
                    if d in w.index:
                        rows.append((g, per, d, 'pnw2021'))
    ex = pd.DataFrame(rows, columns=['gauge_id', 'period', 'date', 'kind'])
    ex.to_parquet(f'{P}/extremes.parquet')

    # free forcing for simulations / unlabelled inputs
    allc = list(A.index)
    blocked = set(exam) | set(region) | set(A.index[A.huc2.astype(str).str.zfill(2).isin(REGION_HUC2)])
    free = sorted(g for g in allc if g not in blocked)

    # balance report
    from scipy.stats import ks_2samp
    bal = {}
    cols = {'frac_snow': 'frac_snow', 'aridity': 'aridity_FAO_PM', 'area': 'area', 'elev': 'ele_mt_sav',
            'lat': 'gauge_lat', 'lon': 'gauge_lon', 'forest': 'for_pc_sse'}
    twm = {g: float(pd.read_parquet(f'{P}/wt/{g}.parquet').tw.mean()) for g in usable}
    for nm, ids in (('dev', dev), ('exam', exam), ('region', region), ('temporal', temporal)):
        bal[nm] = {}
        for k, c in cols.items():
            bal[nm][k] = {'median': float(A.loc[ids, c].median()), 'median_real_train': float(A.loc[real_train, c].median()),
                          'ks_p_vs_real_train': float(ks_2samp(A.loc[ids, c], A.loc[real_train, c]).pvalue)}
        x = [twm[g] for g in ids]; y = [twm[g] for g in real_train]
        bal[nm]['tw_mean_all_labels'] = {'median': float(np.median(x)), 'median_real_train': float(np.median(y)),
                                         'ks_p_vs_real_train': float(ks_2samp(x, y).pvalue)}
        bal[nm]['huc2'] = {k: int(v) for k, v in pd.Series([huc2[g] for g in ids]).value_counts().sort_index().items()}
        bal[nm]['snow_class'] = {k: int(v) for k, v in pd.Series(np.digitize(A.loc[ids, 'frac_snow'], [0.1, 0.3])).map(
            {0: 'lt0.1', 1: '0.1-0.3', 2: 'ge0.3'}).value_counts().items()}
    bal['real_train'] = {'huc2': {k: int(v) for k, v in pd.Series([huc2[g] for g in real_train]).value_counts().sort_index().items()}}
    json.dump(bal, open(f'{P}/split_balance.json', 'w'), indent=1)

    exsum = ex.groupby(['period', 'kind']).agg(days=('date', 'count'), basins=('gauge_id', 'nunique'))
    sp = {
        'frozen': pd.Timestamp.utcnow().isoformat(), 'seed': SEED, 'version': 1,
        'windows': {'train_years': TRAIN, 'exam_years': EXAM, 'region_window': REGION_WIN, 'warm_up_days': 365,
                    'forcing_end': '2023-12-30'},
        'station_year_min_days': SY_MIN,
        'basins': {'real_train': real_train, 'dev': dev, 'exam': exam, 'region': region, 'temporal': temporal,
                   'unused': unused},
        'counts': {'usable_gauges': len(usable), 'real_train': len(real_train), 'dev': len(dev), 'exam': len(exam),
                   'exam_only_exam_years': len(only_exam), 'exam_drawn_from_both': len(exam) - len(only_exam),
                   'region': len(region), 'temporal': len(temporal), 'unused': len(unused),
                   'real_train_station_years': N, 'dev_station_years': len(pool_dev),
                   'exam_station_years': int(sum(nex[g] for g in exam)),
                   'temporal_station_years': int(sum(nex[g] for g in temporal)),
                   'region_station_years': int(sum(len(sy[g][(sy[g].index >= 1981) & (sy[g].index <= 2023)]) for g in region))},
        'region_huc2': REGION_HUC2,
        'stratification': {
            'region': 'every usable gauge in HUC2 03 (South Atlantic-Gulf: the warm humid south-east) and HUC2 10 '
                      '(Missouri: semi-arid plains + Rocky Mountain snow). Design choice before any model ran: the third '
                      'largest region and a western semi-arid one, unlike the training backbone (HUC2 17 Pacific '
                      'Northwest, HUC2 02 Mid-Atlantic). Scored on all labelled years WY1981-2023.',
            'dev': f'{N_DEV} gauges with >= 3 train-year station-years (outside the region HUC2s), sorted by snow class '
                   '(frac_snow < 0.1 / 0.1-0.3 / >= 0.3) then aridity, systematic sample with a seeded random start',
            'exam': f'every gauge whose station-years are all in the exam years, plus a systematic {EXAM_FRAC:.0%} sample '
                    '(seeded start) of the gauges with both train- and exam-year station-years, sorted by HUC2 then '
                    'frac_snow',
            'real_train': 'every remaining gauge (all have >= 1 train-year station-year); its exam-year labels form '
                          'the temporal exam',
        },
        'station_years': {'real_train': pool_rt, 'dev': pool_dev},
        'free_forcing': {'basins': free, 'until': TRAIN[1],
                         'rule': 'simulated training and unlabelled real inputs (forcing, discharge, attributes) may use '
                                 'these CAMELS-US basins, dates <= 2015-09-30. Not allowed: temperature exam / region '
                                 'basins, any basin in HUC2 03 or 10, any date after 2015-09-30.'},
        'extremes': {'kinds': {'hot': f'labelled days at or above the basin-period\'s own {HOT_Q:.0%} quantile of '
                                      'observed water temperature (top 5 % days; selected on the observation)',
                               'heatwave': f'labelled days where the 3-day mean ERA5-Land T_max reaches the basin\'s '
                                           f'1981-2010 {HEAT_Q:.0%} quantile, plus the {HEAT_LAG} following days '
                                           '(selected on forcing only)',
                               'pnw2021': f'the 2021 Pacific Northwest heat dome, {PNW[0]}..{PNW[1]}, HUC2 17 gauges'},
                     'summary': {f'{a}/{b}': {'days': int(r.days), 'basins': int(r.basins)} for (a, b), r in exsum.iterrows()}},
        'rules': [
            'Exam (main), region and every date after 2015-09-30 are read only by harness/exam.py, once.',
            'Real-train labels (train years only) are read only through tempdata.LabelBudget; arms declare the curve '
            'subsets they used (members) and register.py audits the ledger.',
            'Dev labels (train years) may be used by every arm for rung gates, widen-only calibration and simulator '
            'calibration; they are never a training target of a learner and are not counted in k.',
            'Simulated training and unlabelled inputs: free_forcing basins, dates <= 2015-09-30.',
            'Discharge at the scored gauge (same day) is an input in every protocol; water temperature is an input '
            'only in the gauged protocol, up to day t - lead.',
        ],
        'files': {'curves.json': sha(f'{P}/curves.json'), 'extremes.parquet': sha(f'{P}/extremes.parquet'),
                  'stations.parquet': sha(f'{P}/stations.parquet'),
                  'wt/': hashlib.sha256(''.join(sha(f'{P}/wt/{f}') for f in sorted(os.listdir(f'{P}/wt'))).encode()).hexdigest(),
                  'qc_report.json': sha(f'{P}/qc_report.json')},
    }
    json.dump(sp, open(f'{P}/splits.json', 'w'), indent=1, default=str)
    open(f'{P}/SPLITS_SHA256', 'w').write(sha(f'{P}/splits.json') + '  splits.json\n')
    print(json.dumps(sp['counts'], indent=1))
    print(json.dumps(sp['extremes']['summary'], indent=1))


if __name__ == '__main__':
    main()
