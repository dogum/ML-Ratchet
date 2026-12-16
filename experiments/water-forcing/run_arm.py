"""Runner for the water-forcing exam (experiments/water-forcing/PREREG.md, frozen 12 Dec 2026).

Each stage runs a shipped entry point unchanged, in its own Python process, with `waterdata.forcing` replaced by the
arm's forcing inside `watersim.camels_forcing.swapped` (PREREG section 6):
  E       ERA5-Land (Caravan v1.6): the shipped path, nothing replaced
  D-PT    CAMELS Daymet P, T_mean, T_min, T_max; the rest ERA5-Land       cf.forcing(source='daymet', swap='PT')
  N-PT    CAMELS NLDAS P, T_mean; ERA5-Land diurnal range; rest ERA5-Land  cf.forcing(source='nldas', swap='PT')
  D-all   CAMELS Daymet for every variable it has, PET recomputed           cf.forcing(source='daymet', swap='all')
  D-lvl   D-PT with P x k_b; k_b = mean ERA5-Land P / mean Daymet P over 1999-10-01..2008-09-30 for basin b
Under a forcing arm a call that ends after 2014-12-31 (the end of the CAMELS record) ends there (PREREG section 4).

Tags: E, and <arm>-refit / <arm>-frozen for each forcing arm (the two baseline modes of section 3).
Per tag, under work/water-forcing/<tag>/ (git-ignored):
  water/data/proc/  links to the real data root's folders, except baselines/ (a real, empty folder filled here)
  water/data/raw/   links
  work/             ML_RATCHET_WORK for FlowCast and BasinDetective (their run-once guards are per tag)
  logs/, done/      one log and one marker per stage; a crashed run resumes after the last finished stage
Stages:
  setup      the links (and, with --dev, the stand-ins below)
  coverage   stop rule 3: finite P, T_mean and PET on every day 1980-10-01..2014-12-31 for every basin; the eight
             FlowCast inputs on 1988-10-01..1999-10-01; D-lvl's factors written here
  gr4j       refit: data/scripts/run_gr4j.py (calibrations in --shards processes, each on a slice of the basins,
             then one full pass that finds every JSON and writes the simulations); frozen: arm E's JSONs copied
             first, then run_gr4j.py (simulation only)
  flow, peaks, detective   data/scripts/run_baselines_{flow,peaks,detective}.py
  bd         models/basindetective/training/exam_v11.py main(weights/basindetective_v1_1.npz), then the paired
             bootstrap of rescore.py through its functions (rescore.main() writes into the model folder; not called)
  flowcast   models/flowcast/training/src/rescore_main.py run() and summary(); rescore_recent.py's peak_table() on
             the main-exam predictions, made as rescore_recent.run() makes them (the recent exam is not re-scored).
             A frozen tag reuses its arm's refit-tag FlowCast predictions (the model does not see the baseline mode)
  collect    per-basin scores (no time series) and summaries to experiments/water-forcing/results/<tag>/, once
Every start, finish and crash is appended to results/RUNLOG.md.

  python run_arm.py run --tag E --shards 4
  python run_arm.py check-e                  stop rule 2: arm E against the shipped numbers -> results/E_check.json
  python run_arm.py run --tag D-PT-refit     (refused until E_check passes)
  python run_arm.py run --tag D-PT-frozen    (needs E and D-PT-refit)
--dev: the runner check (PREREG section 6). The 52 dev basins only (13 of them play the exam basins); every value
dated 1988-10-01..1999-09-30 replaced by the value 12 years later (2000-10..2011-09) and every value from 2014-10-01
on set missing, in forcing, flow and NWIS peaks; NWM replaced by a stand-in (the dev basins' own flow, lagged).
No exam basin and no exam-window value is read into any number. Output under work/water-forcing-dev/.
"""
import argparse
import contextlib
import datetime
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(HERE, 'results')
WATER_CODE = os.path.join(REPO, 'shared', 'water')
SCRIPTS = os.path.join(WATER_CODE, 'data', 'scripts')
FC_SRC = os.path.join(REPO, 'models', 'flowcast', 'training', 'src')
FC_RESULTS = os.path.join(REPO, 'models', 'flowcast', 'training', 'results')
FC_YAML = os.path.join(REPO, 'models', 'flowcast', 'model.yaml')
BD_TRAIN = os.path.join(REPO, 'models', 'basindetective', 'training')
BD_YAML = os.path.join(REPO, 'models', 'basindetective', 'model.yaml')
BD_WEIGHTS = os.path.join(REPO, 'models', 'basindetective', 'weights', 'basindetective_v1_1.npz')
PREREG = os.path.join(HERE, 'PREREG.md')
FROZEN = os.path.join(RESULTS, 'PREREG_FROZEN.json')
RUNLOG = os.path.join(RESULTS, 'RUNLOG.md')
SPLITS_SHA = '33f88ca0225180dcce979eceed26bf5157b92455e13bb7b78e135e9fd4d98c6b'
CODE_FILES = ('run_arm.py', 'analysis.py', 'fetch_nwm_main.py')

ARMS = {'E': None,
        'D-PT': {'source': 'daymet', 'swap': 'PT'},
        'N-PT': {'source': 'nldas', 'swap': 'PT'},
        'D-all': {'source': 'daymet', 'swap': 'all'},
        'D-lvl': {'source': 'daymet', 'swap': 'PT', 'level': True}}
MODES = ('refit', 'frozen')
TAGS = ['E'] + [f'{a}-{m}' for a in ARMS if a != 'E' for m in MODES]
CAMELS_END = '2014-12-31'
LVL_WIN = ('1999-10-01', '2008-09-30')
COVER = ('1980-10-01', '2014-12-31')
FC_WIN = ('1988-10-01', '1999-10-01')
DYN = ['P', 'PET', 'T_mean', 'T_min', 'T_max', 'SRAD', 'vp', 'wind']
STAGES = ['setup', 'coverage', 'gr4j', 'flow', 'peaks', 'detective', 'bd', 'flowcast', 'collect']
# --dev
DEV_SHIFT_YEARS = 12
MAIN_WIN = ('1988-10-01', '1999-09-30')     # main exam window and its 365-day warm-up
RECENT_FROM = '2014-10-01'                   # recent exam window and its warm-up, to the end of every record


def real_water():
    return os.path.abspath(os.environ.get('ML_RATCHET_WATER') or WATER_CODE)


def work_root(dev):
    return os.path.join(REPO, 'work', 'water-forcing-dev' if dev else 'water-forcing')


def tag_root(tag, dev):
    return os.path.join(work_root(dev), tag)


def parse_tag(tag):
    """'E' -> ('E', 'refit') (GR4J calibrated on ERA5-Land, as shipped); '<arm>-<mode>' -> (arm, mode)."""
    if tag == 'E':
        return 'E', 'refit'
    arm, _, mode = tag.rpartition('-')
    if arm not in ARMS or arm == 'E' or mode not in MODES:
        raise ValueError(f'unknown tag {tag!r}; known: {TAGS}')
    return arm, mode


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------- forcing of an arm
def clamp_end(end):
    """A forcing arm's calls end at the end of the CAMELS record (PREREG section 4)."""
    if end is not None and pd.Timestamp(end) > pd.Timestamp(CAMELS_END):
        return CAMELS_END
    return end


def level_factor(p_era5, p_src):
    """D-lvl's k_b: mean ERA5-Land P / mean source P over the same days (every day finite)."""
    a, b = np.asarray(p_era5, float), np.asarray(p_src, float)
    if a.size == 0 or a.size != b.size or not (np.isfinite(a).all() and np.isfinite(b).all()) or b.mean() <= 0:
        raise ValueError('level factor needs two equally long, finite precipitation series with a positive mean')
    return float(a.mean() / b.mean())


def leveled(df, k):
    """The frame with P multiplied by k on every day (P keeps its dtype)."""
    out = df.copy()
    out['P'] = (out['P'].astype(np.float64) * k).astype(df['P'].dtype)
    return out


def dev_remap(obj):
    """--dev only. Values dated 1988-10-01..1999-09-30 are replaced by the values 12 years later; values from
    2014-10-01 on become missing (numeric columns). No exam-window value survives. Needs the full record."""
    df = obj.to_frame() if isinstance(obj, pd.Series) else obj.copy()
    idx = pd.DatetimeIndex(df.index)
    m = np.asarray((idx >= pd.Timestamp(MAIN_WIN[0])) & (idx <= pd.Timestamp(MAIN_WIN[1])))
    if m.any():
        src = df.reindex(idx[m] + pd.DateOffset(years=DEV_SHIFT_YEARS))
        for c in df.columns:
            df.loc[m, c] = src[c].to_numpy()
    r = np.asarray(idx >= pd.Timestamp(RECENT_FROM))
    if r.any():
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                df.loc[r, c] = np.nan
    return df.iloc[:, 0].rename(obj.name) if isinstance(obj, pd.Series) else df


def dev_roles(dev_ids):
    """--dev: 13 of the 52 dev basins play the exam basins, the other 39 the dev donors."""
    dev = sorted(dev_ids)
    test = dev[::4]
    return dev, test, [b for b in dev if b not in test]


def install_dev(wd):
    """--dev: waterdata sees the 52 dev basins only (13 as 'exam'), and remapped flow."""
    real = wd.splits()
    cu = real['camels_us']
    dev, test, donors = dev_roles(cu['dev'])
    a0 = wd.attributes('camels')
    sp = json.loads(json.dumps(real))
    c = sp['camels_us']
    c['exam'], c['dev'] = test, donors
    c['exam_531'] = [b for b in test if bool(a0.loc[b, 'in_531'])]
    c['ungauged_folds_k12'] = {b: f for b, f in cu['ungauged_folds_k12'].items() if b in dev}
    orig_attr, orig_sf = wd.attributes, wd.streamflow

    def attributes(region='camels', split=None):
        if region == 'camels' and split is None:
            return orig_attr(region).loc[dev]
        return orig_attr(region, split)

    def streamflow(basin_id, source='best', start=None, end=None):
        return dev_remap(orig_sf(basin_id, source)).loc[start:end]

    wd.splits = lambda: sp
    wd.attributes = attributes
    wd.streamflow = streamflow
    return dev, test, donors


@contextlib.contextmanager
def arm_forcing(wd, arm, dev=False):
    """Inside the block wd.forcing(b, start, end, extras=True) returns arm `arm`'s forcing. Yields the provider;
    provider.k holds D-lvl's factors as they are computed."""
    spec = ARMS[arm]
    orig = wd.forcing
    if spec is None and not dev:
        orig.k = {}
        yield orig
        return
    if spec is None:
        ctx = contextlib.nullcontext()
    else:
        sys.path.insert(0, os.path.join(WATER_CODE, 'watersim'))
        from watersim import camels_forcing as cf
        ctx = cf.swapped(wd, spec['source'], swap=spec['swap'])
    with ctx:
        swapped = wd.forcing
        kcache = {}

        def k_of(b):
            if b not in kcache:
                kcache[b] = level_factor(orig(b, *LVL_WIN, extras=False)['P'].to_numpy(),
                                         swapped(b, *LVL_WIN, extras=False)['P'].to_numpy())
            return kcache[b]

        def base(basin_id, start, end, extras):
            if spec is None:
                return orig(basin_id, start, end, extras)
            f = swapped(basin_id, start, clamp_end(end), extras)
            return leveled(f, k_of(basin_id)) if spec.get('level') else f

        if dev:
            def provider(basin_id, start=None, end=None, extras=True):
                return dev_remap(base(basin_id, None, None, extras)).loc[start:end]
        else:
            def provider(basin_id, start=None, end=None, extras=True):
                return base(basin_id, start, end, extras)
        provider.k = kcache
        wd.forcing = provider
        try:
            yield provider
        finally:
            wd.forcing = swapped
    wd.forcing = orig


# ------------------------------------------------------------------------------------------------ stages (child)
class Ctx:
    def __init__(self, tag, dev, shard=None):
        self.tag, self.dev, self.shard = tag, dev, shard
        self.arm, self.mode = parse_tag(tag)
        self.root = tag_root(tag, dev)
        self.proc = f'{self.root}/water/data/proc'
        self.work = f'{self.root}/work'


def run_script(name):
    import runpy
    runpy.run_path(os.path.join(SCRIPTS, name), run_name='__main__')


def st_coverage(c, wd, provider):
    ids = list(wd.basins('camels'))
    exam = set(wd.basins('camels', 'exam'))
    hi = (pd.Timestamp(RECENT_FROM) - pd.Timedelta(days=1)).strftime('%Y-%m-%d') if c.dev else COVER[1]
    days = pd.date_range(COVER[0], hi)
    fdays = pd.date_range(*FC_WIN)
    bad, dyn_bad = {}, {}
    for b in ids:
        f = wd.forcing(b, COVER[0], hi)
        x = f[['P', 'T_mean', 'PET']].reindex(days).to_numpy(float)
        nb = int((~np.isfinite(x)).any(axis=1).sum())
        if nb:
            bad[b] = nb
        g = f.loc[FC_WIN[0]:FC_WIN[1], DYN].reindex(fdays).to_numpy(float)
        nb = int((~np.isfinite(g)).any(axis=1).sum())
        if nb:
            dyn_bad[b] = nb
    out = {'tag': c.tag, 'window': [COVER[0], hi], 'n_days': len(days), 'n_basins': len(ids),
           'n_exam_basins': len(exam), 'basins_with_missing_P_Tmean_PET': bad,
           'exam_basins_with_missing_P_Tmean_PET': sorted(b for b in bad if b in exam),
           'flowcast_window': list(FC_WIN), 'basins_with_missing_flowcast_inputs': dyn_bad}
    if ARMS[c.arm] and ARMS[c.arm].get('level'):
        k = pd.Series({b: provider.k[b] for b in ids}, name='k_b')
        k.index.name = 'basin'
        k.to_csv(f'{c.root}/dlvl_factors.csv', float_format='%.9g', lineterminator='\n')
        out['dlvl_factor_median'] = float(k.median())
        out['dlvl_factor_p10_p90'] = [float(k.quantile(0.1)), float(k.quantile(0.9))]
    with open(f'{c.root}/coverage.json', 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}, indent=1))
    if out['exam_basins_with_missing_P_Tmean_PET'] or dyn_bad:
        raise SystemExit(f'STOP (rule 3): missing forcing in {len(bad)} basins, FlowCast inputs in {len(dyn_bad)}')


def st_gr4j(c, wd):
    gdir = f'{c.proc}/baselines/gr4j'
    if c.shard is not None:
        k, n = c.shard
        mine = list(wd.basins('camels'))[k::n]
        orig_b = wd.basins
        wd.basins = lambda region='camels', split=None: (mine if region == 'camels' and split is None
                                                         else orig_b(region, split))
        print(f'shard {k}/{n}: {len(mine)} basins', flush=True)
    elif c.mode == 'frozen':
        src = f'{tag_root("E", c.dev)}/water/data/proc/baselines/gr4j'
        ids = list(wd.basins('camels'))
        missing = [b for b in ids if not os.path.exists(f'{src}/{b}.json')]
        if missing:
            raise SystemExit(f'frozen mode needs arm E\'s calibrations; {len(missing)} missing in {src}')
        os.makedirs(gdir, exist_ok=True)
        for b in ids:
            if not os.path.exists(f'{gdir}/{b}.json'):
                shutil.copy2(f'{src}/{b}.json', f'{gdir}/{b}.json')
        print(f'frozen: {len(ids)} calibrations copied from arm E', flush=True)
    run_script('run_gr4j.py')


def st_bd(c, wd):
    sys.path.insert(0, BD_TRAIN)
    import rescore
    # exam.py imports evaluate.py, which imports scikit-learn at import time, and exam_v11.main imports exam before
    # it calls rescore._sklearn_shim(); scikit-learn is not installed here, so the shim goes in first
    rescore._sklearn_shim()
    import exam_v11
    if all(os.path.exists(f'{exam_v11.OUT}/{x}') for x in ('exam.json', 'exam_pred.parquet')):
        print('exam_v11 outputs exist (a later step crashed); bootstrap only', flush=True)
    elif not c.dev:
        exam_v11.main(BD_WEIGHTS)
    else:                                   # exam_v11.main without its 619-basin assertion
        import realfeats
        import exam
        os.makedirs(exam_v11.OUT, exist_ok=True)
        if os.path.exists(f'{exam_v11.OUT}/exam.json'):
            raise SystemExit('exam already run for this tag')
        rescore._sklearn_shim()
        realfeats.B = rescore.stage_baselines()
        realfeats.WATER_PROC, peaks_src = rescore.stage_peaks()
        realfeats.build('exam')
        exam.main(BD_WEIGHTS)
        shutil.move(f'{exam_v11.D}/exam.json', f'{exam_v11.OUT}/exam.json')
        shutil.move(f'{exam_v11.D}/feats/exam_pred.parquet', f'{exam_v11.OUT}/exam_pred.parquet')
    bd_bootstrap(c, wd)


def bd_bootstrap(c, wd):
    """rescore.py's per-basin table and paired bootstrap (the code of its main() after exam.main, through its
    functions) on this tag's exam outputs. Writes <tag>/work/bd_basins.csv and bd_rescore.json."""
    import rescore as R
    from common import D, DELTA_T, EPSQ
    ids = list(wd.basins('camels', 'exam'))
    meta = pd.read_parquet(f'{D}/feats/real_exam_meta.parquet')
    pred = pd.read_parquet(f'{D}/exam_v1.1/exam_pred.parquet')
    assert list(meta.basin) == list(pred.basin) and sorted(meta.basin) == sorted(ids)
    LEVEL, LOGT = R.LEVEL, R.LOGT
    pb = pd.DataFrame({'basin': meta.basin})
    for t in DELTA_T:
        pb[f'mu_{t}'] = pred[f'mu_{t}']
        pb[f'sd_{t}'] = pred[f'sd_{t}']
        pb[f'true_{t}'] = meta[f'true_{t}']
        pb[f'gr4j_{t}'] = meta[f'gr4j_{t}']
        lv = LEVEL[t]
        g, cc = meta[f'gr4jlvl_{lv}'].values, meta[f'cal_{lv}'].values
        pb[f'gr4jown_{t}'] = (np.log(g + EPSQ) - np.log(cc + EPSQ)) if t in LOGT else g - cc
    for t in ('d_logq', 'd_rr'):
        pb[f'budyko_{t}'] = meta[f'budyko_{t}']
    for lv in LEVEL.values():
        pb[f'cal_{lv}'] = meta[f'cal_{lv}']
        pb[f'tgtobs_{lv}'] = meta[f'tgtobs_{lv}']
        pb[f'gr4jlvl_{lv}'] = meta[f'gr4jlvl_{lv}']
    pb['p_regulated'] = pred['p_reg']
    pb['mu_log_dor'], pb['sd_log_dor'] = pred['mu_log_dor'], pred['sd_log_dor']
    pb['dor'] = meta['dor']
    pb['peak_reg_frac'] = meta['peak_reg_frac']
    pb['reg_peak_code'] = (meta['peak_reg_frac'] >= 1 / 3).astype(int)
    pb['reg_dor_gt_0.1'] = (meta['dor'] > 0.1).astype(int)
    pb['gr4j_nse_cal'] = meta['gr4j_nse_cal']
    pb['seasdamp'] = meta['seasdamp']
    z = np.load(f'{D}/feats/real_exam.npz')
    names = [str(s) for s in z['names']]
    pb['c_fsnow'], pb['c_arid'] = z['X'][:, names.index('c_fsnow')], z['X'][:, names.index('c_arid')]
    pb.to_csv(f'{c.work}/bd_basins.csv', index=False, float_format='%.7g', lineterminator='\n')

    n = len(pb)
    idx_all = np.random.default_rng(R.SEED).integers(0, n, size=(R.NBOOT, n))
    res = {'method': 'rescore.py paired bootstrap (its functions) on this tag\'s exam_v11.py outputs: '
                     f'{R.NBOOT} resamples, numpy default_rng({R.SEED})',
           'model': os.path.relpath(BD_WEIGHTS, os.path.dirname(BD_TRAIN)), 'n_basins': n, 'changes': {},
           'levels': {}, 'regulation': {}, 'coverage': {}}
    for t in DELTA_T:
        y = pb[f'true_{t}'].values
        bl = {'GR4J model-implied': pb[f'gr4j_{t}'].values, 'GR4J vs own record': pb[f'gr4jown_{t}'].values,
              'no change': None}
        if t in ('d_logq', 'd_rr'):
            bl['Budyko-Fu'] = pb[f'budyko_{t}'].values
        res['changes'][t] = R.compare(n, idx_all, y, pb[f'mu_{t}'].values, bl)
        mu, sd = pb[f'mu_{t}'].values, pb[f'sd_{t}'].values
        for k, zz in (('cov68', 1.0), ('cov95', 1.96)):
            inside = (np.abs(y - mu) <= zz * sd).astype(float)
            res['coverage'].setdefault(t, {})[k] = R.boot(idx_all, lambda ix: inside[ix].mean())
    for t, lv in LEVEL.items():
        y = pb[f'tgtobs_{lv}'].values
        model = R.lvl(t, pb[f'cal_{lv}'].values, pb[f'mu_{t}'].values)
        bl = {'own 1999-2008 value': pb[f'cal_{lv}'].values, 'GR4J sim (gauged)': pb[f'gr4jlvl_{lv}'].values}
        res['levels'][lv] = R.compare(n, idx_all, y, model, bl)
    p, mis, sdx = pb['p_regulated'].values, 1 - pb['gr4j_nse_cal'].values, -pb['seasdamp'].values
    dor = pb['dor'].values
    truths = [('dor>0.1 (mid+high)', dor > 0.1), ('dor>0.5 (high)', dor > 0.5), ('dor>0 (any)', dor > 0),
              ('NWIS peak code 5/6 in >=1/3 of WY1990-2008 peaks', pb['peak_reg_frac'].values >= 1 / 3)]
    for name, y in truths:
        if c.dev and min(y.sum(), (~y).sum()) < 2:     # 13 dev basins: a truth with < 2 positives has no AUC
            res['regulation'][name] = f'--dev: {int(y.sum())} positives, not scored'
            continue
        r = {'n_pos': int(y.sum()), 'auc': R.boot(idx_all, lambda ix: R.auc(y[ix], p[ix])), 'vs': {}}
        for bn, s in (('GR4J misfit (1-NSE_cal)', mis), ('seasonal damping index', sdx)):
            d = R.boot(idx_all, lambda ix: R.auc(y[ix], p[ix]) - R.auc(y[ix], s[ix]))
            d['baseline'] = R.auc(y, s)
            d['verdict'] = R.verdict_vs(d, True)
            r['vs'][bn] = d
        d = R.boot(idx_all, lambda ix: R.auc(y[ix], p[ix]) - 0.5)
        d['baseline'] = 0.5
        d['verdict'] = R.verdict_vs(d, True)
        r['vs']['chance (AUC 0.5)'] = d
        r['verdict'] = R.row_verdict(r['vs'])
        r['at_chance'] = bool(d['lo'] <= 0 <= d['hi'])
        res['regulation'][name] = r
    res['peaks_source'] = 'nwis'
    with open(f'{c.work}/bd_rescore.json', 'w', newline='\n') as f:
        json.dump(res, f, indent=1, default=float)
    print('bd bootstrap written', n, 'basins', flush=True)


def st_flowcast(c, wd):
    sys.path.insert(0, FC_SRC)
    import rescore_main as rm
    for d in ('results', 'preds'):
        os.makedirs(f'{rm.ROOT}/{d}', exist_ok=True)
    if c.dev:
        rm.exam_ids = lambda: list(wd.basins('camels', 'exam'))
    files = ('results/rescore_main.parquet', 'results/rescore_main_nowcast.parquet', 'preds/rescore_val.npz',
             'preds/rescore_recent.npz')
    if c.mode == 'frozen':
        src = f'{tag_root(c.arm + "-refit", c.dev)}/work/flowcast'
        for rel in files:
            if not os.path.exists(f'{src}/{rel}'):
                raise SystemExit(f'frozen mode reuses {c.arm}-refit\'s FlowCast run; {src}/{rel} is missing')
            shutil.copy2(f'{src}/{rel}', f'{rm.ROOT}/{rel}')
        print('FlowCast predictions and scores copied from', src, flush=True)
    else:
        rm.run()
        # main-exam predictions as rescore_recent.run() makes them (its 'val' branch); recent: not re-scored
        m = rm.fcm.FlowCast()
        preds = {}
        for b in rm.exam_ids():
            sp = wd.spec(b)
            obs = wd.streamflow(b, 'caravan').Q_mm
            if obs.loc[rm.S0:rm.S1].notna().sum() < 365:
                continue
            f = wd.forcing(b, rm.WARM0, rm.END1)
            out = m.predict(f, sp, rm.S0, rm.S1)
            preds[b] = np.stack([out.Q.values, out.q50.values, out.q95.values], 1).astype(np.float32)
        np.savez_compressed(f'{rm.ROOT}/preds/rescore_val.npz', **preds)
        np.savez_compressed(f'{rm.ROOT}/preds/rescore_recent.npz')
    import rescore_recent as rr
    T, R = rr.peak_table()
    T.to_parquet(f'{rm.ROOT}/results/rescore_peaks_val.parquet')
    rm.summary()


def child(tag, stage, dev, shard):
    c = Ctx(tag, dev, shard)
    os.environ.setdefault('PYTHONHASHSEED', '0')
    sys.path.insert(0, WATER_CODE)
    import waterdata as wd
    assert os.path.realpath(wd.ROOT) == os.path.realpath(os.environ['ML_RATCHET_WATER'] + '/data'), wd.ROOT
    if dev:
        install_dev(wd)
    with arm_forcing(wd, c.arm, dev) as provider:
        if stage == 'coverage':
            st_coverage(c, wd, provider)
        elif stage == 'gr4j':
            st_gr4j(c, wd)
        elif stage == 'flow':
            run_script('run_baselines_flow.py')
        elif stage == 'peaks':
            run_script('run_baselines_peaks.py')
        elif stage == 'detective':
            run_script('run_baselines_detective.py')
        elif stage == 'bd':
            st_bd(c, wd)
        elif stage == 'flowcast':
            st_flowcast(c, wd)
        else:
            raise SystemExit(f'unknown child stage {stage}')


# ----------------------------------------------------------------------------------------------- parent: set-up
def _link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        return
    os.symlink(src, dst)


def setup(tag, dev):
    """Per-tag data root: links to the real data, a real empty proc/baselines (and, --dev, the stand-ins)."""
    R = real_water()
    rp, rr = f'{R}/data/proc', f'{R}/data/raw'
    root = tag_root(tag, dev)
    proc, raw = f'{root}/water/data/proc', f'{root}/water/data/raw'
    for d in (proc, raw, f'{proc}/baselines', f'{root}/work', f'{root}/logs', f'{root}/done'):
        os.makedirs(d, exist_ok=True)
    if not dev and not os.path.exists(f'{rp}/nwm/daily_local.parquet'):
        raise SystemExit(f'{rp}/nwm/daily_local.parquet is missing (fetch_nwm_main.py builds it)')
    special_proc = {'baselines'} | ({'nwis', 'nwm'} if dev else set())
    for name in sorted(os.listdir(rp)):
        if name not in special_proc:
            _link(f'{rp}/{name}', f'{proc}/{name}')
    for name in sorted(os.listdir(rr)):
        if not (dev and name == 'nwm'):
            _link(f'{rr}/{name}', f'{raw}/{name}')
    if dev:
        dev_fixtures(rp, proc, raw)


def dev_fixtures(rp, proc, raw):
    """--dev stand-ins: NWIS peaks with exam-year values replaced as in dev_remap; NWM = the dev basins' own flow
    from dev_remap, lagged one day, x 0.9 (main window), and one hourly file (2016-01) for the hourly reader."""
    with open(f'{rp}/splits.json') as f:
        dev = sorted(json.load(f)['camels_us']['dev'])
    os.makedirs(f'{proc}/nwis', exist_ok=True)
    for name in os.listdir(f'{rp}/nwis'):
        if name != 'peaks.parquet':
            _link(f'{rp}/nwis/{name}', f'{proc}/nwis/{name}')
    pk = pd.read_parquet(f'{rp}/nwis/peaks.parquet')
    pk = pk[pk.gauge_id.isin(dev)]
    keep = pk[(pk.wy < 1989) | ((pk.wy > 1999) & (pk.wy < 2015))]
    moved = pk[(pk.wy >= 1989 + DEV_SHIFT_YEARS) & (pk.wy <= 1999 + DEV_SHIFT_YEARS)].copy()
    moved['wy'] = moved['wy'] - DEV_SHIFT_YEARS
    if 'date' in moved.columns:
        moved['date'] = pd.NaT if not pd.api.types.is_datetime64_any_dtype(moved['date']) else \
            moved['date'] - pd.DateOffset(years=DEV_SHIFT_YEARS)
    pd.concat([keep, moved], ignore_index=True).to_parquet(f'{proc}/nwis/peaks.parquet')
    with open(f'{rp}/specs/camels_specs.json') as f:
        specs = json.load(f)
    days = pd.date_range('1989-10-01', '1999-10-31')
    cols = {}
    for b in dev:
        q = pd.read_parquet(f'{rp}/caravan/camels/{b}.parquet', columns=['Q_mm']).Q_mm
        q = dev_remap(q).shift(1).reindex(days) * 0.9
        cols[b.split('_')[1]] = (q * specs[b]['area_km2'] / 86.4).astype(np.float32)
    os.makedirs(f'{proc}/nwm', exist_ok=True)
    pd.DataFrame(cols, index=days).to_parquet(f'{proc}/nwm/daily_local.parquet')
    os.makedirs(f'{raw}/nwm/chanobs_hourly', exist_ok=True)
    hrs = pd.date_range('2016-01-01', '2016-01-31 23:00', freq='h')
    pd.DataFrame({g: np.ones(len(hrs), np.float32) for g in cols}, index=hrs).to_parquet(
        f'{raw}/nwm/chanobs_hourly/2016-01.parquet')


def shard_root(tag, dev, k):
    """A data root for GR4J shard k: the tag's links, its gr4j folder (linked), a private sims folder."""
    root = tag_root(tag, dev)
    sr = f'{root}/shards/{k}/water/data'
    for d in (f'{sr}/proc/baselines/sims', f'{sr}/raw'):
        os.makedirs(d, exist_ok=True)
    os.makedirs(f'{root}/water/data/proc/baselines/gr4j', exist_ok=True)
    for name in os.listdir(f'{root}/water/data/proc'):
        if name != 'baselines':
            _link(os.path.realpath(f'{root}/water/data/proc/{name}'), f'{sr}/proc/{name}')
    for name in os.listdir(f'{root}/water/data/raw'):
        _link(os.path.realpath(f'{root}/water/data/raw/{name}'), f'{sr}/raw/{name}')
    _link(f'{root}/water/data/proc/baselines/gr4j', f'{sr}/proc/baselines/gr4j')
    return f'{root}/shards/{k}/water'


def child_env(tag, dev, water, label):
    root = tag_root(tag, dev)
    env = dict(os.environ)
    env.update({'ML_RATCHET_WATER': water, 'ML_RATCHET_WORK': f'{root}/work', 'PYTHONHASHSEED': '0',
                'NUMBA_CACHE_DIR': f'{root}/numba/{label}', 'OMP_NUM_THREADS': '1', 'NUMBA_NUM_THREADS': '1',
                'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'})
    env.pop('WATERSHED_ROOT', None)
    return env


def launch(tag, dev, stage, shard=None):
    root = tag_root(tag, dev)
    label = stage if shard is None else f'{stage}-shard{shard[0]}'
    water = shard_root(tag, dev, shard[0]) if shard is not None else f'{root}/water'
    cmd = [sys.executable, '-u', os.path.abspath(__file__), 'child', '--tag', tag, '--stage', stage]
    if dev:
        cmd.append('--dev')
    if shard is not None:
        cmd += ['--shard', f'{shard[0]}/{shard[1]}']
    log = open(f'{root}/logs/{label}.log', 'a')
    log.write(f'\n=== {utcnow()} start {label}\n')
    log.flush()
    return subprocess.Popen(cmd, env=child_env(tag, dev, water, label), stdout=log, stderr=subprocess.STDOUT,
                            cwd=HERE), log


def wait(procs, what):
    bad = []
    for p, log in procs:
        rc = p.wait()
        log.write(f'=== {utcnow()} exit {rc}\n')
        log.close()
        if rc:
            bad.append((rc, log.name))
    if bad:
        tails = '\n'.join(f'--- {name} (exit {rc}):\n' + ''.join(open(name).readlines()[-25:]) for rc, name in bad)
        raise RuntimeError(f'{what} failed\n{tails}')


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def git_head():
    try:
        h = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=REPO, capture_output=True, text=True).stdout
        return h[:12] + (' (uncommitted changes)' if dirty.strip() else '')
    except Exception:
        return 'unknown'


def runlog(line):
    new = not os.path.exists(RUNLOG)
    with open(RUNLOG, 'a', newline='\n') as f:
        if new:
            f.write('# Water-forcing run log\n\nWritten by `run_arm.py` (and `analysis.py`): every start, finish and crash, '
                    'with the git commit, the PREREG.md sha256 and the runner\'s sha256. "dev" lines are the runner '
                    'check on the 52 dev basins with exam-window values replaced (no exam number); "exam" lines '
                    'touch exam rows. Hand-written notes (crash fixes) are marked as such.\n\n')
        f.write(f'- {line}\n')


def stamp():
    return (f'git {git_head()}; PREREG {sha256(PREREG)[:16]}; run_arm.py {sha256(os.path.abspath(__file__))[:16]}')


def check_frozen(dev):
    """Exam runs: PREREG.md and the runner files must be the frozen ones; splits.json unchanged."""
    fz = json.load(open(FROZEN))
    if sha256(PREREG) != fz['sha256']:
        raise SystemExit('PREREG.md differs from the frozen sha256; nothing runs')
    sp = os.path.join(real_water(), 'data', 'proc', 'splits.json')
    if sha256(sp) != SPLITS_SHA:
        raise SystemExit('splits.json differs from the frozen split')
    if dev:
        return
    code = fz.get('code') or {}
    for name in CODE_FILES:
        want = (code.get(name) or {}).get('sha256')
        if want is None:
            raise SystemExit(f'{name} has no frozen sha256 in PREREG_FROZEN.json; freeze the code before the exam')
        if sha256(os.path.join(HERE, name)) != want:
            raise SystemExit(f'{name} differs from its frozen sha256; log a crash fix in RUNLOG.md and re-freeze')


def done_path(tag, dev, stage):
    return f'{tag_root(tag, dev)}/done/{stage}.json'


def run(tag, dev, shards):
    arm, mode = parse_tag(tag)
    check_frozen(dev)
    out = out_dir(tag, dev)
    if not dev and os.path.exists(out):
        raise SystemExit(f'{out} exists: tag {tag} was scored already (each arm is scored once)')
    if not dev and tag != 'E':
        ck = os.path.join(RESULTS, 'E_check.json')
        if not (os.path.exists(ck) and json.load(open(ck)).get('pass') is True):
            raise SystemExit('stop rule 2: no forcing arm runs before arm E passes (results/E_check.json)')
    if mode == 'frozen' and not os.path.exists(done_path('E', dev, 'gr4j')):
        raise SystemExit('frozen mode needs arm E\'s GR4J calibrations first')
    if mode == 'frozen' and not os.path.exists(done_path(f'{arm}-refit', dev, 'flowcast')):
        raise SystemExit(f'frozen mode reuses {arm}-refit\'s FlowCast run; run that tag first')
    todo = [s for s in STAGES if not os.path.exists(done_path(tag, dev, s))]
    runlog(f'{utcnow()} {"dev" if dev else "exam"} {tag}: start, stages {", ".join(todo) or "none left"}; '
           f'{stamp()}')
    try:
        for s in todo:
            t0 = time.time()
            print(f'[{utcnow()}] {tag} {s}', flush=True)
            if s == 'setup':
                setup(tag, dev)
            elif s == 'collect':
                collect(tag, dev)
            elif s == 'gr4j' and mode == 'refit' and shards > 1:
                wait([launch(tag, dev, 'gr4j', (k, shards)) for k in range(shards)], f'{tag} gr4j shards')
                wait([launch(tag, dev, 'gr4j')], f'{tag} gr4j')
            else:
                wait([launch(tag, dev, s)], f'{tag} {s}')
            with open(done_path(tag, dev, s), 'w') as f:
                json.dump({'stage': s, 'finished': utcnow(), 'secs': round(time.time() - t0, 1)}, f)
    except BaseException as e:
        runlog(f'{utcnow()} {"dev" if dev else "exam"} {tag}: CRASH in stage {s}: {type(e).__name__}: '
               f'{str(e).splitlines()[0][:200] if str(e) else ""}')
        raise
    runlog(f'{utcnow()} {"dev" if dev else "exam"} {tag}: finished; output {os.path.relpath(out, REPO)}')


# ------------------------------------------------------------------------------------------------------ collect
def out_dir(tag, dev):
    return os.path.join(work_root(True), '_out', tag) if dev else os.path.join(RESULTS, tag)


def per_basin_peaks(t):
    g = t.groupby('basin').pct_err
    return pd.DataFrame({'abs': g.apply(lambda x: x.abs().median()), 'bias': g.median(), 'n': g.size()})


def collect(tag, dev):
    """Per-basin scores (no time series) and the summaries, written once to results/<tag>/."""
    arm, mode = parse_tag(tag)
    root = tag_root(tag, dev)
    B = f'{root}/water/data/proc/baselines'
    fcw = f'{root}/work/flowcast/results'
    bdw = f'{root}/work/basindetective'
    out = out_dir(tag, dev)
    if os.path.exists(out):
        if not dev:
            raise SystemExit(f'{out} exists; results are written once')
        shutil.rmtree(out)
    tmp = out + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    ff = dict(index=False, float_format='%.7g', lineterminator='\n')
    fc = pd.read_parquet(f'{fcw}/rescore_main.parquet')
    fc.to_csv(f'{tmp}/flowcast_basins.csv', **ff)
    pd.read_parquet(f'{fcw}/rescore_main_nowcast.parquet').to_csv(f'{tmp}/flowcast_nowcast_basins.csv', **ff)
    T = pd.read_parquet(f'{fcw}/rescore_peaks_val.parquet')
    rows = []
    for est, t in T[T.period == 'val'].groupby('method'):
        p = per_basin_peaks(t).reset_index()
        p.insert(1, 'estimate', est)
        rows.append(p)
    pd.concat(rows).to_csv(f'{tmp}/flowcast_peaks_basins.csv', **ff)
    sc = pd.read_parquet(f'{B}/flow_scores.parquet')
    sc[(sc.period == 'val') & (sc.split == 'exam')].to_csv(f'{tmp}/baselines_flow_val.csv', **ff)
    PB = pd.read_parquet(f'{B}/peak_scores.parquet')
    rows = []
    for meth, t in PB[PB.period == 'val'].groupby('method'):
        p = per_basin_peaks(t).reset_index()
        p.insert(1, 'method', meth)
        rows.append(p)
    pd.concat(rows).to_csv(f'{tmp}/baselines_peaks_val.csv', **ff)
    gr = []
    for p in sorted(glob.glob(f'{B}/gr4j/*.json')):
        j = json.load(open(p))
        gr.append({'basin': j['basin'], **dict(zip(j['names'], j['params'])), 'nse_cal': j['nse_cal'],
                   'n_obs_cal': j['n_obs_cal']})
    pd.DataFrame(gr).to_csv(f'{tmp}/gr4j_params.csv', index=False, float_format='%.10g', lineterminator='\n')
    shutil.copy2(f'{root}/work/bd_basins.csv', f'{tmp}/bd_basins.csv')
    shutil.copy2(f'{root}/work/bd_rescore.json', f'{tmp}/bd_rescore.json')
    shutil.copy2(f'{bdw}/exam_v1.1/exam.json', f'{tmp}/bd_exam.json')
    shutil.copy2(f'{fcw}/rescore_main_summary_2026-11-18.json', f'{tmp}/flowcast_summary.json')
    for name in ('flow_summary.json', 'peak_summary.json', 'detective_summary.json'):
        shutil.copy2(f'{B}/{name}', f'{tmp}/{name}')
    shutil.copy2(f'{root}/coverage.json', f'{tmp}/coverage.json')
    if os.path.exists(f'{root}/dlvl_factors.csv'):
        shutil.copy2(f'{root}/dlvl_factors.csv', f'{tmp}/dlvl_factors.csv')
    stages = {}
    for s in STAGES[:-1]:
        p = done_path(tag, dev, s)
        if os.path.exists(p):
            stages[s] = json.load(open(p))
    spec = ARMS[arm]
    manifest = {'tag': tag, 'arm': arm, 'baseline_mode': None if arm == 'E' else mode, 'dev': dev,
                'forcing': 'ERA5-Land (Caravan v1.6), as shipped' if spec is None else
                ('cf.forcing(b, s, e, ' + ', '.join(f'{k}={v!r}' for k, v in spec.items() if k != 'level') + ')' +
                 (' with P x k_b (dlvl_factors.csv)' if spec.get('level') else '') + '; calls ending after '
                 f'{CAMELS_END} end there'),
                'gr4j': 'calibrated on this arm\'s forcing (run_gr4j.py)' if mode == 'refit' else
                        'arm E\'s calibrations, re-simulated on this arm\'s forcing',
                'flowcast_predictions': 'this tag' if mode == 'refit' else f'{arm}-refit (same forcing)',
                'collected': utcnow(), 'git': git_head(), 'prereg_sha256': sha256(PREREG),
                'run_arm_sha256': sha256(os.path.abspath(__file__)), 'stages': stages,
                'files': sorted(os.listdir(tmp)) + ['manifest.json']}
    with open(f'{tmp}/manifest.json', 'w', newline='\n') as f:
        json.dump(manifest, f, indent=1)
    os.rename(tmp, out)
    print('collected', out)


# ----------------------------------------------------------------------------------------------- stop rule 2
def _walk(a, b, path, tol_rel, tol_abs, diffs, skip=()):
    if path and path[-1] in skip:
        return
    if isinstance(b, dict):
        for k in b:
            _walk(a.get(k) if isinstance(a, dict) else None, b[k], path + [str(k)], tol_rel, tol_abs, diffs, skip)
    elif isinstance(b, list):
        for i, v in enumerate(b):
            _walk(a[i] if isinstance(a, list) and i < len(a) else None, v, path + [str(i)], tol_rel, tol_abs, diffs,
                  skip)
    elif isinstance(b, (int, float)) and not isinstance(b, bool) and b is not None:
        av = a if isinstance(a, (int, float)) and not isinstance(a, bool) else np.nan
        bv = float(b)
        if np.isnan(bv) and np.isnan(av):
            return
        if not (np.isfinite(av) and abs(av - bv) <= max(tol_abs, tol_rel * abs(bv))):
            diffs.append({'path': '/'.join(path), 'shipped': bv, 'arm_E': None if not np.isfinite(av) else av})


def _decimals(v):
    s = repr(float(v))
    if 'e' in s:
        return 6
    return len(s.split('.')[1].rstrip('0')) if '.' in s else 0


def yaml_values(dev=False, out=None):
    """(model, row index, metric, baseline, printed value, value from a results folder) for the in-scope rows."""
    import yaml
    out = out or out_dir('E', dev)
    S = json.load(open(f'{out}/flowcast_summary.json'))
    FS = json.load(open(f'{out}/flow_summary.json'))
    fl = pd.read_csv(f'{out}/baselines_flow_val.csv')
    fc = pd.read_csv(f'{out}/flowcast_basins.csv').set_index('basin')
    fcp = pd.read_csv(f'{out}/flowcast_peaks_basins.csv')
    fcp = fcp[fcp.estimate == 'mean'].set_index('basin')
    blp = pd.read_csv(f'{out}/baselines_peaks_val.csv')
    BDR = json.load(open(f'{out}/bd_rescore.json'))
    BDE = json.load(open(f'{out}/bd_exam.json'))
    DS = json.load(open(f'{out}/detective_summary.json'))
    attrs = pd.read_parquet(os.path.join(real_water(), 'data', 'proc', 'attributes', 'camels.parquet')).set_index(
        'gauge_id')
    meth = {'12-fold': 'nn_k12', 'U-k12': 'nn_k12', 'dev donors': 'nn_dev', 'U-dev': 'nn_dev', 'Climatology': 'clim',
            'National Water Model': 'nwm', 'NWM': 'nwm', 'Persistence': 'persist1', 'GR4J': 'gr4j'}

    def mkey(name):
        for k, v in meth.items():
            if k in name:
                return v
        raise KeyError(name)

    strata = {10: attrs.frac_snow > 0.3, 11: attrs.aridity_FAO_PM > 1, 12: attrs.aridity_FAO_PM < 0.6,
              13: attrs.reg_class.isin(['mid', 'high']), 14: attrs['area'] > 2000}
    res = []
    y = yaml.safe_load(open(FC_YAML))['exam']['results']
    for i, r in enumerate(y):
        if i in (2, 3, 9, 16):                          # recent rows (out of scope) and the coverage row (no baseline)
            continue
        for b in r.get('baselines', []):
            name, pv = b['name'], b['value']
            if i in (0, 1, 8):
                k = mkey(name)
                v = S['vs'][k]['nse_531' if i == 8 else 'nse']['baseline']
            elif i == 4:
                v = S['vs'][mkey(name)]['kge']['baseline']
            elif i == 5:
                v = FS[f'val/{mkey(name)}']['fhv_median']
            elif i == 6:
                v = S['vs'][mkey(name)]['peak_abs_err_pct_median']['baseline']
            elif i == 7:
                k = 'cal_median' if 'Own-record' in name else 'nwm_ratio' if 'NWM' in name else 'gr4j_ratio'
                g = blp[blp.method == k].set_index('basin')
                v = float(g.loc[g.index.intersection(fcp.index), 'abs'].median())
            elif i in strata:
                k = mkey(name)
                g = fl[fl.method == k].set_index('basin')
                ids = fc.index[strata[i].reindex(fc.index).fillna(False).values.astype(bool)].intersection(g.index)
                v = float(g.loc[ids, 'nse'].median())
            else:                                        # nowcast rows 15 (lead 1), 17 (lead 3), 18 (lead 7)
                L = {15: 1, 17: 3, 18: 7}[i]
                nc = S['nowcast'][f'lead{L}']
                v = nc['nse_persist'] if 'Persistence' in name else nc[f'vs_{mkey(name)}']['baseline']
            res.append(('flowcast', i, r['metric'], name, pv, v))
    y = yaml.safe_load(open(BD_YAML))['exam']['results']
    T = ['d_logq', 'd_rr', 'd_bfi', 'd_logq5', 'd_logq95', 'd_hfd']
    LV = ['q_mean', 'runoff_ratio', 'bfi_lh', 'q5', 'q95', 'hfd_mean']
    REG = ['dor>0.1 (mid+high)', 'dor>0.5 (high)', 'dor>0 (any)', 'NWIS peak code 5/6 in >=1/3 of WY1990-2008 peaks']
    SN = ['snow (frac_snow>=0.15)', 'rain (frac_snow<0.15)', 'arid (PET/P>1)', 'humid (PET/P<=1)',
          'regulated (dor>0.1)', 'runoff ratio > 1 in cal']

    def bkey(name):
        if name.startswith('GR4J+snow calibrated') or name.startswith('GR4J model-implied'):
            return 'GR4J model-implied'
        if name.startswith('GR4J simulated'):
            return 'GR4J vs own record'
        if name.startswith('Budyko'):
            return 'Budyko-Fu'
        if name.startswith('No change'):
            return 'no change'
        if name.startswith('Own 1999'):
            return 'own 1999-2008 value'
        if name.startswith('GR4J sim'):
            return 'GR4J sim (gauged)'
        if name.startswith('Seasonal'):
            return 'seasonal damping index'
        if name.startswith('GR4J calibration misfit'):
            return 'GR4J misfit (1-NSE_cal)'
        if name.startswith('Chance'):
            return 'chance (AUC 0.5)'
        if name.startswith('kNN'):
            return 'kNN'
        raise KeyError(name)

    for i, r in enumerate(y):
        if 22 <= i <= 26:                               # B23 (no baseline) and the four dev-twin rows
            continue
        for b in r.get('baselines', []):
            name, pv = b['name'], b['value']
            try:
                if i < 12:
                    kind = 'rho' if i < 6 else 'mae'
                    v = BDR['changes'][T[i % 6]][kind]['vs'][bkey(name)]['baseline']
                elif i < 18:
                    k = bkey(name)
                    v = (DS[f'{LV[i - 12]}/knn_attr']['spearman'] if k == 'kNN' else
                         BDR['levels'][LV[i - 12]]['rho']['vs'][k]['baseline'])
                elif i < 22:
                    v = BDR['regulation'][REG[i - 18]]['vs'][bkey(name)]['baseline']
                else:
                    st = BDE['strata'][SN[i - 27]]
                    v = ', '.join(f'{st[t]["gr4j"]:.2f}' for t in T)
            except (KeyError, TypeError):
                v = float('nan')
            res.append(('basindetective', i, r['metric'], name, pv, v))
    return res


def check_e(dev=False):
    """Stop rule 2: arm E against the shipped FlowCast and BasinDetective numbers and the model.yaml values."""
    out = out_dir('E', dev)
    rep = {'checked': utcnow(), 'tag': 'E', 'dev': dev, 'groups': {}}

    def group(name, diffs, n, note=''):
        rep['groups'][name] = {'pass': not diffs, 'n_checked': n, 'n_differ': len(diffs), 'differences': diffs[:200],
                               'note': note}

    # FlowCast main-exam summary (medians and the paired bootstrap), 1e-6
    S = json.load(open(f'{out}/flowcast_summary.json'))
    ref = json.load(open(f'{FC_RESULTS}/rescore_main_summary_2026-11-18.json'))
    d = []
    _walk(S, ref, [], 1e-6, 1e-6, d, skip=('claimed',))
    group('flowcast_summary', d, 0, 'rescore_main_summary_2026-11-18.json, every number, tolerance 1e-6')
    # FlowCast per basin (the shipped file is rounded to 4 decimals)
    pbref = json.load(open(f'{FC_RESULTS}/rescore_main_2026-11-18.json'))
    fc = pd.read_csv(f'{out}/flowcast_basins.csv').set_index('basin')
    nw = pd.read_csv(f'{out}/flowcast_nowcast_basins.csv')
    cols = pbref['columns']
    d = []
    for row in pbref['rows']:
        b = row[0]
        for cname, v in zip(cols[1:], row[1:]):
            if cname.startswith('nowcast_nse_lead'):
                L = int(cname[len('nowcast_nse_lead'):])
                x = nw[(nw.basin == b) & (nw.lead == L)].nse
                x = float(x.iloc[0]) if len(x) else np.nan
            else:
                x = float(fc.loc[b, cname]) if b in fc.index else np.nan
            if v is None:
                if np.isfinite(x):
                    d.append({'path': f'{b}/{cname}', 'shipped': None, 'arm_E': x})
            elif not (np.isfinite(x) and abs(round(x, 4) - v) <= 1.5e-4):
                d.append({'path': f'{b}/{cname}', 'shipped': v, 'arm_E': x})
    group('flowcast_per_basin', d, len(pbref['rows']) * (len(cols) - 1),
          'rescore_main_2026-11-18.json rows (4 decimals); tolerance 1.5e-4 after rounding')
    # FlowCast flood peaks, main exam (point values; the shipped intervals came from a longer generator stream)
    PK = json.load(open(f'{FC_RESULTS}/rescore_recent_summary_2026-11-18.json'))['peaks']
    pk = pd.read_csv(f'{out}/flowcast_peaks_basins.csv')
    blp = pd.read_csv(f'{out}/baselines_peaks_val.csv')
    PS = json.load(open(f'{out}/peak_summary.json'))
    d = []
    if abs(PS['ratio_inst_over_daily_dev'] - PK['ratio_inst_over_daily']) > 1e-12:
        d.append({'path': 'ratio_inst_over_daily', 'shipped': PK['ratio_inst_over_daily'],
                  'arm_E': PS['ratio_inst_over_daily_dev']})
    nchk = 1
    for est in ('mean', 'q95', 'q95_released'):
        g = pk[pk.estimate == est].set_index('basin')
        mine = {'n_basins': len(g), 'n_peaks': int(g.n.sum()), 'median_abs_pct_err': float(g['abs'].median()),
                'median_bias_pct': float(g['bias'].median())}
        for k, v in mine.items():
            nchk += 1
            r = PK[f'val/{est}'][k]
            if abs(v - r) > max(1e-6, 1e-6 * abs(r)):
                d.append({'path': f'val/{est}/{k}', 'shipped': r, 'arm_E': v})
    f = pk[pk.estimate == 'mean'].set_index('basin')
    for meth in ('cal_median', 'gr4j_ratio', 'nwm_ratio'):
        g = blp[blp.method == meth].set_index('basin')
        common = f.index.intersection(g.index)
        mine = {'n': len(common), 'flowcast_abs': float(f.loc[common, 'abs'].median()),
                'baseline_abs': float(g.loc[common, 'abs'].median()),
                'flowcast_bias': float(f.loc[common, 'bias'].median()),
                'baseline_bias': float(g.loc[common, 'bias'].median())}
        mine['diff_abs'] = mine['flowcast_abs'] - mine['baseline_abs']
        for k, v in mine.items():
            nchk += 1
            r = PK[f'val/mean_vs_{meth}'][k]
            if abs(v - r) > max(1e-6, 1e-6 * abs(r)):
                d.append({'path': f'val/mean_vs_{meth}/{k}', 'shipped': r, 'arm_E': v})
    group('flowcast_peaks', d, nchk, 'rescore_recent_summary_2026-11-18.json peaks, main exam (val), point values, '
          'tolerance 1e-6; the shipped intervals there drew from a generator already used by the recent-exam rows')
    # BasinDetective v1.1: the bootstrap, exam.json and the per-basin file, 1e-9 relative
    d = []
    _walk(json.load(open(f'{out}/bd_rescore.json')), json.load(open(f'{BD_TRAIN}/exam_v11_rescore.json')), [], 1e-9,
          0.0, d, skip=('exam_json_differences',))
    group('basindetective_rescore', d, 0, 'exam_v11_rescore.json, every number, 1e-9 relative (rescore.py\'s tolerance)')
    d = []
    _walk(json.load(open(f'{out}/bd_exam.json')), json.load(open(f'{BD_TRAIN}/exam_v11.json')), [], 1e-9, 0.0, d)
    group('basindetective_exam_json', d, 0, 'exam_v11.json, every number, 1e-9 relative')
    a = pd.read_csv(f'{out}/bd_basins.csv').set_index('basin')
    b = pd.read_csv(f'{BD_TRAIN}/exam_v11_per_basin.csv').set_index('basin')
    d = [{'path': f'{bas}', 'shipped': 'present', 'arm_E': 'missing'} for bas in b.index.difference(a.index)[:20]]
    bi = b.index.intersection(a.index)
    for col in b.columns:
        x, r = a.loc[bi, col].to_numpy(float), b.loc[bi, col].to_numpy(float)
        bad = ~((np.isnan(x) & np.isnan(r)) | (np.abs(x - r) <= 1e-6 * np.maximum(np.abs(r), 1e-3)))
        for bas in bi[bad][:20]:
            d.append({'path': f'{bas}/{col}', 'shipped': float(b.loc[bas, col]), 'arm_E': float(a.loc[bas, col])})
    group('basindetective_per_basin', d, int(b.size), 'exam_v11_per_basin.csv (7 significant digits), 1e-6 relative')
    gp = pd.read_csv(f'{out}/gr4j_params.csv').set_index('basin')
    gi = b.index.intersection(gp.index)
    x = gp.loc[gi, 'nse_cal'].to_numpy(float)
    r = b.loc[gi, 'gr4j_nse_cal'].to_numpy(float)
    bad = ~(np.abs(x - r) <= 1e-6 * np.maximum(np.abs(r), 1e-3))
    d = [{'path': f'{bas}', 'shipped': 'present', 'arm_E': 'missing'} for bas in b.index.difference(gp.index)[:20]]
    group('gr4j_calibration', d + [{'path': f'{bas}/nse_cal', 'shipped': float(b.loc[bas, 'gr4j_nse_cal']),
                                    'arm_E': float(gp.loc[bas, 'nse_cal'])} for bas in gi[bad][:50]], len(b),
          'calibrated GR4J NSE of the 619 exam basins against exam_v11_per_basin.csv (diagnostic for the parameters)')
    # model.yaml values to their printed digits
    d, n = [], 0
    for model, i, metric, name, pv, v in yaml_values(dev):
        n += 1
        if isinstance(pv, str):
            ok = pv == v
        else:
            ok = np.isfinite(float(v)) and round(float(v), _decimals(pv)) == round(float(pv), _decimals(pv))
        if not ok:
            d.append({'path': f'{model} row {i}: {metric} / {name}', 'shipped': pv, 'arm_E': v})
    group('model_yaml', d, n, 'every in-scope baseline value in the two model.yaml files, rounded to its printed '
          'digits')
    rep['pass'] = all(g['pass'] for g in rep['groups'].values())
    path = os.path.join(work_root(True), '_out', 'E_check.json') if dev else os.path.join(RESULTS, 'E_check.json')
    if not dev and os.path.exists(path):
        old = json.load(open(path))
        rep['previous'] = old.get('previous', []) + [{k: old[k] for k in ('checked', 'pass')}]
    with open(path, 'w', newline='\n') as f:
        json.dump(rep, f, indent=1)
    for k, g in rep['groups'].items():
        print(f'{k:28s} {"pass" if g["pass"] else "FAIL"}  differ {g["n_differ"]} of {g["n_checked"] or "all"}')
    runlog(f'{utcnow()} {"dev" if dev else "exam"} E check (stop rule 2): {"PASS" if rep["pass"] else "FAIL"} '
           f'({", ".join(k for k, g in rep["groups"].items() if not g["pass"]) or "all groups"}); {stamp()}')
    return rep['pass']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--tag', required=True, choices=TAGS)
    p.add_argument('--dev', action='store_true')
    p.add_argument('--shards', type=int, default=1)
    p = sub.add_parser('check-e')
    p.add_argument('--dev', action='store_true')
    p = sub.add_parser('child')
    p.add_argument('--tag', required=True, choices=TAGS)
    p.add_argument('--stage', required=True)
    p.add_argument('--dev', action='store_true')
    p.add_argument('--shard', default=None)
    a = ap.parse_args()
    if a.cmd == 'run':
        run(a.tag, a.dev, a.shards)
    elif a.cmd == 'check-e':
        sys.exit(0 if check_e(a.dev) else 1)
    else:
        shard = tuple(int(x) for x in a.shard.split('/')) if a.shard else None
        child(a.tag, a.stage, a.dev, shard)


if __name__ == '__main__':
    main()
