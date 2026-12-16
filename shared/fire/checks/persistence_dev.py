"""Fit firesim.persistence on the 40 DEV fires (16 Dec 2026; HANDOFF section 7 item 1; owner task 3). Exam fires never
touched (firedata's guard; replay_dev.fire_days asserts it).

Two targets (persistence.CALIBRATION_NEEDS, backlog firesim-p2):
  T1  share of FEDS half-day steps that grow, dlog10(A + 0.01 km2) > 0.01 (FireDetective's rule), over the first 12
      steps (6 days) from the first perimeter with area (FireDetective's window). Real dev: FEDS areas.
      Twin: a free run of each dev fire from that first perimeter to its 12th step, viewed at the real FEDS step times
      by observe('viirs', S-NPP) and the FEDS emulator (firesim.feds preset 'firecast', 90 m, init_mask = the first
      perimeter). Areas of the emulated perimeters.
  T2  next-day growth: median over dev growth fire-days (replay_dev.fire_days: FEDS PM -> next PM, 12-36 h, new area
      > 0) of log10(twin new area / real new area) (firedata.metrics.nextday, as replay_dev). Twin: restart from the
      observed PM perimeter.
Base physics for both: FireSim p2, crown van_wagner, no spotting, Nelson moisture, the dev-calibrated ROS factors by
fuel group (checks/replay_calibration.json; first-day factor on a fire's first replay day, as replay_dev). The
persistence options under test are passed to persistence.run.

usage (from shared/fire/checks):
  python3 persistence_dev.py run <tag> '<json options>' [seed]   # both targets, 16 processes, -> out/persistence/<tag>.json
  python3 persistence_dev.py real                                 # real T1 shares
  python3 persistence_dev.py report                               # -> checks/persistence_dev.json
"""
import json
import os
import zlib
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from _common import write, OUT
import firesim as fs
from firesim import realdata as RD
from firesim import replay as RP
from firesim import persistence as PS
import replay_dev as RDV

warnings.filterwarnings('ignore')
fd = RD._fd()
G = __import__('firedata.grid', fromlist=['burn'])
CAL = json.load(open(RDV.CALIB_FILE))
OUTD = os.path.join(OUT, 'persistence')
os.makedirs(OUTD, exist_ok=True)
T_STEPS = 12
GROW = 0.01
HERE = os.path.dirname(os.path.abspath(__file__))


def grow_flags(areas_km2):
    d = np.diff(np.log10(np.asarray(areas_km2, float) + 0.01))
    return d > GROW


def window(fid):
    pr = fd.perimeters(fid)
    k0 = int(np.argmax(pr.farea_km2.values > 0))
    return pr.iloc[k0:k0 + T_STEPS].reset_index(drop=True)


def real_t1():
    rows = []
    for fid in RDV.dev_ids():
        pw = window(fid)
        for k, g in enumerate(grow_flags(pw.farea_km2.values), start=1):
            rows.append(dict(fid=fid, k=k, half=pw.half.iloc[k], grow=bool(g)))
    return pd.DataFrame(rows)


def t1_fire(fid, P, seed):
    """Free-run twin of one dev fire over its 12-step window: emulated FEDS areas and growth flags per step."""
    assert not fd.guard.is_exam(fid)
    pw = window(fid)
    g90 = fd.grid(fid)
    ls_full = RD.landscape_from_firedata(fd.landscape(fid))
    m0 = G.burn([pw.geometry.iloc[0]], g90).astype(bool)
    mN = G.burn([pw.geometry.iloc[-1]], g90).astype(bool) | m0
    r0, r1, c0, c1 = RP.crop_box(mN, ls_full.res, RDV.MARGIN_M)
    ls = ls_full.subset(r0, r1, c0, c1)
    m0c = m0[r0:r1, c0:c1]
    gt = ls_full.meta['transform']
    rr, cc = np.nonzero(m0)
    x = gt[0] + (cc.mean() + 0.5) * gt[1]
    y = gt[3] + (rr.mean() + 0.5) * gt[5]
    W = fd.weather(fid)
    w = RD.weather_series(W, x, y)
    lon, lat = w.attrs['lonlat']
    w = RD.fill_precip_from_daily(w, W.get('daily'), lon)
    t_utc = pd.DatetimeIndex(pw.t_utc)
    t_utc = t_utc.tz_localize('UTC') if t_utc.tz is None else t_utc
    start, end = t_utc[0].floor('h'), t_utc[-1] + pd.Timedelta(hours=1)
    params = RP.calibrated_params(CAL)
    o = PS.run(ls, w, {'mask': m0c}, start, end, persistence=P, rng=seed, lon=lon, crown='van_wagner',
               spotting=False, moisture='nelson', params=params, return_perimeters=False)
    ob = fs.observe(o, 'viirs', overpasses=[(t, 'S-NPP', 0.0) for t in t_utc], rng=seed, lat=lat, lon=lon)
    ty = ls.meta['transform']
    fe = fs.feds.from_observation(ob, m0c.shape, ls.res, lon, x0=ty[0], y1=ty[3], preset='firecast', init_mask=m0c)
    masks = np.asarray(fe['masks'], bool)
    cell = (ls.res / 1000.0) ** 2
    lab_t = [ts[0] for ts in fe['times']]
    area = {pd.Timestamp(t): float(m.sum()) * cell for t, m in zip(lab_t, masks)}
    A = [float(m0c.sum()) * cell]
    for t in t_utc[1:]:
        A.append(max(area.get(pd.Timestamp(t), A[-1]), A[-1]))
    g = grow_flags(A)
    segs = o.get('segments')
    return dict(fid=fid, areas_km2=A, grow=g.astype(int).tolist(), half=list(pw.half.iloc[1:]),
                stalled=None if segs is None else segs.stalled.astype(int).tolist())


def t2_fire(fid, P, seed):
    """Next-day replays of one dev fire's growth fire-days."""
    rows = []
    for info, d in RDV.fire_days(fid):
        if d is None:
            continue
        b = d['box']
        now_c = d['now'][b[0]:b[1], b[2]:b[3]]
        params = RP.calibrated_params(CAL, fire_day_index=info['i'])
        o = PS.run(d['ls'], d['w'], {'mask': now_c}, d['start'], d['end'], persistence=P, rng=int(np.random.SeedSequence([seed, info['i']]).generate_state(1)[0] % (2 ** 31)),
                   lon=d['w'].attrs['lonlat'][0], age0=info['i'], crown='van_wagner', spotting=False,
                   moisture='nelson', params=params, return_perimeters=False)
        a = o['arrival_time']
        dt_h = (pd.Timestamp(d['end']) - pd.Timestamp(d['start'])) / pd.Timedelta(hours=1)
        pred = np.isfinite(a) & (a <= dt_h)
        m = RDV.score_day(d, pred)
        rows.append(dict(i=info['i'], new_obs_km2=m['new_obs_km2'], new_pred_km2=m['new_pred_km2'],
                         log10_area_ratio=m['log10_area_ratio'], f1=m['f1']))
    return dict(fid=fid, days=rows)


def fire_seed(seed, fid):
    """One random stream per fire (a shared seed gave every fire the same stall draws)."""
    return int(np.random.SeedSequence([seed, zlib.crc32(fid.encode())]).generate_state(1)[0] % (2 ** 31))


def _job(a):
    kind, fid, P, seed = a
    seed = fire_seed(seed, fid)
    t = time.time()
    try:
        r = (t1_fire if kind == 't1' else t2_fire)(fid, P, seed)
    except Exception as e:                                   # recorded, not hidden
        r = dict(fid=fid, error=repr(e)[:300])
    r['kind'], r['wall_s'] = kind, time.time() - t
    return r


def summarise(res, real):
    t1 = [r for r in res if r['kind'] == 't1' and 'error' not in r]
    g = np.concatenate([r['grow'] for r in t1]) if t1 else np.zeros(0)
    h = np.concatenate([r['half'] for r in t1]) if t1 else np.zeros(0)
    days = [d for r in res if r['kind'] == 't2' and 'error' not in r for d in r['days']]
    lr = np.array([d['log10_area_ratio'] for d in days], float)
    fin = np.isfinite(lr)
    return dict(t1=dict(n_fires=len(t1), n_steps=int(len(g)), share=float(g.mean()) if len(g) else None,
                        share_AM=float(g[h == 'AM'].mean()) if (h == 'AM').any() else None,
                        share_PM=float(g[h == 'PM'].mean()) if (h == 'PM').any() else None,
                        real_share=float(real.grow.mean()), real_AM=float(real[real.half == 'AM'].grow.mean()),
                        real_PM=float(real[real.half == 'PM'].grow.mean())),
                t2=dict(n_fire_days=int(len(lr)), n_fires=len({r['fid'] for r in res if r['kind'] == 't2' and 'error' not in r}),
                        log10_area_ratio_median=float(np.median(np.where(fin, lr, -3.0))) if len(lr) else None,
                        ratio_median=float(10 ** np.median(np.where(fin, lr, -3.0))) if len(lr) else None,
                        share_zero_pred=float(np.mean([d['new_pred_km2'] == 0 for d in days])) if days else None,
                        f1_median=float(np.median([d['f1'] for d in days])) if days else None),
                errors=[(r['kind'], r['fid'], r['error']) for r in res if 'error' in r])


def run(tag, P, seed=0, kinds=('t1', 't2'), procs=16):
    P = PS.options(**P)
    ids = RDV.dev_ids()
    jobs = [(k, fid, P, seed) for k in kinds for fid in reversed(ids)]   # large fires first
    t = time.time()
    with Pool(procs) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    out = dict(tag=tag, options={k: v for k, v in P.items()}, seed=seed, kinds=list(kinds),
               summary=summarise(res, real_t1()), wall_s=time.time() - t, per_fire=res)
    json.dump(out, open(os.path.join(OUTD, f'{tag}.json'), 'w'), default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v))
    print(tag, json.dumps(out['summary']), f"{out['wall_s']:.0f}s", flush=True)
    return out


FIT = dict(p_stall_day=0.5, p_stall_night=0.5, night_ros=0.7)


def report():
    """Collect every run in out/persistence/ into checks/persistence_dev.json. The fit is the grid point with the
    smallest squared error on the real AM and PM shares, seed-averaged; T2 is a check, never fitted."""
    import glob
    real = real_t1()
    R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUTD, '*.json')))}

    def S(t):
        return R[t]['summary']
    grid = {}
    for t, d in R.items():
        if t.startswith('g_'):
            grid.setdefault(t.rsplit('_s', 1)[0], []).append(d)
    rA, rP = S('off')['t1']['real_AM'], S('off')['t1']['real_PM']
    gtab = []
    for k, ds in grid.items():
        am = float(np.mean([d['summary']['t1']['share_AM'] for d in ds]))
        pm = float(np.mean([d['summary']['t1']['share_PM'] for d in ds]))
        gtab.append(dict(options={kk: ds[0]['options'][kk] for kk in FIT}, n_seeds=len(ds),
                         share=float(np.mean([d['summary']['t1']['share'] for d in ds])), share_AM=am, share_PM=pm,
                         loss=(am - rA) ** 2 + (pm - rP) ** 2))
    gtab.sort(key=lambda r: r['loss'])
    fires = sorted(real.fid.unique())
    half = [f for f in fires if zlib.crc32(f.encode()) % 2 == 0]

    def sh(k, fs):
        g = np.concatenate([np.array(r['grow']) for d in grid[k] for r in d['per_fire'] if r['fid'] in fs])
        h = np.concatenate([np.array(r['half']) for d in grid[k] for r in d['per_fire'] if r['fid'] in fs])
        return float(g[h == 'AM'].mean()), float(g[h == 'PM'].mean())

    def rs(fs):
        r = real[real.fid.isin(fs)]
        return float(r[r.half == 'AM'].grow.mean()), float(r[r.half == 'PM'].grow.mean())
    split = []
    for fit_f, test_f in ((half, [f for f in fires if f not in half]), ([f for f in fires if f not in half], half)):
        ra = rs(fit_f)
        best = min(grid, key=lambda k: sum((x - y) ** 2 for x, y in zip(sh(k, fit_f), ra)))
        split.append(dict(n_fit=len(fit_f), n_test=len(test_f), picked={kk: grid[best][0]['options'][kk] for kk in FIT},
                          test_real_AM_PM=rs(test_f), test_twin_AM_PM=sh(best, test_f)))
    fit_tags = [t for t in sorted(R) if t.startswith('fit_s')]
    fits = [S(t) for t in fit_tags]
    out = dict(what=__doc__.split('\n\n')[0], generated=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()),
               real_t1=dict(n_steps=int(len(real)), share=float(real.grow.mean()), AM=rA, PM=rP,
                            per_fire_median=float(real.groupby('fid').grow.mean().median())),
               off=S('off'), first_sweep={t: S(t) for t in sorted(R) if t.startswith('s')}, grid=gtab, split_half=split,
               fit=dict(options=FIT, seeds=[R[t]['seed'] for t in fit_tags], runs=fits,
                        t1_share_mean=float(np.mean([f['t1']['share'] for f in fits])),
                        t2_ratio_median_mean=float(np.mean([f['t2']['ratio_median'] for f in fits])),
                        t2_f1_median_mean=float(np.mean([f['t2']['f1_median'] for f in fits]))))
    write(os.path.join(HERE, 'persistence_dev.json'), out)
    print(json.dumps(dict(off=dict(t1=S('off')['t1']['share'], t2=S('off')['t2']['ratio_median'],
                                   f1=S('off')['t2']['f1_median']),
                          fit=out['fit']['t1_share_mean'], t2=out['fit']['t2_ratio_median_mean'],
                          f1=out['fit']['t2_f1_median_mean'], best=gtab[0]['options'], split=split), indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'real':
        r = real_t1()
        print(len(r), r.grow.mean(), r.groupby('half').grow.mean().to_dict())
    elif sys.argv[1] == 'run':
        kinds = tuple(os.environ.get('KINDS', 't1,t2').split(','))
        run(sys.argv[2], json.loads(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0, kinds)
    elif sys.argv[1] == 'report':
        report()
