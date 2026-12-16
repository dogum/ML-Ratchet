"""Physics 1.5 (ORDC scarcity pricing in dispatch) vs 1.4 on ERCOT's dev years: price spikes against ERCOT's
day-ahead HB_HUBAVG price, with and without Winter Storm Uri, per dev year.

The HANDOFF P1 "done when" for scarcity pricing: hours above $1,000 within +-25 % on the dev years, and the timing
correlation up. It is measured on the day-ahead price: GridSim's dispatch prices one market (the day-ahead-like
clearing of the whole day with its lookahead), and checks/check_ercot_dispatch.py and checks/coal_commitment.json
compare it with ERCOT's DAM HB_HUBAVG (the "238 real hours above $200" of 2022 in LIMITS.md D is that series). The
real-time part the day-ahead market cannot see is physics 1.2's `gridsim.market` layer, unchanged here.

Runs (MILP, full years 2019 and 2021, the dev years of splits.json; observed nuclear fixed, EIA-923 fuel prices,
expected outages; as checks/check_coal_commitment.py), one dispatch per year under 1.5. Its quantities are 1.4's and
res.energy_price is 1.4's price (the identity section checks both), so one run gives:
  1.4               the energy price (physics 1.4)
  1.5               the shipped ORDC (data/scarcity_v1_5.json: mu, sigma pooled over both dev years)
  1.5_fit<a>_on<b>  out of sample: mu and sigma fitted on dev year a alone (fit_scarcity.py by_year), scored on year b
Per run, year and window (all hours; without Uri, 2021-02-08 to 2021-02-24 UTC): hours above $200, $500, $1,000 and
$3,000 (sim and real), the timing measures (hourly Pearson r of price, rank correlation, correlation of daily maxima,
the share of real hours above $200 that the simulation also has above $200 in the same hour and within +-2 h on the
same day, the share of simulated hours above $200 that are real ones), mean price, the afternoon share (13-20 h local)
of spike hours, spike hours by month.
Identity (no data needed): under 1.5 quantities equal 1.4's on a synthetic fleet (merit, LP, MILP) and
energy_price equals 1.4's price; scarcity=False equals 1.4; generate_states and market equal 1.4's.

usage: python shared/grid/checks/check_scarcity.py [--jobs N]   (two MILP years, ~10-15 min each on one core)
       Writes checks/scarcity.json and the hourly frames to $ML_RATCHET_GRID/checks/out/scarcity_<year>_1.5.parquet.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GRID_CODE = os.path.abspath(os.path.join(HERE, '..'))
GRID_ROOT = os.environ.get('ML_RATCHET_GRID') or GRID_CODE
sys.path.insert(0, f"{GRID_CODE}/gridsim")
sys.path.insert(0, GRID_CODE)
sys.path.insert(0, HERE)
OUT_JSON = f"{HERE}/scarcity.json"
OUT = f"{GRID_ROOT}/checks/out"
URI = ('2021-02-08', '2021-02-24')
THRESH = (200.0, 500.0, 1000.0, 3000.0)
TARGET_PCT = 25.0
AFTERNOON = range(13, 21)


def dev_years():
    import griddata as gd
    dev = [int(y) for y in gd.splits()['time']['dev']]
    assert dev == [2019, 2021], dev
    return dev


def run_year(year):
    assert year in (2019, 2021), 'dev years only'
    import check_ercot_dispatch as C
    from gridsim.dispatch import dispatch
    y = C.real_inputs(year)
    t0 = time.time()
    r = dispatch(C.FLEET, y.d, wind_MW=y.ng_WND, solar_MW=y.ng_SUN, imports_MW=-y.ti, hydro_MW=y.ng_WAT,
                 fixed_MW={'nuclear': y.ng_NUC}, method='milp', version='1.5')
    wall = time.time() - t0
    fr = r.frame()
    fr['dam_hubavg'] = C.load_prices(year, fr.index)
    os.makedirs(OUT, exist_ok=True)
    fr.to_parquet(f"{OUT}/scarcity_{year}_1.5.parquet")
    print(year, 'MILP done', round(wall), 's', flush=True)
    return dict(year=year, wall_s=round(wall, 1), scarcity_model=r.scarcity_model,
                days_resolved_without_history=int(getattr(r, 'n_days_relaxed', 0) or 0))


def timing(p, q, index):
    """Timing of spikes: sim p against real q (both $/MWh, same hours)."""
    from scipy.stats import spearmanr
    out = dict(pearson=float(np.corrcoef(p, q)[0, 1]), spearman=float(spearmanr(p, q)[0]))
    day = index.tz_convert('America/Chicago').normalize()
    dm = pd.DataFrame({'p': p, 'q': q}, index=index).groupby(day.values).max()
    out['daily_max_pearson'] = float(np.corrcoef(dm.p, dm.q)[0, 1])
    sp, sq = p > 200, q > 200
    out['real_200_hit_same_hour'] = float((sp & sq).sum() / max(sq.sum(), 1))
    near = pd.Series(sp.astype(float), index=index).rolling(5, center=True, min_periods=1).max().values > 0
    same_day = pd.Series(sp, index=index).groupby(day.values).transform('max').values
    out['real_200_hit_within_2h'] = float((near & same_day & sq).sum() / max(sq.sum(), 1))
    out['sim_200_precision_same_hour'] = float((sp & sq).sum() / max(sp.sum(), 1))
    return out


def window_stats(p, q, index):
    loc = index.tz_convert('America/Chicago')
    d = dict(n=int(len(p)), mean_sim=float(p.mean()), mean_real=float(q.mean()),
             median_sim=float(np.median(p)), median_real=float(np.median(q)), max_sim=float(p.max()),
             max_real=float(q.max()))
    for v in THRESH:
        d[f'h{int(v)}'] = dict(sim=int((p > v).sum()), real=int((q > v).sum()))
    d['h1000_err_pct'] = (float(100.0 * (d['h1000']['sim'] - d['h1000']['real']) / d['h1000']['real'])
                          if d['h1000']['real'] else None)
    d['h200_err_pct'] = (float(100.0 * (d['h200']['sim'] - d['h200']['real']) / d['h200']['real'])
                         if d['h200']['real'] else None)
    d['timing'] = timing(p, q, index)
    for lab, x in (('sim', p), ('real', q)):
        s = x > 200
        d[f'afternoon_share_200_{lab}'] = float(np.isin(loc.hour[s], list(AFTERNOON)).mean()) if s.any() else None
        d[f'h200_by_month_{lab}'] = np.bincount(loc.month[s] - 1, minlength=12).tolist()
    return d


def score_year(year, fit):
    from gridsim.dispatch import ordc_adder, ordc_shift
    fr = pd.read_parquet(f"{OUT}/scarcity_{year}_1.5.parquet")
    lam = fr['energy_price_$_per_MWh'].values
    R = fr['ordc_reserve_MW'].values
    q = fr['dam_hubavg'].values
    uri = (fr.index >= pd.Timestamp(URI[0], tz='UTC')) & (fr.index < pd.Timestamp(URI[1], tz='UTC'))
    runs = {'1.4': lam, '1.5': fr['price_$_per_MWh'].values}
    for a, v in fit['by_year'].items():
        if int(a) != year:
            sm = dict(fit['params'], mu_MW=v['mu_MW'], sigma_MW=v['sigma_MW'])
            runs[f'1.5_fit{a}_on{year}'] = lam + ordc_adder(R, lam, sm, 9000.0, shift=ordc_shift(fr.index, sm))
    out = {}
    for name, p in runs.items():
        rec = {}
        for lab, m in (('all', np.ones(len(fr), bool)), ('no_uri', ~uri)):
            ok = m & np.isfinite(q)
            rec[lab] = window_stats(p[ok], q[ok], fr.index[ok])
        out[name] = rec
    out['adder'] = dict(hours_above_1=int((fr['ordc_adder_$_per_MWh'] > 1).sum()),
                        mean=float(fr['ordc_adder_$_per_MWh'].mean()),
                        reserve_MW_p0_p1_p50=[float(np.percentile(R, v)) for v in (0, 1, 50)])
    return out


def identity():
    """1.5 adds a price adder only: quantities equal 1.4's, energy_price equals 1.4's price, scarcity=False equals
    1.4, and generate_states and market equal 1.4's (synthetic fleet, 48 h at 80 % of capacity, merit, LP, MILP)."""
    from gridsim import generator, market
    from gridsim.dispatch import dispatch
    a = generator.generate_states(40, seed=4, version='1.4')
    b = generator.generate_states(40, seed=4, version='1.5')
    states_same = a[0] == b[0] and a[1] == b[1] and a[2].equals(b[2])
    t = pd.date_range('2019-07-01', periods=72, freq='h', tz='UTC')
    market_same = bool(np.array_equal(market.rt_scarcity(t, seed=3, version='1.4'),
                                      market.rt_scarcity(t, seed=3, version='1.5'))
                       and np.array_equal(market.expected(t, version='1.4'), market.expected(t, version='1.5')))
    fl = generator.generate_fleet(seed=11, region='ERCO')
    hrs = np.arange(len(t))
    dem = pd.Series(0.8 * float(fl.pmax_MW.sum()) * (0.8 + 0.2 * np.sin(2 * np.pi * hrs / 24)), index=t)
    qty, energy, off, moved = True, True, True, False
    for method in ('merit', 'lp', 'milp'):
        r4 = dispatch(fl, dem, method=method, version='1.4')
        r5 = dispatch(fl, dem, method=method, version='1.5')
        r0 = dispatch(fl, dem, method=method, version='1.5', scarcity=False)
        qty &= all(np.array_equal(getattr(r4, k), getattr(r5, k)) for k in ('u', 'p', 'seg', 'shed', 'co2_t'))
        energy &= bool(np.array_equal(r4.price, r5.energy_price))
        off &= bool(np.array_equal(r4.price, r0.price) and np.array_equal(r4.p, r0.p))
        moved |= bool((r5.price > r4.price).any())
    return dict(states_1_5_equal_1_4=bool(states_same), market_1_5_equal_1_4=market_same,
                quantities_1_5_equal_1_4=bool(qty), energy_price_equals_1_4_price=bool(energy),
                scarcity_off_equals_1_4=bool(off), adder_moves_prices=bool(moved))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--reuse', action='store_true', help='score the saved hourly frames, do not re-run the MILP')
    a = ap.parse_args(argv)
    from gridsim import fleet
    t0 = time.time()
    years = dev_years()
    fit = json.load(open(fleet.SCARCITY_FILE))
    runs_meta = {}
    if not a.reuse:
        if a.jobs > 1:
            from multiprocessing import Pool
            with Pool(min(a.jobs, len(years))) as p:
                rows = p.map(run_year, years, chunksize=1)
        else:
            rows = [run_year(y) for y in years]
        runs_meta = {str(r['year']): r for r in rows}
    scores = {str(y): score_year(y, fit) for y in years}
    table, within, corr_up = {}, {}, {}
    for y, sc in scores.items():
        for name, rec in sc.items():
            if name == 'adder':
                continue
            for lab in ('all', 'no_uri'):
                if y == '2019' and lab == 'no_uri':
                    continue
                w = rec[lab]
                key = f'{y}_{lab}_{name}'
                table[key] = dict(h1000_sim=w['h1000']['sim'], h1000_real=w['h1000']['real'],
                                  h200_sim=w['h200']['sim'], h200_real=w['h200']['real'],
                                  pearson=round(w['timing']['pearson'], 3), spearman=round(w['timing']['spearman'], 3),
                                  mean_sim=round(w['mean_sim'], 2), mean_real=round(w['mean_real'], 2))
                if name != '1.4':
                    hr = w['h1000']['real']
                    within[key] = bool(abs(w['h1000']['sim'] - hr) <= TARGET_PCT / 100.0 * hr) if hr else None
                    corr_up[key] = bool(w['timing']['pearson'] > sc['1.4'][lab]['timing']['pearson'])
                print(key, table[key], flush=True)
    out = dict(
        what=('ERCOT hourly price spikes, GridSim physics 1.4 vs 1.5 (ORDC adder in dispatch), MILP, dev years %s, '
              'against ERCOT DAM HB_HUBAVG' % years),
        target=f'hours above $1,000 within +-{TARGET_PCT:.0f} % of the real day-ahead count per dev year, and the '
               'timing correlation (hourly Pearson r of price) above 1.4\'s',
        measured_on='day-ahead (ERCOT DAM HB_HUBAVG), as check_ercot_dispatch.py and coal_commitment.json',
        uri_utc=list(URI), params=fit['params'],
        params_by_year={k: dict(mu_MW=v['mu_MW'], sigma_MW=v['sigma_MW']) for k, v in fit['by_year'].items()},
        table=table, h1000_within_target=within, pearson_up_vs_1_4=corr_up, runs=scores, meta=runs_meta,
        identity=identity(), wall_s=round(time.time() - t0, 1))
    json.dump(out, open(OUT_JSON, 'w'), indent=1)
    print(json.dumps(dict(h1000_within_target=within, pearson_up_vs_1_4=corr_up, identity=out['identity']), indent=1))


if __name__ == '__main__':
    main()
