"""Physics 1.4 (coal commitment) vs 1.1 on ERCOT's dev years: annual coal and gas against EIA-930, with and without
Winter Storm Uri.

Runs (MILP, full years 2019 and 2021, the dev years of splits.json; observed nuclear fixed, EIA-923 fuel prices,
expected outages; as checks/check_ercot_dispatch.py):
  1.1_economic     physics 1.1, pure economics (coal offers at its delivered coal price)
  1.1_calibrated   physics 1.1 'calibrated': coal must-run plus the -5.73 $/MWh coal adder fitted on 2019
  1.4              physics 1.4: the coal commitment model of data/coal_commitment_v1_4.json (theta pooled over both
                   dev years), no adder
  1.4_fit<a>_on<b> out of sample: theta fitted on dev year a alone (fit_coal_commitment.py by_year), scored on year b
Per run: coal and gas TWh and error (all hours; without Uri, 2021-02-08 to 2021-02-24 UTC), hourly correlation,
monthly coal, coal by net-load decile (GW), CO2 vs CAMPD, day-ahead price vs ERCOT HB_HUBAVG, minimum inertia.
Identity (no data): 1.4 gives 1.3's generate_states and market values; dispatch with coal=False under 1.4 equals 1.1.

usage: python shared/grid/checks/check_coal_commitment.py [--jobs N] [--runs name,...]
       (~20 min per MILP year on one core, 8 runs; --jobs 4 takes ~45 min). Writes checks/coal_commitment.json and the
       hourly frames to $ML_RATCHET_GRID/checks/out/coal_<year>_<run>.parquet.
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
OUT_JSON = f"{HERE}/coal_commitment.json"
OUT = f"{GRID_ROOT}/checks/out"
URI = ('2021-02-08', '2021-02-24')
FUELS = ('COL', 'NG', 'NUC', 'WND', 'SUN', 'WAT', 'OTH')
TARGET_PCT = 10.0
INERTIA_2019 = dict(min_GWs=134.6, hours_below_150=79)     # Texas RE 2025 Assessment (check_ercot_inertia.py)


def dev_years():
    import griddata as gd
    dev = [int(y) for y in gd.splits()['time']['dev']]
    assert dev == [2019, 2021], dev
    return dev


def run_specs(years):
    from gridsim import fleet
    cal = fleet.calibration('1.1').get('ercot_dispatch', {})
    fit = json.load(open(fleet.COAL_FILE))
    specs = []
    for y in years:
        specs.append((y, '1.1_economic', dict(version='1.1', coal=False)))
        specs.append((y, '1.1_calibrated', dict(version='1.1', coal=False, must_run=tuple(cal['must_run']),
                                                offer_adders=dict(cal['offer_adders']))))
        specs.append((y, '1.4', dict(version='1.4')))
    for a in years:
        for b in years:
            if a != b:
                specs.append((b, f'1.4_fit{a}_on{b}', dict(version='1.4',
                                                          coal=dict(theta=fit['by_year'][str(a)]['theta']))))
    return specs


def deciles(fr, y, m):
    net = (y.d - y.ng_WND - y.ng_SUN).values[m]
    q = np.percentile(net, np.arange(10, 100, 10))
    k = np.searchsorted(q, net)
    sim, real = fr.MW_COL.values[m], y.ng_COL.values[m]
    return dict(net_load_GW=[round(float(net[k == i].mean() / 1e3), 2) for i in range(10)],
                coal_sim_GW=[round(float(sim[k == i].mean() / 1e3), 2) for i in range(10)],
                coal_real_GW=[round(float(real[k == i].mean() / 1e3), 2) for i in range(10)])


def run_one(spec):
    year, name, kw = spec
    assert year in (2019, 2021), 'dev years only'
    import check_ercot_dispatch as C
    from gridsim.dispatch import dispatch
    y = C.real_inputs(year)
    t0 = time.time()
    r = dispatch(C.FLEET, y.d, wind_MW=y.ng_WND, solar_MW=y.ng_SUN, imports_MW=-y.ti, hydro_MW=y.ng_WAT,
                 fixed_MW={'nuclear': y.ng_NUC}, method='milp', **kw)
    wall = time.time() - t0
    fr = r.frame()
    fr['co2_campd_units_t'] = r.co2_t[:, [c['tech'] not in ('biomass', 'other') for c in r.cf.clusters]].sum(1)
    os.makedirs(OUT, exist_ok=True)
    fr.to_parquet(f"{OUT}/coal_{year}_{name}.parquet")
    uri = (fr.index >= pd.Timestamp(URI[0], tz='UTC')) & (fr.index < pd.Timestamp(URI[1], tz='UTC'))
    rec = dict(year=year, run=name, theta=(r.coal_model or {}).get('theta'), wall_s=round(wall, 1),
               days_resolved_without_history=int(getattr(r, 'n_days_relaxed', 0) or 0))
    for lab, m in (('all', np.ones(len(fr), bool)), ('no_uri', ~uri)):
        d = {}
        for f in FUELS:
            sim = fr.get('MW_' + f, pd.Series(0.0, index=fr.index)).values[m]
            real = y['ng_' + f].values[m]
            d[f] = dict(sim_TWh=float(sim.sum() / 1e6), real_TWh=float(real.sum() / 1e6),
                        err_pct=float(100 * (sim.sum() - real.sum()) / max(real.sum(), 1)),
                        hourly_corr=float(np.corrcoef(sim, real)[0, 1]) if sim.std() > 0 and real.std() > 0 else None)
        d['shed_GWh'] = float(fr.shed_MW.values[m].sum() / 1e3)
        d['coal_by_net_load_decile'] = deciles(fr, y, m)
        p = fr['price_$_per_MWh'].values[m]
        dam = C.load_prices(year, fr.index)
        if dam is not None:
            dm = dam[m]
            ok = np.isfinite(dm)
            d['price'] = dict(sim_mean=float(p.mean()), sim_median=float(np.median(p)),
                              dam_mean=float(dm[ok].mean()), dam_median=float(np.median(dm[ok])),
                              mae=float(np.abs(p[ok] - dm[ok]).mean()),
                              corr=float(np.corrcoef(p[ok], dm[ok])[0, 1]), n=int(ok.sum()))
        else:
            d['price'] = dict(sim_mean=float(p.mean()), sim_median=float(np.median(p)))
        rec[lab] = d
    mon = pd.DataFrame({'s': fr.MW_COL.values, 'r': y.ng_COL.values}, index=fr.index).resample('MS').sum() / 1e6
    rec['coal_monthly_TWh'] = dict(sim=[round(float(v), 3) for v in mon.s], real=[round(float(v), 3) for v in mon.r])
    rec['coal_monthly_err_pct'] = [round(float(100 * (a - b) / b), 1) for a, b in zip(mon.s, mon.r)]
    co2 = C.campd_co2(year)
    if co2 is not None:
        rec['co2'] = dict(sim_Mt=float(fr.co2_campd_units_t.sum() / 1e6), campd_Mt=co2['co2_Mt'],
                          err_pct=float(100 * (fr.co2_campd_units_t.sum() / 1e6 - co2['co2_Mt']) / co2['co2_Mt']))
    E = fr.inertia_MWs.values / 1e3
    rec['inertia'] = dict(min_GWs=float(E.min()), hours_below_150=int((E < 150).sum()),
                          p50_GWs=float(np.median(E)), reported=INERTIA_2019 if year == 2019 else None)
    return rec


def identity():
    """1.4 changes only dispatch with coal units: generate_states and the market layer equal 1.3's; dispatch with
    coal=False under 1.4 equals 1.1 (a synthetic fleet with coal, merit and LP, 3 days)."""
    from gridsim import generator, market
    from gridsim.dispatch import dispatch
    a = generator.generate_states(40, seed=4, version='1.3')
    b = generator.generate_states(40, seed=4, version='1.4')
    states_same = a[0] == b[0] and a[1] == b[1] and a[2].equals(b[2])
    t = pd.date_range('2019-07-01', periods=72, freq='h', tz='UTC')
    market_same = bool(np.array_equal(market.rt_scarcity(t, seed=3, version='1.3'),
                                      market.rt_scarcity(t, seed=3, version='1.4'))
                       and np.array_equal(market.expected(t, version='1.3'), market.expected(t, version='1.4')))
    fl = generator.generate_fleet(seed=11, region='ERCO')
    n_coal = int((fl.tech == 'coal_steam').sum())
    hrs = np.arange(len(t))
    dem = pd.Series(0.5 * float(fl.pmax_MW.sum()) * (0.8 + 0.2 * np.sin(2 * np.pi * hrs / 24)), index=t)
    same, moved = True, False
    for method in ('merit', 'lp'):
        r1 = dispatch(fl, dem, method=method, version='1.1')
        r0 = dispatch(fl, dem, method=method, version='1.4', coal=False)
        r4 = dispatch(fl, dem, method=method, version='1.4')
        same &= bool(np.array_equal(r1.p, r0.p) and np.array_equal(r1.price, r0.price))
        moved |= not np.array_equal(r1.p, r4.p)
    return dict(states_1_4_equal_1_3=bool(states_same), market_1_4_equal_1_3=bool(market_same),
                dispatch_coal_off_equals_1_1=bool(same), synthetic_fleet_coal_units=n_coal,
                dispatch_1_4_moves_coal_fleet=bool(moved))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--runs')
    a = ap.parse_args(argv)
    years = dev_years()
    specs = run_specs(years)
    if a.runs:
        keep = set(a.runs.split(','))
        specs = [s for s in specs if s[1] in keep]
    t0 = time.time()
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as p:
            rows = p.map(run_one, specs, chunksize=1)
    else:
        rows = [run_one(s) for s in specs]
    runs = {f"{r['year']}_{r['run']}": r for r in rows}
    table = {}
    for k, r in runs.items():
        table[k] = {f'{f}_{lab}_err_pct': round(r[lab][f]['err_pct'], 1) for f in ('COL', 'NG') for lab in ('all', 'no_uri')}
        print(k, table[k], flush=True)
    within = {k: bool(all(abs(v) <= TARGET_PCT for v in t.values())) for k, t in table.items() if '1.4' in k}
    fit = json.load(open(__import__('gridsim.fleet', fromlist=['COAL_FILE']).COAL_FILE))
    out = dict(
        what='ERCOT annual coal and gas generation, GridSim physics 1.1 vs 1.4, MILP, dev years %s only' % years,
        target=f'|coal error| and |gas error| <= {TARGET_PCT:.0f} % per dev year, with and without Uri',
        uri_utc=list(URI), theta=fit['params']['theta'], theta_by_year={k: v['theta'] for k, v in fit['by_year'].items()},
        errors_pct=table, within_target_1_4=within, runs=runs, identity=identity(), wall_s=round(time.time() - t0, 1))
    json.dump(out, open(OUT_JSON, 'w'), indent=1)
    print(json.dumps(dict(within_target_1_4=within, identity=out['identity']), indent=1))


if __name__ == '__main__':
    main()
