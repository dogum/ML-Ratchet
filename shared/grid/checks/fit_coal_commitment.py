"""Fit GridSim physics 1.4's coal commitment on the DEV years only (2019, 2021 of splits.json).

The gap (checks/coal_commitment.json, 'before'): under 1.1 GridSim's ERCOT coal output is off by year. The economic
configuration makes coal -50 % in 2019 and -7 % in 2021 against EIA-930; 1.1's 'calibrated' configuration (coal
must-run plus a -5.73 $/MWh coal adder fitted on 2019) makes it +7 % in 2019 and +18 % in 2021. The cause: GridSim
offers coal at its delivered coal price, so coal follows the gas price (Henry Hub 2.56 $/MMBtu in 2019, 3.89 in 2021).
Real ERCOT coal does not. By net-load decile it is the same in both years (2019: 5.5 GW in the lowest decile to
12.7 GW in the highest; 2021: 5.0 to 11.3 GW), although delivered gas doubled.

Physics 1.4 (dispatch, opt-in): coal_steam units
  1. are self-committed whenever available (must-run at pmin; US coal plants self-schedule);
  2. offer at theta x the capacity-weighted delivered gas price of the fleet's gas units that day, times their own
     heat-rate curve, plus VOM (an opportunity-cost offer: fuel under take-or-pay contracts and stockpile limits is
     priced against what gas would cost, not at its book cost). Fuel use, fuel cost and CO2 still use the coal price;
  3. make at least pmin x their expected availability when committed (not pmin in hours a unit is on outage);
  4. are unavailable in a year if EIA-860 reports them out of service (OS or OA) at the end of both that year and the
     year before (J T Deely 1 and 2, 840 MW, ERCOT: OS 2018-2022, no CAMPD output in 2019 or 2021).
Only theta is fitted. The out-of-service table is a fleet input (like the fleet's online and retirement dates, from
the same EIA-860 tables); nothing is fitted to it.

Fit: theta scanned on a grid with the LP dispatch (the 'economic' configuration: observed nuclear, EIA-923 fuel
prices, expected outages; LP gave the same annual coal as the MILP under 1.1's calibrated configuration: +6.8 % and
+17.7 % both ways), full years, Winter Storm Uri (2021-02-08 to 2021-02-24 UTC) excluded. theta for each dev year is
the zero of its annual coal error (linear interpolation on the grid); the shipped theta is the zero of the pooled
error (both dev years' coal TWh summed). Out of sample: each year's theta scored on the other year.

Data: EIA-930 ERCO hourly (demand, wind, solar, hydro, nuclear, interchange; COL and NG are the targets) and the
ERCOT fleet, dev years only (the exam years 2023-2025, the reserve 2026 and the training-input years 2018, 2020 and
2022 are never read for any target). EIA-860 status (PUDL out_eia__yearly_generators) for the out-of-service table.

Writes gridsim/gridsim/data/coal_commitment_v1_4.json.
usage: python shared/grid/checks/fit_coal_commitment.py [--jobs N] [--grid 0.50,0.52,...]
       (needs proc/eia930/ba/ERCO.parquet, proc/fleet/fleet_ERCO.parquet, the fuel price tables and raw/pudl;
       ~3 min per LP year on one core; 10 runs)
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GRID_CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
GRID_ROOT = os.environ.get('ML_RATCHET_GRID') or GRID_CODE
sys.path.insert(0, f"{GRID_CODE}/gridsim")
sys.path.insert(0, GRID_CODE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = f"{GRID_CODE}/gridsim/gridsim/data/coal_commitment_v1_4.json"
PUDL_GEN = f"{GRID_ROOT}/data/raw/pudl/out_eia__yearly_generators.parquet"
URI = ('2021-02-08', '2021-02-24')              # Winter Storm Uri, UTC (as checks/check_rt_scarcity.py)
GRID = (0.50, 0.52, 0.54, 0.56, 0.58)
COAL_TECH = ('Conventional Steam Coal', 'Coal Integrated Gasification Combined Cycle')   # fleet tech coal_steam
IDLE = ('OS', 'OA')       # EIA-860: out of service, not expected to return within the next calendar year / will return
BASE = dict(self_commit=True, pmin_availability=True)


def dev_years():
    import griddata as gd
    dev = [int(y) for y in gd.splits()['time']['dev']]
    assert dev == [2019, 2021], dev
    return dev


def last_status_year():
    """EIA-860 status is read only for years before the exam period (as 1.1's outage defaults: sources describing
    years before 2023), so nothing from the exam or reserve years enters the table."""
    import griddata as gd
    return min(int(y) for y in gd.splits()['time']['exam']) - 1


def out_of_service_table(path=PUDL_GEN, last_year=None):
    """{unit id 'plant_generator': [years]} for US coal generators that EIA-860 reports OS or OA at the end of both
    year y-1 and year y, for report years up to last_year (default: the year before the exam years). A fleet input
    (generator status), not a target."""
    last_year = last_status_year() if last_year is None else int(last_year)
    g = pd.read_parquet(path, columns=['plant_id_eia', 'generator_id', 'report_date', 'operational_status_code',
                                       'technology_description'])
    g = g[g.technology_description.isin(COAL_TECH)].copy()
    g['year'] = pd.to_datetime(g.report_date).dt.year
    g = g[g.year <= last_year]
    g['uid'] = g.plant_id_eia.astype(int).astype(str) + '_' + g.generator_id.astype(str)
    st = g.drop_duplicates(['uid', 'year']).set_index(['uid', 'year']).operational_status_code
    out = {}
    for uid, s in st.groupby(level=0):
        s = s.droplevel(0)
        yrs = [int(y) for y in s.index if s.get(y) in IDLE and s.get(y - 1) in IDLE]
        if yrs:
            out[uid] = yrs
    return dict(sorted(out.items()))


def run_one(args):
    """One LP year at one theta: annual coal and gas (TWh) sim vs EIA-930, all hours and without Uri."""
    year, theta, oos, method = args
    import check_ercot_dispatch as C
    from gridsim.dispatch import dispatch
    assert year in (2019, 2021), 'dev years only'
    y = C.real_inputs(year)
    t0 = time.time()
    r = dispatch(C.FLEET, y.d, wind_MW=y.ng_WND, solar_MW=y.ng_SUN, imports_MW=-y.ti, hydro_MW=y.ng_WAT,
                 fixed_MW={'nuclear': y.ng_NUC}, method=method,
                 coal=dict(BASE, theta=float(theta), out_of_service=oos))
    fr = r.frame()
    uri = (fr.index >= pd.Timestamp(URI[0], tz='UTC')) & (fr.index < pd.Timestamp(URI[1], tz='UTC'))
    rec = dict(year=year, theta=float(theta), method=method, wall_s=round(time.time() - t0, 1))
    for lab, m in (('all', np.ones(len(fr), bool)), ('no_uri', ~uri)):
        for f in ('COL', 'NG'):
            sim, real = float(fr['MW_' + f].values[m].sum() / 1e6), float(y['ng_' + f].values[m].sum() / 1e6)
            rec[f'{f}_{lab}'] = dict(sim_TWh=sim, real_TWh=real, err_pct=100 * (sim - real) / real)
    return rec


def root(thetas, errs):
    """theta where the (decreasing) error crosses zero, by linear interpolation on the grid."""
    t, e = np.asarray(thetas, float), np.asarray(errs, float)
    o = np.argsort(e)
    if not (e.min() <= 0 <= e.max()):
        raise RuntimeError(f'coal error does not change sign on the grid {t.tolist()}: {e.round(2).tolist()}')
    return float(np.interp(0.0, e[o], t[o]))


def at(thetas, vals, th):
    return float(np.interp(th, np.asarray(thetas, float), np.asarray(vals, float)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--grid', default=','.join(str(x) for x in GRID))
    ap.add_argument('--method', default='lp')
    a = ap.parse_args(argv)
    years = dev_years()
    grid = [float(x) for x in a.grid.split(',')]
    oos = out_of_service_table()
    tasks = [(y, th, oos, a.method) for y in years for th in grid]
    t0 = time.time()
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as p:
            rows = p.map(run_one, tasks, chunksize=1)
    else:
        rows = [run_one(t) for t in tasks]
    for r in rows:
        print(r['year'], r['theta'], 'coal %+.1f %% (no Uri %+.1f %%), gas %+.1f %% (no Uri %+.1f %%)' % (
            r['COL_all']['err_pct'], r['COL_no_uri']['err_pct'], r['NG_all']['err_pct'], r['NG_no_uri']['err_pct']),
            flush=True)

    def series(y, key, lab='no_uri', what='err_pct'):
        rr = sorted((r for r in rows if r['year'] == y), key=lambda r: r['theta'])
        return [r['theta'] for r in rr], [r[f'{key}_{lab}'][what] for r in rr]

    by_year = {}
    for y in years:
        th, e = series(y, 'COL')
        t = root(th, e)
        by_year[str(y)] = dict(theta=t, gas_err_pct_no_uri=at(*series(y, 'NG'), t),
                               coal_err_pct_all=at(*series(y, 'COL', 'all'), t),
                               gas_err_pct_all=at(*series(y, 'NG', 'all'), t))
    # pooled: zero of the summed coal error over both dev years (Uri excluded)
    th = sorted(set(r['theta'] for r in rows))
    pooled_err = []
    for x in th:
        rr = [r for r in rows if r['theta'] == x]
        sim = sum(r['COL_no_uri']['sim_TWh'] for r in rr)
        real = sum(r['COL_no_uri']['real_TWh'] for r in rr)
        pooled_err.append(100 * (sim - real) / real)
    theta = round(root(th, pooled_err), 3)
    scored = {str(y): dict(coal_err_pct_no_uri=at(*series(y, 'COL'), theta), gas_err_pct_no_uri=at(*series(y, 'NG'), theta),
                           coal_err_pct_all=at(*series(y, 'COL', 'all'), theta),
                           gas_err_pct_all=at(*series(y, 'NG', 'all'), theta)) for y in years}
    cross = {}
    for fy in years:
        for sy in years:
            if fy != sy:
                tf = by_year[str(fy)]['theta']
                cross[f'fit_{fy}_scored_on_{sy}'] = dict(
                    theta=tf, coal_err_pct_no_uri=at(*series(sy, 'COL'), tf), gas_err_pct_no_uri=at(*series(sy, 'NG'), tf),
                    coal_err_pct_all=at(*series(sy, 'COL', 'all'), tf), gas_err_pct_all=at(*series(sy, 'NG', 'all'), tf))
    ercot_oos = {k: v for k, v in oos.items() if k in set(pd.read_parquet(
        f"{GRID_ROOT}/data/proc/fleet/fleet_ERCO.parquet", columns=['id']).id.astype(str))}
    out = dict(
        version='1.4', fitted=time.strftime('%Y-%m-%d'),
        fitted_on=f'EIA-930 ERCO hourly coal and gas generation of the dev years {years} only (splits.json), Winter '
                  f'Storm Uri ({URI[0]} to {URI[1]} UTC) excluded; training-input, exam and reserve years unused',
        script='shared/grid/checks/fit_coal_commitment.py',
        model='coal_steam: self-committed when available; offer = heat-rate curve x theta x capacity-weighted '
              'delivered gas price of the fleet\'s gas units (that day) + VOM; committed minimum = pmin x expected '
              'availability; EIA-860 OS/OA at the end of years y-1 and y -> unavailable in y. Fuel use, fuel cost '
              'and CO2 at the coal price.',
        params=dict(theta=theta, **BASE, out_of_service=oos),
        fit=dict(method=a.method, configuration='economic (observed nuclear fixed, EIA-923 fuel prices, expected '
                                                'outages)', grid=grid, pooled_coal_err_pct_no_uri=pooled_err,
                 theta_pooled_unrounded=root(th, pooled_err), at_theta=scored),
        by_year=by_year, cross_year=cross, scan=rows,
        out_of_service_in_ercot_fleet=ercot_oos,
        sources=dict(targets='EIA-930 BALANCE, ERCO, COL and NG net generation, 2019 and 2021',
                     status='EIA-860 operational_status_code via PUDL out_eia__yearly_generators (codes OS, OA), '
                            f'report years up to {last_status_year()} only (before the exam years)',
                     gas_price='GridSim fuel_prices_daily: EIA-923 delivered gas, plant-level else state monthly, '
                               'moved daily with Henry Hub'),
        notes=['theta is behavioural, not a measured cost: it says ERCOT coal offered as if its fuel cost '
               '%.2f x delivered gas. EIA-923 withholds delivered coal costs for most ERCOT coal plants (the '
               'merchant ones), so the plants\' real fuel prices cannot be used instead.' % theta,
               'Gibbons Creek (470 MW) made nothing in 2019 but EIA-860 reported it operating until it retired on '
               '2019-10-01, so the status rule cannot catch it (about 2 TWh of simulated 2019 coal).',
               'Fit with the LP dispatch for speed; checks/check_coal_commitment.py scores the shipped theta with the '
               'MILP.'],
        wall_s=round(time.time() - t0, 1))
    json.dump(out, open(OUT, 'w'), indent=1)
    print(json.dumps(dict(theta=theta, by_year=by_year, cross_year=cross, at_theta=scored), indent=1))
    return out


if __name__ == '__main__':
    main()
