"""Fit GridSim physics 1.5's scarcity pricing (an ORDC price adder in dispatch) on the DEV years only (2019, 2021).

The gap (measured first, physics 1.4, MILP, full dev years, against ERCOT's day-ahead HB_HUBAVG price, which is what
checks/check_ercot_dispatch.py and checks/coal_commitment.json compare the dispatch price with): the dispatch never
prices above $1,000/MWh (maximum $276 in 2019 and $321 in 2021), against 35 real hours in 2019 and 3 in 2021 without
Winter Storm Uri (160 with it); hours above $200 are 32 / 55 / 17 against 119 / 214 / 39 (2019 / 2021 / 2021 without
Uri). The only scarcity term is a 3-block reserve shortage curve inside the optimisation ($250, $1,500, $5,000 per MW
short), and the expected-outage fleet seldom reaches it.

Physics 1.5 (dispatch, opt-in) prices scarcity the way ERCOT did from 2014 until real-time co-optimisation in
Dec 2025: an operating reserve demand curve (ORDC) adder on top of the energy price, computed from each hour's reserve
after the dispatch, not co-optimised with it. BatteryPilot's price simulator has the same curve (fitted there on its
own reserve definition, mu -4,000 MW, sigma 5,000 MW); the form is copied here, not imported:

    adder = max(VOLL - lambda, 0) x LOLP(R - X),   LOLP(x) = 1 - Phi((x - mu) / sigma) for x > 0, 1 for x <= 0

    LOLP(x) = 1 - Phi((x - mu - S(t) sigma) / sigma)   with S(t) ERCOT's rightward shifts of the curve

lambda = the dispatch's energy price (1.4's price), VOLL = $9,000 (ERCOT's cap in 2019-2021), X = 2,000 MW (ERCOT's
minimum contingency level in 2019-2021). S(t) = 0 until 1 Mar 2019, 0.25 from then and 0.5 from 1 Mar 2020: the
PUCT's two 0.25-standard-deviation shifts (Project 48551; ERCOT OBDRR011, approved 12 Feb 2019). X, VOLL and S are
protocol values, not fitted. R = the dispatched reserve (gridsim.dispatch.ordc_reserve): 'available' counts every
available unit's headroom (no commitment, as BatteryPilot's reserve); 'online_quickstart' counts committed units'
headroom plus uncommitted quick-start units (gas turbines, engines, oil), as ERCOT splits it; both add hydro and
storage headroom. Unforecast outages and forecast misses enter through LOLP: sigma is the spread of the change in
reserve the dispatch cannot see. Only mu and sigma are fitted. Quantities do not depend on them, so one MILP run per
dev year gives lambda and R, and the fit is a grid search on those arrays. For comparison each reserve definition is
also fitted without S (one curve for both years).

Fit: mu on -6,000..6,000 MW and sigma on 250..10,000 MW (250 MW steps), for each reserve definition; the loss is the
sum over the targets (hours above $1,000 and above $200 of ERCOT's day-ahead HB_HUBAVG price) of
log((sim + 5) / (real + 5))^2, Winter Storm Uri (2021-02-08 to 2021-02-24 UTC) excluded (its outages are frozen gas
supply, not in the fleet model, and EIA-930 demand in it is served load). Per dev year, and pooled over both (the sum
of both years' losses: what ships). Out of sample: each year's fit scored on the other year. The reserve definition
that ships is the one with the lower pooled loss whose cross-year scores are not worse.

Data: EIA-930 ERCO hourly inputs, the ERCOT fleet and ERCOT DAM HB_HUBAVG prices of the dev years only (the
training-input years 2018, 2020 and 2022, the exam years 2023-2025 and the reserve 2026 are never read).

Writes gridsim/gridsim/data/scarcity_v1_5.json and the hourly arrays to $ML_RATCHET_GRID/checks/out/scarcity_fit_<year>.parquet.
usage: python shared/grid/checks/fit_scarcity.py [--jobs N] [--reuse]
       (two MILP dev years, ~10-15 min each on one core; --reuse reads the saved hourly arrays instead of re-running)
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
OUT_JSON = f"{GRID_CODE}/gridsim/gridsim/data/scarcity_v1_5.json"
OUT = f"{GRID_ROOT}/checks/out"
URI = ('2021-02-08', '2021-02-24')              # Winter Storm Uri, UTC (as the other dev-year checks)
X_MW = 2000.0                                   # ERCOT minimum contingency level 2019-2021 (Nodal Protocols 6.5.7.3)
VOLL = 9000.0                                   # ERCOT system-wide offer cap 2019-2021 ($/MWh); dispatch's default voll
KINDS = ('available', 'online_quickstart')
SHIFT_SD = [['2019-03-01T00:00:00-06:00', 0.25], ['2020-03-01T00:00:00-06:00', 0.5]]   # OBDRR011, Central time
MU = np.arange(-6000.0, 6000.0 + 1, 250.0)
SIGMA = np.arange(250.0, 10000.0 + 1, 250.0)
TARGETS = (('h1000', 1000.0), ('h200', 200.0))
C_COUNT = 5.0                                   # smoothing of the count ratio (as BatteryPilot's calibration loss)
PROBE = dict(mu_MW=0.0, sigma_MW=1000.0, X_MW=X_MW, shift_sd=SHIFT_SD)   # any values: quantities and lambda do
                                                                           # not depend on them


def dev_years():
    import griddata as gd
    dev = [int(y) for y in gd.splits()['time']['dev']]
    assert dev == [2019, 2021], dev
    return dev


def uri_mask(index):
    return (index >= pd.Timestamp(URI[0], tz='UTC')) & (index < pd.Timestamp(URI[1], tz='UTC'))


def run_year(year):
    """MILP dispatch of a dev year under 1.5 (observed nuclear, EIA-923 fuel prices, expected outages, as
    check_coal_commitment.py): energy price and both reserve definitions per hour."""
    assert year in (2019, 2021), 'dev years only'
    import check_ercot_dispatch as C
    from gridsim.dispatch import dispatch, ordc_reserve
    y = C.real_inputs(year)
    t0 = time.time()
    r = dispatch(C.FLEET, y.d, wind_MW=y.ng_WND, solar_MW=y.ng_SUN, imports_MW=-y.ti, hydro_MW=y.ng_WAT,
                 fixed_MW={'nuclear': y.ng_NUC}, method='milp', version='1.5',
                 scarcity=dict(PROBE, reserve=KINDS[0]))
    cf = r.cf
    pe = cf.pmax[None, :] * r.derate
    hcap = cf.capacity_of(cf.hydro, r.times)
    Pst = cf.capacity_of(cf.storage, r.times) if len(cf.storage) else np.zeros(len(r.times))
    f = pd.DataFrame(index=r.times)
    f['energy_price'] = r.energy_price
    for k in KINDS:
        f[f'R_{k}'] = ordc_reserve(cf, r.u, r.p, r.navail, pe, r.hydro, hcap, r.dis, r.ch, Pst, kind=k)
    f['dam'] = C.load_prices(year, r.times)
    f['net_load_MW'] = r.demand - r.imports - r.fixed_total - r.wind_avail - r.solar_avail
    os.makedirs(OUT, exist_ok=True)
    f.to_parquet(f"{OUT}/scarcity_fit_{year}.parquet")
    print(year, 'MILP done', round(time.time() - t0), 's', flush=True)
    return year, round(time.time() - t0, 1)


def counts(price, real, mask):
    p, q = price[mask], real[mask]
    return {k: (int((p > v).sum()), int((q > v).sum())) for k, v in TARGETS}


def shift_of(f, use_shift):
    from gridsim.dispatch import ordc_shift
    return ordc_shift(f.index, dict(shift_sd=SHIFT_SD)) if use_shift else np.zeros(len(f))


def loss_grid(f, kind, mask, use_shift=True):
    """Loss of every (mu, sigma) on the grid for one year: (len(MU), len(SIGMA))."""
    from scipy.special import ndtr
    lam = f.energy_price.values[mask]
    R = f[f'R_{kind}'].values[mask]
    S = shift_of(f, use_shift)[mask]
    real = f.dam.values[mask]
    x = R - X_MW
    L = np.zeros((len(MU), len(SIGMA)))
    head = np.maximum(VOLL - lam, 0.0)
    for i, mu in enumerate(MU):
        z = (x[None, :] - mu - S[None, :] * SIGMA[:, None]) / SIGMA[:, None]     # (sigma, hours)
        lolp = np.where(x[None, :] <= 0, 1.0, 1.0 - ndtr(z))
        p = lam[None, :] + head[None, :] * lolp
        for _, v in TARGETS:
            s = (p > v).sum(1)
            r_ = (real > v).sum()
            L[i] += np.log((s + C_COUNT) / (r_ + C_COUNT)) ** 2
    return L


def best(L):
    i, j = np.unravel_index(np.argmin(L), L.shape)
    return float(MU[i]), float(SIGMA[j]), float(L[i, j])


def score(f, kind, mu, sigma, mask, use_shift=True):
    from gridsim.dispatch import ordc_adder
    p = f.energy_price.values + ordc_adder(f[f'R_{kind}'].values, f.energy_price.values,
                                           dict(mu_MW=mu, sigma_MW=sigma, X_MW=X_MW), VOLL,
                                           shift=shift_of(f, use_shift))
    real = f.dam.values
    ok = mask & np.isfinite(real)
    c = counts(p, real, ok)
    out = {f'{k}_sim': c[k][0] for k in c}
    out.update({f'{k}_real': c[k][1] for k in c})
    out['loss'] = float(sum(np.log((c[k][0] + C_COUNT) / (c[k][1] + C_COUNT)) ** 2 for k in c))
    out['corr'] = float(np.corrcoef(p[ok], real[ok])[0, 1])
    out['mean_sim'] = float(p[ok].mean())
    out['mean_real'] = float(real[ok].mean())
    return out


def fit_kind(F, M, years, kind, use_shift):
    Ly = {y: loss_grid(F[y], kind, M[y], use_shift) for y in years}
    pooled = best(sum(Ly.values()))
    by_year = {str(y): best(Ly[y]) for y in years}
    rec = dict(pooled=dict(mu_MW=pooled[0], sigma_MW=pooled[1], loss=pooled[2],
                           score={str(y): score(F[y], kind, pooled[0], pooled[1], M[y], use_shift) for y in years}),
               by_year={k: dict(mu_MW=v[0], sigma_MW=v[1], loss=v[2],
                                score=score(F[int(k)], kind, v[0], v[1], M[int(k)], use_shift))
                        for k, v in by_year.items()})
    rec['cross_year'] = {}
    for ya in years:
        for yb in years:
            if ya != yb:
                mu, sg = by_year[str(ya)][:2]
                rec['cross_year'][f'fit{ya}_on{yb}'] = dict(mu_MW=mu, sigma_MW=sg,
                                                            **score(F[yb], kind, mu, sg, M[yb], use_shift))
    rec['cross_year_loss'] = float(sum(v['loss'] for v in rec['cross_year'].values()))
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--reuse', action='store_true')
    a = ap.parse_args(argv)
    t0 = time.time()
    years = dev_years()
    walls = {}
    if not a.reuse:
        if a.jobs > 1:
            from multiprocessing import Pool
            with Pool(min(a.jobs, len(years))) as p:
                walls = dict(p.map(run_year, years, chunksize=1))
        else:
            walls = dict(run_year(y) for y in years)
    F = {y: pd.read_parquet(f"{OUT}/scarcity_fit_{y}.parquet") for y in years}
    M = {y: (~uri_mask(F[y].index)) & np.isfinite(F[y].dam.values) for y in years}
    res, res_noshift = {}, {}
    for kind in KINDS:
        res[kind] = fit_kind(F, M, years, kind, True)
        res_noshift[kind] = fit_kind(F, M, years, kind, False)
        for lab, r in (('shift', res[kind]), ('no shift', res_noshift[kind])):
            print(kind, lab, json.dumps({k: r[k] for k in ('pooled', 'by_year')}, default=float), flush=True)
            print('  cross', json.dumps(r['cross_year'], default=float), flush=True)
    pick = min(KINDS, key=lambda k: (res[k]['pooled']['loss'], res[k]['cross_year_loss']))
    if res[pick]['cross_year_loss'] > min(r['cross_year_loss'] for r in res.values()) + 1e-9:
        pick = min(KINDS, key=lambda k: res[k]['cross_year_loss'])
    ch = res[pick]
    out = dict(
        version='1.5', fitted=time.strftime('%Y-%m-%d'),
        fitted_on=('ERCOT day-ahead HB_HUBAVG prices and EIA-930 ERCO hourly inputs of the dev years %s only '
                   '(splits.json), Winter Storm Uri (%s to %s UTC) excluded; training-input, exam and reserve years '
                   'unused' % (years, URI[0], URI[1])),
        script='shared/grid/checks/fit_scarcity.py',
        model=('price = lambda + max(VOLL - lambda, 0) x LOLP(R - X); LOLP(x) = 1 - Phi((x - mu - S sigma) / sigma) '
               'for x > 0, 1 for x <= 0; S = ERCOT\'s shifts (shift_sd); R = dispatched reserve (dispatch.ordc_reserve, kind "reserve"); computed after the '
               'dispatch (not co-optimised), as ERCOT\'s ORDC until Dec 2025; quantities unchanged'),
        params=dict(mu_MW=ch['pooled']['mu_MW'], sigma_MW=ch['pooled']['sigma_MW'], X_MW=X_MW, reserve=pick,
                    shift_sd=SHIFT_SD),
        fit=dict(loss='sum over {hours above $1,000, hours above $200} of log((sim + 5) / (real + 5))^2, per year; '
                      'pooled = sum of the two years', grid_mu_MW=[float(MU[0]), float(MU[-1]), 250.0],
                 grid_sigma_MW=[float(SIGMA[0]), float(SIGMA[-1]), 250.0], voll=VOLL, X_MW=X_MW,
                 method='milp (relaxed pricing), observed nuclear, EIA-923 fuel prices, expected outages, physics 1.4 '
                        'quantities'),
        by_reserve_definition=res,
        without_shift=res_noshift,
        by_year={k: dict(v, reserve=pick) for k, v in ch['by_year'].items()},
        cross_year=ch['cross_year'],
        notes=['X, VOLL and the shift schedule are ERCOT protocol values for 2019-2021, not fitted. From 2022 the '
               'PUCT changed the ORDC again (higher X, lower cap); those rules are not in the schedule, so a year after '
               '2021 is priced with the 2020-2021 curve.',
               'The adder does not change quantities, so the fit is exact on one MILP run per year.',
               'BatteryPilot (models/batterypilot/training/pricesim.py) has the same curve on its own reserve '
               '(available thermal capacity minus output, no commitment): mu -4,000 MW, sigma 5,000 MW fitted to RT '
               'statistics. Copied as an idea; nothing is imported from models/.'],
        wall_s=dict(walls, total=round(time.time() - t0, 1)))
    json.dump(out, open(OUT_JSON, 'w'), indent=1, default=float)
    print('ships', out['params'], flush=True)


if __name__ == '__main__':
    main()
