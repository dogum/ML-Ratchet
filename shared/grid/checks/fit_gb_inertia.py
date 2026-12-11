"""Fit GridSim physics 1.3's GB inertia level on the DEV years only (2019, 2021 of splits.json).

GridSim's GB states (generate_states) commit about 30 % too little inertia per MW of demand: at a matched
non-synchronous share s they sit at 0.67-0.72 of NESO's outturn (LawFinder v1.0 found it on the exam;
check_gb_inertia.py measures it on dev). Physics 1.3 rescales the inertia of each GB state to NESO's dev-year level
at the state's own demand D and s, the way GridPulse's wrapper does (models/gridpulse/training/gpsim.py), with a law
instead of a draw from the data so GridSim stays data-free:

    E / D = a - b s,   times exp(sigma z), z standard normal (the scatter of NESO's half hours around the law)

Data: NESO outturn inertia (GVA s) per settlement period and the NESO historic generation mix of the same half hour,
dev years only (the exam years 2023-2025 and the reserve year 2026 are dropped on load and never read further).
    D = GENERATION (MW; all parts: transmission and embedded wind, solar, imports, storage, gas, nuclear, ...)
    s = (WIND + WIND_EMB + SOLAR + IMPORTS) / GENERATION   (LawFinder's definition: the part of D no synchronous
        machine serves; GridSim's ibr_share means the same: generate_states commits synchronous units for D (1 - s))
Fit: ordinary least squares of E/D on s, pooled over the two dev years; sigma = standard deviation of
log(E/D / law). Also by year, and each year's fit scored on the other year (the only out-of-sample check that
stays inside dev).

Writes gridsim/gridsim/data/gb_inertia_v1_3.json.
usage: python shared/grid/checks/fit_gb_inertia.py      (needs proc/frequency/GB/inertia.parquet and genmix.parquet:
       `mlratchet data grid`, or `scripts/neso_fetch.py inertia` and `genmix` then finalize's two tables)
"""
import json
import os
import sys
import time

import numpy as np

GRID_CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, f"{GRID_CODE}/gridsim")
sys.path.insert(0, GRID_CODE)
OUT = f"{GRID_CODE}/gridsim/gridsim/data/gb_inertia_v1_3.json"
BIN = 0.05


def dev_half_hours():
    """NESO dev-year half hours: DataFrame with D (MW), s, E (MW s), k = E/D (s), year. Dev years only."""
    import griddata as gd
    dev = list(gd.splits()['time']['dev'])
    assert dev == [2019, 2021], dev
    ine = gd.gb_inertia()
    ine = ine[ine.time_utc.dt.year.isin(dev)].set_index('time_utc')
    mix = gd.gb_genmix()
    mix = mix[mix.time_utc.dt.year.isin(dev)].set_index('time_utc')
    j = ine.join(mix, how='inner')
    j = j[(j.GENERATION > 0) & (j.inertia_outturn_GVAs > 0)].dropna(
        subset=['inertia_outturn_GVAs', 'GENERATION', 'WIND', 'WIND_EMB', 'SOLAR', 'IMPORTS'])
    out = j.assign(D=j.GENERATION.astype(float), E=j.inertia_outturn_GVAs.astype(float) * 1e3,
                   s=((j.WIND + j.WIND_EMB + j.SOLAR + j.IMPORTS) / j.GENERATION).astype(float),
                   year=j.index.year)[['D', 'E', 's', 'year']]
    out['k'] = out.E / out.D
    assert set(out.year.unique()) <= set(dev)
    return out


def fit(d):
    A = np.c_[np.ones(len(d)), d.s.values]
    c, *_ = np.linalg.lstsq(A, d.k.values, rcond=None)
    a, b = float(c[0]), float(-c[1])
    lr = np.log(d.k.values / (a - b * d.s.values))
    return dict(a_s=a, b_s=b, sigma_log=float(lr.std()), n=int(len(d)))


def score(p, d):
    """Law vs real E/D on half hours d: median ratio, median bias, MdAPE (%)."""
    pred = p['a_s'] - p['b_s'] * d.s.values
    r = pred / d.k.values
    return dict(n=int(len(d)), median_ratio=float(np.median(pred) / np.median(d.k.values)),
                bias_median_pct=float(100 * np.median(r - 1)), mdape_pct=float(100 * np.median(np.abs(r - 1))))


def main():
    d = dev_half_hours()
    p = fit(d)
    years = sorted(int(y) for y in d.year.unique())
    by_year = {y: dict(fit(d[d.year == y]), **{'median_k_s': float(d.k[d.year == y].median()),
                                               'median_D_MW': float(d.D[d.year == y].median()),
                                               'median_E_GVAs': float(d.E[d.year == y].median() / 1e3),
                                               'median_s': float(d.s[d.year == y].median())}) for y in years}
    cross = {f'fit_{a}_scored_on_{b}': score(by_year[a], d[d.year == b]) for a in years for b in years if a != b}
    bins = []
    for lo in np.arange(0.0, 0.80, BIN):
        m = (d.s >= lo) & (d.s < lo + BIN)
        if m.sum() >= 20:
            bins.append(dict(s_lo=round(float(lo), 2), n=int(m.sum()), median_k_s=float(d.k[m].median()),
                             law_s=float(p['a_s'] - p['b_s'] * (lo + BIN / 2))))
    out = dict(version='1.3', fitted=time.strftime('%Y-%m-%d'),
               fitted_on=f'NESO outturn inertia and historic generation mix, GB half hours of the dev years {years} '
                         'only (splits.json); training-input, exam and reserve years unused',
               law='E / D = a_s - b_s * s, times exp(sigma_log * z), z ~ N(0, 1); E outturn inertia (MW s), '
                   'D = GENERATION (MW), s = (WIND + WIND_EMB + SOLAR + IMPORTS) / GENERATION',
               script='shared/grid/checks/fit_gb_inertia.py', **p,
               s_range_p05_p995=[float(x) for x in np.percentile(d.s, [0.5, 99.5])],
               mdape_in_sample_pct=score(p, d)['mdape_pct'], by_year=by_year, cross_year=cross, bins=bins,
               note='A level fix (GridPulse\'s rescale), not a commitment model: NESO publishes total inertia only, '
                    'so dev data cannot split it into committed MVA, inertia constants and demand-side inertia. The '
                    'law keeps a_s - b_s = %.2f s per MW at s = 1 (inertia that no transmission generator explains). '
                    'Outside the dev range of s the law is extrapolated.' % (p['a_s'] - p['b_s']))
    json.dump(out, open(OUT, 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('a_s', 'b_s', 'sigma_log', 'n', 'mdape_in_sample_pct')}))
    print(json.dumps(cross))


if __name__ == '__main__':
    main()
