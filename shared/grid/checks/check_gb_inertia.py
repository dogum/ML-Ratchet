"""Check GridSim physics 1.3's GB inertia level against NESO's outturn on the DEV years only (2019, 2021).

1. Level. A fixed random draw of NESO dev half hours (N_PER_YEAR a year). For each, one GridSim GB state at that half
   hour's non-synchronous share s: generate_states(1, seed, systems=('GB',), ibr_share=(s, s)), under 1.1 (the
   default) and 1.3 with the same seed, so the same fleet and commitment. Inertia per MW of demand, simulated vs real,
   paired per half hour: median ratio, median bias, MdAPE; by year and by bin of s. Under 1.3 also the law alone
   (z = 0, no scatter).
2. Cross-year: the law fitted on one dev year only (fit_gb_inertia.py), scored on the other year's half hours.
3. The four GB dev events of splits.json: NESO outturn inertia of the event's half hour vs the law at its D and s.
4. Identity: under 1.3 every GB state equals its 1.1 state except the synchronous H_s and H_extra_MWs, all scaled by
   one factor k per state; ERCOT states are unchanged. k and the synchronous H after the rescale (p5/p50/p95/max).
5. Could commitment alone reach the level? For random GB fleets (generate_fleet) at generate_states' demand and IBR
   ranges: the inertia of every synchronous unit online (plus the average 7.5 % extra inertia) per MW of demand,
   against the law at the same s. Where it falls short, no commitment rule can reach NESO's level without changing
   the fleets or their inertia constants.
Exam and reserve years are never read.

usage: python shared/grid/checks/check_gb_inertia.py   -> checks/gb_inertia.json
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

GRID_CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, f"{GRID_CODE}/gridsim")
sys.path.insert(0, f"{GRID_CODE}/checks")
sys.path.insert(0, GRID_CODE)
from gridsim import generator  # noqa: E402
from gridsim.frequency import inertia_MWs  # noqa: E402
from fit_gb_inertia import dev_half_hours, score  # noqa: E402

N_PER_YEAR = 500
SEED = 20261211
OUT = f"{GRID_CODE}/checks/gb_inertia.json"


def paired(sim_k, real_k):
    r = np.asarray(sim_k) / np.asarray(real_k)
    return dict(n=int(len(r)), median_ratio=float(np.median(sim_k) / np.median(real_k)),
                bias_median_pct=float(100 * np.median(r - 1)), mdape_pct=float(100 * np.median(np.abs(r - 1))),
                sim_median_s=float(np.median(sim_k)), real_median_s=float(np.median(real_k)))


def pct(x):
    return [float(np.percentile(x, q)) for q in (5, 50, 95)] + [float(np.max(x))]


def level(d, P):
    rng = np.random.default_rng(SEED)
    rows = []
    for y in sorted(d.year.unique()):
        dy = d[d.year == y]
        for i in rng.choice(len(dy), N_PER_YEAR, replace=False):
            r = dy.iloc[i]
            seed = int(rng.integers(1 << 30))
            row = dict(year=int(y), s=float(r.s), real_k=float(r.k))
            for v in ('1.1', '1.3'):
                st, _, lab = generator.generate_states(1, seed=seed, systems=('GB',), ibr_share=(r.s, r.s), version=v)
                row[f'k_{v}'] = float(lab.inertia_s_per_demand.iloc[0])
                if v == '1.3':
                    sync = [u for u in st[0]['units'] if u['tech'] in generator.SYNC_TECHS]
                    row['k_rescale'] = row['k_1.3'] / row['k_1.1']
                    row['H_sync_max'] = max(u['H_s'] for u in sync)
                    row['H_sync_mvaw'] = sum(u['H_s'] * u['mva'] for u in sync) / sum(u['mva'] for u in sync)
            row['k_law'] = float(P['a_s'] - P['b_s'] * r.s)
            rows.append(row)
    t = pd.DataFrame(rows)
    out = {}
    sets = [('both', np.ones(len(t), bool))] + [(str(y), (t.year == y).values) for y in sorted(t.year.unique())]
    for name, sel in sets:
        tt = t[sel]
        out[name] = {'1.1': paired(tt['k_1.1'], tt.real_k), '1.3': paired(tt['k_1.3'], tt.real_k),
                     '1.3_law_z0': paired(tt.k_law, tt.real_k)}
    bins = []
    for lo in np.arange(0.05, 0.70, 0.1):
        m = (t.s >= lo) & (t.s < lo + 0.1)
        if m.sum() >= 10:
            bins.append(dict(s_lo=round(float(lo), 2), n=int(m.sum()), real_median_s=float(t.real_k[m].median()),
                             sim_1_1_median_s=float(t['k_1.1'][m].median()),
                             sim_1_3_median_s=float(t['k_1.3'][m].median())))
    out['by_s'] = bins
    out['rescale_k_p5_p50_p95_max'] = pct(t.k_rescale)
    out['H_sync_mva_weighted_1_3_p5_p50_p95_max'] = pct(t.H_sync_mvaw)
    out['H_sync_unit_max_1_3_p5_p50_p95_max'] = pct(t.H_sync_max)
    return out


def dev_events(d, P):
    import griddata as gd
    ids = gd.splits()['events']['GB']['dev']
    rows = []
    for eid in ids:
        t0 = pd.Timestamp(eid.split('_')[1], tz='UTC').floor('30min')
        if t0 not in d.index:
            rows.append(dict(event_id=eid, note='no NESO half hour'))
            continue
        r = d.loc[t0]
        law = P['a_s'] - P['b_s'] * r.s
        rows.append(dict(event_id=eid, half_hour_utc=str(t0), D_MW=float(r.D), s=float(r.s),
                         neso_E_GVAs=float(r.E / 1e3), law_E_GVAs=float(law * r.D / 1e3),
                         law_vs_neso_pct=float(100 * (law * r.D / r.E - 1))))
    return rows


def identity():
    a = generator.generate_states(60, seed=4, version='1.1')
    b = generator.generate_states(60, seed=4, version='1.3')
    same, ks, n_gb, n_erco = True, [], 0, 0
    for s1, s3 in zip(a[0], b[0]):
        if s1['region'] == 'GB':
            n_gb += 1
            E1 = inertia_MWs(s1)
            k = inertia_MWs(s3) / E1
            ks.append(k)
            for u1, u3 in zip(s1['units'], s3['units']):
                if u1['tech'] in generator.SYNC_TECHS:
                    same &= bool(np.isclose(u3['H_s'], u1['H_s'] * k, rtol=1e-12))
                    u1, u3 = {x: y for x, y in u1.items() if x != 'H_s'}, {x: y for x, y in u3.items() if x != 'H_s'}
                same &= (u1 == u3)
            same &= bool(np.isclose(s3['H_extra_MWs'], s1['H_extra_MWs'] * k, rtol=1e-12))
            same &= all(s1[x] == s3[x] for x in s1 if x not in ('units', 'H_extra_MWs'))
        else:
            n_erco += 1
            same &= (s1 == s3)
    la, lb = a[2], b[2]
    other = [c for c in la.columns if c not in ('inertia_MWs', 'inertia_s_per_demand')]
    same &= bool(la[other].equals(lb[other])) and a[1] == b[1]
    same &= bool(la[la.system == 'ERCO'].equals(lb[lb.system == 'ERCO']))
    return dict(states=len(a[0]), gb=n_gb, erco=n_erco, only_gb_inertia_changes=bool(same),
                k_p5_p50_p95_max=pct(ks))


def full_commitment(P, n=1000):
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for _ in range(n):
        fl = generator.generate_fleet(seed=int(rng.integers(1 << 30)), region='GB')
        dfrac, s = rng.uniform(0.35, 1.0), rng.uniform(0.0, 0.85)
        th = fl[~fl.ibr.astype(bool)]
        full_k = float((th.inertia_H_s * th.mva_base).sum()) * 1.075 / (fl.attrs['peak_MW'] * dfrac)
        rows.append((dfrac, full_k < P['a_s'] - P['b_s'] * s))
    t = pd.DataFrame(rows, columns=['dfrac', 'short'])
    out = dict(n=n, share_short=float(t.short.mean()), by_demand_over_peak=[])
    for lo, hi in ((0.35, 0.55), (0.55, 0.75), (0.75, 1.0)):
        m = (t.dfrac >= lo) & (t.dfrac <= hi)
        out['by_demand_over_peak'].append(dict(lo=lo, hi=hi, n=int(m.sum()), share_short=float(t.short[m].mean())))
    return out


def main():
    t0 = time.time()
    P = generator.gb_inertia_params()
    full = json.load(open(generator.GB_INERTIA_FILE))
    d = dev_half_hours()
    out = dict(physics='1.3', params={k: P[k] for k in ('a_s', 'b_s', 'sigma_log')},
               fitted_on=full['fitted_on'], n_dev_half_hours=int(len(d)),
               law_in_sample=score(P, d),
               cross_year={k: v for k, v in full['cross_year'].items()},
               level=level(d, P), dev_events=dev_events(d, P), identity=identity(),
               full_commitment=full_commitment(P))
    out['seconds'] = round(time.time() - t0, 1)
    json.dump(out, open(OUT, 'w'), indent=1)
    lv = out['level']['both']
    print('inertia per MW, sim / NESO dev (median ratio): 1.1 %.3f, 1.3 %.3f; MdAPE 1.1 %.1f %%, 1.3 %.1f %%' % (
        lv['1.1']['median_ratio'], lv['1.3']['median_ratio'], lv['1.1']['mdape_pct'], lv['1.3']['mdape_pct']))
    print('identity:', out['identity'])
    print('full commitment short of the law:', out['full_commitment'])


if __name__ == '__main__':
    main()
