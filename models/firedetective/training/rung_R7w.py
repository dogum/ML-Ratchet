"""Weather-blind mode (16 Dec 2026, the owner's choice after rung_R7b; sim and dev only).

rung_R7b showed that with BI blanked, R7fb's blind wind came from the other weather (temperature, humidity, fuel
moisture), and a plain least-squares fit on that weather beat it on the 40 dev fires. The owner chose to test a blind
mode that hides all the weather, so the blind wind can only come from the fire's growth, fuel, terrain and season.
Blind mode now sets tmmx, rmin, rmax, fm100, fm1000, erc, bi, pr and vpd to their training mean on every blind
sequence (train.py --blind-blank). Same banks and recipe as 27 Nov and rung_R7b; two arms of 3 seeds (run_R7w.sh):
  R6cw   shipped flag scaling (sd 1e-3), all weather blanked     R7fw   flag sd 1, all weather blanked
R6 (released weights), R6c, R7f, R6cb and R7fb are re-scored under the same definition.
The weather-blind pair read its blind wind from the static inputs (fuel, terrain, season; see leak_joint), so a
second pair hides those too in blind mode (train.py --blind-static; run_R7x.sh), and the fire's own sequence is the
only source:  R6cx  shipped flag scaling, weather and static blanked     R7fx  flag sd 1, weather and static blanked

Gates, fixed before any score was seen (as rung_R7b, with R6 scored on the weather-blind definition):
  rule, each headline output on its own, 3 seeds vs 3 seeds (R7fw vs R6cw), each dev year.
  weather  R7fw's dev blind wind must beat the weather baseline (rung_R7b.weather_baseline, refitted here) on both
           Spearman rho and mean absolute error. A fire-only wind that loses to the weather is not worth an exam.
  If R7fw (or R7fx, added after R7fw was scored) passes all of these, it goes to the exam once. Otherwise the
  exam stays closed.
  leak     as rung_R7b, plus a static group (fuel, terrain, season set to their training mean).

python rung_R7w.py   -> training/rung_R7w.json
"""
import copy

import rung_R7b as B
from rung_R7b import (np, feats, M, spearmanr, load_bank, sim_metrics, dev_metrics, predict, load_records, REAL,
                      rescore_release, compact, by_year, leak, weather_baseline, HEAD, WX, jdump, os)

W = ['tmmx', 'rmin', 'rmax', 'fm100', 'fm1000', 'erc', 'bi', 'pr', 'vpd']
B.DEFS['weather'] = W
ARMS = {'R6cw': 'R6c', 'R7fw': 'R7f', 'R6cx': 'R6c', 'R7fx': 'R7f'}
CONTROL = {'R7fw': 'R6cw', 'R7fx': 'R6cx'}
load_net = B.load_net


def joint_leak(net, ns, val):
    """Blind-wind correlation with the sim truth (val_v3) when groups of inputs are also set to their training mean."""
    S, Sh, St, Lb, labels = val
    y = M.targets(Lb, labels)[0][:, 1]
    F = ['is_day', 'logA', 'dlogA', 'dr_km', 'logN', 'logFRP', 'logFRPmean', 'frac_new', 'gx', 'gy']
    St0 = np.broadcast_to(ns['st_mu'], St.shape).astype(np.float32)
    out = {}
    for tag, cols, st in (('none', [], St), ('all_fire', F, St), ('static', [], St0), ('fire_and_static', F, St0)):
        n2 = copy.deepcopy(ns)
        n2['blind_blank'] = sorted(set(ns.get('blind_blank', [])) | {feats.SEQ_NAMES.index(c) for c in cols})
        out[tag] = float(np.corrcoef(predict(net, n2, Sh, st, blind=True)[0][:, 1], y)[0, 1])
    return out


def main():
    val = load_bank('val_v3')
    recs = [r for r in load_records(f'{REAL}/dev_records_package.pkl') if r is not None]
    out = {'what': __doc__.split('\n\n')[0], 'blind_blank': W, 'arms': ARMS,
           'dev_years': {str(y): sum(r['year'] == y for r in recs) for y in sorted({r['year'] for r in recs})}}
    old = {'R6': rescore_release._load_net('R6')}
    for n in ('R6c', 'R7f', 'R6cb', 'R7fb'):
        old[n] = load_net(n)
    out['old'] = {}
    for name, (net, ns) in old.items():
        n2 = B.with_def(ns, 'weather')
        sm, dm = sim_metrics(net, n2, val), dev_metrics(net, n2, recs)
        out['old'][name] = dict(**compact(sm, dm), by_year=by_year(net, n2, recs))
        print(name, 'windH', round(sm['wind_hidden']['r2'], 3), 'dev wind rho', round(dm['wind_rho'], 3), flush=True)
    net, ns = old['R6']                    # the incumbent on the fire-only definition (weather and static blanked)
    n2 = B.with_def(ns, 'weather')
    n2['blind_static'] = True
    sm, dm = sim_metrics(net, n2, val), dev_metrics(net, n2, recs)
    out['old']['R6_static'] = dict(**compact(sm, dm), by_year=by_year(net, n2, recs))
    print('R6 fire-only def', 'sim', round(sm['primary'], 4), 'windH', round(sm['wind_hidden']['r2'], 3), flush=True)
    out['new'] = {}
    for arm, base in ARMS.items():
        net, ns = load_net(arm)
        assert [feats.SEQ_NAMES[j] for j in ns['blind_blank']] == W, (arm, ns['blind_blank'])
        sm, dm = sim_metrics(net, ns, val), dev_metrics(net, ns, recs)
        seeds = []
        for s in range(3):
            n1, ns1 = load_net(f'{arm}s{s}')
            seeds.append(compact(sim_metrics(n1, ns1, val), dev_metrics(n1, ns1, recs)))
        out['new'][arm] = dict(base=base, blind_static=bool(ns.get('blind_static')), flag_sd=float(ns['seq_sd'][feats.SEQ_NAMES.index('wind_hidden')]),
                               ensemble=compact(sm, dm), seeds=seeds, by_year=by_year(net, ns, recs),
                               leak=leak(net, ns, val), leak_joint=joint_leak(net, ns, val))
        print(arm, 'sim', round(sm['primary'], 4), 'windH', round(sm['wind_hidden']['r2'], 3), 'dev', round(dm['composite'], 3),
              'wind rho', round(dm['wind_rho'], 3), 'mae', round(dm['wind_mae'], 3), flush=True)
    wb = weather_baseline(val, recs)
    out['weather_baseline'] = wb
    print('weather baseline', {k: v for k, v in wb.items() if k not in ('inputs', 'beta')}, flush=True)
    for arm, r in out['new'].items():
        inc = out['old']['R6_static' if r['blind_static'] else 'R6']
        r['incumbent'] = 'R6_static' if r['blind_static'] else 'R6'
        e = r['ensemble']
        d_sim, d_dev = e['sim_primary'] - inc['sim_primary'], e['dev_composite'] - inc['dev_composite']
        g = dict(rule=dict(d_sim=d_sim, d_dev=d_dev, passes=bool(d_sim > 0.01 and d_dev >= -0.05)))
        heads = {}
        for lab, sk, dk in HEAD:
            ds = e[f'sim_{sk}_r2'] - inc[f'sim_{sk}_r2']
            dd = e[f'dev_{dk}'] - inc[f'dev_{dk}']
            heads[lab] = dict(d_sim_r2=ds, d_dev_rho=dd, passes=bool(ds >= -0.01 and dd >= -0.05))
        g['each_headline'] = dict(outputs=heads, passes=all(h['passes'] for h in heads.values()))
        if arm in CONTROL:
            c = out['new'][CONTROL[arm]]['seeds']
            a = np.mean([s['sim_primary'] for s in r['seeds']]) - np.mean([s['sim_primary'] for s in c])
            g['seeds_vs_control'] = dict(control=CONTROL[arm], d_sim_primary_seed_mean=float(a),
                                         arm=[s['sim_primary'] for s in r['seeds']], ctrl=[s['sim_primary'] for s in c],
                                         passes=bool(a > 0.01))
        yr = {y: dict(arm=v['composite'], R6=inc['by_year'][y]['composite'],
                      passes=bool(v['composite'] >= inc['by_year'][y]['composite'] - 0.05)) for y, v in r['by_year'].items()}
        g['each_dev_year'] = dict(years=yr, passes=all(v['passes'] for v in yr.values()))
        g['beats_weather'] = dict(rho=e['dev_wind_rho'], rho_weather=wb['dev_wind_rho'], mae=e['dev_wind_mae'],
                                  mae_weather=wb['dev_wind_mae'],
                                  passes=bool(e['dev_wind_rho'] > wb['dev_wind_rho'] and e['dev_wind_mae'] < wb['dev_wind_mae']))
        g['passes_all'] = all(v['passes'] for v in g.values() if isinstance(v, dict) and 'passes' in v)
        r['gate'] = g
        print(arm, 'gate', {k: v['passes'] for k, v in g.items() if isinstance(v, dict)}, flush=True)
    ok = [a for a in CONTROL if out['new'][a]['gate']['passes_all']]
    out['exam'] = f'open once for {ok[0]}' if ok else 'closed'
    print('exam:', out['exam'])
    jdump(out, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rung_R7w.json'))


if __name__ == '__main__':
    main()
