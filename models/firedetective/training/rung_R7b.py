"""Blind mode without BI (16 Dec 2026, owner decision 7; sim and dev only, the exam stays closed).

The 27 Nov matched pair (rung_R7f.py) showed R7f read wind back from BI in blind mode. The blind task now also blanks
BI (and, as a test, ERC): those inputs are set to their training mean on every blind sequence (train.py --blind-blank).
Same banks and recipe as 27 Nov; four arms of 3 seeds (run_R7b.sh):
  R6cb   shipped flag scaling (sd 1e-3), BI blanked        R7fb   flag sd 1, BI blanked      (the matched pair)
  R6cbe  shipped flag scaling, BI and ERC blanked          R7fbe  flag sd 1, BI and ERC blanked (the ERC test)
The incumbent R6 (released weights) and the 27 Nov arms R6c, R7f are re-scored under each blind definition.

Gates, all on val_v3 and the 40 dev fires (nothing here touches the exam):
  rule   (ratchet.py, shipped): sim primary > R6's + 0.01 AND dev composite >= R6's - 0.05, R6 scored on the same
         blind definition as the arm
  owner  each headline output on its own (crown, blind wind, LFMC): sim R2 >= R6's - 0.01 and dev rho >= R6's - 0.05
         for every one; 3 seeds vs 3 seeds: the arm's seed-mean sim primary beats its matched control's by > 0.01;
         each dev year: dev composite >= R6's - 0.05 in every year
  leak   blind-wind correlation with the sim truth when each remaining input is set to its training mean in blind mode,
         one at a time and in groups (all weather, all fire inputs; val_v3)
  base   the blind wind from the other weather alone: least squares on the training banks (weather_baseline)

python rung_R7b.py   -> training/rung_R7b.json
"""
import copy

from common import *
import ratchet
import feats
from scipy.stats import spearmanr
from train import load_bank, sim_metrics, dev_metrics, real_predict, predict
from real import load_records
import model as M

load_net = ratchet.load_net
import rescore_release                           # noqa: E402  (patches ratchet.load_net to the released R6)
ratchet.load_net = load_net

DEFS = {'none': [], 'bi': ['bi'], 'bi_erc': ['bi', 'erc']}
ARMS = {'R6cb': ('R6c', 'bi'), 'R7fb': ('R7f', 'bi'), 'R6cbe': ('R6c', 'bi_erc'), 'R7fbe': ('R7f', 'bi_erc')}
CONTROL = {'R7fb': 'R6cb', 'R7fbe': 'R6cbe'}
HEAD = [('crown', 'crown', 'hs_rho_all'), ('blind wind', 'wind_hidden', 'wind_rho'), ('LFMC', 'lfmc', 'lfmc_rho')]
LEAK_COLS = ['is_day', 'logA', 'dlogA', 'dr_km', 'logN', 'logFRP', 'logFRPmean', 'frac_new', 'gx', 'gy', 'tmmx',
             'rmin', 'rmax', 'fm100', 'fm1000', 'erc', 'bi', 'pr', 'vpd', 'wind_hidden']


def with_def(ns, d):
    ns = copy.deepcopy(ns)
    ns['blind_blank'] = [feats.SEQ_NAMES.index(c) for c in DEFS[d]]
    return ns


def compact(sm, dm):
    return dict(sim_primary=sm['primary'], **{f'sim_{k}_r2': sm[k]['r2'] for k in ('crown', 'crown_hidden', 'wind',
                'wind_hidden', 'lfmc', 'lfmc_hidden', 'ros')},
                **{f'dev_{k}': dm[k] for k in ('hs_rho_all', 'hs_rho_forest', 'wind_rho', 'wind_mae', 'lfmc_rho',
                                              'composite')})


def by_year(net, ns, recs):
    out = {}
    for y in sorted({r['year'] for r in recs}):
        rr = [r for r in recs if r['year'] == y]
        dm = dev_metrics(net, ns, rr)
        out[str(y)] = dict(n=len(rr), composite=dm['composite'], hs_rho_all=dm['hs_rho_all'], wind_rho=dm['wind_rho'])
    return out


def leak(net, ns, val):
    S, Sh, St, Lb, labels = val
    y = M.targets(Lb, labels)[0][:, 1]
    base = predict(net, ns, Sh, St, blind=True)[0][:, 1]
    out = dict(blind=float(np.corrcoef(base, y)[0, 1]),
               visible=float(np.corrcoef(predict(net, ns, S, St)[0][:, 1], y)[0, 1]))
    for c in LEAK_COLS:
        n2 = copy.deepcopy(ns)
        j = feats.SEQ_NAMES.index(c)
        if j in n2.get('blind_blank', []):
            continue
        n2['blind_blank'] = list(n2.get('blind_blank', [])) + [j]
        out['neutral_' + c] = float(np.corrcoef(predict(net, n2, Sh, St, blind=True)[0][:, 1], y)[0, 1])
    # the sim truth against each raw input (mean over valid steps of the visible sequence): which inputs carry wind
    m = S[..., 0] > 0
    raw = {}
    for c in ('vs', 'bi', 'erc', 'tmmx', 'rmin', 'vpd', 'fm100', 'dr_km', 'dlogA'):
        j = feats.SEQ_NAMES.index(c)
        v = (S[..., j] * m).sum(1) / np.maximum(m.sum(1), 1)
        raw[c] = float(np.corrcoef(v, y)[0, 1])
    out['truth_vs_raw_input_r'] = raw
    return out


WX = ['tmmx', 'rmin', 'rmax', 'fm100', 'fm1000', 'erc', 'pr', 'vpd']


def weather_baseline(val, recs):
    """Plain baseline for the blind wind: least squares of the log wind label on the step-mean of the other weather
    inputs (WX, plus is_day share), fitted on the training banks only (sim; no real label), scored like the network."""
    def X(S):
        m = S[..., 0] > 0
        cols = [feats.SEQ_NAMES.index(c) for c in WX + ['is_day']]
        v = (S[..., cols] * m[..., None]).sum(1) / np.maximum(m.sum(1), 1)[:, None]
        return np.c_[np.ones(len(v)), v]
    S, Sh, St, Lb, labels = load_bank('train_v1:31,train_v2:3,train_v3')
    y = M.targets(Lb, labels)[0][:, 1]
    beta = np.linalg.lstsq(X(Sh), y, rcond=None)[0]
    vS, vSh, vSt, vLb, vlab = val
    vy = M.targets(vLb, vlab)[0][:, 1]
    pv = X(vSh) @ beta
    Sr = np.stack([r['seq_hidden'] for r in recs]).astype(np.float32)
    pw = np.exp(X(Sr) @ beta)
    w = np.array([r['wind'] for r in recs])
    ok = np.isfinite(w)
    by = {}
    for yr in sorted({r['year'] for r in recs}):
        k = ok & np.array([r['year'] == yr for r in recs])
        by[str(yr)] = float(spearmanr(pw[k], w[k])[0])
    return dict(inputs=WX + ['is_day'], n_train=int(len(y)), beta=[float(b) for b in beta],
                sim_wind_hidden_r2=float(1 - np.mean((pv - vy) ** 2) / np.var(vy)),
                sim_corr=float(np.corrcoef(pv, vy)[0, 1]), dev_wind_rho=float(spearmanr(pw[ok], w[ok])[0]),
                dev_wind_mae=float(np.mean(np.abs(pw[ok] - w[ok]))), dev_wind_rho_by_year=by)


def joint_leak(net, ns, val):
    S, Sh, St, Lb, labels = val
    y = M.targets(Lb, labels)[0][:, 1]
    F = ['is_day', 'logA', 'dlogA', 'dr_km', 'logN', 'logFRP', 'logFRPmean', 'frac_new', 'gx', 'gy']
    out = {}
    for tag, cols in (('none', []), ('all_weather', WX), ('all_fire', F), ('weather_and_fire', WX + F)):
        n2 = copy.deepcopy(ns)
        n2['blind_blank'] = sorted(set(ns.get('blind_blank', [])) | {feats.SEQ_NAMES.index(c) for c in cols})
        out[tag] = float(np.corrcoef(predict(net, n2, Sh, St, blind=True)[0][:, 1], y)[0, 1])
    return out


def main():
    val = load_bank('val_v3')
    recs = [r for r in load_records(f'{REAL}/dev_records_package.pkl') if r is not None]
    out = {'what': __doc__.split('\n\n')[0], 'defs': DEFS, 'arms': ARMS,
           'dev_years': {str(y): sum(r['year'] == y for r in recs) for y in sorted({r['year'] for r in recs})}}
    old = {'R6': rescore_release._load_net('R6'), 'R6c': load_net('R6c'), 'R7f': load_net('R7f')}
    out['old'] = {}
    for name, (net, ns) in old.items():
        out['old'][name] = {}
        for d in DEFS:
            n2 = with_def(ns, d)
            sm, dm = sim_metrics(net, n2, val), dev_metrics(net, n2, recs)
            out['old'][name][d] = dict(**compact(sm, dm), by_year=by_year(net, n2, recs))
        out['old'][name]['leak_bi'] = leak(net, with_def(ns, 'bi'), val)
        print(name, {d: round(out['old'][name][d]['sim_wind_hidden_r2'], 3) for d in DEFS}, flush=True)
    out['new'] = {}
    for arm, (base, d) in ARMS.items():
        net, ns = load_net(arm)
        assert [feats.SEQ_NAMES[j] for j in ns['blind_blank']] == DEFS[d], (arm, ns['blind_blank'])
        sm, dm = sim_metrics(net, ns, val), dev_metrics(net, ns, recs)
        seeds = []
        for s in range(3):
            n1, ns1 = load_net(f'{arm}s{s}')
            seeds.append(compact(sim_metrics(n1, ns1, val), dev_metrics(n1, ns1, recs)))
        out['new'][arm] = dict(base=base, blind_def=d, flag_sd=float(ns['seq_sd'][feats.SEQ_NAMES.index('wind_hidden')]),
                               ensemble=compact(sm, dm), seeds=seeds, by_year=by_year(net, ns, recs), leak=leak(net, ns, val))
        out['new'][arm]['leak_joint'] = joint_leak(net, ns, val)
        print(arm, 'sim', round(sm['primary'], 4), 'windH', round(sm['wind_hidden']['r2'], 3), 'dev', round(dm['composite'], 3),
              'wind rho', round(dm['wind_rho'], 3), flush=True)
    out['weather_baseline'] = weather_baseline(val, recs)
    print('weather baseline', {k: v for k, v in out['weather_baseline'].items() if k not in ('inputs', 'beta')}, flush=True)
    # gates
    for arm, r in out['new'].items():
        inc = out['old']['R6'][r['blind_def']]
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
        g['passes_all'] = all(v['passes'] for v in g.values() if isinstance(v, dict) and 'passes' in v)
        r['gate'] = g
        print(arm, 'gate', {k: v['passes'] for k, v in g.items() if isinstance(v, dict)}, flush=True)
    jdump(out, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rung_R7b.json'))


if __name__ == '__main__':
    main()
