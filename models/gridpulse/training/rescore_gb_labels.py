"""Re-score GridPulse's GB exam on corrected loss labels (owner decision 2, 12 Dec 2026).

The released network (gridpulse_weights.npz, numpy) reads the same 412 exam traces as exam.py, once. Its predictions do
not depend on the labels, so only the label-scored metrics change: MW lost by tier, and the RoCoF-with-label-loss
baseline. Every metric is reported twice, on the v1.0 labels (loss_MW_v1, loss_confidence_v1) and on the corrected ones
(shared/grid/data/sources/gb_event_label_corrections.csv). The v1.0 run must reproduce checks/exam.json, or this
script stops before writing anything.

Usage: python3 rescore_gb_labels.py   -> checks/exam_gb_labels_rescore.json
"""
import json, os, sys
from common import *
import evaluate as EV, measure as M, gridpulse_np as GPN
import griddata as gd

REL = dict(np.load(os.path.join(SRC, '..', 'gridpulse_weights.npz')))
PUBLISHED = json.load(open(os.path.join(SRC, 'checks', 'exam.json')))['GB']
E_DEV = 230.0


def mdape(p, y):
    return float(np.median(np.abs(p / y - 1)) * 100)


def inputs(ev):
    gm = gd.gb_genmix().set_index('time_utc')['GENERATION']
    rows, wins = [], []
    for _, r in ev.iterrows():
        m = EV.real_gb(r.event_id)
        wins.append(m['w'][0])
        rows.append(dict(event_id=r.event_id, demand=float(gm.get(pd.Timestamp(r.t0_utc).floor('30min'), np.nan))))
    return pd.DataFrame(rows), np.array(wins)


def scores(df, loss_col, conf_col):
    out = {}
    for tier in ('medium', 'low'):
        g = df[(df[conf_col] == tier) & (df.rocof_1s_Hz_s > 0) & df[loss_col].notna()]
        y = g[loss_col].values; gi = g[g.inertia_outturn_GVAs.notna()]
        z = np.abs(np.log(g.loss_60 / y)) / g.loss_sig_60
        out[tier] = dict(n=int(len(g)), gridpulse_N60=mdape(g.loss_60.values, y), gridpulse_N10=mdape(g.loss_10.values, y),
                         trace_only_N60=mdape(g.loss_trace_only_60.values, y),
                         cov1=float((z <= 1).mean()), cov2=float((z <= 2).mean()),
                         bias_med_pct=float(np.median(g.loss_60 / y - 1) * 100),
                         rocof_assumed_E230=mdape(2 * E_DEV * 1e3 * g.rocof_1s_Hz_s.values / g.f0_Hz.values, y),
                         rocof_true_E=mdape(2 * gi.inertia_outturn_GVAs.values * 1e3 * gi.rocof_1s_Hz_s.values / gi.f0_Hz.values,
                                            gi[loss_col].values),
                         dumb_dev_median=mdape(np.full(len(y), float(gd.events('GB', split='dev')[loss_col].median())), y))
    s = df[df.inertia_outturn_GVAs.notna()]
    lab = s[s[loss_col].notna() & (s.rocof_1s_Hz_s > 0)]
    Er = lab[loss_col] / 1e3 * lab.f0_Hz / (2 * lab.rocof_1s_Hz_s)
    rocof = dict(n=int(len(lab)), MdAPE=mdape(Er.values, lab.inertia_outturn_GVAs.values),
                 gridpulse_same_events=mdape(lab.E_60.values, lab.inertia_outturn_GVAs.values))
    return dict(loss=out, baseline_rocof_with_label_loss=rocof)


def main():
    ev = gd.events('GB', split='exam').reset_index(drop=True)
    df, w = inputs(ev)
    ev = ev.set_index('event_id').loc[df.event_id].reset_index()
    for N in (10, 60):
        mu, sg = GPN.forward(REL, w, np.full(len(w), N), np.ones(len(w)), np.full(len(w), 50.0), df.demand.values)
        df[f'loss_{N}'] = np.exp(mu[:, 0]); df[f'loss_sig_{N}'] = sg[:, 0]; df[f'E_{N}'] = np.exp(mu[:, 1]) / 1e3
        mu2, _ = GPN.forward(REL, w, np.full(len(w), N), np.ones(len(w)), np.full(len(w), 50.0), np.full(len(w), np.nan))
        df[f'loss_trace_only_{N}'] = np.exp(mu2[:, 0])
    for c in ('loss_MW', 'loss_MW_v1', 'loss_confidence', 'loss_confidence_v1', 'loss_corrected', 'inertia_outturn_GVAs',
              'rocof_1s_Hz_s', 'f0_Hz'):
        df[c] = ev[c].values
    v1 = scores(df, 'loss_MW_v1', 'loss_confidence_v1')
    # the v1.0 labels must reproduce the published exam (checks/exam.json) before the corrected numbers mean anything
    for tier in ('medium', 'low'):
        for k in ('n', 'gridpulse_N60', 'gridpulse_N10', 'rocof_true_E', 'dumb_dev_median'):
            a, b = v1['loss'][tier][k], PUBLISHED['loss'][tier][k]
            if abs(a - b) > 0.05: sys.exit(f'v1.0 labels do not reproduce exam.json: {tier} {k} {a} vs {b}')
    corr = scores(df, 'loss_MW', 'loss_confidence')
    changed = df[df.loss_corrected.astype(bool)][['event_id', 'loss_MW_v1', 'loss_MW', 'loss_confidence_v1', 'loss_confidence']]
    out = dict(note='GridPulse r5 (released weights, numpy), the 412 GB exam events read once; v1_0 = labels as shipped in '
                    'GridData v1.0, corrected = after gb_event_label_corrections.csv. The v1_0 numbers reproduce checks/exam.json.',
               corrected_events=changed.to_dict('records'), v1_0=v1, corrected=corr)
    json.dump(out, open(os.path.join(SRC, 'checks', 'exam_gb_labels_rescore.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ('v1_0', 'corrected')}, indent=1, default=float))


if __name__ == '__main__':
    main()
