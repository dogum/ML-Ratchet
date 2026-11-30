"""Phase 2a sanity check: train the shared learner ONCE with arm S1's base recipe (std bank only, k = 0, seed 0,
the fixed budget), export it as a CANDIDATE arm folder under work/ (not an arm: not registered, invisible to exam.py),
check numpy == torch, score it on the FROZEN sim val set and on the dev gate (harness evaluate.py), and put the
references next to it (P0 physics and the classical baselines on sim val; dev numbers from harness/results/dev).
usage: python3 sanity_s1.py            (resumable: the training checkpoints every 250 steps)
"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, '/home/claude/wtemp/harness')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import config as C  # noqa: E402
import bake  # noqa: E402
import score as S  # noqa: E402
import learner as L  # noqa: E402
import banks  # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0          # seed 0 = the sanity run; other seeds = noise checks
SUF = '' if SEED == 0 else f'_seed{SEED}'
WD = os.path.join(HERE, 'work', 'sanity_s1' + SUF)
CAND = os.path.join(HERE, 'work', 'cand', 's1_sanity' + SUF)


def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)


def make_candidate(rec):
    os.makedirs(os.path.join(CAND, 'weights'), exist_ok=True)
    shutil.copy(os.path.join(HERE, 'templates', 'predict_learner.py'), os.path.join(CAND, 'predict.py'))
    meta = {'arm_id': 's1_sanity_cand' + SUF, 'label': 'S1 base recipe (Phase 2a sanity check; NOT an arm)', 'approach': 'S1',
            'family': 'lstm', 'family_label': 'LSTM (shared learner)', 'group': 'sanity', 'protocols': ['ungauged'],
            'numpy_only': True, 'numpy_only_reason': '',
            'compute': {'train_cpu_hours': rec['train_cpu_h'], 'notes': 'one member, one thread'},
            'feature_engineering': 'shared learner inputs (arms_common/learner.py): 16 daily + 18 static',
            'real_labels': {'dev_use': ['gate'], 'notes': 'no real labels; sims only'},
            'members': [{'id': 'k0', 'k': 0, 'subset': 'none', 'rep': 0}], 'headline': 'k0',
            'extra_files': ['../../../learner.py'], 'margin': 0.01, 'rule': 'sanity check only',
            'rungs': [{'id': 'r0', 'change': 'base', 'decision': 'released', 'why': 'sanity candidate'}],
            'released': 'r0'}
    json.dump(meta, open(os.path.join(CAND, 'ratchet.json'), 'w'), indent=1)
    open(os.path.join(CAND, 'card.md'), 'w').write(
        '# S1 sanity candidate (Phase 2a)\n\nThe shared learner trained once on the std StreamHeat bank (k = 0), to '
        'check the pipeline. Lives under work/: not an arm, never registered. See arms_common/ARMS_GUIDE.md.\n')


def p0_dev():
    """P0 reference on the dev gate: StreamHeat default parameters, WaterData spec, observed discharge, run over each
    dev batch's window (a REFERENCE number: an arm may not read the spec at predict time)."""
    sys.path.insert(0, '/home/claude/wtemp/streamheat')
    import streamheat as sh
    import tempdata as td
    rows = []
    for gid in bake.dev_basins():
        b = bake.dev_batch(gid)
        obs = bake.dev_obs(b)
        d = pd.DatetimeIndex(b['dates'])
        f0, f1 = d[0], d[b['n_warm'] + b['n_target'] - 1]          # the extra last row is never needed here
        q = td.discharge(gid, str(f0.date()), str(f1.date()))['Q_cms']
        out = sh.simulate(td.spec(gid), (td.forcing(gid, str(f0.date()), str(f1.date())), td.wd.forcing_meta(gid)),
                          d[b['n_warm']], d[b['n_warm'] + b['n_target'] - 1], discharge='obs', q_obs=q, labels=False)
        m = out['ts']['Tw'].reindex(bake.target_dates(b)).values
        masks = bake.extremes_masks(gid, 'dev', b)
        r = S.score(obs, m, None, 0, point=True)
        for k, mk in masks.items():
            for kk, v in S.score_subset(obs, m, None, mk, point=True).items():
                r[f'{k}_{kk}'] = v
        r['basin'] = gid
        rows.append(r)
    df = pd.DataFrame(rows).set_index('basin')
    s = S.summarize(df)
    for k in ('hot', 'heatwave'):
        sub = df[[c for c in df.columns if c.startswith(k + '_')]].rename(columns=lambda c: c[len(k) + 1:])
        s[k] = S.summarize(sub, cols=('rmse', 'bias'))
    return s, df


def val_refs():
    """References on the frozen sim val set: P0-style physics (default thermal parameters on the sim's own
    hydrology = bank channel tw_p0) and the registered classical arms (fitted on real-train labels) as they are."""
    import armlib
    V = banks.val_bank()
    out = {}
    rows = []
    for i in range(V.n):
        r = S.score(V.target(i), V.target(i, 'tw_p0'), None, 0, point=True)
        rows.append(r)
    out['p0_tw_p0'] = L.val_summary(pd.DataFrame(rows))
    for arm in ('logistic', 'climatology'):
        A = armlib.Arm(os.path.join(C.HARNESS, 'arms_ref', arm))
        df, s = L.eval_val(lambda bs, A=A: A.run(bs, 'kall'))
        out[f'{arm}_kall'] = s
    import refs as R
    P = R.load_params()
    rows = []
    for i in range(V.n):
        b = V.batch(i)
        m, Q = R.predict_row('a2s_pooled', b, P)
        rows.append(S.score(V.target(i), m, Q, 0))
    out['a2s_pooled'] = L.val_summary(pd.DataFrame(rows))
    return out


def main():
    os.makedirs(WD, exist_ok=True)
    res_p = os.path.join(WD, 'sanity.json')
    res = json.load(open(res_p)) if os.path.exists(res_p) else {}
    cfg = L.make_cfg(seed=SEED, arm='s1_sanity', member='k0', note='S1 base recipe: std bank, k = 0 (Phase 2a sanity)')
    ck = os.path.join(WD, 's1.pt')
    if not os.path.exists(ck):
        log('training (4000 steps)')
        net, rec = L.train(cfg, [(L.BankSource('std'), 1.0)], ck, log=log)
    net, cfg = L.load_torch(ck)
    import torch
    rec = torch.load(ck, weights_only=False)['rec']
    res['train'] = {k: rec[k] for k in ('steps', 'n_params', 'train_cpu_s', 'train_cpu_h', 'windows_per_source_per_step')}
    res['train']['last_hist'] = rec['hist'][-3:]
    make_candidate(rec)
    npz = L.export(net, cfg, os.path.join(CAND, 'weights', 'k0.npz'))
    V = banks.val_bank()
    chk_b = [V.batch(i) for i in range(8)] + [bake.dev_batch(g) for g in bake.dev_basins()[:2]]
    res['np_check'] = L.np_check(net, cfg, npz, chk_b)
    log(f'np_check {res["np_check"]}')
    t0 = time.process_time()
    M = L.Model(npz)
    df, s = L.eval_val(M.predict_many)
    res['val'] = s
    res['val_cpu_s'] = round(time.process_time() - t0, 1)
    df.to_parquet(os.path.join(WD, 'val_scores.parquet'))
    log(f'sim val: skill (median NSE) {s["skill"]:.4f} median RMSE {s["rmse"]:.3f} cov90 {s["cov90"]:.3f}')
    # harness path agrees with learner.eval_val
    import armlib
    from evaluate import eval_pairs
    A = armlib.Arm(CAND)
    dfe = eval_pairs(A, 'k0', banks.val_pairs(idx=range(20)))
    res['eval_pairs_check_max_abs_rmse_diff'] = float(np.max(np.abs(dfe['rmse'].values - df['rmse'].values[:20])))
    log(f'eval_pairs vs eval_val (20 sims): {res["eval_pairs_check_max_abs_rmse_diff"]:.2e}')
    json.dump(res, open(res_p, 'w'), indent=1, default=float)
    if 'val_refs' not in res and SEED == 0:
        res['val_refs'] = val_refs()
        json.dump(res, open(res_p, 'w'), indent=1, default=float)
    log('val refs ' + json.dumps({k: round(v['rmse'], 3) for k, v in res.get('val_refs', {}).items()}))
    # dev gate through the harness (writes CAND/work/eval/)
    subprocess.run([sys.executable, os.path.join(HERE, 'evaluate_dev.py'), CAND, '--tag', 's1_sanity' + SUF], check=True)
    ev = json.load(open(os.path.join(CAND, 'work', 'eval', f's1_sanity{SUF}_summary.json')))
    res['dev'] = ev['dev']['k0|ungauged']
    res['dev_paired_vs_refs'] = ev.get('paired_vs_refs')
    res['dev_predict_cpu_s'] = ev['predict_cpu_s']
    if 'p0_dev' not in res and SEED == 0:
        s0, d0 = p0_dev()
        res['p0_dev'] = s0
        d0.to_parquet(os.path.join(WD, 'p0_dev.parquet'))
    res['dev_refs'] = json.load(open(os.path.join(C.RESULTS, 'dev', 'dev_refs_summary.json')))
    json.dump(res, open(res_p, 'w'), indent=1, default=float)
    d = res['dev']
    log(f'DEV S1 sanity: rmse {d["rmse"]:.2f} nse {d["nse"]:.3f} bias {d["bias"]:+.2f} cov90 {d["cov90"]} '
        f'hot {d["hot"]["rmse"]:.2f} | P0 rmse {res.get("p0_dev", {}).get("rmse", float("nan")):.2f}')
    log('done')


if __name__ == '__main__':
    main()
