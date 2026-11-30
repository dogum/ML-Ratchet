"""Score an arm on the dev gate (what rung decisions may look at, together with a frozen simulated val set).

usage: python3 evaluate.py <arm_dir> [--members all|headline|id,id] [--protocols ungauged,gauged] [--tag TAG]
                           [--save-preds]
       python3 evaluate.py --refs      (once, by the harness: dev rows of the reference baselines -> results/dev/)
Writes <arm>/work/eval/<tag>_summary.json and <tag>_dev.parquet (per dev basin x member x protocol x lead), with the
dev extremes subsets ('hot', 'heatwave') scored as in the exam. --save-preds writes the daily dev predictions
(<tag>_preds.npz: obs, mean, q05..q95 per basin/member/job) for widen-only or conformal fitting on dev.
Scoring on simulations: score.score(y_sim, mean, Q) per run, the same metrics (see HARNESS.md section 6).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import bake  # noqa: E402
import score as S  # noqa: E402
import refs as R  # noqa: E402
from armlib import Arm, strip_batch  # noqa: E402

DEV_DIR = os.path.join(C.RESULTS, 'dev')


def jobs_for(protocols):
    J = [('ungauged', None)] if 'ungauged' in protocols else []
    return J + ([('gauged', L) for L in C.LEADS] if 'gauged' in protocols else [])


def jname(protocol, lead):
    return protocol if lead is None else f'{protocol}_L{lead}'


def score_row(obs, m, Q, nc, masks, point=False):
    r = S.score(obs, m, Q, nc, point=point)
    for k, mk in masks.items():
        for kk, v in S.score_subset(obs, m, Q, mk, point=point).items():
            r[f'{k}_{kk}'] = v
    return r


def eval_dev(arm, members, protocols, save=None):
    rows = []
    for protocol, lead in jobs_for(protocols):
        for gid in bake.dev_basins():
            b = bake.dev_batch(gid, protocol, lead)
            obs = bake.dev_obs(b)
            masks = bake.extremes_masks(gid, 'dev', b)
            for mem in members:
                out = arm.run([strip_batch(b)], mem)[0]
                m, Q, nc = S.check_output(out, b['n_target'])
                r = score_row(obs, m, Q, nc, masks)
                r.update({'basin': gid, 'member': mem, 'protocol': protocol, 'lead': lead or 0})
                rows.append(r)
                if save is not None:
                    save[f'{gid}|{mem}|{jname(protocol, lead)}'] = np.concatenate([obs[:, None], m[:, None], Q], 1).astype(np.float32)
    return pd.DataFrame(rows)


def summarize_dev(df):
    out = {}
    for (mem, proto, lead), g in df.groupby(['member', 'protocol', 'lead']):
        g = g.set_index('basin')
        s = S.summarize(g)
        for k in ('hot', 'heatwave'):
            sub = g[[c for c in g.columns if c.startswith(k + '_')]].rename(columns=lambda c: c[len(k) + 1:])
            if len(sub.columns):
                s[k] = S.summarize(sub, cols=('rmse', 'mae', 'bias', 'crps', 'cov90'))
        out[f'{mem}|{jname(proto, lead or None)}'] = s
    return out


def curve_table(summ, meta):
    """Learning curve on dev: per k, mean and sd over repeats of the median RMSE (ungauged)."""
    ks = {}
    for m in meta['members']:
        s = summ.get(f'{m["id"]}|ungauged')
        if s is None:
            continue
        ks.setdefault(m['k'], []).append(s['rmse'])
    return {str(k): {'n_repeats': len(v), 'rmse_median_mean': float(np.mean(v)), 'rmse_median_sd': float(np.std(v))}
            for k, v in sorted(ks.items())}


def run_arm(arm_dir, members='all', protocols=None, tag=None, save_preds=False):
    arm = Arm(arm_dir)
    meta = arm.meta
    if members == 'all':
        mems = arm.members
    elif members == 'headline':
        mems = [meta['headline']]
    else:
        mems = members.split(',')
    protocols = protocols or meta['protocols']
    tag = tag or meta['released']
    od = os.path.join(arm.dir, 'work', 'eval')
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    save = {} if save_preds else None
    df = eval_dev(arm, mems, protocols, save)
    df.to_parquet(os.path.join(od, f'{tag}_dev.parquet'))
    summ = {'arm_id': meta['arm_id'], 'tag': tag, 'dev': summarize_dev(df), 'curve_dev': curve_table(summarize_dev(df), meta),
            'predict_cpu_s': round(arm.seconds, 1), 'wall_s': round(time.time() - t0, 1)}
    if os.path.exists(os.path.join(DEV_DIR, 'dev_refs.parquet')):
        ref = pd.read_parquet(os.path.join(DEV_DIR, 'dev_refs.parquet'))
        hd = df[(df.member == meta['headline']) & (df.protocol == protocols[0])].set_index('basin')
        summ['paired_vs_refs'] = {}
        for row in sorted(ref.row.unique()):
            g = ref[ref.row == row].set_index('basin')
            summ['paired_vs_refs'][row] = S.compare(hd, g)
    json.dump(summ, open(os.path.join(od, f'{tag}_summary.json'), 'w'), indent=1, default=float)
    if save is not None:
        np.savez_compressed(os.path.join(od, f'{tag}_preds.npz'), **save)
    return summ


# ------------------------------------------------------------------ dev reference rows (harness, once)
def build_dev_refs():
    os.makedirs(DEV_DIR, exist_ok=True)
    P = R.load_params()
    clim = json.load(open(os.path.join(C.HARNESS, 'arms_ref', 'climatology', 'params.json')))['kall']['table']
    rows = []
    for gid in bake.dev_basins():
        b = bake.dev_batch(gid)
        obs = bake.dev_obs(b)
        masks = bake.extremes_masks(gid, 'dev', b)
        m, Q = R.predict_row('a2s_pooled', b, P)
        rows.append({**score_row(obs, m, Q, 0, masks), 'basin': gid, 'row': 'a2s_pooled', 'lead': 0})
        # own-basin rows: 2-fold over water years (odd / even), each half predicted by a fit on the other half
        wyt = np.asarray(pd.DatetimeIndex(bake.target_dates(b)).year + (pd.DatetimeIndex(bake.target_dates(b)).month >= 10))
        for kind in R.REFS_OWN if hasattr(R, 'REFS_OWN') else C.REFS_OWN:
            mm = np.full(b['n_target'], np.nan); QQ = np.full((b['n_target'], 5), np.nan)
            for par in (0, 1):
                ytr = np.where(wyt % 2 == par, obs, np.nan)
                fit = R.fit_own(kind, [(b, ytr)])
                m1, Q1 = R.predict_row(kind, b, fit)
                sel = wyt % 2 != par
                mm[sel] = m1[sel]; QQ[sel] = Q1[sel]
            rows.append({**score_row(obs, mm, QQ, 0, masks), 'basin': gid, 'row': kind + '_2fold', 'lead': 0})
        for L in C.LEADS:
            bg = bake.dev_batch(gid, 'gauged', L)
            fb = np.asarray(clim)[bg['doy'][bg['n_warm']:bg['n_warm'] + bg['n_target']] - 1]
            m, _ = R.predict_row('persistence', bg, P, fallback=fb)
            rows.append({**score_row(obs, m, None, 0, masks, point=True), 'basin': gid, 'row': 'persistence',
                         'lead': L})
        print(gid, flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(DEV_DIR, 'dev_refs.parquet'))
    summ = {}
    for (row, L), g in df.groupby(['row', 'lead']):
        g = g.set_index('basin')
        s = S.summarize(g)
        for k in ('hot', 'heatwave'):
            sub = g[[c for c in g.columns if c.startswith(k + '_')]].rename(columns=lambda c: c[len(k) + 1:])
            s[k] = S.summarize(sub, cols=('rmse', 'mae', 'bias', 'crps', 'cov90'))
        summ[row + ('' if not L else f'_L{L}')] = s
    json.dump(summ, open(os.path.join(DEV_DIR, 'dev_refs_summary.json'), 'w'), indent=1, default=float)
    return summ


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('arm', nargs='?')
    ap.add_argument('--members', default='all')
    ap.add_argument('--protocols', default=None)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--save-preds', action='store_true')
    ap.add_argument('--refs', action='store_true')
    a = ap.parse_args()
    if a.refs:
        s = build_dev_refs()
        for k, v in s.items():
            print(f'{k:24s} rmse {v["rmse"]:.2f} nse {v["nse"]:.3f} bias {v["bias"]:+.2f} hot rmse {v["hot"]["rmse"]:.2f}')
        sys.exit(0)
    s = run_arm(a.arm, a.members, a.protocols.split(',') if a.protocols else None, a.tag, a.save_preds)
    for k, v in s['dev'].items():
        print(f'{k:28s} rmse {v["rmse"]:.2f} nse {v["nse"]:.3f} kge {v["kge"]:.3f} bias {v["bias"]:+.2f} '
              f'cov90 {v.get("cov90")} hot rmse {v.get("hot", {}).get("rmse")}')
    print('curve', json.dumps(s['curve_dev']))


def eval_pairs(arm, member, pairs):
    """Score an arm on simulated (or any) pairs [(batch, y_true (n_target,)), ...] with the exam metrics, e.g. a
    frozen StreamHeat validation set. Returns a per-pair DataFrame; summarize with score.summarize(df)."""
    rows = []
    for i, (b, y) in enumerate(pairs):
        m, Q, nc = S.check_output(arm.run([strip_batch(b)], member)[0], b['n_target'])
        r = S.score(np.asarray(y, float), m, Q, nc)
        r['pair'] = i
        rows.append(r)
    return pd.DataFrame(rows).set_index('pair')
