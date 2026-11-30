"""Dev gate for an arm: a thin wrapper around harness/evaluate.py (unchanged), same arguments and outputs.

usage: python3 evaluate_dev.py <arm_dir> [--members all|headline|id,id] [--protocols ungauged,gauged] [--tag TAG]
                               [--save-preds]

Why: harness evaluate.py (as of 2026-11-28) crashes in its paired comparison against the dev references when it
reaches the persistence row (3 leads per basin -> 30 index rows against the arm's 10: "operands could not be
broadcast together with shapes (10,) (30,)"). This wrapper runs evaluate.run_arm exactly, with that block skipped,
then adds 'paired_vs_refs' itself: each reference row at each lead is compared with the headline member on the same
protocol (lead 0 = ungauged; persistence leads 1/3/7 only against the arm's gauged rows at the same lead).
Everything else (scoring, files in <arm>/work/eval/) is the harness's own code.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, '/home/claude/wtemp/harness')
import pandas as pd  # noqa: E402
import config as C  # noqa: E402
import score as S  # noqa: E402
import evaluate as E  # noqa: E402

REAL_DEV_DIR = E.DEV_DIR


def paired(arm_dir, tag):
    meta = json.load(open(os.path.join(arm_dir, 'ratchet.json')))
    od = os.path.join(arm_dir, 'work', 'eval')
    df = pd.read_parquet(os.path.join(od, f'{tag}_dev.parquet'))
    ref = pd.read_parquet(os.path.join(REAL_DEV_DIR, 'dev_refs.parquet'))
    out = {}
    for (row, lead), g in ref.groupby(['row', 'lead']):
        proto = 'ungauged' if lead == 0 else 'gauged'
        hd = df[(df.member == meta['headline']) & (df.protocol == proto) & (df.lead == lead)]
        if hd.empty:
            continue
        key = row if lead == 0 else f'{row}_L{lead}'
        out[key] = S.compare(hd.set_index('basin'), g.set_index('basin'))
    return out


def run(arm_dir, members='all', protocols=None, tag=None, save_preds=False):
    arm_dir = os.path.abspath(arm_dir)
    E.DEV_DIR = os.path.join(arm_dir, 'work', '_no_refs_here')      # skip the crashing block inside run_arm
    try:
        summ = E.run_arm(arm_dir, members, protocols, tag, save_preds)
    finally:
        E.DEV_DIR = REAL_DEV_DIR
    summ['paired_vs_refs'] = paired(arm_dir, summ['tag'])
    summ['evaluated_by'] = 'arms_common/evaluate_dev.py (harness evaluate.run_arm + paired_vs_refs by row and lead)'
    p = os.path.join(arm_dir, 'work', 'eval', f'{summ["tag"]}_summary.json')
    json.dump(summ, open(p, 'w'), indent=1, default=float)
    return summ


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('arm')
    ap.add_argument('--members', default='all')
    ap.add_argument('--protocols', default=None)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--save-preds', action='store_true')
    a = ap.parse_args()
    s = run(a.arm, a.members, a.protocols.split(',') if a.protocols else None, a.tag, a.save_preds)
    for k, v in s['dev'].items():
        print(f'{k:28s} rmse {v["rmse"]:.2f} nse {v["nse"]:.3f} kge {v["kge"]:.3f} bias {v["bias"]:+.2f} '
              f'cov90 {v.get("cov90")} hot rmse {v.get("hot", {}).get("rmse")}')
    print('curve', json.dumps(s['curve_dev']))
    for k, v in s['paired_vs_refs'].items():
        r = v.get('rmse', v)
        print(f'vs {k:22s}', json.dumps(r, default=float)[:160])
