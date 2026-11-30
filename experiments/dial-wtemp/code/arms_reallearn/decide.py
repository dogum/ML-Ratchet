"""Rung decision (ARMS_GUIDE section 6, real-label arms): keep the candidate if the kall dev median RMSE falls by
> 0.10 degC versus the incumbent AND the frozen sim val skill does not fall by more than 0.01.
usage: python3 decide.py <cand_dir> <cand_tag> <inc_dir> <inc_tag>   -> prints + writes <cand>/work/eval/decision.json"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl  # noqa: E402,F401
import pandas as pd  # noqa: E402
import score as S  # noqa: E402


def load(d, tag):
    df = pd.read_parquet(os.path.join(d, 'work', 'eval', f'{tag}_dev.parquet'))
    sv = json.load(open(os.path.join(d, 'work', 'eval', f'{tag}_simval.json')))
    return df[(df.member == 'kall') & (df.protocol == 'ungauged')].set_index('basin'), sv


def main():
    cd, ct, idir, it = sys.argv[1:5]
    a, sa = load(cd, ct)
    b, sb = load(idir, it)
    cmp = S.compare(a, b)
    d_rmse = sa['dev']['kall|ungauged']['rmse'] - sb['dev']['kall|ungauged']['rmse']
    d_skill = sa['simval']['kall']['skill'] - sb['simval']['kall']['skill']
    keep = (d_rmse < -0.10) and (d_skill >= -0.01)
    out = {'cand': ct, 'incumbent': it, 'dev_rmse_cand': sa['dev']['kall|ungauged']['rmse'],
           'dev_rmse_inc': sb['dev']['kall|ungauged']['rmse'], 'd_dev_rmse': d_rmse,
           'skill_cand': sa['simval']['kall']['skill'], 'skill_inc': sb['simval']['kall']['skill'], 'd_skill': d_skill,
           'paired_rmse': cmp.get('rmse'), 'paired_hot': cmp.get('hot_rmse'),
           'hot_cand': sa['dev']['kall|ungauged']['hot_rmse'], 'hot_inc': sb['dev']['kall|ungauged']['hot_rmse'],
           'decision': 'kept' if keep else 'rejected'}
    json.dump(out, open(os.path.join(cd, 'work', 'eval', 'decision.json'), 'w'), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
