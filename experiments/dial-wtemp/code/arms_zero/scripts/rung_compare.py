"""Paired bootstrap (harness score.compare, 10,000 resamples over the 10 dev basins) of a candidate rung's dev
per-basin RMSE vs the incumbent's (headline k0, ungauged), plus sim val skill difference. usage:
python3 rung_compare.py <arm_dir> <cand_rung> <incumbent_rung>"""
import json, os, sys
sys.path.insert(0, '/home/claude/wtemp/harness')
import pandas as pd, score as S
arm, c, i = sys.argv[1:4]
def dev(r):
    df = pd.read_parquet(f'/home/claude/wtemp/arms_zero/{arm}/work/{r}/work/eval/{r}_dev.parquet')
    return df[(df.member == 'k0') & (df.protocol == 'ungauged')].set_index('basin')
def val(r):
    return json.load(open(f'/home/claude/wtemp/arms_zero/{arm}/work/{r}/work/eval/val_{r}.json'))
cmp = S.compare(dev(c), dev(i))
vc, vi = val(c), val(i)
dc, di = dev(c), dev(i)
out = {'cand': c, 'incumbent': i, 'dev_rmse': [float(dc.rmse.median()), float(di.rmse.median())],
       'dev_diff_boot': cmp, 'val_skill': [vc['skill'], vi['skill']], 'val_skill_diff': vc['skill'] - vi['skill'],
       'dev_hot_rmse': [float(dc['hot_rmse'].median()) if 'hot_rmse' in dc else None,
                        float(di['hot_rmse'].median()) if 'hot_rmse' in di else None]}
os.makedirs(f'/home/claude/wtemp/arms_zero/{arm}/work/decisions', exist_ok=True)
json.dump(out, open(f'/home/claude/wtemp/arms_zero/{arm}/work/decisions/{c}_vs_{i}.json', 'w'), indent=1, default=float)
print(json.dumps(out, default=float))
