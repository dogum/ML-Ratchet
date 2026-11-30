"""Rung gate numbers for a candidate (agent Rb): dev gate (arms_common/evaluate_dev.py) + frozen sim val skill.

usage: python3 evalc.py ARM RUNG [MEMBERS=kall] [--no-val]
  -> <cand>/work/eval/<rung>_summary.json (dev, from evaluate_dev) and <cand>/work/eval/<rung>_simval.json
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, '/home/claude/wtemp/arms_common')
import train_lib as T  # noqa: E402


def simval(d, member='kall'):
    import banks
    import evaluate as E
    import score as S
    from armlib import Arm
    t0 = time.process_time()
    df = E.eval_pairs(Arm(d), member, banks.val_pairs())
    s = S.summarize(df)
    s['skill'] = s['nse']
    s['n_sims'] = int(len(df))
    s['cpu_s'] = round(time.process_time() - t0, 1)
    return s, df


if __name__ == '__main__':
    import evaluate_dev
    arm, r = sys.argv[1], sys.argv[2]
    mem = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 'kall'
    d = T.cand_dir(arm, r)
    t0 = time.process_time()
    s = evaluate_dev.run(d, mem, None, r, False)
    k = f'kall|ungauged'
    if k in s['dev']:
        v = s['dev'][k]
        print(f'DEV {arm} {r} kall rmse {v["rmse"]:.3f} nse {v["nse"]:.3f} bias {v["bias"]:+.2f} cov90 {v.get("cov90")} '
              f'hot {v.get("hot", {}).get("rmse")} cpu {time.process_time() - t0:.0f}s', flush=True)
    print('curve', json.dumps(s['curve_dev']), flush=True)
    if '--no-val' not in sys.argv:
        sv, df = simval(d)
        od = os.path.join(d, 'work', 'eval')
        df.to_parquet(os.path.join(od, f'{r}_simval.parquet'))
        json.dump(sv, open(os.path.join(od, f'{r}_simval.json'), 'w'), indent=1, default=float)
        print(f'SIMVAL {arm} {r} skill {sv["skill"]:.4f} rmse {sv["rmse"]:.3f} cpu {sv["cpu_s"]}', flush=True)
