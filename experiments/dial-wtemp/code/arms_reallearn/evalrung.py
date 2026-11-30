"""Evaluate a folder (candidate or final arm): dev gate through arms_common/evaluate_dev.py (harness run_arm), and the
FROZEN sim val set (600 sims, learner.eval_val through the arm's own predict_many) for the chosen sim-val members.
usage: python3 evalrung.py <dir> <tag> <dev members: all | id,id> [<simval members: id,id | none>]
Writes <dir>/work/eval/<tag>_summary.json (evaluate_dev) and <tag>_simval.json."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl  # noqa: E402,F401
import learner as L  # noqa: E402
import armlib  # noqa: E402
sys.path.insert(0, rl.COMMON)
import evaluate_dev  # noqa: E402


def main():
    d, tag, mem = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
    sv = sys.argv[4] if len(sys.argv) > 4 else 'kall'
    t0 = time.process_time()
    s = evaluate_dev.run(d, mem, None, tag, False)
    out = {'dev': {k: {kk: v.get(kk) for kk in ('rmse', 'rmse_pooled', 'nse', 'kge', 'bias', 'crps', 'cov90', 'cov50')}
                   | {'hot_rmse': v.get('hot', {}).get('rmse'), 'hot_bias': v.get('hot', {}).get('bias'),
                      'heatwave_rmse': v.get('heatwave', {}).get('rmse')}
                   for k, v in s['dev'].items()},
           'curve_dev': s['curve_dev'],
           'paired_vs_refs': {k: v.get('rmse', v) for k, v in s['paired_vs_refs'].items()}}
    out['dev_cpu_s'] = round(time.process_time() - t0, 1)
    if sv != 'none':
        A = armlib.Arm(d)
        out['simval'] = {}
        for m in sv.split(','):
            t1 = time.process_time()
            df, ss = L.eval_val(lambda bs, m=m: A.run(bs, m))
            out['simval'][m] = {k: ss.get(k) for k in ('skill', 'rmse', 'kge', 'bias', 'crps', 'cov90', 'n_sims')}
            out['simval'][m]['cpu_s'] = round(time.process_time() - t1, 1)
            df.to_parquet(os.path.join(d, 'work', 'eval', f'{tag}_simval_{m}.parquet'))
    json.dump(out, open(os.path.join(d, 'work', 'eval', f'{tag}_simval.json'), 'w'), indent=1, default=float)
    for k, v in out['dev'].items():
        print(f'dev {k:24s} rmse {v["rmse"]:.3f} bias {v["bias"]:+.2f} cov90 {v["cov90"]} hot {v["hot_rmse"]}')
    print('curve', json.dumps(out['curve_dev']))
    for m, v in out.get('simval', {}).items():
        print(f'simval {m}: skill {v["skill"]:.4f} rmse {v["rmse"]:.3f}')


if __name__ == '__main__':
    main()
