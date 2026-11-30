"""Score a candidate folder (or arm folder) on the FROZEN sim val set (600 sims) through its own predict_many,
member k0. Writes <dir>/work/eval/val_<tag>.json (summary) + val_<tag>.parquet (per sim)."""
import json, os, sys, time
sys.path.insert(0, '/home/claude/wtemp/arms_common'); sys.path.insert(0, '/home/claude/wtemp/harness')
import learner as L, armlib
d, tag = os.path.abspath(sys.argv[1]), sys.argv[2]
A = armlib.Arm(d)
t = time.process_time()
df, s = L.eval_val(lambda bs: A.run(bs, 'k0'))
s['cpu_s'] = round(time.process_time() - t, 1)
os.makedirs(os.path.join(d, 'work', 'eval'), exist_ok=True)
df.to_parquet(os.path.join(d, 'work', 'eval', f'val_{tag}.parquet'))
json.dump(s, open(os.path.join(d, 'work', 'eval', f'val_{tag}.json'), 'w'), indent=1, default=float)
print('VAL', tag, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if not isinstance(v, dict)}, default=float))
