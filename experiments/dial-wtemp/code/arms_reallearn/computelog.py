"""Write COMPUTE_LOG.md (arms_reallearn): single-thread CPU of every training run, evaluation and registration of R4/R5.
usage: python3 computelog.py      (reads work/train/*.json, work/eval/*_simval.json, work/register_<arm>.json)"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl  # noqa: E402

CAND = os.path.join(rl.ROOT, 'work', 'cand')


def j(p):
    return json.load(open(p))


def eval_cpu(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, 'work', 'eval', '*_simval.json'))):
        s = j(f)
        tag = os.path.basename(f)[:-len('_simval.json')]
        out[tag] = s.get('dev_cpu_s', 0) + sum(v.get('cpu_s', 0) for v in s.get('simval', {}).values())
    return out


def main():
    lines = ['# arms_reallearn compute log (agent Ra: R4, R5)', '',
             'Single-thread CPU (process time), one thread per job, `nice`, 2 shared cores. Training CPU is the learner\'s',
             'own counter (`train_cpu_h`, carried across `.resume`); steps lost between the last 250-step resume save and a',
             'container kill (04:12, 07:15) were redone and are counted once; the killed partial CPU is not counted (at most',
             '~0.01 h per job per restart).', '']
    grand = 0.0
    for arm in ('r4', 'r5'):
        a = rl.ARMS[arm]
        d = os.path.join(rl.ROOT, a['arm_id'])
        lines += [f'## {a["approach"]} `{a["arm_id"]}`', '', '| item | members | CPU-h |', '|---|---|---|']
        tot = 0.0
        for c in sorted(glob.glob(os.path.join(CAND, f'{arm}_r*'))):
            fs = sorted(glob.glob(os.path.join(c, 'work', 'train', '*.json')))
            fs = [f for f in fs if 'partial' not in os.path.basename(f)]
            h = sum(j(f).get('train_cpu_h', 0) for f in fs)
            ev = sum(eval_cpu(c).values()) / 3600
            lines.append(f'| train, rung candidate {os.path.basename(c)} | {", ".join(os.path.basename(f)[:-5] for f in fs)} '
                         f'| {h:.3f} |')
            lines.append(f'| eval (dev gate + 600-sim val), {os.path.basename(c)} | | {ev:.3f} |')
            tot += h + ev
        fs = sorted(glob.glob(os.path.join(d, 'work', 'train', '*.json')))
        per = {os.path.basename(f)[:-5]: j(f).get('train_cpu_h', 0) for f in fs if not f.endswith('kall.json')}
        h = sum(per.values())
        lines.append(f'| train, final folder (14 members; kall = screened candidate checkpoint, k0 = '
                     f'{"pretrained copy" if arm == "r4" else "untrained init"}, 0 CPU) | '
                     f'{", ".join(f"{k} {v:.3f}" for k, v in per.items())} | {h:.3f} |')
        tot += h
        for tag, s in eval_cpu(d).items():
            what = ('dev gate, all 16 members + 600-sim val of k0, kall' if tag == 'final'
                    else 'early look: dev gate, k0010_r0..r3')
            lines.append(f'| eval {tag} ({what}) | | {s / 3600:.3f} |')
            tot += s / 3600
        rp = os.path.join(rl.ROOT, 'work', f'register_{arm}.json')
        if os.path.exists(rp):
            r = j(rp)
            lines.append(f'| register.py (audit + smoke + determinism) | | {r["cpu_s"] / 3600:.3f} |')
            tot += r['cpu_s'] / 3600
        try:
            th = j(os.path.join(d, 'ratchet.json'))['compute']['train_cpu_hours']
            lines.append(f'| (ratchet.json `train_cpu_hours`: training only, candidates + final) | | {th:.3f} |')
        except Exception:
            pass
        lines += [f'| **total {a["approach"]}** | | **{tot:.3f}** |', '']
        grand += tot
    lines += [f'**Both arms: {grand:.2f} CPU-h** (the shared S1 pretraining R4 starts from, 0.119 CPU-h in Phase 2a, '
              'is not included).', '']
    open(os.path.join(rl.ROOT, 'COMPUTE_LOG.md'), 'w').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
