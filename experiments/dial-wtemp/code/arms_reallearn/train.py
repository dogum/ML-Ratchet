"""Train members of one R4/R5 rung into a folder (a candidate under work/cand/, or the final arm folder).
usage: python3 train.py <r4|r5> <rung r0|r1|r2> <target_dir> <members: all | id,id> [--on r0|r1]
Resumable: learner.train_member reuses finished checkpoints (<dir>/work/ckpt/<id>.pt) and resumes from .resume files.
Members run sequentially in this one process (so the label ledger has a single writer)."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl  # noqa: E402
import learner as L  # noqa: E402
import banks  # noqa: E402


def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arm'); ap.add_argument('rung'); ap.add_argument('dir'); ap.add_argument('members')
    ap.add_argument('--on', default='r0')
    a = ap.parse_args()
    d = os.path.abspath(a.dir)
    os.makedirs(os.path.join(d, 'work'), exist_ok=True)
    spec = rl.spec_for(a.arm, a.rung, a.on)
    json.dump({'arm': a.arm, 'rung': a.rung, 'on': a.on, 'spec': spec,
               'init_from': rl.PRE if spec['init'] else None,
               'init_from_sha256': rl.sha(rl.PRE) if spec['init'] else None},
              open(os.path.join(d, 'work', 'spec.json'), 'w'), indent=1)
    if not os.path.exists(os.path.join(d, 'predict.py')):
        rl.write_predict(d, spec)
    if not os.path.exists(os.path.join(d, 'ratchet.json')):
        rl.write_meta(d, a.arm, [{'id': a.rung, 'change': 'candidate', 'decision': 'released', 'why': 'candidate'}],
                      a.rung, 0.0, 'candidate')
    if not os.path.exists(os.path.join(d, 'card.md')):
        open(os.path.join(d, 'card.md'), 'w').write(
            f'# {rl.ARMS[a.arm]["arm_id"]} rung {a.rung} (candidate)\n\nspec: {json.dumps(spec)}\n\n'
            'A rung candidate under work/ (not an arm, never registered). See ../../../STATUS.md.\n')
    mem = rl.members16()
    if a.members != 'all':
        want = a.members.split(',')
        mem = [m for m in mem if m['id'] in want]
    note = f'{a.arm} {a.rung}: ' + json.dumps(spec)
    for m in mem:
        if m['k'] == 0:
            rl.export_k0(d, a.arm)
            log(f'{m["id"]}: exported k0 ({"pretrained S1 sanity model" if a.arm == "r4" else "untrained net"})')
            continue
        t0 = time.time()
        log(f'{m["id"]}: building source (k = {m["k"]})')
        src, lb = rl.real_source(d, m, spec)
        sources = [(src, 1.0 - spec['mix'])]
        if spec['mix'] > 0:
            sources.append((L.BankSource('std'), spec['mix']))
        log(f'{m["id"]}: {src.n_labels} labels in {len(src.items)} basins; sources {[(s.name, w) for s, w in sources]}')
        hooks = rl.hooks_for(a.arm, spec, m['id'], note)
        net, cfg, rec = L.train_member(d, m, sources, log=lambda s, i=m['id']: log(f'{i} {s}'), **hooks)
        log(f'{m["id"]}: done, train cpu {rec.get("train_cpu_h")} h, wall {time.time() - t0:.0f} s')
    log('all done')


if __name__ == '__main__':
    main()
