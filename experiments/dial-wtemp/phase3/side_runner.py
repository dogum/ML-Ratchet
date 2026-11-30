"""Phase 3 side runner: a second exam worker process, using exam.py's own --worker mode and the SAME run id.

The exam driver (exam.py --run) scores targets in sorted order and skips any target whose rows/<target>/DONE.json
exists. This runner takes targets from the END of that order while the driver is busy with the long g1_chronos job, so
the two processes never score the same target. It starts a target only if the driver is still at or before
g1_chronos and the estimated time left in g1 (registry estimate minus elapsed) exceeds 1.4 x the target's estimate.
Otherwise it stops and the driver does the rest. Exam data is read only inside exam.py's worker (the guard is
per-process). Nothing here chooses anything: the same deterministic jobs, the same outputs.
"""
import json
import os
import subprocess
import sys
import time

H = '/home/claude/wtemp/harness'
LOCK = f'{H}/results/EXAM_RUNNING.json'
ORDER = ['__refs__', 'a1_enkf_streamheat', 'climatology', 'g1_chronos', 'logistic', 'p0_physics',
         'r1_calib_discrepancy', 'r2_phys_residual', 'r3_phys_penalty', 'r4_pretrain_finetune', 'r5_blackbox',
         's1_simonly', 's2_domrand', 's3_domadapt']
SIDE = ['s3_domadapt', 's2_domrand', 's1_simonly', 'r5_blackbox', 'r4_pretrain_finetune', 'r3_phys_penalty',
        'r2_phys_residual', 'r1_calib_discrepancy']


def log(*a):
    print(time.strftime('%Y-%m-%dT%H:%M:%S'), *a, flush=True)


def est(t):
    try:
        return json.load(open(f'{H}/registry/{t}.json'))['smoke'].get('exam_cpu_estimate_min', 5.0)
    except Exception:
        return 5.0


def main():
    rid = json.load(open(LOCK))['run_id']
    rows = f'{H}/results/exam_{rid}/rows'
    G1_EST = est('g1_chronos')
    for t in SIDE:
        if os.path.exists(f'{rows}/{t}/DONE.json'):
            continue
        if os.path.isdir(f'{rows}/{t}'):
            log('stop: driver or an earlier side run already started', t)
            return
        started = [x for x in ORDER if os.path.isdir(f'{rows}/{x}') and x not in SIDE]
        cur = started[-1] if started else '__refs__'
        if ORDER.index(cur) > ORDER.index('g1_chronos'):
            log('stop: driver is past g1_chronos at', cur)
            return
        if cur == 'g1_chronos':
            el = (time.time() - os.path.getctime(f'{rows}/g1_chronos')) / 60
            left = G1_EST - el
        else:
            left = G1_EST + 10
        need = 1.4 * est(t)
        if left < need:
            log(f'stop: g1 time left {left:.0f} min < {need:.0f} min needed for {t}')
            return
        log(f'start {t} (est {est(t):.1f} min; g1 left ~{left:.0f} min)')
        t0 = time.time()
        env = dict(os.environ)
        env.pop('WTEMP_EXAM_RUN', None)
        rc = subprocess.call([sys.executable, '-u', f'{H}/exam.py', '--worker', t, '--mode', 'exam', '--run-id', rid],
                             env=env)
        log(f'{t} exit {rc} in {(time.time() - t0) / 60:.1f} min')
        if rc != 0:
            return
    log('side runner: all side targets done')


if __name__ == '__main__':
    main()
