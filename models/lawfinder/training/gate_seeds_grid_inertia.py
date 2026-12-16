"""Like-with-like check of the i2 inertia rung (docs/method.md, gate rules of 12 Dec 2026).

fit_law.py searched each bank with one seed (i1: seed 0, i2: seed 1). Here the same recipe runs with three seeds per
bank: search the train bank, walk the front on that bank's frozen set and dev, keep the released law. The i2 recipe's
three laws are compared with the incumbent recipe's (i1) three laws on the i2 frozen set and on dev, as means.
Dev is 4 GB events, all in 2019 (one dev year); inertia is the law's only output.

usage: python3 gate_seeds_grid_inertia.py <i1|i2> <seed>   -> WORK/results/grid_inertia_seed_<ver>_<seed>.json
       python3 gate_seeds_grid_inertia.py summary           -> WORK/results/grid_inertia_gate_seeds.json
"""
import json, sys, time
import numpy as np
import lawratchet as lr
import law_grid_inertia as L

ROOT = lr.ROOT
SEEDS = {'i1': (0, 10, 20), 'i2': (1, 11, 21)}   # seed 0 / 1 = fit_law.py's own run


def one(ver, seed):
    dev = L.load_dev(); Xd, yd = L.X_of(dev), L.target(dev)
    tr = L.load_bank(ver, 'train'); va = L.load_bank(ver, 'val')
    t0 = time.time()
    if seed == SEEDS[ver][0]:
        front = json.load(open(f'{ROOT}/results/grid_inertia_search_{ver}.json'))['front']   # fit_law's run
    else:
        front = lr.search(L.VARS, L.X_of(tr), L.target(tr), None, seconds=L.SEARCH_SECONDS, seed=seed,
                          log=open(f'{ROOT}/logs/grid_inertia_seed_{ver}_{seed}.log', 'a'))
    rungs = [dict(id=f'{ver}s{seed}-c{f["complexity"]}', **f) for f in front if f['complexity'] > 1]
    Xv, yv = L.X_of(va), L.target(va)
    for r in rungs:
        r['sim'], r['dev'] = lr.score(r, Xv, yv, Xd, yd, dev_err=L.dev_error)
    _, inc = lr.walk(rungs)
    va2 = L.load_bank('i2', 'val'); X2, y2 = L.X_of(va2), L.target(va2)
    sim2, devv = lr.score(inc, X2, y2, Xd, yd, dev_err=L.dev_error)
    out = dict(version=ver, seed=seed, released=inc['id'], expr=inc['expr'], complexity=inc['complexity'],
               sim_own_val=inc['sim'], sim_val_i2=sim2, dev=devv, seconds=time.time() - t0)
    json.dump(out, open(f'{ROOT}/results/grid_inertia_seed_{ver}_{seed}.json', 'w'), indent=1)
    print(json.dumps(out))


def summary():
    rows = {v: [json.load(open(f'{ROOT}/results/grid_inertia_seed_{v}_{s}.json')) for s in SEEDS[v]] for v in SEEDS}
    m = {v: dict(sim_val_i2=float(np.mean([r['sim_val_i2'] for r in rows[v]])), dev=float(np.mean([r['dev'] for r in rows[v]])))
         for v in rows}
    sim_ok = m['i2']['sim_val_i2'] > m['i1']['sim_val_i2'] + lr.MARGIN
    dev_ok = m['i2']['dev'] <= lr.DEV_TOL * m['i1']['dev']
    out = dict(rule='3-seed means, i2 recipe vs the incumbent (i1) recipe, on the i2 frozen set and dev (4 events, 2019): '
                    f'frozen-set skill must beat by more than {lr.MARGIN}, dev error no more than {lr.DEV_TOL - 1:.0%} worse',
               runs=rows, means=m, frozen_set_pass=bool(sim_ok), dev_pass=bool(dev_ok), passed=bool(sim_ok and dev_ok))
    json.dump(out, open(f'{ROOT}/results/grid_inertia_gate_seeds.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    summary() if sys.argv[1] == 'summary' else one(sys.argv[1], int(sys.argv[2]))
