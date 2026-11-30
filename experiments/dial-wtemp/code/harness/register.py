"""Register (freeze) an arm for the exam.

usage: python3 register.py <arm_dir> [--replace]      (--replace: re-register a changed arm BEFORE the exam; logged)
       python3 register.py --verify <arm_dir|arm_id>  (recompute the hash and compare; changes nothing)
       python3 register.py --list

What it does, in order (any failure = not registered):
 1. ratchet.json has the required fields (armlib.validate_meta: approach, members = the learning curve, headline,
    real_labels.dev_use, one released rung, compute.train_cpu_hours), card.md exists, predict(batch, member) exists.
 2. Hashes the frozen artefact: the arm folder except work/, __pycache__/, .numba/, logs/, *.log, plus
    ratchet.json['extra_files'].
 3. Label audit (real-label accounting): every member with a curve subset must have an entry in labels_used.json
    (written by tempdata.LabelBudget) with the same subset and k, exactly the subset's station-years, the splits hash
    in force, and a labels_sha256 that matches the labels recomputed now. k = 0 members must have no entry; the ledger
    may not hold members the arm does not declare.
 4. Smoke run (batches are built BEFORE the audit starts): 3 dev basins for the headline member and 1 dev basin for
    every other member, per protocol (gauged at leads 1, 3, 7); a discharge-gap batch (60 days of q set to NaN);
    every output validated (keys, shapes, finite).
 5. Audit while the arm runs: every file opened (open, np.load, pd.read_parquet) under /home/claude/wtemp must be in
    the hashed set or harness/tempdata code; any data file (data/proc/...) read at predict time is refused; any
    tempdata label read at predict time is refused.
 6. Causality (gauged): tw_obs after row r0 is replaced by noise; predictions for target rows before r0 + lead must
    not change (|diff| <= 1e-6 degC).
 7. Determinism: the same batch twice gives the same output (warning only).
 8. Writes registry/<arm_id>.json (hash, files, harness hash, members with k, smoke timings, exam CPU estimate).
Registration is refused once the exam has started (results/EXAM_RUNNING.json or EXAM_DONE.json exists).
"""
import argparse
import builtins
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import bake  # noqa: E402
import score as S  # noqa: E402
import armlib  # noqa: E402
import tempdata as td  # noqa: E402
from armlib import Arm, strip_batch  # noqa: E402

SMOKE_BASINS = 3
SMOKE_SEED = 20261128
LEDGER = 'labels_used.json'
EXAM_BASIN_DAYS = 44 * 2922 + 36 * 2922 + 25 * 15700      # rough target-days for the CPU estimate (main+temporal+region)


def smoke_basins():
    ids = bake.dev_basins()
    rng = np.random.default_rng(SMOKE_SEED)
    return [ids[i] for i in sorted(rng.choice(len(ids), SMOKE_BASINS, replace=False))]


class Audit:
    """Records files opened under the wtemp tree (builtins.open, io.open, np.load, pd.read_parquet) and counts
    tempdata label reads while active."""

    def __init__(self):
        self.paths = set()
        self.label_reads = 0

    def _rec(self, file):
        try:
            p = os.path.abspath(os.fsdecode(file)) if isinstance(file, (str, bytes, os.PathLike)) else None
        except Exception:
            p = None
        if p and p.startswith(C.WTEMP):
            self.paths.add(p)

    def __enter__(self):
        self._open, self._io_open, self._npload, self._rpq = builtins.open, io.open, np.load, pd.read_parquet
        self._rwt = td._read_wt
        aud = self

        def w_open(file, *a, **k):
            aud._rec(file); return aud._open(file, *a, **k)

        def w_np(file, *a, **k):
            aud._rec(file); return aud._npload(file, *a, **k)

        def w_pq(path, *a, **k):
            aud._rec(path); return aud._rpq(path, *a, **k)

        def w_wt(*a, **k):
            aud.label_reads += 1; return aud._rwt(*a, **k)
        builtins.open = io.open = w_open
        np.load = w_np
        pd.read_parquet = w_pq
        td._read_wt = w_wt
        return self

    def __exit__(self, *exc):
        builtins.open, io.open, np.load, pd.read_parquet = self._open, self._io_open, self._npload, self._rpq
        td._read_wt = self._rwt


def exam_started():
    return os.path.exists(bake.LOCK) or os.path.exists(bake.DONE)


def _recompute_hash(sy):
    by = {}
    for g, y in sy:
        by.setdefault(g, set()).add(int(y))
    out = {}
    for g in sorted(by):
        w = td._read_wt(g).loc[td.TRAIN[0]:td.TRAIN[1]]
        keep = np.isin(td.wy_of(w.index), sorted(by[g]))
        out[g] = w.tw.where(keep).astype('float32')
    return td.labels_hash(out)


def audit_labels(arm_dir, meta):
    """Step 3. Returns (problems, summary)."""
    probs = []
    c = td.curves()
    p = os.path.join(arm_dir, LEDGER)
    led = json.load(open(p)) if os.path.exists(p) else {}
    declared = {m['id']: m for m in meta['members']}
    for mid in led:
        if mid not in declared:
            probs.append(f'{LEDGER} holds member {mid}, which ratchet.json does not declare')
    summ = {}
    for mid, m in declared.items():
        e = led.get(mid)
        if m['subset'] == 'none':
            if e and e.get('n_labels', 0) > 0:
                probs.append(f'member {mid} declares k = 0 but the ledger shows {e["n_labels"]} real-train labels')
            summ[mid] = {'k': 0, 'n_labels': 0}
            continue
        if e is None:
            probs.append(f'member {mid}: no ledger entry in {LEDGER} (read labels via tempdata.LabelBudget)')
            continue
        want = sorted([list(x) for x in c['subsets'][m['subset']]])
        if e.get('subset') != m['subset'] or e.get('k') != m['k']:
            probs.append(f'member {mid}: ledger subset/k {e.get("subset")}/{e.get("k")} != declared '
                         f'{m["subset"]}/{m["k"]}')
        if sorted([list(x) for x in e.get('station_years', [])]) != want:
            probs.append(f'member {mid}: ledger station-years differ from curves.json subset {m["subset"]}')
        if e.get('splits_sha256') != td._sha(td.SPLITS):
            probs.append(f'member {mid}: labels were read under a different splits.json')
        if e.get('labels_sha256') != _recompute_hash(want):
            probs.append(f'member {mid}: labels_sha256 does not match the subset\'s labels as they are now')
        summ[mid] = {'k': m['k'], 'n_labels': e.get('n_labels'), 'subset': m['subset']}
    return probs, summ


def check_arm(arm_dir):
    """Steps 1-7. Returns (record, problems, warnings)."""
    problems, warns = [], []
    arm_dir = os.path.abspath(arm_dir)
    meta = armlib.read_meta(arm_dir)
    problems += armlib.validate_meta(meta, arm_dir)
    if problems:
        return None, problems, warns
    h, per = armlib.artefact_hash(arm_dir, meta)
    hashed = {os.path.abspath(os.path.join(arm_dir, k)) for k in per}
    lp, lsum = audit_labels(arm_dir, meta)
    problems += lp
    rec = {'arm_id': meta['arm_id'], 'arm_dir': arm_dir, 'hash': h, 'files': per, 'protocols': meta['protocols'],
           'members': [{k: m.get(k) for k in ('id', 'k', 'subset', 'rep')} for m in meta['members']],
           'headline': meta['headline'], 'labels': lsum,
           'meta': {k: meta.get(k) for k in ('label', 'approach', 'family', 'family_label', 'group', 'reference',
                                              'numpy_only', 'numpy_only_reason', 'compute', 'released',
                                              'feature_engineering', 'real_labels')},
           'smoke': {}}
    jobs = ([('ungauged', None)] if 'ungauged' in meta['protocols'] else []) + \
           ([('gauged', L) for L in C.LEADS] if 'gauged' in meta['protocols'] else [])
    sb = smoke_basins()
    # build every smoke batch first (the harness reads data here, outside the audit)
    B = {}
    for protocol, lead in jobs:
        for gid in sb:
            B[(gid, protocol, lead)] = bake.dev_batch(gid, protocol, lead)
    gap = strip_batch(B[(sb[0],) + jobs[0]])
    gap['q_mm'][400:460] = np.nan; gap['q_cms'][400:460] = np.nan
    obs = {gid: bake.dev_obs(gid) for gid in sb}
    mods_before = set(sys.modules)
    timing = {}
    with Audit() as aud:
        t0 = time.process_time()
        arm = Arm(arm_dir)
        rec['smoke']['load_cpu_s'] = round(time.process_time() - t0, 2)
        for protocol, lead in jobs:
            tn = protocol if lead is None else f'{protocol}_L{lead}'
            rmse = []
            c0 = arm.seconds
            for gid in sb:
                b = B[(gid, protocol, lead)]
                o = arm.run([strip_batch(b)], meta['headline'])[0]
                m, Q, nc = S.check_output(o, b['n_target'])
                rmse.append(S.score(obs[gid], m, Q)['rmse'])
            timing[tn] = (arm.seconds - c0) / sum(B[(g, protocol, lead)]['n_target'] for g in sb)
            for mem in arm.members:
                if mem == meta['headline']:
                    continue
                b = B[(sb[1], protocol, lead)]
                S.check_output(arm.run([strip_batch(b)], mem)[0], b['n_target'])
            rec['smoke'][tn] = {'dev_rmse_headline': [round(float(x), 3) for x in rmse]}
            if protocol == 'gauged':
                b = B[(sb[0], protocol, lead)]
                r0 = b['n_warm'] + 200
                o1 = arm.run([strip_batch(b)], meta['headline'])[0]
                bp = strip_batch(b)
                rng = np.random.default_rng(1)
                bp['tw_obs'][r0:] = rng.uniform(0, 30, len(bp['tw_obs']) - r0).astype(np.float32)
                o2 = arm.run([bp], meta['headline'])[0]
                m1, _, _ = S.check_output(o1, b['n_target'])
                m2, _, _ = S.check_output(o2, b['n_target'])
                lim = r0 + lead - b['n_warm']
                d = float(np.max(np.abs(m1[:lim] - m2[:lim])))
                rec['smoke'][tn]['causality_maxdiff'] = d
                if d > 1e-6:
                    problems.append(f'{tn}: prediction for target rows before r0+lead changed by {d:.3g} when '
                                    f'tw_obs after r0 was perturbed: the arm reads water temperature it may not see yet')
                if np.max(np.abs(m1[lim:] - m2[lim:])) == 0:
                    warns.append(f'{tn}: perturbing tw_obs changed nothing at all: is tw_obs used?')
        try:
            S.check_output(arm.run([gap], meta['headline'])[0], gap['n_target'])
        except Exception as e:  # noqa: BLE001
            problems.append(f'discharge-gap batch (60 days of NaN discharge) failed: {type(e).__name__}: {e}')
        b = B[(sb[0],) + jobs[0]]
        o1, o2 = arm.run([strip_batch(b)], meta['headline'])[0], arm.run([strip_batch(b)], meta['headline'])[0]
        d = max(float(np.max(np.abs(np.asarray(o1[k], float) - np.asarray(o2[k], float)))) for k in S.OUT_KEYS)
        rec['smoke']['determinism_maxdiff'] = d
        if d > 1e-9:
            warns.append(f'not deterministic: max diff {d:.3g} between two identical calls')
    rec['smoke']['predict_cpu_ms_per_target_day'] = {k: round(1000 * v, 4) for k, v in timing.items()}
    if aud.label_reads:
        problems.append(f'the arm read water-temperature labels through tempdata at predict time ({aud.label_reads} '
                        'reads); predictions may use only the batch')
    mods = []
    for name in set(sys.modules) - mods_before:
        f = getattr(sys.modules[name], '__file__', None)
        if f:
            mods.append(os.path.abspath(f))
    used = {p for p in aud.paths | set(mods) if p.startswith(C.WTEMP)}
    code_ok = (C.HARNESS + os.sep, os.path.join(C.WTEMP, 'tempdata') + os.sep)
    refdir = os.path.join(C.HARNESS, 'arms_ref') + os.sep
    data_dir = os.path.join(C.WTEMP, 'data') + os.sep
    outside = sorted(p for p in used if p not in hashed and not (p.startswith(code_ok) and not p.startswith(refdir)
                                                                    and p.endswith('.py')))
    rec['smoke']['files_used'] = sorted(os.path.relpath(p, C.WTEMP) for p in used)
    data_reads = [p for p in outside if p.startswith(data_dir)]
    if data_reads:
        problems.append('the arm read data files at predict time (predictions may use only the batch): '
                        + ', '.join(os.path.relpath(p, C.WTEMP) for p in data_reads[:5]))
    other = [p for p in outside if not p.startswith(data_dir)]
    if other:
        problems.append('files used at predict time but not in the hashed artefact (add them to the arm folder or to '
                        'ratchet.json "extra_files"): ' + ', '.join(os.path.relpath(p, C.WTEMP) for p in other))
    nm = len(meta['members'])
    est = sum(timing.get(j, 0) for j in timing if j == 'ungauged') * EXAM_BASIN_DAYS * nm + \
        sum(timing.get(j, 0) for j in timing if j.startswith('gauged')) * 44 * 2922 * nm
    rec['smoke']['exam_cpu_estimate_min'] = round(est / 60, 1)
    rec['harness_hash'] = armlib.harness_hash()[0]
    return rec, problems, warns


def reg_path(arm_id):
    return os.path.join(C.REGISTRY, f'{arm_id}.json')


def register(arm_dir, replace=False):
    if exam_started():
        print('REFUSED: the exam has started or finished; no registrations after that.')
        return 2
    meta = armlib.read_meta(arm_dir)
    p = reg_path(meta['arm_id'])
    old = json.load(open(p)) if os.path.exists(p) else None
    if old and os.path.abspath(arm_dir) != old['arm_dir']:
        print(f'REFUSED: arm_id {meta["arm_id"]} is already registered from {old["arm_dir"]}')
        return 2
    rec, problems, warns = check_arm(arm_dir)
    for w in warns:
        print('WARNING:', w)
    if problems:
        print('NOT REGISTERED:')
        for x in problems:
            print(' -', x)
        return 1
    if old and old['hash'] != rec['hash'] and not replace:
        print(f'REFUSED: {meta["arm_id"]} is registered with a different hash ({old["hash"][:12]} vs now '
              f'{rec["hash"][:12]}). Pass --replace to re-register before the exam (logged).')
        return 2
    rec['registered_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    rec['history'] = (old or {}).get('history', []) + ([{'hash': old['hash'], 'registered_at': old['registered_at'],
                                                         'replaced_at': rec['registered_at']}]
                                                       if old and old['hash'] != rec['hash'] else [])
    os.makedirs(C.REGISTRY, exist_ok=True)
    json.dump(rec, open(p + '.tmp', 'w'), indent=1, default=float)
    os.replace(p + '.tmp', p)
    with open(os.path.join(C.REGISTRY, 'log.jsonl'), 'a') as f:
        f.write(json.dumps({'arm_id': rec['arm_id'], 'hash': rec['hash'], 'at': rec['registered_at'],
                            'replaced': bool(old and old['hash'] != rec['hash'])}) + '\n')
    print(f'REGISTERED {rec["arm_id"]} hash {rec["hash"][:16]} ({len(rec["files"])} files, {len(rec["members"])} '
          f'members); smoke {json.dumps(rec["smoke"], default=float)[:400]}')
    return 0


def registered():
    out = {}
    if os.path.isdir(C.REGISTRY):
        for f in sorted(os.listdir(C.REGISTRY)):
            if f.endswith('.json') and f != 'excluded.json':
                r = json.load(open(os.path.join(C.REGISTRY, f)))
                out[r['arm_id']] = r
    return out


def verify(rec):
    meta = armlib.read_meta(rec['arm_dir'])
    h, per = armlib.artefact_hash(rec['arm_dir'], meta)
    changed = sorted(k for k in set(per) | set(rec['files']) if per.get(k) != rec['files'].get(k))
    return h == rec['hash'], h, changed


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('arm', nargs='?')
    ap.add_argument('--replace', action='store_true')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    if a.list:
        for k, r in registered().items():
            ok, h, ch = verify(r)
            print(f'{k:24s} {r["hash"][:12]} {"OK" if ok else "CHANGED " + str(ch)} {r["arm_dir"]}')
        sys.exit(0)
    if a.verify:
        regs = registered()
        r = regs.get(a.arm) or next((x for x in regs.values() if x['arm_dir'] == os.path.abspath(a.arm)), None)
        if r is None:
            print('NOT REGISTERED'); sys.exit(1)
        ok, h, ch = verify(r)
        print('OK' if ok else f'CHANGED since registration: {ch}')
        sys.exit(0 if ok else 1)
    sys.exit(register(a.arm, a.replace))
