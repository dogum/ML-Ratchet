"""Harness guard tests (no exam data is read; nothing is left behind). usage: python3 tests/test_guard.py
Writes results/test_guard.json. Each test prints PASS or FAIL. Run only before the exam."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
import config as C  # noqa: E402
import bake  # noqa: E402
import exam  # noqa: E402
import register as REG  # noqa: E402
import tempdata as td  # noqa: E402

PY = sys.executable
results = {}
TMP = os.path.join(H, 'tmp')
os.makedirs(TMP, exist_ok=True)


def run(args, env=None):
    e = dict(os.environ if env is None else env)
    e.pop(td._GUARD_ENV, None) if env is None else None
    p = subprocess.run([PY] + args, cwd=H, capture_output=True, text=True, env=e)
    return p.returncode, p.stdout + p.stderr


def check(name, cond, detail=''):
    results[name] = {'pass': bool(cond), 'detail': str(detail)[-600:]}
    print(('PASS ' if cond else 'FAIL ') + name + ('' if cond else '\n' + str(detail)[-1500:]), flush=True)


def raises(f, exc=PermissionError):
    try:
        f()
    except exc as e:
        return True, str(e)
    except Exception as e:  # noqa: BLE001
        return False, f'{type(e).__name__}: {e}'
    return False, 'no exception'


assert not os.path.exists(bake.LOCK) and not os.path.exists(bake.DONE), 'run these tests only before the exam'
EX, RG = td.basins('exam')[0], td.basins('region')[0]
RT, DV = td.basins('real_train')[0], td.basins('dev')[0]
made_prereg = not os.path.exists(exam.PREREG_FROZEN)
if made_prereg:                               # a temporary freeze record so --check can pass; removed at the end
    json.dump({'sha256': exam.sha(exam.PREREG), 'at': 'test'}, open(exam.PREREG_FROZEN, 'w'))

try:
    # 1. tempdata guard
    for nm, f in [('td.wt exam basin', lambda: td.wt(EX)), ('td.forcing region basin', lambda: td.forcing(RG)),
                  ('td.discharge exam basin', lambda: td.discharge(EX)),
                  ('td.wt dev basin after 2015-09-30', lambda: td.wt(DV, end='2018-01-01')),
                  ('td.forcing dev basin after 2015-09-30', lambda: td.forcing(DV, end='2016-06-01')),
                  ('td.wt real-train basin (labels only via LabelBudget)', lambda: td.wt(RT)),
                  ('td.dev_frame non-dev basin', lambda: td.dev_frame(RT))]:
        ok, msg = raises(f)
        check(f'tempdata guard: {nm} refused', ok, msg)
    ok, msg = raises(lambda: td.LabelBudget('k9999_r9', ledger=os.path.join(TMP, 'x.json'), member='x'), KeyError)
    check('LabelBudget: unknown subset refused', ok, msg)
    # 2. bake guard
    for nm, f in [('exam_basins', lambda: bake.exam_basins('main')),
                  ('exam_batch', lambda: bake.exam_batch(EX, 'main')),
                  ('exam_obs', lambda: bake.exam_obs(EX, 'main')),
                  ('extremes_masks exam period', lambda: bake.extremes_masks(EX, 'main', None)),
                  ('real_batch exam basin dev window', lambda: bake.real_batch(EX, 'dev')),
                  ('real_batch dev basin main window', lambda: bake.real_batch(DV, 'main')),
                  ('real_batch real-train basin temporal window', lambda: bake.real_batch(RT, 'temporal')),
                  ('dev_batch exam basin', lambda: bake.dev_batch(EX)),
                  ('dev_obs exam basin', lambda: bake.dev_obs(EX)),
                  ('real_train_batch exam basin', lambda: bake.real_train_batch(EX)),
                  ('real_train_batch into exam years', lambda: bake.real_train_batch(RT, '2014-10-01', '2017-09-30')),
                  ('real_train_batch gauged (labels outside LabelBudget)', lambda: bake.real_train_batch(RT, protocol='gauged', lead=1))]:
        ok, msg = raises(f)
        check(f'bake guard: {nm} refused without the exam lock', ok, msg)
    os.environ[td._GUARD_ENV] = 'fake-run'
    ok, msg = raises(lambda: bake.exam_basins('main'))
    check('guard: env var alone (no lock file) is refused', ok, msg)
    ok, msg = raises(lambda: td.wt(EX))
    check('guard: tempdata with env var alone (no lock file) is refused', ok, msg)
    os.environ.pop(td._GUARD_ENV)
    rc, out = run(['-c', f'import bake; bake.exam_obs("{EX}", "main")'],
                  env={**{k: v for k, v in os.environ.items()}, td._GUARD_ENV: 'x'})
    check('guard: a separate process with a fake run id is refused', rc != 0 and 'PermissionError' in out, out)

    # 3. lock naming another run; exam once; registration after start (temporary lock paths)
    tmpd = tempfile.mkdtemp(dir=TMP)
    real = (td.LOCK, bake.LOCK, bake.DONE)
    td.LOCK = bake.LOCK = os.path.join(tmpd, 'EXAM_RUNNING.json')
    bake.DONE = os.path.join(tmpd, 'EXAM_DONE.json')
    try:
        json.dump({'run_id': 'run-A'}, open(bake.LOCK, 'w'))
        ok, msg = raises(lambda: bake._unlock('run-B'))
        check('guard: a lock naming a different run id is refused', ok, msg)
        bake._relock()
        ok, msg = raises(lambda: exam.drive('exam'), exam.Refused)
        check('exam: --run refused while a run is in progress (lock present)', ok and 'in progress' in msg, msg)
        os.remove(bake.LOCK)
        json.dump({'run_id': 'run-A'}, open(bake.DONE, 'w'))
        ok, msg = raises(lambda: exam.preflight(None, 'exam'), exam.Refused)
        check('exam: refused once EXAM_DONE exists (runs once)', ok and 'once' in msg, msg)
        check('register: refused once the exam has started or finished',
              REG.exam_started() and REG.register(os.path.join(H, 'arms_ref', 'climatology')) == 2)
    finally:
        td.LOCK, bake.LOCK, bake.DONE = real
        bake._relock()
        shutil.rmtree(tmpd)

    # 4. preflight passes with the registered arms; PREREG must be frozen and unchanged
    rc, out = run(['exam.py', '--check'])
    check('exam --check passes with the registered arms', rc == 0 and 'CHECK PASSED' in out, out)
    fr = open(exam.PREREG_FROZEN).read()
    os.remove(exam.PREREG_FROZEN)
    rc, out = run(['exam.py', '--check'])
    check('exam --check refuses when PREREG.md is not frozen', rc == 3 and 'not frozen' in out, out)
    open(exam.PREREG_FROZEN, 'w').write(fr)
    orig = open(exam.PREREG, 'rb').read(); st = os.stat(exam.PREREG)
    try:
        open(exam.PREREG, 'ab').write(b'\nH6: added after the freeze\n')
        rc, out = run(['exam.py', '--check'])
        check('exam --check refuses when PREREG.md changed after the freeze', rc == 3 and 'changed after' in out, out)
    finally:
        open(exam.PREREG, 'wb').write(orig); os.utime(exam.PREREG, (st.st_atime, st.st_mtime))
    rc, out = run(['exam.py', '--freeze-prereg'])
    check('exam --freeze-prereg refuses to re-freeze (or refuses placeholders)', rc == 3, out)

    # 5. splits.json is hash-checked
    sp_copy = os.path.join(TMP, 'splits_edit.json')
    shutil.copy(td.SPLITS, sp_copy)
    with open(sp_copy, 'a') as f:
        f.write(' ')
    real_sp = td.SPLITS
    td.SPLITS = sp_copy; td.splits.cache_clear()
    ok, msg = raises(lambda: td.splits(), RuntimeError)
    check('tempdata: an edited splits.json is refused (sha256)', ok, msg)
    td.SPLITS = real_sp; td.splits.cache_clear(); os.remove(sp_copy)

    # 6. unregistered arm folder; naming an unregistered arm
    tdir = os.path.join(H, 'arms_ref', '_guardtest_unregistered')
    shutil.copytree(os.path.join(H, 'arms_ref', 'climatology'), tdir, ignore=shutil.ignore_patterns('work'))
    meta = json.load(open(os.path.join(tdir, 'ratchet.json')))
    meta['arm_id'] = 'guardtest_unregistered'
    json.dump(meta, open(os.path.join(tdir, 'ratchet.json'), 'w'))
    rc, out = run(['exam.py', '--check'])
    check('exam --check refuses an unregistered arm folder', rc == 3 and 'unregistered arm folder' in out, out)
    rc, out = run(['exam.py', '--check', '--arm', 'guardtest_unregistered'])
    check('exam --check --arm <unregistered> is refused', rc == 3 and 'not registered' in out, out)
    rc, out = run(['exam.py', '--rehearsal', '--arm', 'guardtest_unregistered'])
    check('exam --rehearsal --arm <unregistered> is refused', rc == 3, out)
    shutil.rmtree(tdir)

    # 7. changed / added files
    card = os.path.join(H, 'arms_ref', 'climatology', 'card.md')
    orig = open(card, 'rb').read(); st = os.stat(card)
    try:
        open(card, 'ab').write(b'\nedited after registration\n')
        rc, out = run(['exam.py', '--check'])
        check('exam --check refuses a registered arm whose artefact changed', rc == 3 and 'artefact changed' in out, out)
        rc, out = run(['register.py', '--verify', 'climatology'])
        check('register --verify reports the change', rc == 1 and 'card.md' in out, out)
        rc, out = run(['register.py', 'arms_ref/climatology'])
        check('register.py refuses a silent re-registration (needs --replace)', rc == 2 and '--replace' in out, out)
    finally:
        open(card, 'wb').write(orig); os.utime(card, (st.st_atime, st.st_mtime))
    extra = os.path.join(H, 'arms_ref', 'climatology', 'extra_weights.npz')
    try:
        open(extra, 'wb').write(b'x')
        rc, out = run(['exam.py', '--check'])
        check('exam --check refuses an arm with an added file', rc == 3 and 'extra_weights.npz' in out, out)
    finally:
        os.remove(extra)
    rc, out = run(['exam.py', '--check'])
    check('exam --check passes again after restoring the bytes', rc == 0, out)
    ok, msg = raises(lambda: exam.run_worker('no_such_arm', 'rehearsal', 'x'), exam.Refused)
    check('exam worker refuses an unregistered arm id', ok, msg)

    # 8. audits at registration (temporary arm folders, removed afterwards)
    def tmp_arm(name, src='climatology', edit=None, meta_edit=None, ledger_edit=None):
        d = os.path.join(TMP, name)
        if os.path.exists(d):
            shutil.rmtree(d)
        shutil.copytree(os.path.join(H, 'arms_ref', src), d, ignore=shutil.ignore_patterns('work'))
        m = json.load(open(os.path.join(d, 'ratchet.json')))
        m['arm_id'] = name
        if meta_edit:
            meta_edit(m)
        json.dump(m, open(os.path.join(d, 'ratchet.json'), 'w'))
        if edit:
            p = os.path.join(d, 'predict.py')
            src = open(p).read()
            open(p, 'w').write(edit(src))
        if ledger_edit:
            p = os.path.join(d, 'labels_used.json')
            L = json.load(open(p)); ledger_edit(L); json.dump(L, open(p, 'w'))
        return d

    def probs(d):
        rec, pr, w = REG.check_arm(d)
        shutil.rmtree(d)
        return pr

    outside = os.path.join(H, 'arms_ref', 'logistic', 'params.json')
    pr = probs(tmp_arm('guardtest_audit', edit=lambda s: s.replace(
        "_P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')))",
        "_P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')))\n"
        f"_X = open({outside!r}).read()")))
    check('register: audit refuses an arm that reads a file outside its artefact',
          any('not in the hashed artefact' in p for p in pr), pr)
    pr = probs(tmp_arm('guardtest_data', edit=lambda s: s.replace(
        'def predict(batch, member):\n', 'def predict(batch, member):\n    import pandas as _pd; '
        f'_pd.read_parquet({os.path.join(td.PROC, "wt", RT + ".parquet")!r})\n')))
    check('register: audit refuses an arm that reads a data file at predict time',
          any('read data files at predict time' in p for p in pr), pr)
    pr = probs(tmp_arm('guardtest_labels', edit=lambda s: s.replace(
        'def predict(batch, member):\n', 'def predict(batch, member):\n    import tempdata as _t; '
        f'_t._read_wt({RT!r})\n')))
    check('register: audit refuses an arm that reads labels through tempdata at predict time',
          any('read water-temperature labels' in p for p in pr), pr)
    pr = probs(tmp_arm('guardtest_ledger_sy', ledger_edit=lambda L: L['k0030_r1'].__setitem__(
        'station_years', L['k0030_r2']['station_years'])))
    check('register: ledger with the wrong station-years for a member is refused',
          any('differ from curves.json' in p for p in pr), pr)
    pr = probs(tmp_arm('guardtest_ledger_hash', ledger_edit=lambda L: L['kall'].__setitem__('labels_sha256', '0' * 64)))
    check('register: ledger whose labels hash does not match is refused', any('labels_sha256' in p for p in pr), pr)
    pr = probs(tmp_arm('guardtest_ledger_missing', ledger_edit=lambda L: L.pop('k0010_r3')))
    check('register: a member without a ledger entry is refused', any('no ledger entry' in p for p in pr), pr)
    pr = probs(tmp_arm('guardtest_ledger_extra', ledger_edit=lambda L: L.__setitem__('secret', L['kall'])))
    check('register: a ledger entry for an undeclared member is refused', any('does not declare' in p for p in pr), pr)
    pr = probs(tmp_arm('guardtest_cherry', meta_edit=lambda m: m.__setitem__(
        'members', [x for x in m['members'] if x['id'] != 'k0010_r4'])))
    check('register: a real-label arm that drops a curve subset is refused',
          any('every curve subset' in p for p in pr), pr)
    pr = probs(tmp_arm('guardtest_k0', meta_edit=lambda m: (m.__setitem__('members', [{'id': 'kall', 'k': 0, 'subset': 'none'}]))))
    check('register: a k = 0 member whose ledger shows real labels is refused',
          any('declares k = 0' in p for p in pr), pr)

    # 9. causality (gauged arm that reads same-day water temperature)
    d = os.path.join(TMP, 'guardtest_peek')
    os.makedirs(d, exist_ok=True)
    json.dump({'arm_id': 'guardtest_peek', 'label': 'cheat', 'approach': 'other', 'family': 'test', 'group': 'test',
               'protocols': ['gauged'], 'numpy_only': True, 'compute': {'train_cpu_hours': 0},
               'feature_engineering': 'none', 'real_labels': {'dev_use': ['none']},
               'members': [{'id': 'k0', 'k': 0, 'subset': 'none'}], 'headline': 'k0', 'released': 'r0',
               'rungs': [{'id': 'r0', 'change': 'x', 'decision': 'released', 'why': 'test'}]},
              open(os.path.join(d, 'ratchet.json'), 'w'))
    open(os.path.join(d, 'card.md'), 'w').write('test arm that cheats: copies the observed temperature of the same day ' * 2)
    open(os.path.join(d, 'predict.py'), 'w').write(
        'import numpy as np\n'
        'def predict(b, member):\n'
        '    q = np.nan_to_num(np.asarray(b["tw_obs"], float), nan=10.0)[b["n_warm"]:b["n_warm"] + b["n_target"]]\n'
        '    return {k: q for k in ("mean", "q05", "q25", "q50", "q75", "q95")}\n')
    pr = probs(d)
    check('register: causality test refuses a gauged arm that reads same-day water temperature',
          any('may not see yet' in p for p in pr), pr)
finally:
    if made_prereg and os.path.exists(exam.PREREG_FROZEN):
        os.remove(exam.PREREG_FROZEN)

json.dump(results, open(os.path.join(C.RESULTS, 'test_guard.json'), 'w'), indent=1)
n = sum(v['pass'] for v in results.values())
print(f'{n}/{len(results)} passed')
sys.exit(0 if n == len(results) else 1)
