"""Prior Wars round 2 (experiments/priorwars/round2.py, ROUND2_PREREG.md) is opt-in and leaves round 1 alone.

- With PW_PROFILE unset, the harness constants are round 1's: n_estimators 2 and the R_max(F) values that Amendment A1
  lists in the frozen PREREG.md.
- With PW_PROFILE=round2, a toy model runs every stage end to end (tune_dev, tune_sim, freeze, exam_predict, score) in
  its own work folder, under round 2's settings, and the gates still hold: no exam prediction without a round-2
  freeze, no second score.

TabPFN is replaced by ridge and logistic regression, so no weights, GPU or exam data are needed. The harness imports
torch and scikit-learn at module level; without them these tests skip.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PW = ROOT / "experiments" / "priorwars"
pytestmark = pytest.mark.skipif(not (PW / "round2.py").exists(), reason="experiments/priorwars/round2.py not present")
pytest.importorskip("torch")
pytest.importorskip("sklearn")


def run(code: str, work: Path, profile: str = "") -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PW_")}
    env.update(ML_RATCHET_WORK=str(work), PYTHONPATH=str(PW), PYTHONDONTWRITEBYTECODE="1")
    if profile:
        env["PW_PROFILE"] = profile
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, cwd=PW, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return r.stdout


def test_round1_settings_are_unchanged(tmp_path):
    out = run("""
        import json, harness as h, tp_common as tc
        print(json.dumps(dict(n_est=h.N_EST, fork=h.FORK, cap=h.ROW_CAP, ladder=h.CTX_LADDER, device=tc.DEVICE, mem=tc._MEM,
                              rmax={F: h.r_max(F) for F in (150, 86, 12, 112, 171, 149)}, lc=h.lc_ks(2000), root=h.ROOT)))
    """, tmp_path)
    s = json.loads(out.strip().splitlines()[-1])
    assert s["n_est"] == 2 and s["fork"] is True and s["cap"] is None and s["ladder"] is None
    assert s["device"] == "cpu" and s["mem"] == {"memory_saving_mode": True, "fit_mode": "low_memory"}
    # Amendment A1: BasinDetective 1,152; GridPulse 2,048; RECS 2,560; BDG2 1,600; PlantDetective 1,024; EnergyNet 1,152
    assert s["rmax"] == {"150": 1152, "86": 2048, "12": 2560, "112": 1600, "171": 1024, "149": 1152}
    assert s["lc"] == [5, 10, 20, 40, 80, 160, 320]
    assert s["root"].endswith("/priorwars")


def test_round1rerun_keeps_round1_settings(tmp_path):
    """The control of ROUND2_PREREG.md 7.2: round 1's constants, only the fork and the test batch changed."""
    out = run("""
        import json, harness as h
        print(json.dumps(dict(n_est=h.N_EST, fork=h.FORK, cap=h.ROW_CAP, ladder=h.CTX_LADDER, bs=h.PREDICT_BS, a3=h.NO_2048,
                              simdev=h.SIMDEV_SIM_MAX, rmax={F: h.r_max(F) for F in (150, 86, 12, 112, 171, 149)},
                              lc=h.lc_ks(2000), work=h._P.WORK)))
    """, tmp_path, profile="round1rerun")
    s = json.loads(out.strip().splitlines()[-1])
    assert s["n_est"] == 2 and s["fork"] is False and s["cap"] is None and s["ladder"] is None
    assert s["bs"] == 4096 and s["a3"] is True and s["simdev"] == 1024
    assert s["rmax"] == {"150": 1152, "86": 2048, "12": 2560, "112": 1600, "171": 1024, "149": 1152}
    assert s["lc"] == [5, 10, 20, 40, 80, 160, 320]
    assert s["work"].endswith("/priorwars/round1rerun")


def test_round2_prereg_is_lf_and_names_every_changed_setting():
    txt = (PW / "ROUND2_PREREG.md").read_bytes().decode("utf-8")
    assert "\r" not in txt, "ROUND2_PREREG.md is hashed when a run freezes it: keep LF line endings"
    sys.path.insert(0, str(PW))
    try:
        import round2
    finally:
        sys.path.remove(str(PW))
    S = round2.SETTINGS
    assert f"| {S['N_EST']} |" in txt
    for n in (S["ROW_CAP"], S["SIMDEV_SIM_MAX"], *S["CTX_LADDER"], *S["LC_KS_ALL"][-2:]):
        assert f"{n:,}" in txt, f"{n} is set in round2.py but not stated in ROUND2_PREREG.md"


TOY = """
    import json, os, runpy, shutil, sys, types
    import numpy as np
    import harness as h, tp_common as tc, pw_paths as P
    from sklearn.linear_model import LogisticRegression, Ridge

    used = []
    class Reg:
        def __init__(s, n): used.append(n); s.m = Ridge(1e-3)
        def fit(s, X, y): s.n = len(X); s.m.fit(X, y); return s
        def predict(s, X): return s.m.predict(X)
    class Clf(Reg):
        def __init__(s, n): used.append(n); s.m = LogisticRegression()
        def fit(s, X, y): s.m.fit(X, y); s.classes_ = s.m.classes_; return s
        def predict_proba(s, X): return s.m.predict_proba(X)
    tc.regressor = lambda n_estimators=4, seed=0, **kw: Reg(n_estimators)
    tc.classifier = lambda n_estimators=4, seed=0, **kw: Clf(n_estimators)

    a = types.ModuleType('adapters.toy'); a.__doc__ = 'Toy model for the round-2 harness test.'
    w = np.array([1.0, -2.0, 0.5, 0.0])
    def table(n, seed, shift=0.0):
        r = np.random.default_rng(seed); X = r.normal(size=(n, 4)).astype(np.float32)
        y = X @ w + shift + 0.3 * r.normal(size=n)
        return X, {'y': y, 'c': (y > 0).astype(float)}, np.arange(n)
    a.TITLE, a.HEADLINE, a.UNIT = 'Toy', 'mean of -MAE and AUC', 'row'
    a.TARGETS = [dict(name='y', kind='reg'), dict(name='c', kind='clf')]
    a.metrics = lambda n: ['mae'] if n == 'y' else ['auc']
    a.norm = lambda X: X / 2
    a.dev = lambda: table(1400, 1, 0.5)
    a.exam_X = lambda: (table(300, 2, 0.5)[0], np.arange(300))
    a.exam_truth = lambda: (table(300, 2, 0.5)[1], np.arange(300))
    a.sim_pool = lambda: table(9000, 3)
    a.sim_val = lambda: table(600, 4)
    a.P_predict = lambda X: {'y': X @ w, 'c': 1 / (1 + np.exp(-(X @ w)))}
    sys.modules['adapters.toy'] = a

    assert P.WORK.endswith('/priorwars/round2') and h.ROOT == P.WORK and not h.FORK
    h.tune_dev('toy'); h.tune_sim('toy')
    ts = json.load(open(f'{P.WORK}/toy/tune_sim.json'))
    assert ts['chosen_ctx'] in h.CTX_LADDER and 'raw@2048' in ts['grid'], ts['grid'].keys()
    kept = [int(k.split('@')[1]) for k in ts['grid'] if k.startswith(ts['chosen_prep'])]
    assert max(kept) <= 2 * ts['chosen_ctx'], 'the ladder stops at the first step that does not gain'

    def gate(fn):
        try: fn('toy')
        except AssertionError as e: return str(e)
        return None
    assert 'not frozen' in gate(h.exam_predict), 'round 2 must not accept the shipped round-1 freeze'
    shutil.copy(f'{P.HERE}/ROUND2_PREREG.md', f'{P.WORK}/PREREG.md')
    n = sum(l.startswith('## ') and l[3].isdigit() for l in open(f'{P.WORK}/PREREG.md', encoding='utf-8'))
    sys.argv = ['prereg_section.py', 'toy', str(n)]
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): runpy.run_path(f'{P.HERE}/prereg_section.py', run_name='__main__')
    assert buf.getvalue().startswith(f'## {n}. Toy')
    open(f'{P.WORK}/PREREG.md', 'a', encoding='utf-8', newline='').write('\\n' + buf.getvalue())
    sys.argv = ['freeze.py', 'toy']; runpy.run_path(f'{P.HERE}/freeze.py', run_name='__main__')
    h.exam_predict('toy'); h.score('toy', B=40)
    assert 'already scored' in gate(h.score)
    R = json.load(open(f'{P.WORK}/toy/exam_scores.json'))
    assert set(R['arms']) >= {'P', 'G-dev', 'G-sim', 'G-sim+dev'}
    assert set(used) == {8}, used                       # every fit asked for round 2's n_estimators
    assert {int(k) for k in R['lc'] if k != 'all'} == {5, 10, 20, 40, 80, 160, 320, 640, 1280}
    log = open(f'{P.WORK}/toy/log.txt').read()
    assert 'G-dev 1400 of 1400 real rows' in log and '+ 1400 real (R_max 10000)' in log, log
    assert not os.path.exists(f'{os.path.dirname(P.WORK)}/toy'), 'round 2 wrote outside its own folder'
    print('ok')
"""


def test_round2_runs_a_toy_model_end_to_end(tmp_path):
    assert run(TOY, tmp_path, profile="round2").strip().endswith("ok")
    assert (tmp_path / "priorwars" / "round2" / "prereg_log.json").exists()
