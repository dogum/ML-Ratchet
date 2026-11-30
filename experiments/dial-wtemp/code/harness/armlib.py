"""Loading, validating and hashing arms (one arm per process: arms may have sibling modules with the same names).

An arm is a folder with predict.py (predict(batch, member) -> dict; optional predict_many(batches, member) -> list),
card.md, ratchet.json and, for arms that used real-train labels, labels_used.json (written by tempdata.LabelBudget).
See HARNESS.md, "The arm contract"."""
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import numpy as np  # noqa: E402

IGNORE_DIRS = {'work', '__pycache__', '.numba', 'logs', '.ipynb_checkpoints', '.venv', 'venv', '.pytest_cache'}
IGNORE_SUFFIX = ('.log', '.pyc', '.swp', '.tmp')
REQUIRED = ['arm_id', 'label', 'approach', 'family', 'group', 'protocols', 'numpy_only', 'compute',
            'feature_engineering', 'real_labels', 'members', 'rungs', 'released']
APPROACHES = {'P0': '-', 'S1': '0-2', 'S2': '0-2', 'S3': '3', 'G1': '-', 'R1': '4', 'R2': '4-5', 'R3': '4-5',
              'R4': '5', 'R5': '6', 'A1': '-', 'baseline': '-', 'other': '-'}
DEV_USES = {'gate', 'widen', 'sim_calibration', 'none'}


def read_meta(arm_dir):
    with open(os.path.join(arm_dir, 'ratchet.json')) as f:
        return json.load(f)


def curve_ids():
    import tempdata as td
    c = td.curves()
    return c, {sid: len(v) for sid, v in c['subsets'].items()}


def validate_meta(meta, arm_dir):
    errs = []
    for k in REQUIRED:
        if k not in meta:
            errs.append(f'ratchet.json: missing "{k}"')
    if errs:
        return errs
    if meta['approach'] not in APPROACHES:
        errs.append(f'approach must be one of {sorted(APPROACHES)}')
    if not meta['protocols'] or not set(meta['protocols']) <= {'ungauged', 'gauged'}:
        errs.append('protocols must be a non-empty subset of ["ungauged", "gauged"]')
    if not isinstance(meta['numpy_only'], bool):
        errs.append('numpy_only must be true/false')
    if meta['numpy_only'] is False and not meta.get('numpy_only_reason'):
        errs.append('numpy_only is false: give numpy_only_reason')
    if not isinstance(meta['compute'], dict) or 'train_cpu_hours' not in meta['compute']:
        errs.append('compute.train_cpu_hours is required (single-thread CPU-hours of training, all rungs and members)')
    rl = meta['real_labels']
    if not isinstance(rl, dict) or 'dev_use' not in rl:
        errs.append('real_labels must be a dict with "dev_use" (list from gate, widen, sim_calibration, none)')
    elif not set(rl['dev_use']) <= DEV_USES:
        errs.append(f'real_labels.dev_use must be a subset of {sorted(DEV_USES)}')
    # members (the learning curve)
    c, sizes = curve_ids()
    ms = meta['members']
    if not isinstance(ms, list) or not ms:
        errs.append('members must be a non-empty list')
        return errs
    ids = [m.get('id') for m in ms]
    if len(set(ids)) != len(ids):
        errs.append('member ids must be unique')
    used = set()
    for m in ms:
        for k in ('id', 'k', 'subset'):
            if k not in m:
                errs.append(f'member {m.get("id")}: missing "{k}"')
        if m.get('subset') == 'none':
            if m.get('k') != 0:
                errs.append(f'member {m.get("id")}: subset "none" needs k = 0')
        elif m.get('subset') not in sizes:
            errs.append(f'member {m.get("id")}: subset {m.get("subset")} is not in curves.json')
        elif sizes[m['subset']] != m.get('k'):
            errs.append(f'member {m.get("id")}: k = {m.get("k")} but subset {m["subset"]} has {sizes[m["subset"]]} '
                        'station-years')
        else:
            used.add(m['subset'])
    if used:          # a real-label arm reports the WHOLE frozen curve (no cherry-picked subsets)
        miss = sorted(set(c['required']) - used)
        if miss:
            errs.append(f'a real-label arm must include every curve subset: missing {miss}')
    if 'headline' not in meta or meta['headline'] not in ids:
        errs.append('"headline" must name one member (the arm\'s row on the main boards; usually the largest k)')
    rel = [r for r in meta['rungs'] if r.get('decision') == 'released']
    if len(rel) != 1 or rel[0].get('id') != meta['released']:
        errs.append('exactly one rung must have decision "released" and its id must equal "released"')
    for r in meta['rungs']:
        for k in ('id', 'change', 'decision', 'why'):
            if k not in r:
                errs.append(f'rung {r.get("id")}: missing "{k}"')
        if r.get('decision') not in ('base', 'kept', 'rejected', 'released'):
            errs.append(f'rung {r.get("id")}: decision must be base/kept/rejected/released')
    if not os.path.exists(os.path.join(arm_dir, 'card.md')) or os.path.getsize(os.path.join(arm_dir, 'card.md')) < 50:
        errs.append('card.md missing or empty')
    if not os.path.exists(os.path.join(arm_dir, 'predict.py')):
        errs.append('predict.py missing')
    return errs


def artefact_files(arm_dir, meta=None):
    """Every file of the frozen artefact: the arm folder (minus work/, caches, logs) + meta['extra_files']."""
    arm_dir = os.path.abspath(arm_dir)
    files = []
    for root, dirs, fs in os.walk(arm_dir):
        dirs[:] = sorted(d for d in dirs if d not in IGNORE_DIRS)
        files += [os.path.join(root, f) for f in sorted(fs) if not f.endswith(IGNORE_SUFFIX)]
    for x in (meta or {}).get('extra_files', []):
        p = os.path.abspath(os.path.join(arm_dir, x))
        if os.path.isdir(p):
            for root, dirs, fs in os.walk(p):
                dirs[:] = sorted(d for d in dirs if d not in IGNORE_DIRS)
                files += [os.path.join(root, f) for f in sorted(fs) if not f.endswith(IGNORE_SUFFIX)]
        else:
            files.append(p)
    return sorted(set(files))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def artefact_hash(arm_dir, meta=None):
    meta = meta if meta is not None else read_meta(arm_dir)
    arm_dir = os.path.abspath(arm_dir)
    per = {os.path.relpath(p, arm_dir): sha256_file(p) for p in artefact_files(arm_dir, meta)}
    return hashlib.sha256(json.dumps(per, sort_keys=True).encode()).hexdigest(), per


def harness_hash():
    """Hash of the harness code, tempdata code and the frozen data files (recorded at registration and in the exam)."""
    per = {}
    for f in sorted(os.listdir(C.HARNESS)):
        if f.endswith('.py'):
            per[f] = sha256_file(os.path.join(C.HARNESS, f))
    td_dir = os.path.join(C.WTEMP, 'tempdata')
    for f in sorted(os.listdir(td_dir)):
        if f.endswith('.py'):
            per['tempdata/' + f] = sha256_file(os.path.join(td_dir, f))
    for rel in ('data/proc/splits.json', 'data/proc/curves.json', 'data/proc/extremes.parquet',
                'tempdata/vendor/VENDOR.json'):
        p = os.path.join(C.WTEMP, rel)
        if os.path.exists(p):
            per[rel] = sha256_file(p)
    return hashlib.sha256(json.dumps(per, sort_keys=True).encode()).hexdigest(), per


class Arm:
    """Loads predict.py of one arm. .run(batches, member) returns raw outputs."""

    def __init__(self, arm_dir):
        self.dir = os.path.abspath(arm_dir)
        self.meta = read_meta(self.dir)
        if self.dir not in sys.path:
            sys.path.insert(0, self.dir)
        name = 'wtemp_arm_' + ''.join(ch if ch.isalnum() else '_' for ch in self.meta.get('arm_id', 'x'))
        spec = importlib.util.spec_from_file_location(name, os.path.join(self.dir, 'predict.py'))
        self.mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = self.mod
        spec.loader.exec_module(self.mod)
        if not hasattr(self.mod, 'predict'):
            raise AttributeError('predict.py has no predict(batch, member)')
        if len(inspect.signature(self.mod.predict).parameters) < 2:
            raise TypeError('predict must take (batch, member)')
        self.members = [m['id'] for m in self.meta['members']]
        self.seconds = 0.0
        self.calls = 0

    def run(self, batches, member):
        if member not in self.members:
            raise KeyError(f'{member} is not a member of {self.meta["arm_id"]}')
        t0 = time.process_time()
        if hasattr(self.mod, 'predict_many') and len(batches) > 1:
            outs = list(self.mod.predict_many(batches, member))
        else:
            outs = [self.mod.predict(b, member) for b in batches]
        self.seconds += time.process_time() - t0
        self.calls += len(batches)
        if len(outs) != len(batches):
            raise ValueError('predict_many returned a different number of outputs')
        return outs


def load_predict(arm_dir):
    """For wrapper arms (e.g. a conformal layer around another arm): the wrapped arm's predict and module. List the
    wrapped folder in the wrapper's "extra_files" (so it is hashed)."""
    a = Arm(arm_dir)
    return a.mod.predict, a.mod


def strip_batch(b):
    """A defensive copy (arms must not mutate inputs the harness reuses)."""
    c = dict(b)
    for k in ('forcing', 'attrs', 'static', 'tw_obs', 'q_mm', 'q_cms', 'dates', 'doy'):
        if k in c and isinstance(c[k], np.ndarray):
            c[k] = c[k].copy()
    c['classes'] = list(b['classes'])
    return c
