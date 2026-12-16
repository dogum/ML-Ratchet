"""The forcing switch is default-off: the default realdata path gives byte-identical outputs to the committed code.

    python -I experiments/water-forcing/check_default_identical.py [REF]      (REF: a git ref, default HEAD)

Extracts shared/water/watersim/watersim from REF (`git archive`) into a temporary folder and runs the same calls
through REF's realdata and the working tree's realdata, in separate processes, then compares sha256 hashes of every
output (DataFrame values, index and columns, meta and info dicts):
  A. a stand-in WaterData (synthetic forcing 1951-2023, as tests/test_watersim_v11.py uses): 400 random_forcing draws
     (seeds 0-199, years 4 and 9; exact_years False and True), free_windows, check_window on 6 windows,
     nonexam_forcing on 3 windows;
  B. the real Caravan ERA5-Land forcing of the 52 DEV basins (if the data root has it): one random_forcing draw per dev
     basin (basin_id fixed, seed 20261211 + k) and nonexam_forcing WY2001-2008. Dev basins and non-exam windows only;
     nothing is summarised, the frames are only hashed.
Writes experiments/water-forcing/results/default_identity.json.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WATER = os.path.join(REPO, 'shared', 'water')

CHILD = r'''
import hashlib, json, os, sys, types
pkg_parent, water = sys.argv[1], sys.argv[2]
sys.path[:0] = [pkg_parent, water]
import numpy as np, pandas as pd
from watersim import realdata
assert os.path.dirname(realdata.__file__).startswith(pkg_parent), realdata.__file__

def h(obj):
    m = hashlib.sha256()
    if isinstance(obj, pd.DataFrame):
        m.update(np.ascontiguousarray(obj.to_numpy()).tobytes()); m.update(str(list(obj.columns)).encode())
        m.update(np.asarray(obj.index.asi8).tobytes()); m.update(str(obj.dtypes.tolist()).encode())
    else:
        m.update(json.dumps(obj, sort_keys=True, default=str).encode())
    return m.hexdigest()

out = {}
idx = pd.date_range('1951-01-01', '2023-12-30', freq='D')
rng = np.random.default_rng(0)
ff = pd.DataFrame({c: rng.random(len(idx)).astype(np.float32) for c in ['P', 'T_mean', 'T_min', 'T_max', 'SRAD',
                   'vp', 'wind', 'PET']}, index=idx)
fake = types.SimpleNamespace(basins=lambda region='camels', split=None: ['camels_00000001', 'camels_00000002'],
                             forcing=lambda b, start=None, end=None, extras=True: ff.loc[start:end] * (2 if b.endswith('2') else 1),
                             forcing_meta=lambda b: {'basin_id': b})
realdata._wd = lambda: fake
out['free_windows'] = h(realdata.free_windows())
for a, b in [('1980-01-01', '1985-01-01'), ('1989-09-30', '1989-10-01'), ('2000-01-01', '2001-01-01'),
             ('2015-09-30', '2015-10-01'), ('1960-01-01', '1999-10-01'), ('2016-01-01', '2016-02-01')]:
    try:
        realdata.check_window(a, b); out[f'check {a} {b}'] = 'ok'
    except PermissionError as e:
        out[f'check {a} {b}'] = 'PermissionError ' + str(e)
for a, b in [('1960-01-01', '1965-12-31'), ('2000-10-01', '2008-09-30'), ('1951-01-01', '1951-01-31')]:
    df, meta = realdata.nonexam_forcing('camels_00000002', a, b)
    out[f'nonexam {a} {b}'] = [h(df), h(meta)]
for exact in (False, True):
    for years in (4, 9):
        for seed in range(200):
            try:
                df, meta, info = realdata.random_forcing(seed, years=years, exact_years=exact)
                out[f'rf {exact} {years} {seed}'] = [h(df), h(meta), h(info)]
            except PermissionError as e:
                out[f'rf {exact} {years} {seed}'] = 'PermissionError ' + str(e)
if len(sys.argv) > 3:                                    # real dev-basin ERA5-Land
    import importlib
    del realdata._wd
    importlib.reload(realdata)
    sp = json.load(open(os.path.join(water, 'data', 'proc', 'splits.json')))['camels_us']
    for k, b in enumerate(sp['dev']):
        df, meta, info = realdata.random_forcing(20261211 + k, years=5, basin_id=b)
        out[f'real rf {b}'] = [h(df), h(meta), h(info)]
        df, meta = realdata.nonexam_forcing(b, '2000-10-01', '2008-09-30')
        out[f'real nonexam {b}'] = [h(df), h(meta)]
print(json.dumps(out))
'''


def run(pkg_parent, real):
    env = dict(os.environ, PYTHONHASHSEED='0', ML_RATCHET_WATER=os.environ.get('ML_RATCHET_WATER') or WATER)
    args = [sys.executable, '-I', '-c', CHILD, pkg_parent, WATER] + (['real'] if real else [])
    r = subprocess.run(args, capture_output=True, text=True, env=env, cwd=tempfile.gettempdir())
    if r.returncode:
        raise SystemExit(r.stderr[-3000:])
    return json.loads(r.stdout)


def main(ref='HEAD'):
    real = os.path.isdir(os.path.join(os.environ.get('ML_RATCHET_WATER') or WATER, 'data', 'proc', 'caravan', 'camels'))
    with tempfile.TemporaryDirectory() as tmp:
        tar = subprocess.run(['git', '-C', REPO, 'archive', ref, 'shared/water/watersim/watersim'], capture_output=True,
                             check=True).stdout
        subprocess.run(['tar', '-x', '-C', tmp], input=tar, check=True)
        old_parent = os.path.join(tmp, 'shared', 'water', 'watersim')
        old = run(old_parent, real)
    new = run(os.path.join(WATER, 'watersim'), real)
    keys = sorted(set(old) | set(new))
    differ = [k for k in keys if old.get(k) != new.get(k)]
    rep = {'ref': ref, 'ref_commit': subprocess.run(['git', '-C', REPO, 'rev-parse', ref], capture_output=True,
                                                    text=True).stdout.strip(),
           'outputs_compared': len(keys), 'differ': differ, 'real_dev_basins_included': real,
           'n_permission_errors': sum(1 for k in keys if str(new.get(k)).startswith('PermissionError')),
           'what': 'sha256 of every output of the default realdata calls, REF code vs the working tree'}
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    with open(os.path.join(HERE, 'results', 'default_identity.json'), 'w') as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    return 0 if not differ else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
