"""Pack Prior Wars round 2's git-ignored inputs into one zip for the Colab A100 run (ROUND2_PREREG.md 7.4-7.5).

Run on the machine that holds the rebuilt inputs, from the repository root:
    python experiments/priorwars/colab/make_bundle.py <out.zip>
Paths in the zip are repository-relative, so colab/setup.sh unpacks it on top of a clone of this branch. The list is
what the six adapters open (sim_pool, sim_val, dev, exam_X, exam_truth, baselines_exam, P_predict), traced on
11 Dec 2026, plus the TabPFN weights ($TABPFN_WEIGHTS). MANIFEST.json gives every file's size and sha256."""
import hashlib
import json
import os
import sys
import zipfile

V1R = 'experiments/priorwars/work/v1/road/roadsim-roaddata-v1.0'
V1B = 'experiments/priorwars/work/v1/bldg/detective'
PATHS = [
    'models/basindetective/work/bank/v3', 'models/basindetective/work/bank/v4', 'models/basindetective/work/feats',
    'models/gridpulse/work/data/bank_train_p1', 'models/gridpulse/work/data/bank_train_p1b',
    'models/gridpulse/work/data/noise.npz', 'models/gridpulse/work/data/val_p2s.npz',
    'shared/grid/data/proc/frequency/GB/events', 'shared/grid/data/proc/frequency/GB/genmix.parquet',
    'shared/grid/data/proc/frequency/gb_events.parquet',
    'models/plantdetective/work/data/set_v2.npz',
    'models/plantdetective/work/data/models/R4_ens_s0.npz', 'models/plantdetective/work/data/models/R4_ens_s1.npz',
    'models/plantdetective/work/data/models/R4_ens_s2.npz',
    'experiments/priorwars/work/plantdetective',
    f'{V1B}/feats/f2', f'{V1B}/feats/real',
    f'{V1R}/energynet/src', f'{V1R}/energynet/rungs.json', f'{V1R}/roadsim', f'{V1R}/realdata',
    *[f'{V1R}/energynet/ckpt/{m}.npz' for m in ('r5_phev', 'r6_s1', 'r6_s2', 'r6_s3', 'r6_s4')],
    f'{V1R}/energynet/data/bank_train_v4', f'{V1R}/energynet/data/bank_val_v4', f'{V1R}/energynet/data/exam_ved.parquet',
    *[f'{V1R}/energynet/data/real_ved_{s}{e}' for s in ('dev', 'exam') for e in ('.npz', '_meta.parquet')],
]


def files(p):
    if os.path.isfile(p):
        yield p
        return
    if not os.path.isdir(p):
        sys.exit(f'missing: {p}')
    for root, dirs, fs in os.walk(p):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for f in sorted(fs):
            yield os.path.join(root, f)


def main(out):
    w = os.environ.get('TABPFN_WEIGHTS') or 'experiments/priorwars/work/weights'
    items = [(f, f.replace(os.sep, '/')) for p in PATHS for f in files(p)]
    items += [(f, 'experiments/priorwars/work/weights/' + os.path.relpath(f, w).replace(os.sep, '/')) for f in files(w)]
    man = {}
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
        for src, arc in items:
            b = open(src, 'rb').read()
            man[arc] = {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
            z.writestr(arc, b)
        z.writestr('experiments/priorwars/colab/MANIFEST.json', json.dumps(man, indent=0, sort_keys=True))
    print(f'{out}: {len(man)} files, {sum(v["bytes"] for v in man.values()) / 1e6:.0f} MB')


if __name__ == '__main__':
    main(sys.argv[1])
