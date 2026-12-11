"""Which Prior Wars inputs are present on this machine. Reads no exam label.

python check_inputs.py [<model> ...]      exit code 0 if every named model is ready, else 1

For each model it loads the adapter and calls dev(), exam_X(), sim_pool() and sim_val() (inputs only; exam_truth() is
never called) and P_predict() on a few dev rows. It also checks the TabPFN-v2 checkpoints, the tabpfn version and, for a
GPU profile, that CUDA is there. Nothing is written.
"""
import importlib
import os
import subprocess
import sys

MODELS = ['gridpulse', 'basindetective', 'bldg_recs', 'bldg_bdg2', 'plantdetective', 'energynet']


def main(names):
    import pw_paths as _P
    import tp_common as tc
    ok_all = True
    if names[:1] == ['--one']:                  # the per-model child: just the model's own block
        return _one(names[1])
    print(f'profile: {_P.PROFILE or "round 1 (CPU)"}   device: {tc.DEVICE}   work: {_P.WORK}')
    for ck in (tc.REG_CKPT, tc.CLF_CKPT):
        have = os.path.exists(ck)
        ok_all &= have
        print(f'  {"ok     " if have else "MISSING"} {ck}')
    try:
        import tabpfn
        v = getattr(tabpfn, '__version__', '?')
        print(f'  tabpfn {v}' + ('' if v == '10.2.0' else '   (round 1 used 10.2.0)'))
    except ImportError:
        ok_all = False
        print('  MISSING tabpfn (pip install tabpfn==10.2.0)')
    if tc.DEVICE != 'cpu':
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f'  GPU {p.name}, {p.total_memory / 2**30:.0f} GiB')
        else:
            ok_all = False
            print('  MISSING a CUDA device (PW_DEVICE is not cpu)')
    ready = []
    for name in names:
        print(f'\n{name}')
        if len(names) > 1:      # one process per model, as the harness runs them: several adapters import training
            r = subprocess.run([sys.executable, os.path.abspath(__file__), '--one', name],   # modules of the same
                               capture_output=True, text=True)                              # name (dataset, ...)
            print(r.stdout.rstrip() or f'  NOT READY: {r.stderr.strip().splitlines()[-1:]}')
            if r.returncode == 0:
                ready.append(name)
            else:
                ok_all = False
            continue
        try:
            a = importlib.import_module(f'adapters.{name}')
            Xd, Yd, _ = a.dev()
            Xe, _ = a.exam_X()
            Xs, _, _ = a.sim_pool()
            Xv, _, _ = a.sim_val()
            a.P_predict(Xd[:4])
        except Exception as e:                      # a missing file, a missing package, a moved checkpoint
            ok_all = False
            print(f'  NOT READY: {type(e).__name__}: {e}')
            continue
        ready.append(name)
        print(f'  ready: dev {len(Xd)} rows x {Xd.shape[1]} features, exam {len(Xe)} rows, '
              f'simulated pool {len(Xs)}, frozen simulated set {len(Xv)}; P runs')
    print('\nready: ' + (' '.join(ready) or 'none'))
    return ok_all



def _one(name):
    try:
        a = importlib.import_module(f'adapters.{name}')
        Xd, Yd, _ = a.dev()
        Xe, _ = a.exam_X()
        Xs, _, _ = a.sim_pool()
        Xv, _, _ = a.sim_val()
        a.P_predict(Xd[:4])
    except Exception as e:                          # a missing file, a missing package, a moved checkpoint
        print(f'  NOT READY: {type(e).__name__}: {e}')
        return False
    print(f'  ready: dev {len(Xd)} rows x {Xd.shape[1]} features, exam {len(Xe)} rows, '
          f'simulated pool {len(Xs)}, frozen simulated set {len(Xv)}; P runs')
    return True

if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1:] or MODELS) else 1)
