"""Assemble a released arm folder from its candidate rungs (agent Rb).

usage: python3 finalize.py ARM       (ARM in r1, r2, r3; reads <arm>/work/rungs.json, written by hand from the gates)
  - copies the released rung's weights (+ R1 calibrations) and arm.json into <arm>/, writes predict.py
  - writes ratchet.json (members = the 15 curve members, rungs log, compute summed from every training record)
  - checks the ledger holds exactly the 15 members
card.md is written by hand.
"""
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_lib as T  # noqa: E402

LABEL = {'r1': 'StreamHeat calibrated on the member labels (pooled) + shared LSTM on the discrepancy',
         'r2': 'StreamHeat (P0) Tw as input + shared LSTM on the residual obs - P0',
         'r3': 'Shared LSTM on real labels + heat-budget penalty in the loss (PINN-style)'}
FE = {'r1': 'shared learner inputs (16 daily + 18 static) + StreamHeat Tw with the member pooled-calibrated thermal '
            'parameters (physics_shared on the batch); residual head centred on it',
      'r2': 'shared learner inputs (16 daily + 18 static) + StreamHeat default-parameter Tw (physics_shared on the '
            'batch); residual head centred on it',
      'r3': 'shared learner inputs only (16 daily + 18 static); physics (StreamHeat T_e, T_in, beta, tau with '
            'default parameters) enters the training loss only'}


def compute(arm):
    tot, n, notes = 0.0, 0, []
    for f in sorted(glob.glob(os.path.join(T.arm_dir(arm), 'work', 'cand', '*', 'work', 'train', '*.json'))):
        r = json.load(open(f))
        tot += r['train_cpu_s'] + r.get('prep_cpu_s', 0.0)
        n += 1
    cal = 0.0
    if arm == 'r1':
        for f in glob.glob(os.path.join(T.arm_dir(arm), 'work', 'calib', '*', '*.json')):
            cal += json.load(open(f))['cpu_s']
    notes.append(f'{n} training runs (4,000 steps each, one thread) over all rungs, incl. source/physics prep')
    if cal:
        notes.append(f'R1 pooled calibrations {cal / 3600:.2f} CPU-h (15 members)')
    return {'train_cpu_hours': round((tot + cal) / 3600, 3), 'training_runs': n,
            'calibration_cpu_hours': round(cal / 3600, 3), 'notes': '; '.join(notes)}


def main(arm):
    import bake
    d = T.arm_dir(arm)
    R = json.load(open(os.path.join(d, 'work', 'rungs.json')))
    rel = [r['id'] for r in R['rungs'] if r['decision'] == 'released']
    assert len(rel) == 1, rel
    rel = rel[0]
    mem = [T.K0] + bake.curve_members()
    T.copy_release(arm, rel, mem)
    if T.rung(arm, rel)['arm'].get('params') == 'calib':
        os.makedirs(os.path.join(d, 'calib'), exist_ok=True)
        for m in mem:
            shutil.copy2(os.path.join(T.cand_dir(arm, rel), 'calib', f'{m["id"]}.json'),
                         os.path.join(d, 'calib', f'{m["id"]}.json'))
    led = json.load(open(os.path.join(d, 'labels_used.json')))
    assert sorted(led) == sorted(m['id'] for m in mem if m['k'] > 0), sorted(led)
    meta = {'arm_id': T.ARMS[arm], 'label': LABEL[arm], 'approach': arm.upper(), 'family': 'lstm',
            'family_label': 'LSTM (shared learner)', 'group': 'realphys', 'protocols': ['ungauged'],
            'numpy_only': True, 'numpy_only_reason': '',
            'compute': compute(arm), 'feature_engineering': FE[arm],
            'real_labels': {'dev_use': ['gate'],
                            'notes': 'real-train labels through tempdata.LabelBudget, all 15 curve subsets; dev only '
                                     'for the rung gate (kall)' + ('; R1 calibrates on the same member labels'
                                                                   if arm == 'r1' else '')},
            'members': mem, 'headline': 'kall', 'extra_files': T.extra_files(d), 'margin': 0.01,
            'rule': 'ARMS_GUIDE section 6, real-label arms: keep a rung if the kall dev median RMSE falls by > 0.10 '
                    'degC AND the frozen sim val skill does not fall by more than 0.01; rungs screened on kall only',
            'rungs': R['rungs'], 'released': rel, 'physics_shared_sha256': T.PS_SHA}
    meta.update({k: v for k, v in R.items() if k not in ('rungs',)})
    json.dump(meta, open(os.path.join(d, 'ratchet.json'), 'w'), indent=1)
    print(json.dumps(meta['compute']), rel)


if __name__ == '__main__':
    main(sys.argv[1])
