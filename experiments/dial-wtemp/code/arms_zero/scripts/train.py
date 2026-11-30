"""Agent Z (zero real labels) training driver: one candidate rung = one folder <arm>/work/<rung>/ with predict.py,
ratchet.json (stub), card.md (stub) and weights/k0.npz, trained with the shared learner (learner.train_member).
usage: python3 train.py <arm> <rung>      arm in s1, s2, s3   (resumable: learner checkpoints every 250 steps)"""
import json, os, shutil, sys, time
ZERO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/claude/wtemp/arms_common'); sys.path.insert(0, '/home/claude/wtemp/harness')
sys.path.insert(0, os.path.join(ZERO, 'scripts'))
import numpy as np  # noqa
import learner as L  # noqa
import recipes as R  # noqa

ARMDIR = {'s1': 's1_simonly', 's2': 's2_domrand', 's3': 's3_domadapt'}


def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)


def cand_dir(arm, rung):
    return os.path.join(ZERO, ARMDIR[arm], 'work', rung)


def stub(d, arm, rung, note):
    os.makedirs(os.path.join(d, 'weights'), exist_ok=True)
    shutil.copy('/home/claude/wtemp/arms_common/templates/predict_learner.py', os.path.join(d, 'predict.py'))
    meta = {'arm_id': f'z_{arm}_{rung}_cand', 'label': f'{arm.upper()} candidate {rung} (agent Z; under work/, not an arm)',
            'approach': arm.upper(), 'family': 'lstm', 'family_label': 'LSTM (shared learner)', 'group': 'zero',
            'protocols': ['ungauged'], 'numpy_only': True, 'numpy_only_reason': '',
            'compute': {'train_cpu_hours': 0.0, 'notes': ''}, 'feature_engineering': 'shared learner inputs',
            'real_labels': {'dev_use': ['gate'], 'notes': 'none'},
            'members': [{'id': 'k0', 'k': 0, 'subset': 'none', 'rep': 0}], 'headline': 'k0',
            'extra_files': ['../../../../arms_common/learner.py'], 'margin': 0.01, 'rule': 'candidate',
            'rungs': [{'id': rung, 'change': note, 'decision': 'base', 'why': 'candidate'}], 'released': rung}
    json.dump(meta, open(os.path.join(d, 'ratchet.json'), 'w'), indent=1)
    open(os.path.join(d, 'card.md'), 'w').write(f'# candidate {arm} {rung}\n\n{note}\n')


def main():
    arm, rung = sys.argv[1], sys.argv[2]
    rec = R.RECIPES[(arm, rung)]
    d = cand_dir(arm, rung)
    stub(d, arm, rung, rec['note'])
    m = {'id': 'k0', 'k': 0, 'subset': 'none', 'rep': 0}
    if rec.get('copy_npz'):
        shutil.copy(rec['copy_npz'], os.path.join(d, 'weights', 'k0.npz'))
        log(f'copied {rec["copy_npz"]}')
        return
    sources, kw = rec['build']()
    xl = kw.pop('extra_loss', None)
    kw.setdefault('note', rec['note'])
    net, cfg, r = L.train_member(d, m, sources, extra_loss=xl, log=log, arm=f'z_{arm}', **kw)
    log(f'done: cpu {r["train_cpu_h"]} h')


if __name__ == '__main__':
    main()
