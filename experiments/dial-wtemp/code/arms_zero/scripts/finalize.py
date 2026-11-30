"""Promote the released rung of a learner arm: copy <arm>/work/<rung>/weights/k0.npz to <arm>/weights/k0.npz, the
template predict.py, and write ratchet.json from <arm>/work/rungs.json (written by hand from the logged decisions)
plus card.md (written separately). usage: python3 finalize.py <arm_dir_name>"""
import json, os, shutil, sys
ZERO = '/home/claude/wtemp/arms_zero'
a = sys.argv[1]
d = os.path.join(ZERO, a)
R = json.load(open(os.path.join(d, 'work', 'rungs.json')))
rel = R['released']
os.makedirs(os.path.join(d, 'weights'), exist_ok=True)
shutil.copy(os.path.join(d, 'work', rel, 'weights', 'k0.npz'), os.path.join(d, 'weights', 'k0.npz'))
dst = os.path.join(d, 'predict.py')
if os.path.exists(dst):
    os.chmod(dst, 0o644)
shutil.copy('/home/claude/wtemp/arms_common/templates/predict_learner.py', dst)
os.chmod(dst, 0o644)
meta = {k: R[k] for k in ('arm_id', 'label', 'approach', 'family', 'family_label', 'group', 'protocols', 'numpy_only',
                          'numpy_only_reason', 'compute', 'feature_engineering', 'real_labels', 'members', 'headline',
                          'extra_files', 'margin', 'rule', 'rungs', 'released')}
for k in ('dial_stop', 'notes', 'sim_val_skill', 'dev_rmse'):
    if k in R:
        meta[k] = R[k]
json.dump(meta, open(os.path.join(d, 'ratchet.json'), 'w'), indent=1)
print('finalized', a, rel)
