"""Build the final arm folder for the released rung: copy the screened kall checkpoint from the candidate (identical
recipe, so it is not retrained), then train.py trains the other 14 curve members + exports k0 into the arm folder.
usage: python3 assemble.py <r4|r5> <released rung> <candidate dir> [--on r0|r1]
(then: python3 train.py <arm> <rung> <arm dir> all --on ...)"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl  # noqa: E402


def main():
    arm, rung, cand = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
    on = sys.argv[sys.argv.index('--on') + 1] if '--on' in sys.argv else 'r0'
    d = os.path.join(rl.ROOT, rl.ARMS[arm]['arm_id'])
    os.makedirs(os.path.join(d, 'work', 'ckpt'), exist_ok=True)
    cs = json.load(open(os.path.join(cand, 'work', 'spec.json')))
    assert cs['spec'] == rl.spec_for(arm, rung, on), (cs['spec'], rl.spec_for(arm, rung, on))
    dst = os.path.join(d, 'work', 'ckpt', 'kall.pt')
    if not os.path.exists(dst):
        shutil.copyfile(os.path.join(cand, 'work', 'ckpt', 'kall.pt'), dst)
    json.dump({'kall_ckpt_from': cand, 'sha256': rl.sha(dst)}, open(os.path.join(d, 'work', 'kall_from.json'), 'w'))
    rl.write_predict(d, cs['spec'])
    print('ready:', d)


if __name__ == '__main__':
    main()
