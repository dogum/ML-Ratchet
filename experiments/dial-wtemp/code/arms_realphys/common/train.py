"""Train rung candidates / members of the arms_realphys arms (agent Rb) with the shared learner.

usage: python3 train.py ARM RUNG MEMBER[,MEMBER...]|all       ARM in r1, r2, r3
  -> <arm>/work/cand/<rung>/weights/<member>.npz (+ work/ckpt, work/train records); ledger <arm>/labels_used.json
R1 members need their calibration first (calib.py), which this script runs if missing.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_lib as T  # noqa: E402
from rp import EXTRA_NORM, L  # noqa: E402


def train_one(arm, r, member, log=print):
    import shutil
    R = T.rung(arm, r)
    d = T.cand_dir(arm, r)
    wpath = os.path.join(d, 'weights', f'{member["id"]}.npz')
    if os.path.exists(wpath):
        log(f'{arm} {r} {member["id"]}: done already')
        return
    params, sub = None, 'p0'
    if member['k'] == 0:
        return train_k0(arm, r, member, wpath, log)
    if R['arm'].get('params') == 'calib':
        import calib
        rec = calib.calibrate_member(member)
        params, sub = rec['params'], f'cal_{member["id"]}'
        os.makedirs(os.path.join(d, 'calib'), exist_ok=True)
        shutil.copy2(os.path.join(calib.OUT, f'{member["id"]}.json'), os.path.join(d, 'calib', f'{member["id"]}.json'))
    extras_fn = T.extras_fn_for(R['arm'], params, sub)
    aux_fn = (lambda b: T.r3_aux(b)) if 'loss' in R else None
    t0 = time.process_time()
    src, lb = L.member_source(T.ledger_dir(arm), member, extras_fn=extras_fn, aux_fn=aux_fn)
    sources = [(src, 1.0 - R.get('unlab', 0.0))]
    if R.get('unlab'):
        sources.append((T.unlabelled_source(aux_fn, extras_fn), R['unlab']))
    prep_cpu = time.process_time() - t0
    hooks = dict(R['hooks'])
    if hooks.get('extras'):
        hooks['extra_norm'] = {e: EXTRA_NORM[e] for e in hooks['extras']}
    cfg = L.make_cfg(seed=int(member['rep']), member=member['id'], arm=T.ARMS[arm], note=f'rung {r}', **hooks)
    xl = T.r3_loss(**R['loss']) if 'loss' in R else None
    ck = os.path.join(d, 'work', 'ckpt', f'{member["id"]}.pt')
    net, rec = L.train(cfg, sources, ck, extra_loss=xl, log=log)
    rec['prep_cpu_s'] = round(prep_cpu, 1)
    rec['n_labels'] = src.n_labels
    rec['rung'] = r
    if 'loss' in R:
        rec['extra_loss'] = R['loss']
    L.export(net, cfg, wpath + '.tmp.npz')
    os.replace(wpath + '.tmp.npz', wpath)
    os.makedirs(os.path.join(d, 'work', 'train'), exist_ok=True)
    json.dump(rec, open(os.path.join(d, 'work', 'train', f'{member["id"]}.json'), 'w'), indent=1, default=float)
    log(f'{arm} {r} {member["id"]}: trained, cpu {rec["train_cpu_s"]} s (+ prep {prep_cpu:.0f} s)')


def train_k0(arm, r, member, wpath, log=print):
    """Zero-real-label member: the rung's recipe on sim labels (train_lib.k0_sources). R1: default parameters
    (calib/k0.json = {"params": {}}: no labels, nothing to calibrate)."""
    R = T.rung(arm, r)
    d = T.cand_dir(arm, r)
    if R['arm'].get('params') == 'calib':
        os.makedirs(os.path.join(d, 'calib'), exist_ok=True)
        json.dump({'member': member, 'params': {}, 'note': 'k = 0: no real labels, nothing to calibrate; StreamHeat '
                   'default thermal parameters (= P0 physics)'}, open(os.path.join(d, 'calib', 'k0.json'), 'w'),
                  indent=1)
    t0 = time.process_time()
    sources = T.k0_sources(arm, r)
    prep_cpu = time.process_time() - t0
    hooks = dict(R['hooks'])
    if hooks.get('extras'):
        hooks['extra_norm'] = {e: EXTRA_NORM[e] for e in hooks['extras']}
    cfg = L.make_cfg(seed=0, member='k0', arm=T.ARMS[arm], note=f'rung {r}, k0: sim labels only', **hooks)
    xl = T.r3_loss(**R['loss']) if 'loss' in R else None
    ck = os.path.join(d, 'work', 'ckpt', 'k0.pt')
    net, rec = L.train(cfg, sources, ck, extra_loss=xl, log=log)
    rec.update({'prep_cpu_s': round(prep_cpu, 1), 'n_labels': 0, 'rung': r, 'k0_sources': [s.name for s, _ in sources]})
    if 'loss' in R:
        rec['extra_loss'] = R['loss']
    L.export(net, cfg, wpath + '.tmp.npz')
    os.replace(wpath + '.tmp.npz', wpath)
    os.makedirs(os.path.join(d, 'work', 'train'), exist_ok=True)
    json.dump(rec, open(os.path.join(d, 'work', 'train', 'k0.json'), 'w'), indent=1, default=float)
    log(f'{arm} {r} k0: trained on sims, cpu {rec["train_cpu_s"]} s (+ prep {prep_cpu:.0f} s)')


if __name__ == '__main__':
    import bake
    arm, r = sys.argv[1], sys.argv[2]
    mem = [T.K0] + bake.curve_members()
    T.write_cand(arm, r, mem)
    ids = [m['id'] for m in mem] if sys.argv[3] == 'all' else sys.argv[3].split(',')
    M = {m['id']: m for m in mem}
    for mid in ids:
        train_one(arm, r, M[mid], log=lambda s: print(s, flush=True))
