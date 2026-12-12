"""Dev set: 20 confirmed planets and 20 false positives (clear signals, published radius ratio, impact parameter and a/R*),
drawn at random once. Their stars (every planet and TOI on them) are left out of the exam.

The catalogues change, and v1.0's split was never written down (the 15 Nov 2026 rebuild drew a different one). Since
12 Dec 2026 the first run also writes the split, by reading name, to work/data/split_v2.json; copy that file to
training/split_v2.json and commit it, and every later run reads it. Readings in neither list (other readings on dev stars, or new ones) enter nothing."""
import _paths as _P  # portable paths (see _paths.py)
import os, json, numpy as np
D = _P.WORK + '/data/'
M = json.load(open(D + 'real_meta.json')); FROZEN = _P.SRC + '/split_v2.json'
key = lambda m: (m['kind'], m['name'])
assert len({key(m) for m in M}) == len(M), 'two readings share a (kind, name) key'
if os.path.exists(FROZEN):
    F = json.load(open(FROZEN)); dk, ek = {tuple(k) for k in F['dev']}, {tuple(k) for k in F['exam']}; dev_tics = set(F['dev_tics'])
    dev = [i for i, m in enumerate(M) if key(m) in dk]; exam = [i for i, m in enumerate(M) if key(m) in ek]
    print('split read from', FROZEN, '| missing dev', len(dk) - len(dev), 'missing exam', len(ek) - len(exam), '| in neither list (other readings on dev stars, or new)', len(M) - len(dev) - len(exam))
else:
    rng = np.random.default_rng(2026)
    pl = [i for i, m in enumerate(M) if m['kind'] == 'planet' and m['info']['snr'] >= 10 and np.isfinite([m['k'], m['b'], m['aR']]).all()]
    fp = [i for i, m in enumerate(M) if m['kind'] == 'FP' and m['info']['snr'] >= 10]
    dev = sorted(rng.choice(pl, 20, replace=False).tolist() + rng.choice(fp, 20, replace=False).tolist()); dev_tics = {M[i]['tic'] for i in dev}
    exam = [i for i, m in enumerate(M) if m['tic'] not in dev_tics]
    json.dump(dict(note='TransitNet split, drawn by split.py (seed 2026) on the first run after 12 Dec 2026; committed as training/split_v2.json.', n_readings=len(M),
                   dev_tics=sorted(dev_tics), dev=[key(M[i]) for i in dev], exam=[key(M[i]) for i in exam]), open(D + 'split_v2.json', 'w'), indent=0)
    print('split drawn; copy', D + 'split_v2.json', 'to', FROZEN, 'and commit it')
json.dump(dict(dev=dev, exam=exam, dev_tics=sorted(dev_tics)), open(D + 'split.json', 'w'))
print('dev', len(dev), 'exam readings', len(exam), {k: sum(M[i]['kind'] == k for i in exam) for k in ('planet', 'FP', 'FA')})
print('dev planets', [M[i]['name'] for i in dev if M[i]['kind'] == 'planet'])
