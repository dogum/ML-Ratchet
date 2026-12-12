"""The real records, read once by the pipeline (P pick within 30 s of the ak135 prediction from the catalogue origin),
with the USGS answers. The 40 dev events (drawn at random in v1.0) and the 1,734 exam events are read from split_v1.json."""
import _paths as _P  # portable paths (see _paths.py)
import sys, glob, json, numpy as np
sys.path.insert(0, _P.SRC); import pipeline as PL
D = _P.WORK + '/data/'
X, LS, PK, PI, meta = [], [], [], [], []
for p in sorted(glob.glob(D + 'wf/ev_*.npz')):
    z = np.load(p); x = z['x'].astype(np.float64); m = json.loads(str(z['meta']))
    if not np.isfinite(x).all() or (x.std(1) == 0).any(): continue
    W, ls, pk, peak = PL.read(x, 300); e = m['event']
    X.append(W.astype(np.float16)); LS.append(ls); PK.append(peak); PI.append(pk - 300)
    meta.append(dict(id=e['id'], station=m['station'], mw=e['mag'], dist=m['dist'], depth=e['depth'], baz=m['baz'], time=e['time'], lat=e['lat'], lon=e['lon'], place=e['place'], magType=e['magType']))
# The split is a file since 12 Dec 2026 (split_v1.json, recovered from the release). On the v1.0 record set the original
# draw below gives the same 40 dev events; records of events in neither list are 'new' and enter no v1 step.
ids = sorted({m['id'] for m in meta}); F = json.load(open(_P.SRC + '/split_v1.json')); dev, exam = set(F['dev']), set(F['exam'])
if set(ids) == dev | exam:
    assert set(np.random.default_rng(2026).choice(ids, 40, replace=False).tolist()) == dev
split = ['dev' if m['id'] in dev else 'exam' if m['id'] in exam else 'new' for m in meta]
np.savez(D + 'real.npz', x=np.stack(X), ls=np.array(LS, np.float32), peak=np.array(PK, np.float32), pickoff=np.array(PI))
json.dump(dict(meta=meta, split=split), open(D + 'real_meta.json', 'w'))
print(len(meta), 'records', len(ids), 'events', sum(s == 'dev' for s in split), 'dev records', sum(s == 'new' for s in split), 'new records')
