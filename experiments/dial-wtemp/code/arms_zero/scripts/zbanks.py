"""Agent Z's extra StreamHeat banks (S1/S2 rungs: a different simulator THERMAL prior, same seeds as std/wide).
Reuses arms_common/build_banks.one_sim unchanged; only streamheat.generator.THERMAL_PRIOR is swapped for the run.
Because the thermal-prior keys and draw order are unchanged, every sim gets the same forcing, hydrology and static
vector as the std bank (checked chunk by chunk: X rows must be byte-identical to std's, and tw_p0 = default
thermal parameters on the same hydrology must equal std's tw_p0). Only Y.npy and meta.parquet are stored; X.npy and
side.npz are hard links to the std bank's (read-only) files.
usage: python3 zbanks.py build NAME | assemble NAME        NAME in BANKS below"""
import glob, json, os, shutil, sys, time
sys.path.insert(0, '/home/claude/wtemp/arms_common'); sys.path.insert(0, '/home/claude/wtemp/harness')
sys.path.insert(0, '/home/claude/wtemp/streamheat')
import numpy as np, pandas as pd  # noqa
import banks as BK  # noqa
import build_banks as BB  # noqa
from streamheat import generator as G  # noqa

ZDATA = '/home/claude/wtemp/arms_zero/data'
BANKS = {'devp': {'code': 1, 'n': 6000, 'wide': 1.0, 'chunk': 200, 'prior': 'dev',
                  'what': 'dev-calibrated thermal prior (generator.dev_thermal_prior(): p10-p90 of the 10 per-basin dev '
                          'calibrations), std width'},
         'devpw': {'code': 1, 'n': 6000, 'wide': 2.0, 'chunk': 200, 'prior': 'dev',
                   'what': 'dev-calibrated thermal prior, stretched x2 (as the wide bank)'}}


def set_prior(kind):
    if kind == 'dev':
        G.THERMAL_PRIOR.update(G.dev_thermal_prior())


def build(name):
    cfg = BANKS[name]
    set_prior(cfg['prior'])
    S = BK.Bank('std')
    cd = os.path.join(ZDATA, name, 'chunks'); os.makedirs(cd, exist_ok=True)
    nch = cfg['n'] // cfg['chunk']
    for c in range(nch):
        f = os.path.join(cd, f'c{c:03d}.npz')
        if os.path.exists(f):
            continue
        t0 = time.time()
        rng = np.random.default_rng([BK.SEED, cfg['code'], c])
        Ys, labs, fails, i = [], [], [], 0
        while len(Ys) < cfg['chunk']:
            prior = 'default' if i % 2 == 0 else 'camels'
            i += 1
            sid = f'{name}{c:03d}_{len(Ys):03d}'
            X, Y, b, lab, date0 = BB.one_sim(rng, prior, cfg['wide'], sid, name)   # failures must not happen (std had 0)
            j = c * cfg['chunk'] + len(Ys)
            if not np.array_equal(X.astype(np.float16), np.asarray(S.X[j]), equal_nan=True):
                raise RuntimeError(f'X of sim {j} differs from the std bank: the seed stream diverged')
            if not np.array_equal(Y[:, 2].astype(np.float16), np.asarray(S.Y[j, :, 2]), equal_nan=True):
                raise RuntimeError(f'tw_p0 of sim {j} differs from the std bank: hydrology diverged')
            Ys.append(Y.astype(np.float16)); labs.append(lab)
        np.savez(f + '.tmp.npz', Y=np.stack(Ys))
        pd.DataFrame(labs).to_parquet(f.replace('.npz', '.parquet'))
        json.dump({'draws': i, 'wall_s': round(time.time() - t0, 1)}, open(f.replace('.npz', '.json'), 'w'))
        os.replace(f + '.tmp.npz', f)
        print(f'{name} chunk {c + 1}/{nch} {time.time() - t0:.0f}s (X and tw_p0 identical to std)', flush=True)


def assemble(name):
    cfg = BANKS[name]
    d = os.path.join(ZDATA, name); cd = os.path.join(d, 'chunks')
    fs = sorted(glob.glob(os.path.join(cd, 'c*.npz')))
    assert len(fs) == cfg['n'] // cfg['chunk'], len(fs)
    from numpy.lib.format import open_memmap
    Y = open_memmap(os.path.join(d, 'Y.npy.tmp'), 'w+', 'float16', (cfg['n'], BK.T, len(BK.YCH)))
    a, metas, info = 0, [], []
    for f in fs:
        z = np.load(f)['Y']; Y[a:a + len(z)] = z; a += len(z)
        metas.append(pd.read_parquet(f.replace('.npz', '.parquet'))); info.append(json.load(open(f.replace('.npz', '.json'))))
    Y.flush(); del Y
    os.replace(os.path.join(d, 'Y.npy.tmp'), os.path.join(d, 'Y.npy'))
    pd.concat(metas, ignore_index=True).to_parquet(os.path.join(d, 'meta.parquet'))
    for f in ('X.npy', 'side.npz'):
        if not os.path.exists(os.path.join(d, f)):
            os.link(os.path.join(BK.bank_dir('std'), f), os.path.join(d, f))
    json.dump({**cfg, 'n': a, 'build_wall_s': round(sum(i['wall_s'] for i in info), 1),
               'sha256': {f: BK.sha256_file(os.path.join(d, f)) for f in ('X.npy', 'Y.npy', 'side.npz', 'meta.parquet')},
               'thermal_prior': {k: list(v) for k, v in G.dev_thermal_prior().items()}},
              open(os.path.join(d, 'build_info.json'), 'w'), indent=1)
    shutil.rmtree(cd)
    for f in ('Y.npy', 'meta.parquet', 'build_info.json'):
        os.chmod(os.path.join(d, f), 0o444)
    print(f'{name}: assembled {a}', flush=True)


class ZBank(BK.Bank):
    """banks.Bank over arms_zero/data/<name> (X.npy / side.npz hard-linked to std)."""

    def __init__(self, name):
        d = os.path.join(ZDATA, name)
        self.name = name
        self.X = np.load(os.path.join(d, 'X.npy'), mmap_mode='r')
        self.Y = np.load(os.path.join(d, 'Y.npy'), mmap_mode='r')
        z = np.load(os.path.join(d, 'side.npz'), allow_pickle=False)
        self.static = z['static'].astype(np.float32); self.attrs = z['attrs'].astype(np.float32)
        self.date0 = z['date0'].astype(np.int64); self.lat = z['lat']; self.lon = z['lon']
        self.classes = [str(c).split('|') for c in z['classes']]
        self.n, self.T = self.X.shape[0], self.X.shape[1]
        self._meta = None

    @property
    def meta(self):
        if self._meta is None:
            self._meta = pd.read_parquet(os.path.join(ZDATA, self.name, 'meta.parquet'))
        return self._meta


if __name__ == '__main__':
    {'build': build, 'assemble': assemble}[sys.argv[1]](sys.argv[2])
