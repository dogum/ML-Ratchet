"""Water Temperature Dial, arms_common: the shared StreamHeat banks and the FROZEN simulated validation set.

Build (once, resumable; see build_banks.py):   python3 build_banks.py std | wide | val | assemble | manifest
Load:
    import sys; sys.path.insert(0, '/home/claude/wtemp/arms_common'); import banks
    B = banks.Bank('std')          # or 'wide' (S2 domain randomisation; same seeds and size, thermal ranges x2)
    B.n, B.T                       # 6000 sims, 1826 rows each (365 warm-up + 1460 target + 1 extra row)
    b = B.batch(i)                 # the i-th sim as a harness batch (bake.make_batch format, source='sim')
    y = B.target(i)                # (n_target,) Tw_obs (sensor-noise version, the training target)
    V = banks.val_pairs()          # FROZEN val set: [(batch, y_obs), ...] (600 sims) for evaluate.eval_pairs
    banks.val_channels(i)          # dict of physics channels of val sim i (tw, tw_obs, tw_p0, te, tin, logbeta)

Every sim = one random basin (streamheat.generator.generate_basins: prior alternates WaterSim 'default' and
'camels' donors, hydrology structure drawn per basin, thermal prior; wide=2 for S2) driven by a REAL forcing window
drawn under the harness rule (splits.json['free_forcing']: CAMELS-US minus temperature exam/region gauges minus HUC2
03/10, dates <= 2015-09-30; streamheat.rules.free_forcing), 50 % with the generator's climate perturbation
(P x U(0.85, 1.15), T + U(-1.5, 1.5) degC). 1 forcing year of warm-up + 4 simulated years. The batch is built with
bake.make_batch(forcing_df, q_df, spec, start, end, source='sim') from the sim's forcing frame (C.DYN columns),
its SIMULATED discharge (standing in for observed discharge) and its spec, so sims and real basins are encoded the
same way.

Per-day channels stored next to the batch inputs (float16 in the banks, float32 in val):
    X[..., 0:11]  forcing, config.DYN order (exactly batch['forcing'])
    X[..., 11]    q_mm (simulated discharge, mm/day; batch['q_mm']; q_cms = q_mm * area_km2 / 86.4)
    Y[..., 0]  tw       StreamHeat daily mean water temperature (the truth)
    Y[..., 1]  tw_obs   tw + sensor noise (AR(1) sigma 0.15, rho 0.7, bias N(0, 0.1), rounded 0.1 degC): TARGET
    Y[..., 2]  tw_p0    StreamHeat with DEFAULT thermal parameters on the same hydrology (P0-style physics input)
    Y[..., 3]  te       equilibrium temperature of the run (true thermal parameters)
    Y[..., 4]  tin      flow-weighted inflow temperature (true parameters)
    Y[..., 5]  logbeta  log10 of the heat-exchange number beta = K A_s / (rho c Q)
Row r is date0 + r days. Y is valid on EVERY row: each sim is reported from its first forcing day (StreamHeat's
heat warm-up = the first year run once, cyclic), so physics channels exist on the warm-up rows as they will for real
batches. The batch targets (and the training targets) are rows 365 .. 365 + n_target - 1 only.
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
YCH = ['tw', 'tw_obs', 'tw_p0', 'te', 'tin', 'logbeta']
XCH = ['P', 'T_mean', 'T_min', 'T_max', 'SRAD', 'LRAD_net', 'vp', 'wind', 'PET', 'pressure', 'SWE_era5', 'q_mm']
YEARS = 4
N_WARM = 365
N_TARGET = 4 * 365            # 1460 (4 simulated years always hold exactly one Feb 29: 1461 days, last is the extra row)
T = N_WARM + N_TARGET + 1     # 1826 rows, as bake.make_batch
SEED = 20261128               # bank seed (the Dial's Phase 2a date); chunk c of a bank uses default_rng([SEED, code, c])
BANKS = {
    'std':  {'code': 1, 'n': 6000, 'wide': 1.0, 'dtype': 'float16', 'chunk': 200},
    'wide': {'code': 1, 'n': 6000, 'wide': 2.0, 'dtype': 'float16', 'chunk': 200},   # SAME seeds as std
    'val':  {'code': 9, 'n': 600, 'wide': 1.0, 'dtype': 'float32', 'chunk': 200},    # FROZEN val (standard prior)
}


def bank_dir(name):
    return os.path.join(DATA, name)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================ loading
class Bank:
    """Memory-mapped bank. Arrays: X (n, T, 12), Y (n, T, 6), static (n, 18), attrs (n, 11), date0 (n,) int64 days
    since 1970-01-01, lat/lon (n,), classes (list), meta (DataFrame: true parameters and labels per sim)."""

    def __init__(self, name='std', check=False):
        self.name = name
        d = bank_dir(name)
        if check:
            verify(name)
        self.X = np.load(os.path.join(d, 'X.npy'), mmap_mode='r')
        self.Y = np.load(os.path.join(d, 'Y.npy'), mmap_mode='r')
        z = np.load(os.path.join(d, 'side.npz'), allow_pickle=False)
        self.static = z['static'].astype(np.float32)
        self.attrs = z['attrs'].astype(np.float32)
        self.date0 = z['date0'].astype(np.int64)
        self.lat = z['lat']; self.lon = z['lon']
        self.classes = [str(c).split('|') for c in z['classes']]
        self.n, self.T = self.X.shape[0], self.X.shape[1]
        self._meta = None

    @property
    def meta(self):
        if self._meta is None:
            self._meta = pd.read_parquet(os.path.join(bank_dir(self.name), 'meta.parquet'))
        return self._meta

    @property
    def DOY(self):
        """(n, T) int16 day of year of every row (computed once)."""
        if getattr(self, '_doy', None) is None:
            d = (np.datetime64('1970-01-01', 'D') + self.date0[:, None]) + np.arange(self.T)[None, :]
            self._doy = ((d - d.astype('datetime64[Y]').astype('datetime64[D]')).astype(np.int64) + 1).astype(np.int16)
        return self._doy

    def doy(self, i):
        return self.DOY[i].astype(np.int64)

    def dates(self, i):
        return (np.datetime64('1970-01-01', 'D') + int(self.date0[i])) + np.arange(self.T).astype('timedelta64[D]')

    def batch(self, i):
        """Sim i as a harness batch (identical keys/dtypes to bake.make_batch(..., source='sim'))."""
        X = np.asarray(self.X[i], np.float32)
        qmm = X[:, 11].copy()
        qmm[-1] = np.nan
        dates = self.dates(i)
        return {'uid': f'sim:{self.name}:{i:05d}', 'source': 'sim', 'period': 'sim', 'protocol': 'ungauged',
                'lead': None, 'forcing': X[:, :11].copy(), 'q_mm': qmm,
                'q_cms': (qmm * float(self.attrs[i, 0]) / 86.4).astype(np.float32), 'dates': dates,
                'doy': pd.DatetimeIndex(dates).dayofyear.values, 'n_warm': N_WARM, 'n_target': self.T - N_WARM - 1,
                'attrs': self.attrs[i].copy(), 'static': self.static[i].copy(), 'lat': float(self.lat[i]),
                'lon': float(self.lon[i]), 'classes': list(self.classes[i])}

    def channel(self, i, name):
        """(T,) float32 channel of sim i over all rows."""
        if name in YCH:
            return np.asarray(self.Y[i, :, YCH.index(name)], np.float32)
        return np.asarray(self.X[i, :, XCH.index(name)], np.float32)

    def target(self, i, name='tw_obs'):
        """(n_target,) float64 target over the batch's target rows."""
        return np.asarray(self.Y[i, N_WARM:self.T - 1, YCH.index(name)], np.float64)


_VAL = None


def val_bank():
    global _VAL
    if _VAL is None:
        _VAL = Bank('val')
    return _VAL


def val_pairs(target='tw_obs', idx=None):
    """FROZEN simulated validation set: list of (batch, y) with y = Tw_obs over the target days (1460 per sim).
    Score with evaluate.eval_pairs(arm, member, pairs) or learner.eval_val(model)."""
    V = val_bank()
    idx = range(V.n) if idx is None else idx
    return [(V.batch(i), V.target(i, target)) for i in idx]


def val_channels(i):
    V = val_bank()
    return {k: V.channel(i, k) for k in YCH}


def verify(name):
    """Check a bank's files against MANIFEST.json (raises on mismatch)."""
    man = json.load(open(os.path.join(HERE, 'MANIFEST.json')))
    ent = man['banks'][name]
    for f, h in ent['sha256'].items():
        if sha256_file(os.path.join(bank_dir(name), f)) != h:
            raise RuntimeError(f'bank {name}: {f} does not match MANIFEST.json (frozen)')
    return True
