"""TempData: real daily stream water temperature at CAMELS-US gauges (USGS NWIS, parameter 00010), with QC, plus
the matching ERA5-Land forcing, discharge and attributes (via WaterData), for the Water Temperature Dial.

    import sys; sys.path.insert(0, '/home/claude/wtemp'); import tempdata as td
    sp  = td.splits()                          # frozen splits (data/proc/splits.json, sha256 checked)
    ids = td.basins('dev')                     # 'camels_01022500', ...  ('real_train', 'dev'; exam sets are guarded)
    st  = td.stations()                        # one row per temperature gauge: record, QC counts, split, attributes
    df  = td.dev_frame('camels_XXXXXXXX')      # dev basin: forcing + discharge + QC'd water temperature, train years
    w   = td.wt('camels_XXXXXXXX')             # QC'd water temperature (dev basins; train years only)
    f   = td.forcing(gid, start, end)          # ERA5-Land basin forcing (WaterData), any non-exam basin, <= train end
    q   = td.discharge(gid, start, end)        # NWIS/CAMELS discharge (WaterData 'best'): Q_mm, Q_cms, src, flag
    a   = td.attributes(gid)                   # WaterData attributes row (+ temperature-record columns)
    s   = td.spec(gid)                         # WaterData contract spec (for WaterSim / StreamHeat)
    lb  = td.LabelBudget('k0030_r1', ledger='/path/arm/labels_used.json', member='k0030_r1')
    lab = lb.labels()                          # real-train labels of that frozen subset only (logged to the ledger)

Rules (also in splits.json['rules']; HARNESS.md explains them):
  * Exam basins, region-shift basins and every date after TRAIN_END are readable only inside the harness exam
    (PermissionError otherwise). Real-train temperature labels are read only through LabelBudget (accounted).
  * Dev basins: labels in the train years, for gates, widen-only calibration and simulator calibration.
  * A "day" is the gauge's local standard-time day for water temperature and discharge (USGS), the UTC day for forcing.
"""
import functools
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WTEMP = os.path.dirname(HERE)
DATA = os.path.join(WTEMP, 'data')
PROC = os.path.join(DATA, 'proc')
SPLITS = os.path.join(PROC, 'splits.json')
CURVES = os.path.join(PROC, 'curves.json')
EXTREMES = os.path.join(PROC, 'extremes.parquet')
HARNESS = os.path.join(WTEMP, 'harness')
LOCK = os.path.join(HARNESS, 'results', 'EXAM_RUNNING.json')

os.environ.setdefault('ML_RATCHET_WATER', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), 'shared', 'water'))  # repo shared/water (cloud: /home/claude/water)
_VENDOR = os.path.join(HERE, 'vendor')
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)
import waterdata as wd  # noqa: E402  (byte copy of the repo's shared/water/waterdata; data root /home/claude/water)

# ------------------------------------------------------------------ windows (single source of truth)
TRAIN = ('1980-10-01', '2015-09-30')      # train years WY1981-2015: real-train labels, dev gate, free sim forcing
EXAM = ('2015-10-01', '2023-09-30')       # exam years WY2016-2023 (forcing ends 2023-12-30)
TRAIN_END = pd.Timestamp(TRAIN[1])
WARM = 365                                # warm-up rows before the first target day in every batch
FORCING_START = '1951-01-01'
DYN = ['P', 'T_mean', 'T_min', 'T_max', 'SRAD', 'LRAD_net', 'vp', 'wind', 'PET', 'pressure', 'SWE_era5']
DYN_UNITS = ['mm/d', 'degC', 'degC', 'degC', 'W/m2 NET shortwave', 'W/m2 net longwave (<0 = loss)', 'Pa', 'm/s',
             'mm/d FAO-56 PM', 'kPa', 'mm (ERA5-Land model state)']
SY_MIN_DAYS = 100                         # a station-year (water year) counts when it has >= 100 valid labels
_GUARD_ENV = 'WTEMP_EXAM_RUN'


# ------------------------------------------------------------------ splits
def _sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


@functools.lru_cache(None)
def splits():
    """Frozen splits. The sha256 of the file is recorded in data/proc/SPLITS_SHA256 when frozen and checked here."""
    if not os.path.exists(SPLITS):
        raise FileNotFoundError('splits.json is not frozen yet (see harness/STATUS.md)')
    want = open(os.path.join(PROC, 'SPLITS_SHA256')).read().split()[0]
    got = _sha(SPLITS)
    if got != want:
        raise RuntimeError(f'splits.json sha256 {got[:12]} != frozen {want[:12]}: the splits were edited')
    return json.load(open(SPLITS))


def basins(split):
    """'real_train', 'dev' (open); 'exam', 'region', 'all' (lists of ids; their data stay guarded)."""
    s = splits()['basins']
    if split == 'all':
        return sorted(set(s['real_train']) | set(s['dev']) | set(s['exam']) | set(s['region']))
    return list(s[split])


def split_of(gid):
    for k in ('real_train', 'dev', 'exam', 'region'):
        if gid in splits()['basins'][k]:
            return k
    return None


@functools.lru_cache(None)
def _stations():
    return pd.read_parquet(os.path.join(PROC, 'stations.parquet')).set_index('gauge_id')


def stations(split=None):
    """One row per CAMELS-US gauge with NWIS daily water temperature: record counts per window, QC failures, and the
    split. Counts of exam-year records are shown for every gauge (they are metadata, not labels)."""
    st = _stations().copy()
    if os.path.exists(SPLITS):
        st['split'] = [split_of(g) for g in st.index]
        if split is not None:
            st = st[st.split == split]
    return st


# ------------------------------------------------------------------ guard
def exam_open():
    rid = os.environ.get(_GUARD_ENV)
    if not rid or not os.path.exists(LOCK):
        return False
    try:
        return json.load(open(LOCK)).get('run_id') == rid
    except Exception:
        return False


def _check(gid, end, what):
    if exam_open():
        return
    sp = split_of(gid)
    if sp in ('exam', 'region'):
        raise PermissionError(f'{gid} is a {sp} basin: its {what} is read only by the harness exam')
    if end is None or pd.Timestamp(end) > TRAIN_END:
        raise PermissionError(f'{what} after {TRAIN[1]} (exam years) is read only by the harness exam; '
                              f'pass end <= {TRAIN[1]}')
    if sp is None and what == 'water temperature':
        raise PermissionError(f'{gid} is not a temperature basin of the splits')


# ------------------------------------------------------------------ raw readers (private: no guard; harness only)
def _read_wt(gid):
    return pd.read_parquet(os.path.join(PROC, 'wt', f'{gid}.parquet'))


def _read_forcing(gid, start=None, end=None):
    return wd.forcing(gid, start, end)


def _read_q(gid, start=None, end=None):
    q = wd.streamflow(gid, 'best')
    return q.loc[start:end]


# ------------------------------------------------------------------ public (guarded) readers
def forcing(gid, start=FORCING_START, end=TRAIN[1]):
    """ERA5-Land basin-average forcing (Caravan via WaterData): DYN columns + sm1..sm4. UTC days. SRAD is NET."""
    _check(gid, end, 'forcing')
    return _read_forcing(gid, start, end)


def discharge(gid, start=TRAIN[0], end=TRAIN[1]):
    """Daily discharge: Q_mm (mm/day over WaterData spec area), Q_cms, src (nwis|caravan), flag (USGS qualifier)."""
    _check(gid, end, 'discharge')
    return _read_q(gid, start, end)


def wt(gid, start=TRAIN[0], end=TRAIN[1]):
    """QC'd daily water temperature of a DEV basin (train years). Real-train labels: use LabelBudget."""
    _check(gid, end, 'water temperature')
    if not exam_open() and split_of(gid) != 'dev':
        raise PermissionError(f'{gid} is a real-train basin: read its labels through LabelBudget (accounted)')
    return _read_wt(gid).loc[start:end]


def attributes(gid=None):
    """WaterData attributes (Caravan + HydroATLAS + NWIS) for one gauge (Series) or all temperature gauges."""
    a = wd.attributes('camels')
    if gid is not None:
        return a.loc[gid]
    return a.loc[a.index.intersection(_stations().index)]


def spec(gid, approx_bands=True):
    return wd.spec(gid, approx_bands=approx_bands)


def dev_frame(gid, start=None, end=TRAIN[1]):
    """Everything for one dev basin in one frame (daily, from start = 365 days before its first label):
    forcing DYN columns (UTC days), Q_mm, Q_cms, q_flag (USGS), tw, tw_min, tw_max, ice, wt_src (local days)."""
    if split_of(gid) != 'dev':
        raise PermissionError(f'{gid} is not a dev basin')
    w = wt(gid, TRAIN[0], end)
    if start is None:
        first = w.tw.first_valid_index()
        start = str((first - pd.Timedelta(days=WARM)).date()) if first is not None else TRAIN[0]
    f = forcing(gid, start, end)[DYN]
    q = discharge(gid, start, end)
    df = f.join(q[['Q_mm', 'Q_cms', 'flag']].rename(columns={'flag': 'q_flag'}), how='left')
    df = df.join(w[['tw', 'tw_min', 'tw_max', 'ice', 'src']].rename(columns={'src': 'wt_src'}), how='left')
    df.index.name = 'date'
    return df


# ------------------------------------------------------------------ label accounting
def station_years(split='real_train'):
    """Frozen station-year pool (gauge, water year, n_days) of the train years. Real-train pool = the label budget."""
    return pd.DataFrame(splits()['station_years'][split], columns=['gauge_id', 'wy', 'n_days'])


def curves():
    """Frozen learning-curve subsets: {'k_grid': [...], 'repeats': {...}, 'subsets': {id: [[gauge, wy], ...]}}."""
    c = json.load(open(CURVES))
    want = splits()['files']['curves.json']
    if _sha(CURVES) != want:
        raise RuntimeError('curves.json changed since the splits were frozen')
    return c


def wy_of(idx):
    idx = pd.DatetimeIndex(idx)
    return idx.year + (idx.month >= 10).astype(int)


def labels_hash(frames):
    h = hashlib.sha256()
    for gid in sorted(frames):
        s = frames[gid]
        h.update(gid.encode())
        h.update(np.asarray(s.index.values.astype('datetime64[D]').astype(np.int64)).tobytes())
        h.update(np.asarray(s.values, np.float32).tobytes())
    return h.hexdigest()


class LabelBudget:
    """The only way to read real-train water-temperature labels. Gives the labels of one frozen curve subset (or
    'none' for k = 0) and records what was handed out in a ledger JSON inside the arm folder, which register.py
    audits against curves.json.

        lb = LabelBudget('k0030_r1', ledger=os.path.join(ARM, 'labels_used.json'), member='k0030_r1')
        lab = lb.labels()          # {gid: pd.Series of tw (degC) on the subset's station-years, NaN elsewhere}
        lb.k, lb.station_years     # 30, [(gid, wy), ...]
    Inputs (forcing, discharge) of real-train basins in the train years are free: use forcing()/discharge().
    """

    def __init__(self, subset, ledger, member):
        c = curves()
        if subset == 'none':
            self.sy = []
        elif subset not in c['subsets']:
            raise KeyError(f'unknown subset {subset}; see curves.json')
        else:
            self.sy = [tuple(x) for x in c['subsets'][subset]]
        self.subset, self.ledger, self.member = subset, os.path.abspath(ledger), member
        self.k = len(self.sy)

    @property
    def station_years(self):
        return list(self.sy)

    def labels(self, with_flags=False):
        out, flags = {}, {}
        by = {}
        for g, y in self.sy:
            by.setdefault(g, set()).add(int(y))
        for g in sorted(by):
            if split_of(g) != 'real_train':
                raise PermissionError(f'{g} is not a real-train basin')
            w = _read_wt(g).loc[TRAIN[0]:TRAIN[1]]
            keep = np.isin(wy_of(w.index), sorted(by[g]))
            s = w.tw.where(keep).astype('float32')
            out[g] = s
            if with_flags:
                flags[g] = w.loc[keep, ['tw_min', 'tw_max', 'ice', 'src', 'cd']]
        self._write(out)
        return (out, flags) if with_flags else out

    def _write(self, out):
        led = json.load(open(self.ledger)) if os.path.exists(self.ledger) else {}
        led[self.member] = {'subset': self.subset, 'k': self.k,
                            'station_years': sorted([g, int(y)] for g, y in self.sy),
                            'n_labels': int(sum(int(s.notna().sum()) for s in out.values())),
                            'labels_sha256': labels_hash(out),
                            'splits_sha256': _sha(SPLITS), 'at': pd.Timestamp.utcnow().isoformat()}
        tmp = self.ledger + '.tmp'
        json.dump(led, open(tmp, 'w'), indent=1)
        os.replace(tmp, self.ledger)
