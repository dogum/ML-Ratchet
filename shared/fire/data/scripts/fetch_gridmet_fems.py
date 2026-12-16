"""gridMET daily (Abatzoglou 2013; US public data) at the FEMS fuel-moisture sites -> data/proc/fems/gridmet/.

    python -I shared/fire/data/scripts/fetch_gridmet_fems.py [year ...] [--workers N]

Needs fetch_fems.py first (data/proc/fems/dead_samples.parquet).

Years: by default every non-exam year (fems_lib.non_exam_years: no exam fire, ignition or live-moisture sample) in
which some FEMS site has a 1-, 10- or 100-h sample. Exam years are refused: the check never uses them.
Points: every FEMS site with such a sample in those years, at the nearest gridMET cell centre (1/24 degree, ~4 km).
The same sites are read in every year, so each site has unbroken weather for FireSim's moisture spin-up.
Variables: tmmn, tmmx (K -> C), rmin, rmax (%), vs (m/s at 10 m), pr (mm/day), srad (W/m2, daily mean),
fm100 (%; gridMET's NFDRS-1978 100-h dead fuel moisture). gridMET has no 10-h or 1-h product.
Day: gridMET's day ends at midnight Mountain Standard Time (07 UTC); the table's `date` is that day.

Route: the per-year netCDF files at www.northwestknowledge.net/metdata/data/ (as build_gridmet.py). Each file
(~100-250 MB) is downloaded to data/tmp/gridmet_fems/, read in 61-day blocks and deleted, never stored. The
THREDDS/OPeNDAP server (thredds.northwestknowledge.net) answers on HTTPS (port 8080 is refused from the build
machine), but one site's series of one variable costs about 10 s of server time, so ~4,000 point requests would take
hours; the files take minutes. Resumable per year: a year whose parquet exists is skipped.
Output: gridmet/gridmet_<year>.parquet (site_id, date, the eight variables) and gridmet/sites.json (site -> cell).
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fems_lib as F  # noqa: E402

VARS = ['tmmn', 'tmmx', 'rmin', 'rmax', 'vs', 'pr', 'srad', 'fm100']
URL = 'https://www.northwestknowledge.net/metdata/data/{v}_{y}.nc'
TMP = f'{F._DATA}/data/tmp/gridmet_fems'
S = requests.Session()
S.headers['User-Agent'] = F.UA


def sites_and_years(samples=None, splits=None):
    """(sites DataFrame [site_id, lat, lon], years) the check needs: non-exam years with a 1/10/100-h sample."""
    d = samples if samples is not None else pd.read_parquet(F.SAMPLES)
    d = d[d.cls.isin(['1h', '10h', '100h'])]
    d, _ = F.split_filter(d, splits=splits)
    s = d.groupby('site_id')[['lat', 'lon']].first().reset_index()
    return s, sorted(int(y) for y in d.date.dt.year.unique())


def cell_index(lat_axis, lon_axis, lat, lon):
    """Nearest gridMET cell (row, col) for each point; gridMET's axes are regular (lat descending)."""
    i = np.clip(np.round((np.asarray(lat) - lat_axis[0]) / (lat_axis[1] - lat_axis[0])).astype(int), 0,
                len(lat_axis) - 1)
    j = np.clip(np.round((np.asarray(lon) - lon_axis[0]) / (lon_axis[1] - lon_axis[0])).astype(int), 0,
                len(lon_axis) - 1)
    return i, j


def download(v, y):
    os.makedirs(TMP, exist_ok=True)
    fn = f'{TMP}/{v}_{y}.nc'
    for k in range(5):
        try:
            with S.get(URL.format(v=v, y=y), stream=True, timeout=(30, 600)) as r:
                if 400 <= r.status_code < 500:
                    raise PermissionError(f'{r.status_code} from {URL.format(v=v, y=y)}')
                r.raise_for_status()
                with open(fn + '.part', 'wb') as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch)
            os.replace(fn + '.part', fn)
            return fn
        except PermissionError:
            raise
        except Exception as e:
            print('retry', v, y, e, flush=True)
            time.sleep(15 * (k + 1))
    raise RuntimeError(f'download failed {v} {y}')


def read_points(fn, lat, lon):
    """[ndays, npts] float32 in the file's units (scale and offset applied, fill -> NaN), the days, and the cells."""
    with h5py.File(fn, 'r') as h:
        name = [k for k in h.keys() if k not in ('lat', 'lon', 'day', 'crs')][0]
        d = h[name]
        sf = float(np.ravel(d.attrs.get('scale_factor', [1.0]))[0])
        of = float(np.ravel(d.attrs.get('add_offset', [0.0]))[0])
        fill = d.attrs.get('_FillValue', None)
        fill = None if fill is None else np.ravel(fill)[0]
        i, j = cell_index(h['lat'][:], h['lon'][:], lat, lon)
        i0, i1, j0, j1 = i.min(), i.max() + 1, j.min(), j.max() + 1
        nt = d.shape[0]
        out = np.empty((nt, len(lat)), np.float32)
        for t0 in range(0, nt, 61):
            blk = d[t0:t0 + 61, i0:i1, j0:j1][:, i - i0, j - j0]
            v = blk.astype(np.float32) * sf + of
            if fill is not None:
                v[blk == fill] = np.nan
            out[t0:t0 + 61] = v
        days = pd.Timestamp('1900-01-01') + pd.to_timedelta(h['day'][:], unit='D')
        cells = dict(lat=h['lat'][:][i].tolist(), lon=h['lon'][:][j].tolist())
    return out, days, cells


def one_var(v, y, lat, lon):
    t = time.time()
    fn = download(v, y)
    mb = os.path.getsize(fn) / 1e6
    try:
        arr, days, cells = read_points(fn, lat, lon)
    finally:
        os.remove(fn)
    if v in ('tmmn', 'tmmx'):
        arr = arr - 273.15
    print(f'{y} {v} {mb:.0f} MB {time.time() - t:.0f} s', flush=True)
    return v, arr, days, cells, mb


def main(argv):
    workers = 3
    if '--workers' in argv:
        k = argv.index('--workers')
        workers = int(argv[k + 1])
        argv = argv[:k] + argv[k + 2:]
    asked = [int(a) for a in argv]
    bad = sorted(set(asked) & set(F.exam_years()))
    if bad:
        print('refused: exam years', bad, '(the check never uses them)')
        return 2
    sites, years = sites_and_years()
    years = asked or years
    os.makedirs(F.GRIDMET, exist_ok=True)
    print(f'{len(sites)} sites, years {years}', flush=True)
    total_mb = 0.0
    for y in years:
        out = f'{F.GRIDMET}/gridmet_{y}.parquet'
        if os.path.exists(out):
            continue
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(lambda v: one_var(v, y, sites.lat.to_numpy(), sites.lon.to_numpy()), VARS))
        days = res[0][2]
        assert all(len(r[2]) == len(days) and (r[2] == days).all() for r in res)
        rows = pd.DataFrame({'site_id': np.repeat(sites.site_id.to_numpy(), len(days)),
                             'date': np.tile(days.values, len(sites))})
        for v, arr, _, _, mb in res:
            rows[v] = arr.T.ravel()
            total_mb += mb
        rows.to_parquet(out + '.part', compression='zstd', engine='pyarrow')
        os.replace(out + '.part', out)
        cells = res[0][3]
        json.dump(dict(site_id=sites.site_id.tolist(), lat=sites.lat.tolist(), lon=sites.lon.tolist(),
                       cell_lat=cells['lat'], cell_lon=cells['lon']), open(f'{F.GRIDMET}/sites.json', 'w'))
        print('year done', y, len(rows), 'rows', flush=True)
    print(f'DONE ({total_mb:.0f} MB transferred this run)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
