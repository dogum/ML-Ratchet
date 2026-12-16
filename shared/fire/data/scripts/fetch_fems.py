"""FEMS dead-fuel field samples (USDA Forest Service, fems.fs2c.usda.gov; US public data) -> data/raw/fems/ and
data/proc/fems/.

    python -I shared/fire/data/scripts/fetch_fems.py [first_year last_year] [--refresh]

Downloads, from FEMS's public "Copy Data Link" routes (fems_lib.py; no login, no key):
  raw/fems/sites.csv            every FEMS fuel-moisture site (id, name, lat, lon, elevation in feet, state, area)
  raw/fems/dead_<year>.csv      every Submitted sample in the Dead category that year (1-, 10-, 100-, 1000-h, duff)
then joins them into
  proc/fems/dead_samples.parquet   one row per sample, with its site's coordinates
  proc/fems/sites.parquet

Resumable: a year already on disk is skipped. The current year and the site table are fetched again only with
--refresh (FEMS keeps taking new samples). A refusal is recorded and the script stops; it does not try other routes.

No split filter here: the raw record is kept whole. checks/check_fems_moisture.py applies fems_lib.split_filter
before it computes anything.

Columns of dead_samples.parquet: sample_id, site_id, site_name, fuel_type (FEMS's: '10-Hour' ...), cls ('1h', '10h',
'100h', '1000h' or None), sub_category, method ('Gravimetric', 'Moisture Probe' or empty), value (moisture, % of dry
weight, as entered), status, datetime_raw (FEMS's text, e.g. '2025-07-08T12:00Z'), date (its calendar date),
hour (its hour), lat, lon, elev_m, state, area, group.
"""
import os
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fems_lib as F  # noqa: E402

S = requests.Session()
S.headers['User-Agent'] = F.UA


def get(url, fn):
    """Download url to fn (via fn.part). Returns the size; raises on a refusal (4xx) after one try, retries 5xx."""
    for i in range(4):
        try:
            r = S.get(url, timeout=(30, 600))
            if 400 <= r.status_code < 500:
                raise PermissionError(f'{r.status_code} from {url.split("?")[0]}: {r.text[:200]!r}')
            r.raise_for_status()
            if not r.headers.get('content-type', '').startswith('text/csv'):
                raise PermissionError(f'not a CSV ({r.headers.get("content-type")}) from {url.split("?")[0]}')
            with open(fn + '.part', 'wb') as f:
                f.write(r.content)
            os.replace(fn + '.part', fn)
            return len(r.content)
        except PermissionError:
            raise
        except Exception as e:                                    # network trouble or 5xx: retry, then give up
            print('retry', i + 1, e, flush=True)
            time.sleep(10 * (i + 1))
    raise RuntimeError(f'download failed: {url.split("?")[0]}')


def read_samples(fn):
    d = pd.read_csv(fn, dtype=str, keep_default_na=False)
    if not len(d):
        return d
    d.columns = ['sample_id', 'datetime_raw', 'site_name', 'site_id', 'fuel_type', 'category', 'sub_category',
                 'method', 'value', 'status']
    return d


def build():
    parts = []
    for fn in sorted(os.listdir(F.RAW)):
        if fn.startswith('dead_') and fn.endswith('.csv'):
            d = read_samples(f'{F.RAW}/{fn}')
            if len(d):
                parts.append(d)
    d = pd.concat(parts, ignore_index=True).drop_duplicates('sample_id')
    d['sample_id'] = d.sample_id.astype('int64')
    d['site_id'] = d.site_id.astype('int64')
    d['value'] = pd.to_numeric(d.value, errors='coerce')
    d['cls'] = d.fuel_type.map(F.CLASSES)
    t = pd.to_datetime(d.datetime_raw.str.replace('Z', '', regex=False), format='%Y-%m-%dT%H:%M', errors='coerce')
    d['date'] = t.dt.normalize()
    d['hour'] = t.dt.hour.astype('Int64')
    s = pd.read_csv(f'{F.RAW}/sites.csv', dtype=str, keep_default_na=False)
    s = pd.DataFrame(dict(site_id=s['Site ID'].astype('int64'), site_name_meta=s['Site Name'],
                          lat=pd.to_numeric(s['Latitude'], errors='coerce'),
                          lon=pd.to_numeric(s['Longitude'], errors='coerce'),
                          elev_m=pd.to_numeric(s['Elevation'], errors='coerce') * 0.3048,    # FEMS gives feet
                          state=s['State'], area=s['Area Name'], group=s['Group Name'], site_status=s['Status'],
                          aspect=s['Aspect'], slope=s['Slope']))
    s.to_parquet(F.SITES)
    d = d.merge(s.drop(columns=['site_name_meta']), on='site_id', how='left')
    d = d.sort_values(['date', 'site_id', 'sample_id']).reset_index(drop=True)
    d.to_parquet(F.SAMPLES)
    n10 = d[d.cls == '10h']
    print(f'dead_samples: {len(d):,} samples ({len(n10):,} 10-h at {n10.site_id.nunique()} sites, '
          f'{n10.date.dt.year.min()}-{n10.date.dt.year.max()}); {d.lat.isna().sum()} without site coordinates',
          flush=True)


def main(argv):
    refresh = '--refresh' in argv
    args = [a for a in argv if not a.startswith('--')]
    this_year = pd.Timestamp.now(tz='UTC').year
    y0, y1 = (int(args[0]), int(args[1])) if len(args) == 2 else (F.FIRST_YEAR, this_year)
    os.makedirs(F.RAW, exist_ok=True)
    os.makedirs(F.PROC, exist_ok=True)
    try:
        fn = f'{F.RAW}/sites.csv'
        if refresh or not os.path.exists(fn):
            print('sites', get(F.SITES_URL, fn), 'bytes', flush=True)
        for y in range(y0, y1 + 1):
            fn = f'{F.RAW}/dead_{y}.csv'
            if os.path.exists(fn) and not (refresh and y == this_year):
                continue
            n = get(F.SAMPLE_URL.format(y=y), fn)
            print(y, n, 'bytes', len(read_samples(fn)), 'samples', flush=True)
            time.sleep(1.0)                                       # be gentle with the host
    except PermissionError as e:
        print('REFUSED (recorded; not routed around):', e, flush=True)
        return 2
    build()
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
