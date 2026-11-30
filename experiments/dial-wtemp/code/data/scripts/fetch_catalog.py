"""Fetch the NWIS series catalog (daily values, parameter 00010 water temperature) for the 671 CAMELS-US gauges.
Batches of 50 sites per request, 2 s apart, resumable (skips batches already on disk). Public domain (USGS).
usage: python3 fetch_catalog.py"""
import os, sys, time, urllib.request
import pandas as pd
RAW = '/home/claude/wtemp/data/raw/nwis_catalog'
os.makedirs(RAW, exist_ok=True)
a = pd.read_parquet('/home/claude/water/data/proc/attributes/camels.parquet')
sites = sorted(g.split('_')[1] for g in a.gauge_id)
URL = ('https://waterservices.usgs.gov/nwis/site/?format=rdb&sites={}&seriesCatalogOutput=true'
       '&parameterCd=00010,00060&outputDataTypeCd=dv&siteStatus=all')
for k in range(0, len(sites), 50):
    fn = f'{RAW}/batch_{k // 50:02d}.rdb'
    if os.path.exists(fn):
        continue
    url = URL.format(','.join(sites[k:k + 50]))
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                txt = r.read().decode()
            break
        except Exception as e:
            print('retry', k, e, flush=True); time.sleep(10 * (attempt + 1))
    else:
        sys.exit(f'failed batch {k}')
    open(fn + '.tmp', 'w').write(txt); os.replace(fn + '.tmp', fn)
    print('batch', k // 50, len(txt), flush=True)
    time.sleep(2)
print('done')
