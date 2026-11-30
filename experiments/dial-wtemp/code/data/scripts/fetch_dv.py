"""Fetch USGS NWIS daily values of water temperature (parameter 00010, all statistics and all time series) for every
CAMELS-US gauge that the series catalog lists with 00010 daily values. One request per site, 1.5 s apart, resumable.
Raw RDB kept in raw/nwis_dv/<site>.rdb (US public domain). usage: python3 fetch_dv.py"""
import os, sys, time, urllib.request
import pandas as pd
RAW = '/home/claude/wtemp/data/raw/nwis_dv'
os.makedirs(RAW, exist_ok=True)
c = pd.read_csv('/home/claude/wtemp/data/proc/nwis_catalog.csv', dtype=str)
sites = sorted(c[(c.parm_cd == '00010') & (c.data_type_cd == 'dv')].site_no.unique())
URL = ('https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites={}&parameterCd=00010'
       '&startDT=1950-01-01&endDT=2026-11-26&siteStatus=all')
for n, s in enumerate(sites):
    fn = f'{RAW}/{s}.rdb'
    if os.path.exists(fn):
        continue
    for attempt in range(5):
        try:
            with urllib.request.urlopen(URL.format(s), timeout=180) as r:
                txt = r.read().decode()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                txt = '# 404 no data\n'; break
            print('retry', s, e, flush=True); time.sleep(15 * (attempt + 1))
        except Exception as e:
            print('retry', s, e, flush=True); time.sleep(15 * (attempt + 1))
    else:
        print('FAILED', s, flush=True); continue
    open(fn + '.tmp', 'w').write(txt); os.replace(fn + '.tmp', fn)
    print(n, s, len(txt), flush=True)
    time.sleep(1.5)
print('done', flush=True)
