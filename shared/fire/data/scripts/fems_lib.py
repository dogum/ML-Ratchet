"""FEMS dead-fuel field samples: what fetch_fems.py, fetch_gridmet_fems.py and checks/check_fems_moisture.py share.

FEMS is the USDA Forest Service Fire Environment Mapping System (fems.fs2c.usda.gov); the National Fuel Moisture
Database moved into it. Its Data Download page, Data Subject "Field Sample", has a "Copy Data Link" button that gives
a CSV URL anyone can open (no login). The route below is that link with every site and the Dead category; the site
table is the same page's "Site Metadata" link. Both were found in FEMS's public web app on 11 Dec 2026.

The split rule lives here so the fetchers and the check cannot disagree. Read it before using a sample.
"""
import json
import os
import re

_CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # shared/fire (code)
_DATA = os.environ.get('ML_RATCHET_FIRE') or _CODE                                       # data root (git-ignored)
RAW = f'{_DATA}/data/raw/fems'
PROC = f'{_DATA}/data/proc/fems'
SAMPLES = f'{PROC}/dead_samples.parquet'
SITES = f'{PROC}/sites.parquet'
GRIDMET = f'{PROC}/gridmet'                       # gridmet_<year>.parquet: daily gridMET at the FEMS sites
SPLITS = f'{_CODE}/data/proc/splits.json'         # tracked, frozen

HOST = 'https://fems.fs2c.usda.gov'
SAMPLE_URL = (HOST + '/fuelmodel/sample/download?returnAll=true&responseFormat=csv&siteId=All&sampleId='
              '&startDate={y}-01-01T00:00:00.000Z&endDate={y}-12-31T23:59:59.000Z&filterByFuelId='
              '&filterByStatus=Submitted&filterByCategory=Dead&filterBySubCategory=All&filterByMethod=All'
              '&sortBy=fuel_type&sortOrder=asc')
SITES_URL = HOST + '/fuelmodel/siteMetadataDownload/download?'
UA = 'mlratchet-data-rebuild/1.0 (research data rebuild)'
FIRST_YEAR = 1990                                 # FEMS has nothing before 1994 in the Dead category (11 Dec 2026)

# FEMS fuel types -> FireSim's dead timelag classes
CLASSES = {'1-Hour': '1h', '10-Hour': '10h', '100-Hour': '100h', '1000-Hour': '1000h'}

# Exam years that splits.json does not spell out as fire IDs. FireDetective's live-moisture exam scores Globe-LFMC
# samples from 2012-2022 at 90 % of sites (data/scripts/baselines_moisture.py); many FEMS sites are the same sites.
LFMC_EXAM_YEARS = (2012, 2022)


def exam_years(splits=None):
    """Every calendar year that holds any exam unit of the fire platform, from the frozen splits:
    exam MTBS fires (FEDS progression; the year of the ignition date in the Event_ID), GOFER and WildfireSpreadTS
    exam fires, FireSize's FPA-FOD universe (every ignition but a 1.5 % dev sample is exam), and Globe-LFMC exam
    samples. A year is 'non-exam' only if none of them touches it."""
    s = splits if splits is not None else json.load(open(SPLITS))
    ys = {int(f[13:17]) for f in s['fires']['exam']}                    # MTBS Event_ID: ST + 5 + 6 digits + YYYYMMDD
    ys |= {int(k.rsplit('|', 1)[1]) for k, v in s['gofer'].items() if v['split'] == 'exam'}
    ys |= {int(v['year']) for v in s['wsts'].values() if v['split'] == 'exam'}
    a, b = map(int, re.search(r'(\d{4})-(\d{4})', s['firesize']['universe']).groups())
    ys |= set(range(a, b + 1))
    ys |= set(range(LFMC_EXAM_YEARS[0], LFMC_EXAM_YEARS[1] + 1))
    return sorted(ys)


def non_exam_years(first=FIRST_YEAR, last=2026, splits=None):
    ex = set(exam_years(splits))
    return [y for y in range(first, last + 1) if y not in ex]


def split_filter(df, date_col='date', splits=None):
    """Keep only samples dated in a non-exam year. The fire exams cover all of CONUS (FireSize: every FPA-FOD
    ignition 2012-2020; FEDS: 4,197 fires 2012-2024 in every region; Globe-LFMC exam sites, often FEMS's own sites,
    2012-2022), so no site or region is outside them: only whole years are. Returns (kept, n_dropped)."""
    ex = set(exam_years(splits))
    keep = ~df[date_col].dt.year.isin(ex)
    return df[keep].copy(), int((~keep).sum())
