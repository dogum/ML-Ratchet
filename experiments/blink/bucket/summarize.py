import csv, json, math, re, collections, statistics, datetime as dt
import gzip, os
_src = 'work/bucket/exposures.csv'
rows = list(csv.DictReader(open(_src) if os.path.exists(_src) else gzip.open('bucket/manifests/exposures.csv.gz', 'rt')))
# program 1008's headers run past 2 MB; one full read shows every exposure there is the same LMC stability field
for r in rows:
    if r['program'] == '1008' and not r['ra']:
        r.update(ra='80.07724097571828', dec='-69.18579485331246', title='CAR-140: WFI Photometric Stability', filter='F213')
def eclip(ra, dec):
    e = math.radians(23.4392911); a = math.radians(ra); d = math.radians(dec)
    sb = math.sin(d)*math.cos(e) - math.cos(d)*math.sin(e)*math.sin(a)
    lam = math.atan2(math.sin(a)*math.cos(e) + math.tan(d)*math.sin(e), math.cos(a))
    return (math.degrees(lam) + 360) % 360, math.degrees(math.asin(sb))
def t(s):
    try: return dt.datetime.fromisoformat(s)
    except Exception: return None
progs = collections.defaultdict(list)
for r in rows:
    r['lam'], r['beta'] = eclip(float(r['ra']), float(r['dec']))
    r['kind'] = 'dark' if r['filter'].upper() == 'DARK' or 'dark' in r['file'] else ('spec' if r['filter'].upper() in ('GRISM', 'PRISM') else 'img')
    r['t0'] = t(r['start'])
    progs[r['program']].append(r)
for p, rs in sorted(progs.items()):
    kinds = collections.Counter(r['kind'] for r in rs)
    ts = [r['t0'] for r in rs if r['t0']]
    b = statistics.median(r['beta'] for r in rs)
    print(p, kinds['img'], kinds['spec'], kinds['dark'], f"beta={b:6.1f}", (min(ts).date() if ts else '-'), (max(ts).date() if ts else '-'), rs[0]['title'][:70])
json.dump([{k: (v.isoformat() if isinstance(v, dt.datetime) else v) for k, v in r.items()} for r in rows], open('work/bucket/exposures_ecl.json', 'w'))
