import json, collections, statistics, datetime as dt, base64, io
from PIL import Image, ImageOps
B = json.load(open('work/bucket/bucket_page.json'))
rows = [r for r in json.load(open('work/bucket/exposures_ecl.json')) if r['kind'] == 'img' and r['start'] and abs(r['beta']) <= 15]
T = lambda s: dt.datetime.fromisoformat(s)
def session(prog, day0, day1, sel=lambda r: True):
    rs = sorted([r for r in rows if r['program'] == prog and day0 <= r['start'][:10] <= day1 and sel(r)], key=lambda r: r['start'])
    fields = collections.defaultdict(list)
    for r in rs: fields[(round(float(r['ra']) / 0.1), round(float(r['dec']) / 0.1))].append(r)
    per = max(len(v) for v in fields.values())
    f = max(fields.values(), key=len)
    ts = [T(r['start']) for r in f]
    visits = [ts[0]] + [b for a, b in zip(ts, ts[1:]) if (b - a).total_seconds() > 180]
    vg = [(b - a).total_seconds() / 60 for a, b in zip(visits, visits[1:])]
    burst = statistics.median([(b - a).total_seconds() / 60 for a, b in zip(ts, ts[1:]) if (b - a).total_seconds() <= 180] or [0])
    return dict(n_fields=len(fields), per=per, texp=round(statistics.median(float(r['texp']) for r in f)),
                filters=dict(collections.Counter(r['filter'] for r in f)), base=round((ts[-1] - ts[0]).total_seconds() / 3600, 1),
                visit_gap=round(statistics.median(vg)) if vg else None, burst=round(burst, 1), lam=round(statistics.median(r['lam'] for r in rs), 1),
                beta=round(statistics.median(r['beta'] for r in rs), 1), start=ts[0].strftime('%b %-d'), title=rs[0]['title'])
ecl = session('1083', '2026-09-30', '2026-10-01', lambda r: abs(float(r['ra']) - 303.1) < 0.3)
b29 = session('1054', '2026-09-29', '2026-09-30')
b15 = session('1054', '2026-09-15', '2026-09-16')
bg = session('1020', '2026-09-15', '2026-09-15', lambda r: r['beta'] > 13)
for s in (ecl, b29, b15, bg): print(s)
filt = lambda d: ', '.join(f"{k} ×{v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))
seq = [
 {'prog': '1083', 'field': f"λ {ecl['lam']}°, β {ecl['beta']}°", 'frames': f"{ecl['per']}", 'exp': f"{ecl['texp']} s", 'filters': filt(ecl['filters']), 'base': f"{ecl['base']} h", 'cad': f"every {ecl['burst']} min", 'when': 'Sep 30 – Oct 1', 'pick': True},
 {'prog': '1054', 'field': f"6 bulge fields, β ≈ {b29['beta']}°", 'frames': f"{b29['per']} each", 'exp': f"{b29['texp']} s", 'filters': filt(b29['filters']), 'base': f"{b29['base']} h", 'cad': f"bursts of 5, every {b29['visit_gap']} min", 'when': 'Sep 29–30', 'pick': False},
 {'prog': '1054', 'field': f"same 6 fields", 'frames': f"{b15['per']} each", 'exp': f"{b15['texp']} s", 'filters': filt(b15['filters']), 'base': f"{b15['base']} h", 'cad': f"every {b15['visit_gap']} min", 'when': 'Sep 15–16', 'pick': False},
 {'prog': '1020', 'field': f"λ {bg['lam']}°, β {bg['beta']}°", 'frames': f"{bg['per']}", 'exp': f"{bg['texp']} s", 'filters': '7 filters ×2', 'base': f"{bg['base']} h", 'cad': 'filter sweep', 'when': 'Sep 15', 'pick': False},
]
def fetch_thumb(prog, name):
    """two real thumbnails for the bucket section; fetched once into work/bucket/thumbs"""
    import os, urllib.request
    os.makedirs('work/bucket/thumbs', exist_ok=True); path = f'work/bucket/thumbs/{name}'
    if not os.path.exists(path):
        urllib.request.urlretrieve(f'https://stpubdata.s3.amazonaws.com/roman/public/{prog}/L2/{name}', path)
    return path
def neg(path):
    th = Image.open(path).convert('L'); n = ImageOps.invert(ImageOps.autocontrast(th, cutoff=1))
    buf = io.BytesIO(); n.save(buf, 'PNG', optimize=True); return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
B['seq'] = seq
B['thumbs'] = [
  {'src': neg(fetch_thumb('1083', 'r0108301001001001001_0001_wfi07_f146_thumb.png')), 'cap': 'Ecliptic deep field, program 1083: detector WFI07, first F146 frame, Sept 30 16:20 UT'},
  {'src': neg(fetch_thumb('1054', 'r0105402002001002001_0001_wfi07_f146_thumb.png')), 'cap': 'Bulge field, program 1054: detector WFI07, first F146 frame, Sept 29 19:58 UT'}]
B.pop('thumb', None); B.pop('thumbCap', None)
B['labels'] = [[300.9, 0.0, 'Ecliptic deep field, program 1083'], [267.6, -5.6, 'Early bulge fields, program 1054'], [312.0, -85.4, 'LMC calibration fields'], [83.6, -28.6, 'Orion, program 1083'], [307.1, 65.1, 'Kepler field, program 1087']]
B['pick'] = '1083'
B['note'] = (f"Start with the field that program 1083 spent a night on: {ecl['per']} exposures of {ecl['texp']} seconds, {ecl['base']} hours end to end, "
             f"sitting right on the ecliptic where Kuiper Belt objects are thickest. The {ecl['filters'].get('F146', 0)} F146 frames came {ecl['burst']} minutes apart; "
             f"the F106 and F158 runs extend the baseline through the night. The bulge fields of program 1054 are the second course: crowded, shallower frames, but six fields at once. "
             f"Every frame is about 207 MB per detector, 18 detectors per exposure.")
json.dump(B, open('work/bucket/bucket_page.json', 'w'), ensure_ascii=False)
print('ok', len(json.dumps(B)) // 1024, 'KB')
