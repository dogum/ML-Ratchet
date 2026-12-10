import json, math, collections, statistics, datetime as dt, glob, base64, io
from PIL import Image, ImageOps
rows = json.load(open('work/bucket/exposures_ecl.json'))
sizes = {}
for f in glob.glob('work/bucket/listing/*_L2.json'):
    for name, sz in json.load(open(f)):
        if name.endswith('_cal.asdf'): sizes[name] = sz
calTB = sum(sizes.values()) / 1e12
nondark = [r for r in rows if r['kind'] != 'dark']
img = [r for r in rows if r['kind'] == 'img']
near = [r for r in img if abs(r['beta']) <= 15]
nondark_files = [n for n in sizes if '_dark_' not in n]
summary = {'asof': 'Dec 9, 2026', 'programs': len({r['program'] for r in rows}), 'exposures': len(nondark),
           'tb': round(sum(sizes[n] for n in nondark_files) / 1e12, 1), 'near': len(near), 'calTB_all': round(calTB, 1)}
bins = collections.Counter((round(r['lam']), round(r['beta'])) for r in nondark)
points = [[l % 360, b, n] for (l, b), n in sorted(bins.items())]
def clean(t):
    t = t.replace('â\u0080\u0093', '–').replace('\n', ' ')
    return ' '.join(t.split())
def span(rs):
    ts = sorted(dt.datetime.fromisoformat(r['start']) for r in rs if r['start'])
    if not ts: return '–'
    a, b = ts[0], ts[-1]
    return a.strftime('%b %-d') if a.date() == b.date() else f"{a.strftime('%b %-d')} – {b.strftime('%b %-d')}"
def revisit(rs):
    by = collections.defaultdict(list)
    for r in rs:
        if r['start']: by[(round(float(r['ra']), 2), round(float(r['dec']), 2), r['filter'])].append(dt.datetime.fromisoformat(r['start']))
    gaps = []
    for ts in by.values():
        ts.sort(); gaps += [(b - a).total_seconds() / 60 for a, b in zip(ts, ts[1:]) if 5 < (b - a).total_seconds() / 60 < 24 * 60]
    if not gaps: return 'single visits'
    g = statistics.median(gaps)
    return f"{g:.0f} min" if g < 90 else f"{g / 60:.1f} h"
progs = collections.defaultdict(list)
for r in near: progs[r['program']].append(r)
table = []
for p, rs in sorted(progs.items(), key=lambda kv: -len(kv[1])):
    table.append({'id': p, 'title': clean(rs[0]['title']), 'n': len(rs), 'span': span(rs), 'beta': round(statistics.median(r['beta'] for r in rs), 1), 'gap': revisit(rs)})
# the best night in 1054
s = [r for r in rows if r['program'] == '1054' and r['start'][:10] in ('2026-09-29', '2026-09-30') and r['filter'] == 'F146']
fields = collections.Counter((round(float(r['ra']) / 0.2), round(float(r['dec']) / 0.2)) for r in s)
ts = sorted(dt.datetime.fromisoformat(r['start']) for r in s)
night_h = (ts[-1] - ts[0]).total_seconds() / 3600
labels = [[267.6, -5.6, 'Early bulge fields, program 1054'], [312.0, -85.4, 'LMC calibration fields'], [83.6, -28.6, 'Orion, program 1083']]
kep = [r for r in rows if r['program'] == '1087']
if kep: labels.append([round(statistics.median(r['lam'] for r in kep), 1), round(statistics.median(r['beta'] for r in kep), 1), 'Kepler field, program 1087'])
note = (f"Start with program 1054. On Sept 29–30 Roman came back to six bulge fields for {night_h:.1f} hours: five back-to-back 66-second F146 frames "
        f"roughly every 47 minutes, then pairs every 20, {max(fields.values())} F146 frames per field. That night the fields sat about 82° east of the Sun, "
        f"where a body 40 AU out drifts about 1.1″ an hour, some 70 Roman pixels across the night. The Roman preset above uses that geometry, "
        f"so the same settings carry over. One detector's night is {max(fields.values())} files of about 207 MB.")
# a real thumbnail, turned into a negative plate
import os, urllib.request
os.makedirs('work/bucket/thumbs', exist_ok=True)
_t = 'work/bucket/thumbs/r0105402002001002001_0001_wfi07_f146_thumb.png'
if not os.path.exists(_t): urllib.request.urlretrieve('https://stpubdata.s3.amazonaws.com/roman/public/1054/L2/' + os.path.basename(_t), _t)
th = Image.open(_t).convert('L')
neg = ImageOps.invert(ImageOps.autocontrast(th, cutoff=1))
buf = io.BytesIO(); neg.save(buf, 'PNG', optimize=True)
thumb = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
out = {'summary': summary, 'points': points, 'labels': labels, 'programs': table, 'pick': '1054', 'note': note,
       'thumb': thumb, 'thumbCap': 'A real one: detector WFI07, first F146 frame of Sept 29, 19:58 UT, program 1054. Roman’s 256-pixel preview of a 4088-pixel detector, shown as a negative.'}
json.dump(out, open('work/bucket/bucket_page.json', 'w'), ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k not in ('points', 'thumb')}, indent=1, ensure_ascii=False)[:2500])
print('points', len(points), 'thumb bytes', len(thumb))
