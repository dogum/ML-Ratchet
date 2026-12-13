"""Known-object check: which catalogued small bodies were inside the searched detectors, as seen from Roman, and which
of them are the objects Blink found.

Run it on a machine that can reach ssd-api.jpl.nasa.gov. Needs only
Python 3.9+ and numpy. Run from experiments/blink:

    python pipeline/known_objects.py                 # query JPL, write results/known_objects.json, print a summary
    python pipeline/known_objects.py --dry-run       # print the request URL and stop
    python pipeline/known_objects.py --from-file work/sb_ident_response.json   # redo the matching offline

Inputs (both committed): pages/field/field.json (detector corners and the confirmed objects, with sky positions at three
epochs) and results/observer.json (Roman's state per frame, from observer_state.py).

The query uses JPL's SB Identification API (https://ssd-api.jpl.nasa.gov/doc/sb_ident.html) with Roman's heliocentric
position and velocity (`xobs-hel`, au and au/day, ICRF). Parallax matters: Roman sits 1.4 million km from Earth, which
moves a 40 AU object by about 50 arcsec, so a geocentric query would put every prediction in the wrong place.
If the heliocentric form is refused, the script retries without velocity and then with the geocentric form (`xobs`).

A match needs the predicted position within max(--radius, 3 x the predicted position error) of one of our objects at the
same moment. Near misses out to 120 arcsec are listed for a look by eye; an object on a poorly known orbit can be off by
more than its quoted error.
"""
import argparse, json, math, re, sys, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone

from pathlib import Path

import numpy as np

API = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
ap = argparse.ArgumentParser()
ap.add_argument("--field", default="pages/field/field.json")
ap.add_argument("--observer", default="results/observer.json")
ap.add_argument("--out", default="results/known_objects.json")
ap.add_argument("--raw", default="work/sb_ident_response.json", help="where to save the API's reply")
ap.add_argument("--from-file", help="use a saved API reply instead of querying")
ap.add_argument("--radius", type=float, default=8.0, help="smallest match radius, arcsec")
ap.add_argument("--margin", type=float, default=1.0, help="arcmin added around the field when asking JPL")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

F = json.load(open(a.field)); O = json.load(open(a.observer))["frames"]
objs = F["objects"] + F.get("prograde", [])
epoch = objs[0]["utc"] if objs else O[len(O) // 2]["utc"][:19]          # the F146 mid-time all positions refer to
t_ep = datetime.fromisoformat(epoch).replace(tzinfo=timezone.utc)


def mjd(dt):
    return (dt - datetime(1858, 11, 17, tzinfo=timezone.utc)).total_seconds() / 86400.0


# Roman's state at the epoch: linear between the two nearest frames (frames are about 5 minutes apart)
m = np.array([f["mjd_utc"] for f in O]); me = mjd(t_ep); i = int(np.clip(np.searchsorted(m, me), 1, len(m) - 1))
w = (me - m[i - 1]) / (m[i] - m[i - 1])
lerp = lambda k: (1 - w) * np.array(O[i - 1][k]) + w * np.array(O[i][k])
helio_p, helio_v, geo_p, geo_v = lerp("helio_au"), lerp("helio_au_day"), lerp("geo_km"), lerp("geo_kms")

# field geometry: tangent plane at the field centre, arcsec, x east-positive
c0 = F["center"]
def tan(ra, dec):
    r = math.pi / 180; a_, d, a0, d0 = ra * r, dec * r, c0[0] * r, c0[1] * r
    cc = math.sin(d0) * math.sin(d) + math.cos(d0) * math.cos(d) * math.cos(a_ - a0)
    return (math.cos(d) * math.sin(a_ - a0) / cc * 206264.806, (math.cos(d0) * math.sin(d) - math.sin(d0) * math.cos(d) * math.cos(a_ - a0)) / cc * 206264.806)


def inside(pt, poly):
    x, y = pt; n = len(poly); hit = False
    for k in range(n):
        (x1, y1), (x2, y2) = poly[k], poly[(k + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


dets = [(d["det"], [tan(*c) for c in d["corners"]]) for d in F["detectors"] if d.get("corners")]
allc = [c for d in F["detectors"] if d.get("corners") for c in d["corners"]]
ras, decs = [c[0] for c in allc], [c[1] for c in allc]
pad = a.margin / 60.0
ra_lo, ra_hi = min(ras) - pad / math.cos(math.radians(c0[1])), max(ras) + pad / math.cos(math.radians(c0[1]))
dec_lo, dec_hi = min(decs) - pad, max(decs) + pad


def hms(deg):
    h = (deg % 360) / 15; hh = int(h); mm = int((h - hh) * 60); ss = (h - hh - mm / 60) * 3600
    return f"{hh:02d}-{mm:02d}-{ss:05.2f}"


def dms(deg):
    s = "M" if deg < 0 else ""; d = abs(deg); dd = int(d); mm = int((d - dd) * 60); ss = (d - dd - mm / 60) * 3600
    return f"{s}{dd:02d}-{mm:02d}-{ss:04.1f}"


base = {"obs-time": epoch.replace("T", "_"), "fov-ra-lim": f"{hms(ra_lo)},{hms(ra_hi)}", "fov-dec-lim": f"{dms(dec_lo)},{dms(dec_hi)}",
        "two-pass": "true", "suppress-first-pass": "true", "mag-required": "false"}
vec = lambda v: ",".join(f"{x:.12e}" for x in v)
tries = [("xobs-hel, position and velocity", {"xobs-hel": vec(list(helio_p) + list(helio_v))}),
         ("xobs-hel, position only", {"xobs-hel": vec(helio_p)}),
         ("xobs (geocentric km, km/s)", {"xobs": vec(list(geo_p) + list(geo_v))})]
url_of = lambda extra: API + "?" + urllib.parse.urlencode({**extra, **base}, safe=",:-_")

if not objs or a.radius <= 0:
    sys.exit("Need objects and a positive match radius")
print(f"epoch {epoch} UTC; Roman heliocentric {np.round(helio_p, 6).tolist()} au, {np.linalg.norm(geo_p):,.0f} km from Earth")
print(f"field box RA {base['fov-ra-lim']}, Dec {base['fov-dec-lim']}; {len(dets)} detectors, {len(objs)} confirmed objects")
if a.dry_run:
    for name, extra in tries:
        print(f"\n{name}:\n{url_of(extra)}")
    sys.exit(0)

reply, used = None, None
if a.from_file:
    reply = json.load(open(a.from_file))
    used = None
    for name, extra in tries:
        k, v = next(iter(extra.items()))
        values = [float(x) for x in reply.get("summary", {}).get(k, "").split(",") if x]
        expected = [float(x) for x in v.split(",")]
        if len(values) == len(expected) and np.allclose(values, expected, rtol=1e-10, atol=1e-12):
            used = name
            break
    if used is None:
        sys.exit("Saved query is not for this spacecraft state")
else:
    for name, extra in tries:
        u = url_of(extra)
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "blink-known-objects/1"}), timeout=600) as r:
                j = json.load(r)
        except urllib.error.HTTPError as e:
            print(f"[{name}] HTTP {e.code}: {e.read()[:400].decode('utf8', 'replace')}"); continue
        except Exception as e:  # network trouble: say so and stop, there is no point trying other forms
            print(f"[{name}] request failed: {e}\nURL: {u}"); sys.exit(1)
        if "error" in j or ("message" in j and "fields_second" not in j and "fields_first" not in j):
            print(f"[{name}] API said: {j.get('error') or j.get('message')}"); continue
        reply, used = j, name; reply["_query"] = dict(form=name, url=u, fetched_utc=datetime.now(timezone.utc).isoformat()[:19])
        Path(a.raw).parent.mkdir(parents=True, exist_ok=True)
        json.dump(reply, open(a.raw, "w"), indent=1); print(f"[{name}] ok; reply saved to {a.raw}")
        break
if reply is None:
    print("No form of the query worked. Paste the URLs from --dry-run into a browser to see JPL's message."); sys.exit(1)

# Fail closed. A missing or truncated table must never look like an empty catalogue.
if reply.get("signature", {}).get("version") != "1.1":
    sys.exit("Check the SB Identification API version and column units")
for k, expected in base.items():
    if str(reply["summary"].get(k, "")).replace(" ", "_") != expected:
        sys.exit(f"Query mismatch: {k}")
fields = reply["fields_second"]
rows = reply["data_second_pass"]
if len(rows) != int(reply["n_second_pass"]) or any(len(r) != len(fields) for r in rows):
    sys.exit("Incomplete second-pass data")
col = lambda *keys: next((k for k, f in enumerate(fields) if all(s.lower() in f.lower() for s in keys)), None)
iN, iRA, iDE, iV = col("name"), col("RA", "hh"), col("Dec", "dd"), col("magnitude")
iRr, iDr, iEr, iEd = col("RA rate"), col("Dec rate"), col("error RA"), col("error Dec")


if None in (iN, iRA, iDE):
    sys.exit("Missing name or position column")


def motion(row):
    if iRr is None or iDr is None:
        return None
    rate = []
    for i in (iRr, iDr):
        if num(row[i]) is None:
            return None
        if '("/h)' in fields[i]:
            factor = 1
        elif "(deg/s)" in fields[i]:
            factor = 3600 ** 2
        else:
            raise ValueError(f"Unknown rate unit: {fields[i]}")
        rate.append(num(row[i]) * factor)
    return rate


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def ra_deg(s):
    h, mi, se = (float(x) for x in re.findall(r"[\d.]+", s)[:3]); return 15 * (h + mi / 60 + se / 3600)


def dec_deg(s):
    d, mi, se = (float(x) for x in re.findall(r"[\d.]+", s)[:3]); return (-1 if s.strip().startswith("-") else 1) * (d + mi / 60 + se / 3600)


# our objects at the epoch, and their rates from the first to last epoch (arcsec/hr, RA rate includes cos Dec)
ours = []
for o in objs:
    # Two edge tracks lack the F158 position. Use the latest measured epoch.
    last = max(i for i, p in enumerate(o["sky"]) if None not in p)
    p0, p2, dt = o["sky"][0], o["sky"][last], o["taus"][last] - o["taus"][0]
    rr = (p2[0] - p0[0]) * math.cos(math.radians(p0[1])) * 3600 / dt; dr = (p2[1] - p0[1]) * 3600 / dt
    ours.append(dict(id=o["id"], det=o["det"], xy=tan(o["ra"], o["dec"]), rate=(rr, dr)))

known, matches = [], {}
for r in rows:
    ra, dec = ra_deg(r[iRA]), dec_deg(r[iDE]); xy = tan(ra, dec)
    det = next((n for n, poly in dets if inside(xy, poly)), None)
    rate = motion(r)
    err = math.hypot(num(r[iEr]) or 0, num(r[iEd]) or 0) if None not in (iEr, iEd) else None
    best = min(ours, key=lambda q: math.dist(q["xy"], xy)) if ours else None
    sep = math.dist(best["xy"], xy) if best else None
    k = dict(name=r[iN].strip(), ra=round(ra, 6), dec=round(dec, 6), V=num(r[iV]) if iV is not None else None, det=det,
             rate_arcsec_hr=[round(x, 3) for x in rate] if rate else None, pos_err_arcsec=round(err, 1) if err is not None else None,
             in_search_space=bool(rate and 0.1 <= math.hypot(*rate) <= 1.9 and rate[0] < 0),  # slow and westward, like the search grid
             nearest_id=best["id"] if best else None, nearest_sep_arcsec=round(sep, 1) if sep is not None else None)
    # Retain every positional association, including ambiguous ones.
    for q in ours:
        d = math.dist(q["xy"], xy)
        if d <= max(a.radius, 3 * (err or 0)):
            matches.setdefault(q["id"], []).append(dict(name=k["name"], sep_arcsec=round(d, 3)))
            k.setdefault("match_ids", []).append(q["id"])
    known.append(k)

inside_k = [k for k in known if k["det"]]
checks = []
for q in ours:
    distances = [(math.dist(q["xy"], tan(ra_deg(r[iRA]), dec_deg(r[iDE]))), idx) for idx, r in enumerate(rows)]
    distance, idx = min(distances, default=(None, None))
    nearest = known[idx] if idx is not None else {}
    checks.append(dict(id=q["id"], det=q["det"], rate_arcsec_hr=[round(x, 4) for x in q["rate"]],
                       nearest_name=nearest.get("name"), sep_arcsec=round(distance, 3) if distance is not None else None,
                       associations=matches.get(q["id"], [])))
query = dict(form=used, url=url_of(dict(tries)[used]), signature=reply["signature"],
             fetched_utc=reply.get("_query", {}).get("fetched_utc"), columns=fields)
out = dict(epoch_utc=epoch, query=query, radius_arcsec=a.radius,
           note="Nominal second-pass positions at one epoch. No positional match does not establish a discovery.",
           n_known_in_box=len(known), n_known_on_detectors=len(inside_k), checked=len(checks), matched=len(matches),
           objects=checks, known=known)
Path(a.out).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
print(f"{len(known)} known in box, {len(inside_k)} on detectors, {len(matches)}/{len(ours)} positional matches.")
for q in sorted(checks, key=lambda q: q["sep_arcsec"] or 0)[:5]:
    print(q["id"], q["nearest_name"], q["sep_arcsec"], "arcsec")
print(f"Wrote {a.out}")
