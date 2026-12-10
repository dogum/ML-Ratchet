"""Known-object check: which catalogued small bodies were inside the searched detectors, as seen from Roman, and which
of them are the objects Blink found.

Run it on a machine that can reach ssd-api.jpl.nasa.gov (the cloud workspace that ran the search cannot). Needs only
Python 3.9+ and numpy. Run from experiments/blink:

    python pipeline/known_objects.py                 # query JPL, write results/known_objects.json, print a summary
    python pipeline/known_objects.py --dry-run       # print the request URL and stop
    python pipeline/known_objects.py --from-file results/sb_ident_response.json   # redo the matching offline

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

import numpy as np

API = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
ap = argparse.ArgumentParser()
ap.add_argument("--field", default="pages/field/field.json")
ap.add_argument("--observer", default="results/observer.json")
ap.add_argument("--out", default="results/known_objects.json")
ap.add_argument("--raw", default="results/sb_ident_response.json", help="where to save the API's reply")
ap.add_argument("--from-file", help="use a saved API reply instead of querying")
ap.add_argument("--radius", type=float, default=8.0, help="smallest match radius, arcsec")
ap.add_argument("--margin", type=float, default=1.0, help="arcmin added around the field when asking JPL")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

F = json.load(open(a.field)); O = json.load(open(a.observer))["frames"]
objs = F["objects"]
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

print(f"epoch {epoch} UTC; Roman heliocentric {np.round(helio_p, 6).tolist()} au, {np.linalg.norm(geo_p):,.0f} km from Earth")
print(f"field box RA {base['fov-ra-lim']}, Dec {base['fov-dec-lim']}; {len(dets)} detectors, {len(objs)} confirmed objects")
if a.dry_run:
    for name, extra in tries:
        print(f"\n{name}:\n{url_of(extra)}")
    sys.exit(0)

reply, used = None, None
if a.from_file:
    reply = json.load(open(a.from_file)); used = reply.get("_query", {}).get("form", "saved reply")
else:
    for name, extra in tries:
        u = url_of(extra)
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "blink-known-objects/1"}), timeout=300) as r:
                j = json.load(r)
        except urllib.error.HTTPError as e:
            print(f"[{name}] HTTP {e.code}: {e.read()[:400].decode('utf8', 'replace')}"); continue
        except Exception as e:  # network trouble: say so and stop, there is no point trying other forms
            print(f"[{name}] request failed: {e}\nURL: {u}"); sys.exit(1)
        if "error" in j or ("message" in j and "fields_second" not in j and "fields_first" not in j):
            print(f"[{name}] API said: {j.get('error') or j.get('message')}"); continue
        reply, used = j, name; reply["_query"] = dict(form=name, url=u, fetched_utc=datetime.now(timezone.utc).isoformat()[:19])
        json.dump(reply, open(a.raw, "w"), indent=1); print(f"[{name}] ok; reply saved to {a.raw}")
        break
if reply is None:
    print("No form of the query worked. Paste the URLs from --dry-run into a browser to see JPL's message."); sys.exit(1)

fields = reply.get("fields_second") or reply.get("fields_first") or []
rows = reply.get("data_second_pass") or reply.get("data_first_pass") or []
col = lambda *keys: next((k for k, f in enumerate(fields) if all(s.lower() in f.lower() for s in keys)), None)
iN, iRA, iDE, iV = col("name"), col("RA", "hh"), col("Dec", "dd"), col("magnitude")
iRr, iDr, iEr, iEd = col("RA rate"), col("Dec rate"), col("error RA"), col("error Dec")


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
    p0, p2, dt = o["sky"][0], o["sky"][2], o["taus"][2] - o["taus"][0]
    rr = (p2[0] - p0[0]) * math.cos(math.radians(p0[1])) * 3600 / dt; dr = (p2[1] - p0[1]) * 3600 / dt
    ours.append(dict(id=o["id"], det=o["det"], xy=tan(o["ra"], o["dec"]), mag=o["mag"], r_au=o["r_au"], rate=(rr, dr)))

known, matches = [], {}
for r in rows:
    ra, dec = ra_deg(r[iRA]), dec_deg(r[iDE]); xy = tan(ra, dec)
    det = next((n for n, poly in dets if inside(xy, poly)), None)
    rate = None
    if iRr is not None and num(r[iRr]) is not None:
        rate = (num(r[iRr]) * 3600 * 3600, num(r[iDr]) * 3600 * 3600)                    # deg/s -> arcsec/hr
    err = math.hypot(num(r[iEr]) or 0, num(r[iEd]) or 0) if iEr is not None else 0.0
    best = min(ours, key=lambda q: math.dist(q["xy"], xy)) if ours else None
    sep = math.dist(best["xy"], xy) if best else None
    k = dict(name=r[iN].strip(), ra=round(ra, 6), dec=round(dec, 6), V=num(r[iV]) if iV is not None else None, det=det,
             rate_arcsec_hr=[round(x, 3) for x in rate] if rate else None, pos_err_arcsec=round(err, 1),
             in_search_space=bool(rate and 0.1 <= math.hypot(*rate) <= 1.9 and rate[0] < 0),  # slow and westward, like the search grid
             nearest_id=best["id"] if best else None, nearest_sep_arcsec=round(sep, 1) if sep is not None else None)
    if best and sep <= max(a.radius, 3 * err):
        k["match"] = best["id"]; matches.setdefault(best["id"], []).append(k)
        if rate:
            k["rate_diff_arcsec_hr"] = round(math.dist(rate, best["rate"]), 3)
    known.append(k)

inside_k = [k for k in known if k["det"]]
new = [q for q in ours if q["id"] not in matches]
missed = [k for k in inside_k if "match" not in k and k["in_search_space"]]
near = [k for k in inside_k if "match" not in k and k["nearest_sep_arcsec"] is not None and k["nearest_sep_arcsec"] <= 120]
out = dict(epoch_utc=epoch, query=dict(form=used, url=reply.get("_query", {}).get("url"), signature=reply.get("signature")),
           n_known_in_box=len(known), n_known_on_detectors=len(inside_k),
           matched=[dict(id=i_, det=next(q["det"] for q in ours if q["id"] == i_), known=[k["name"] for k in ks],
                         sep_arcsec=[k["nearest_sep_arcsec"] for k in ks], V=[k["V"] for k in ks]) for i_, ks in sorted(matches.items())],
           not_in_catalogue=[dict(id=q["id"], det=q["det"], mag_f146=q["mag"], r_au=q["r_au"]) for q in new],
           known_in_search_space_not_found=missed, near_misses=near, known=known)
json.dump(out, open(a.out, "w"), indent=1)

print(f"\nJPL lists {len(known)} catalogued bodies in the box, {len(inside_k)} on a searched detector "
      f"({sum(k['in_search_space'] for k in inside_k)} slow and westward enough for the search grid).")
print(f"Matched: {len(matches)} of our {len(ours)} objects.")
for i_, ks in sorted(matches.items()):
    q = next(q for q in ours if q["id"] == i_)
    print(f"  #{i_:<3d} {q['det']}  F146 {q['mag']:.2f}  = {', '.join(k['name'] for k in ks)}  (sep {ks[0]['nearest_sep_arcsec']}\", V {ks[0]['V']})")
print(f"Not in JPL's catalogue: {len(new)} of our objects" + (f" (#{', #'.join(str(q['id']) for q in new)})" if new else ""))
if missed:
    print(f"Known bodies on a detector, inside the search space, that we did not find: {len(missed)}")
    for k in sorted(missed, key=lambda k: k["V"] or 99):
        print(f"  {k['name']:<28s} {k['det']}  V {k['V']}  rate {k['rate_arcsec_hr']} arcsec/hr  nearest of ours {k['nearest_sep_arcsec']}\"")
if near:
    print(f"Near misses (unmatched, within 120\" of one of ours): {len(near)}; see {a.out}")
print(f"Wrote {a.out}")
