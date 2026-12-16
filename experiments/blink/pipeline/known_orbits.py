"""Which of Blink's tracks could be catalogued bodies on uncertain orbits? Screens with orbit covariances.

Usage (from experiments/blink, network to ssd-api.jpl.nasa.gov):
    python -I pipeline/known_orbits.py [--out results/known_orbits.json] [--n 100000]

The first JPL check (known_objects.py) asked which bodies' nominal positions fell in the field. A body on a poorly
known orbit can be in the field while its nominal position is degrees away. Three screens, then clouds:

  1. Catalogue: every TNO and Centaur in JPL's small-body database (sbdb_query), plus the 103 bodies the first
     check found near the field. Distant bodies are kept when their orbit plane passes within 1.5 deg of the line
     of sight (heliocentric longitude 302.85 deg), perihelion and aphelion overlap 15-100 AU (with 20% margin),
     and JPL's orbit quality code is 4 or worse. Code 3 or better drifts under 86" per decade, so the first check
     (1' margin) would have listed it.
  2. Motion: the body is placed, on its nominal orbit, where that orbit crosses the field as seen from Roman. Its
     sky rate there must be within 25% in speed and 20 deg in direction of at least one track's rate.
  3. Along-track reach: the nominal position on this night must lie within 0.6 deg plus 3 times the code's
     per-decade runoff of the field centre (MPC: code 4 6.3', 5 28', 6 2.1 deg, 7 9.2 deg, 8 41 deg; 9 unlimited).
  4. Clouds: orbits drawn from each survivor's JPL covariance (inflated 4x in sigma for codes 8-9, where the
     Gaussian is only a rough guide) are propagated as two-body orbits to this night and seen from Roman. A
     pair (body, track) survives when at least one sample lands within 120" of the track, within 0.15"/h of its
     rate, and at a distance where the track's parallax fit has chi^2 within 9 of its minimum. The count of such
     samples ranks the pairs; n_chance is how many would land there if the cloud's in-field samples with that
     rate and distance were spread evenly over the 0.6 deg disc (a cloud that merely crosses the field). The 103 nearby bodies are scored the same way, with uninflated covariances; each
     cloud is shifted so its nominal sits on Horizons' full-force position and rate (from known_objects.py).
Survivors go to linkage fits with the bodies' own observations (link_orbits.py). A pair that fails here is
excluded only as far as the covariance describes the orbit.
"""
import argparse, glob, json, math, os, sys, time, urllib.parse, urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orbit_clouds as oc                                # noqa: E402

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{root}/results/known_orbits.json")
ap.add_argument("--n", type=int, default=100000); ap.add_argument("--cache", default=f"{root}/work/known"); a = ap.parse_args()
os.makedirs(f"{a.cache}/sbdb", exist_ok=True)
RUN = {4: 6.3 / 60, 5: 28 / 60, 6: 2.1, 7: 9.2, 8: 41.0, 9: 360.0}
LAM = 302.85; POS_TOL, RATE_TOL, DCHI = 120.0, 0.15, 9.0


def get(url, path):
    if not os.path.exists(path):
        for k in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    open(path, "wb").write(r.read()); break
            except Exception:
                time.sleep(2 * (k + 1))
        time.sleep(0.2)
    return json.load(open(path))


def sbdb(name):
    q = urllib.parse.urlencode({"sstr": name, "cov": "mat", "full-prec": "1", "phys-par": "1"})
    return get(f"https://ssd-api.jpl.nasa.gov/sbdb.api?{q}", f"{a.cache}/sbdb/{name.replace(' ', '_').replace('/', '_')}.json")


# ---- Roman, the field and the tracks ---------------------------------------------------------------------------
O = json.load(open(f"{root}/results/observer.json"))["frames"]; m = np.array([f["mjd_utc"] for f in O])
MJD = 61313.725628; JD = MJD + 2400000.5 + 69.184 / 86400                      # reference epoch, TT
obs = np.array([np.interp(MJD, m, [f["helio_au"][k] for f in O]) for k in range(3)])
ov = np.array([np.interp(MJD, m, [f["helio_au_day"][k] for f in O]) for k in range(3)])
F = json.load(open(f"{root}/pages/field/field.json")); C0 = F["center"]
curves = {}
for f in glob.glob(f"{root}/results/run1/astrometry*.json") + glob.glob(f"{root}/results/run2/wfi*/astrometry*.json"):
    det = "wfi07" if "/run1/" in f else f.split("/")[-2]; kind = "mirror" if "mirror" in f else "main"
    for r in json.load(open(f)):
        if r.get("label") == "real" and r.get("quality") == "ok":
            curves[(kind, det, round(r["x"]), round(r["y"]))] = r["chi2_curve"]
for f in glob.glob(f"{root}/results/run2/flagged/*_curve_main_*.json"):
    c = json.load(open(f))
    if "chi2_curve" in c and c["distance_lo"] > 2.05:
        d, _, xy = os.path.basename(f).partition("_curve_main_"); x, y = xy[:-5].split("_"); curves[("main", d, int(x), int(y))] = c["chi2_curve"]
tracks = []
for kind, lst in (("main", F["objects"]), ("mirror", F.get("prograde", []))):
    for o in lst:
        (r0, d0), (r1, d1) = o["sky"][0], o["sky"][1]; dt = o["taus"][1] - o["taus"][0]
        cv = curves.get((kind, o["det"], round(o["x"]), round(o["y"])))
        if cv:
            mn = min(c for _, c in cv if c is not None); ok = [D for D, c in cv if c is not None and c <= mn + DCHI]
            drange = (min(ok), max(ok))
        else:
            drange = None                                  # no usable distance: position and rate only
        tracks.append(dict(id=o["id"], det=o["det"], ra=r0, dec=d0, mag=o.get("mag"), drange=drange,
                           rate=((r1 - r0) * math.cos(math.radians(d0)) * 3600 / dt, (d1 - d0) * 3600 / dt)))
TR = np.array([[t["rate"][0], t["rate"][1]] for t in tracks])


def sep_deg(ra1, de1, ra2, de2):
    r1, d1, r2, d2 = map(np.radians, (ra1, de1, ra2, de2))
    return np.degrees(np.arccos(np.clip(np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2), -1, 1)))


# ---- screens 1-3 on the catalogue -------------------------------------------------------------------------------
fields = "full_name,pdes,e,q,tp,om,w,i,epoch,condition_code,H,data_arc,n_obs_used,class"
rows = []
for cls in ("TNO", "CEN"):
    d = get("https://ssd-api.jpl.nasa.gov/sbdb_query.api?" + urllib.parse.urlencode({"fields": fields, "sb-class": cls}), f"{a.cache}/sbdb_{cls.lower()}.json")
    rows += [dict(zip(d["fields"], r)) for r in d["data"]]
n_cat = len(rows); stage = dict(catalogue=n_cat)
nu = np.radians(np.arange(0, 360, 0.25)); cand = []
for r in rows:
    try:
        e, q, i, om, w, tp, cc = (float(r[k]) for k in ("e", "q", "i", "om", "w", "tp", "condition_code"))
    except (TypeError, ValueError):
        continue
    if e >= 1 or cc < 4:
        continue
    Q = q * (1 + e) / (1 - e)
    if abs(math.degrees(math.atan(math.tan(math.radians(i)) * math.sin(math.radians(LAM - om))))) >= 1.5 or Q * 1.2 < 15 or q * 0.8 > 100:
        continue
    stage["plane"] = stage.get("plane", 0) + 1
    aa = q / (1 - e); n = math.sqrt(oc.GM_AU_D / aa ** 3)
    E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2)); M = E - e * np.sin(E)
    X = np.tile([e, q, 0.0, om, w, i], (len(nu), 1)); X[:, 2] = JD - M / n
    ra, de, D, rate = oc.apparent(X, JD, obs, ov); s = sep_deg(ra, de, *C0); k = int(np.argmin(s))
    if s[k] > 0.6:
        continue
    p = rate[k]; sp = np.hypot(*p); s2 = np.hypot(TR[:, 0], TR[:, 1])
    ang = np.degrees(np.arccos(np.clip((TR @ p) / (sp * s2), -1, 1)))
    if not ((np.abs(s2 / sp - 1) < 0.25) & (ang < 20)).any():
        continue
    stage["motion"] = stage.get("motion", 0) + 1
    ra0, de0, _, _ = oc.apparent(np.array([[e, q, tp, om, w, i]]), JD, obs, ov)
    if sep_deg(ra0[0], de0[0], *C0) > 0.6 + 3 * RUN[int(cc)]:
        continue
    cand.append(dict(name=r["full_name"].strip(), code=int(cc), arc_d=float(r["data_arc"] or 0), cls=r["class"],
                     nominal_sep_deg=round(float(sep_deg(ra0[0], de0[0], *C0)), 2)))
stage["reach"] = len(cand)
near = json.load(open(f"{root}/results/known_objects.json"))["known"]
names = {c["name"] for c in cand}
for k in near:
    if k["name"] not in names:
        cand.append(dict(name=k["name"], code=None, arc_d=None, cls="near-field (known_objects.py)", nominal_sep_deg=None))
anchor = {k["name"]: k for k in near}       # Horizons full-force positions and rates for the near-field bodies
print(json.dumps(stage), "+", len(cand) - stage["reach"], "near-field bodies", flush=True)

# ---- screen 4: covariance clouds --------------------------------------------------------------------------------
rng = np.random.default_rng(20261216); out = []
t0 = time.time()
for k, c in enumerate(cand):
    key = c["name"].split("(")[-1].rstrip(")") if "(" in c["name"] else c["name"]
    rec = sbdb(key)
    if "orbit" not in rec or not rec["orbit"].get("covariance"):
        c.update(status="no covariance from JPL"); out.append(c); continue
    o = rec["orbit"]; code = int(o.get("condition_code") or 9); c.update(code=code, arc_d=float(o.get("data_arc") or 0), last_obs=o.get("last_obs"),
                                                                       kind=rec["object"].get("orbit_class", {}).get("name"))
    H = next((float(p["value"]) for p in rec.get("phys_par", []) if p["name"] == "H"), None)
    try:
        _, x, Cm = oc.elements_from_sbdb(rec); S, _ = oc.sample(x, Cm * (16.0 if code >= 8 else 1.0), a.n, rng); c["kept_frac"] = round(len(S) / a.n, 4)
    except (np.linalg.LinAlgError, ValueError, KeyError) as err:
        c.update(status=f"covariance unusable: {err}"); out.append(c); continue
    if len(S) == 0:
        c.update(status="no elliptic samples"); out.append(c); continue
    ra, de, D, rate = oc.apparent(S, JD, obs, ov)
    if c["name"] in anchor:                 # two-body misses main-belt positions by arcminutes: keep only the spread
        h = anchor[c["name"]]; r0, d0, _, v0 = oc.apparent(x[None], JD, obs, ov)
        de = de + (h["dec"] - d0[0]); ra = (ra + (h["ra"] - r0[0])) % 360
        if h.get("rate_arcsec_hr"):
            rate = rate + (np.array(h["rate_arcsec_hr"]) - v0[0])
        c["anchor_shift_arcsec"] = round(float(sep_deg(h["ra"], h["dec"], r0[0], d0[0])) * 3600, 1)
    infield = sep_deg(ra, de, *C0) < 0.6; c["frac_within_0p6deg"] = round(float(infield.mean()), 6)
    pairs = []
    if infield.any():
        ra_i, de_i, D_i, rt_i = ra[infield], de[infield], D[infield], rate[infield]
        for t in tracks:
            dpos = sep_deg(ra_i, de_i, t["ra"], t["dec"]) * 3600; drt = np.hypot(rt_i[:, 0] - t["rate"][0], rt_i[:, 1] - t["rate"][1])
            okD = np.ones_like(dpos, bool) if t["drange"] is None else (D_i >= t["drange"][0]) & (D_i <= t["drange"][1])
            hit = (dpos < POS_TOL) & (drt < RATE_TOL) & okD
            if hit.any():
                n_exp = float(((drt < RATE_TOL) & okD).sum()) * (POS_TOL / (0.6 * 3600)) ** 2   # same rate and distance, anywhere in the 0.6 deg disc
                j = np.argmin(np.where(hit, dpos, np.inf))
                V = None
                if H is not None:                       # predicted V at the sample (phase angle ~2 deg here: ignored)
                    r_h = np.linalg.norm(oc.state(S[infield][j:j + 1], JD)[0]); V = round(H + 5 * math.log10(r_h * D_i[j]), 2)
                pairs.append(dict(track=t["id"], det=t["det"], n=int(hit.sum()), n_chance=round(n_exp, 2), frac=round(float(hit.sum()) / a.n, 7),
                                  closest_arcsec=round(float(dpos[j]), 1), rate_diff=round(float(drt[j]), 3), D_au=round(float(D_i[j]), 2),
                                  V_pred=V, track_F146=t["mag"]))
    c.update(status="screened", inflated=code >= 8, pairs=sorted(pairs, key=lambda p: -p["n"])); out.append(c)
    if pairs or k % 50 == 0:
        print(f"[{k + 1}/{len(cand)}] {c['name']} code {code} in-field {c['frac_within_0p6deg']:.2e} pairs {len(pairs)} kept {c['kept_frac']:.2f} {time.time() - t0:.0f}s"
              + (f" best #{pairs[0]['track']} n={pairs[0]['n']}" if pairs else ""), flush=True)

summary = dict(stage, near_field=len(near), screened=sum(c.get("status") == "screened" for c in out),
               bodies_with_pairs=sum(bool(c.get("pairs")) for c in out), pairs=sum(len(c.get("pairs") or []) for c in out))
json.dump(dict(note=__doc__.split("\n\n")[1].replace("\n", " "), epoch_jd_tt=JD, tolerances=dict(pos_arcsec=POS_TOL, rate_arcsec_h=RATE_TOL, dchi2=DCHI),
               summary=summary, bodies=out), open(a.out, "w"), indent=1)
print(json.dumps(summary))
