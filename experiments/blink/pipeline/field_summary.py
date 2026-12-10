"""Merge every searched detector into one field catalogue, and write the field page's data and images.

Usage: python -I field_summary.py <page folder>

Reads results/run1 (WFI07) and results/run2/wfiNN: search, vetting and confirmation files, the parallax astrometry
(astrometry.json, astrometry_mirror.json), each detector's saved WCS under work/prep/f146_wfiNN/wcs, and the page
assets (assets.json, mirror_assets.json) made before the frame arrays were deleted, and, when present, total magnitudes
(results/photometry_check.json) and the count slope with its completeness shift (results/count_slope.json). Writes <page>/field.json,
<page>/img/*.{jpg,png} and results/field_catalog.json / .csv (retrograde movers) and results/prograde_catalog.json.

Mirrored-search peaks are sorted three ways: on a real (retrograde) mover's track, within 25 px of it at some time in
the F146 run; passing vetting off any such track; and, of those, confirmed in the later frames. A confirmed mirrored
peak is a real body drifting east, which at this pointing means about 6 AU from the Sun or closer.
"""
import base64, csv, glob, io, json, math, os, sys, warnings
import numpy as np

warnings.filterwarnings("ignore")
import asdf
from astropy.coordinates import SkyCoord
import astropy.units as u

page = sys.argv[1]; os.makedirs(f"{page}/img", exist_ok=True)
for f_ in glob.glob(f"{page}/img/*"):
    os.remove(f_)
dets = {"wfi07": "results/run1"}
for d in sorted(glob.glob("results/run2/wfi*")):
    dets[os.path.basename(d)] = d


def load(p, default=None):
    return json.load(open(p)) if os.path.exists(p) else default


def save_uri(uri, path):
    open(path, "wb").write(base64.b64decode(uri.split(",", 1)[1])); return os.path.relpath(path, page)


def save_sprite(uris, path):
    """the three epoch images and the composite side by side in one PNG (one file per object keeps the page small)"""
    from PIL import Image
    ims = [Image.open(io.BytesIO(base64.b64decode(u_.split(",", 1)[1]))).convert("L") for u_ in uris]
    w, h = ims[0].size; sp = Image.new("L", (w * len(ims), h))
    for k, im in enumerate(ims):
        sp.paste(im.resize((w, h)), (k * w, 0))
    sp.save(path, optimize=True); return os.path.relpath(path, page), w, h


def track_dist(px, py, c, t0, t1):
    """distance from (px, py) to candidate c's straight path between t0 and t1 hours"""
    ts = np.linspace(t0, t1, 25); return float(np.min(np.hypot(c["x"] + c["vx"] * ts - px, c["y"] + c["vy"] * ts - py)))


def parallax(ast, c):
    """parallax fields for candidate c; heliocentric interval = distance interval shifted by (r - distance) at the best fit"""
    r = ast.get((round(c["x"]), round(c["y"])))
    if not r:
        return {}
    if r.get("quality", "ok") != "ok":     # stack cut by the detector edge, an epoch under 3 sigma, or epochs that disagree
        return dict(par_quality=r["quality"])
    off = r["r_helio_au"] - r["distance_au"]; dchi = r["near_chi2"] - r["far_chi2"]
    inj = [q for q in r.get("_inj", []) if q.get("quality", "ok") == "ok"]
    return dict(par_quality="ok", plants_failed=len(r.get("_inj", [])) - len(inj), v_perp=r["v_perp_kms"], r_par=round(r["r_helio_au"], 1), r_lo=round(r["distance_lo"] + off, 1), r_hi=round(min(r["distance_hi"], 399) + off, 1),
                dchi_near=round(dchi, 1), near=("ruled out" if dchi >= 9 else "disfavoured" if dchi >= 4 else "not decided"),
                bend=r.get("bend"), snr=[round(e["snr"], 1) for e in r["epochs"].values()],
                star_n=min(o["n"] for b, o in r["star_offsets_px"].items() if b != "F146") if len(r["star_offsets_px"]) > 1 else 0,
                inj=[[q["true_distance_au"], q["distance_au"], q["distance_lo"], q["distance_hi"]] for q in inj])


def load_ast(p):
    R = load(p, []); real = {}
    for r in R:
        if r["label"] == "real":
            r["_inj"] = []; real[(round(r["x"]), round(r["y"]))] = r; last = r
        else:
            last["_inj"].append(r)            # planted copies follow the object they were made from
    return real


# total magnitudes (pipeline/photometry_check.py, each detector's own zero point): the search's own magnitudes miss about
# 0.3 mag of light, and far more for the brightest objects, whose cores the search clips; and the completeness curve moved onto the real objects' scale
# (pipeline/count_slope.py). Objects keep the numbers the search's brightness order gave them.
PHOT = {(q["det"], round(q["x"]), round(q["y"])): q for q in (load("results/photometry_check.json", {}) or {}).get("objects", []) if "x" in q}
SLOPE = load("results/count_slope.json", {}) or {}


def with_total(rec):
    q = PHOT.get((rec["det"], round(rec["x"]), round(rec["y"])))
    rec["mag_search"] = rec["mag"]
    if q and q.get("mag_total"):
        rec["mag"] = round(q["mag_total"], 2); rec["mag_err"] = round(q["mag_total_err"], 3)
    return rec


rows, cat, pro = [], [], []
for name in sorted(dets):
    R = dets[name]
    grid = load(f"{R}/grid.json"); cand = load(f"{R}/candidates.json", []); vet = load(f"{R}/vetted.json", [])
    if grid is None:
        continue
    conf = load(f"{R}/confirmed.json", []); objs = load(f"{R}/objects.json", []); assets = load(f"{R}/assets.json", {})
    mvet = load(f"{R}/mirror_vetted.json", []); mcand = load(f"{R}/mirror_candidates.json", None) or mvet   # run 1 kept peaks in the vetting file
    mconf = load(f"{R}/mirror_confirmed.json", None); mobjs = load(f"{R}/mirror_objects.json", []); massets = load(f"{R}/mirror_assets.json", {})
    ast, mast = load_ast(f"{R}/astrometry.json"), load_ast(f"{R}/astrometry_mirror.json")
    cscan = {s["file"]: s for s in (load(f"{R}/curve_scan_mirror.json", {}) or {}).get("scans", [])}   # curved-track results win for near bodies
    th = grid["t_hours"]; t0, t1 = min(th) - 0.3, max(th) + 0.3
    near = lambda m: any(track_dist(m["x"], m["y"], c, t0, t1) <= 25 for c in cand)
    on_real = sum(1 for m in mcand if near(m))
    off_vetted = [m for m in mvet if m["passed"] and not near(m)]
    off_conf = [m for m in (mconf or []) if m.get("confirmed") and not near(m)]
    wf = sorted(glob.glob(f"work/prep/f146_{name}/wcs/*_wcs.asdf"))
    w = asdf.open(wf[len(wf) // 2]).tree["roman"]["wcs_l2"] if wf else None
    corners = [list(map(float, w(x, y))) for x, y in ((0, 0), (4087, 0), (4087, 4087), (0, 4087))] if w else None
    img = save_uri(assets["template"], f"{page}/img/{name}.jpg") if assets.get("template") else None
    st = {}
    for c in conf:
        k = c.get("status", "confirmed" if c.get("confirmed") else "not confirmed"); st[k] = st.get(k, 0) + 1
    rows.append(dict(det=name, nu_scale=round(grid["nu_scale"], 3), seconds=round(grid["seconds"]), peaks=len(cand),
                     vetted=sum(v["passed"] for v in vet), status=st, mirror_peaks=len(mcand), mirror_on_real=on_real,
                     mirror_noise=len(mcand) - on_real, mirror_vetted=sum(m["passed"] for m in mvet), mirror_false=len(off_vetted),
                     mirror_checked=mconf is not None or not off_vetted, mirror_confirmed=len(off_conf), corners=corners, img=img,
                     flag=abs(grid["nu_scale"] - 0.962) > 0.05 * 0.962))
    byxy = {(round(o["x"]), round(o["y"])): o for o in objs}
    ass = {(round(a["x"]), round(a["y"])): a for a in assets.get("objects", [])}
    for c in conf:
        if not c.get("confirmed"):
            continue
        o = byxy.get((round(c["x"]), round(c["y"]))); a = ass.get((round(c["x"]), round(c["y"])))
        if o is None:
            continue
        sky = [list(map(float, w(p[0], p[1]))) for p in a["pos"]] if (a and w) else None
        rec = dict(det=name, x=round(c["x"], 1), y=round(c["y"], 1), ra=round(o["ra"], 6), dec=round(o["dec"], 6), utc=o["utc"][:19],
                   mag=round(o["mag"], 2), nu146=round(c["nu"], 1), nu106=round(c["per_band"]["F106"]["nu"], 1) if c["per_band"].get("F106") else None,
                   nu158=round(c["per_band"]["F158"]["nu"], 1) if c["per_band"].get("F158") else None, nu_later=round(c["confirm_nu"], 1),
                   null_p99=round(c["null_window_max_p99"], 2), west=round(-o["rate_lon_arcsec_hr"], 3), across=round(o["rate_lat_arcsec_hr"], 3),
                   r_au=round(o["r_circ_au"], 1) if o["r_circ_au"] else None, sky=sky, taus=a["taus"] if a else None, **parallax(ast, c))
        cat.append((rec, a))
    mby = {(round(o["x"]), round(o["y"])): o for o in mobjs}; mass_ = {(round(a["x"]), round(a["y"])): a for a in massets.get("objects", [])}
    for c in off_conf:
        o = mby.get((round(c["x"]), round(c["y"]))); a = mass_.get((round(c["x"]), round(c["y"])))
        ra, dec = (o["ra"], o["dec"]) if o else (map(float, w(c["x"], c["y"])) if w else (None, None))
        sky = [list(map(float, w(p[0], p[1]))) for p in a["pos"]] if (a and w) else None
        rec = dict(det=name, x=round(c["x"], 1), y=round(c["y"], 1), ra=round(float(ra), 6) if ra is not None else None, dec=round(float(dec), 6) if dec is not None else None,
                   utc=o["utc"][:19] if o else None, mag=round(c["mag"], 2), nu146=round(c["nu"], 1), nu_later=round(c["confirm_nu"], 1),
                   east=round(o["rate_lon_arcsec_hr"], 3) if o else None, across=round(o["rate_lat_arcsec_hr"], 3) if o else None,
                   speed=round(c["speed_arcsec_hr"], 3), sky=sky, taus=a["taus"] if a else None, **parallax(mast, c))
        cs = cscan.get(f"mirror_{round(c['x'])}_{round(c['y'])}.npz")
        if cs:
            (xa, ya, _), (xb, yb, _) = cs["stops"]["F146"], cs["stops"]["F106"]
            rec.update(par_quality="ok", par_method="curved track", r_par=round(cs["r_helio_au"], 2), r_lo=round(cs["r_lo"], 2), r_hi=round(cs["r_hi"], 2),
                       v_perp=cs["v_perp_kms"], v_circ=cs["v_circ_kms"], f158_snr=cs["f158_fit"]["snr"],
                       speed=round(math.hypot(xb - xa, yb - ya) / 4.906 * 0.1089, 3))   # F146 to F106 stops, 4.906 h apart
            el = (load(f"{R}/f146_meta.json", {}) or {}).get("ecl_dir_px")
            if el:   # drift from the measured stops, not the nearest grid path (a near body can sit off the grid)
                vx, vy = (xb - xa) / 4.906, (yb - ya) / 4.906
                rec.update(east=round((vx * el[0] + vy * el[1]) * 0.1089, 3), across=round((-vx * el[1] + vy * el[0]) * 0.1089, 3))
        pro.append((rec, a))

# field-wide numbering: brightest first
cat.sort(key=lambda ra_: ra_[0]["mag"]); pro.sort(key=lambda ra_: ra_[0]["mag"])     # numbering: the search's brightness order
for rec, _ in cat + pro:
    with_total(rec)
objects, prograde = [], []
for i, (rec, a) in enumerate(cat, 1):
    rec["id"] = i
    if a:
        rec["sprite"], rec["tw"], rec["th"] = save_sprite(a["epochs"] + [a["composite"]], f"{page}/img/o{i:03d}.png")
    objects.append(rec)
for i, (rec, a) in enumerate(pro, 1):
    rec["id"] = f"P{i}"
    if a:
        rec["sprite"], rec["tw"], rec["th"] = save_sprite(a["epochs"] + [a["composite"]], f"{page}/img/p{i:03d}.png")
    prograde.append(rec)
allc = [c for r in rows if r["corners"] for c in r["corners"]]
c0 = SkyCoord(np.mean([c[0] for c in allc]) * u.deg, np.mean([c[1] for c in allc]) * u.deg) if allc else None
comp = load("results/run1/completeness.json", {})
if SLOPE.get("planted_to_ab_wfi07") is not None:   # planted magnitude on WFI07 -> the real objects' total AB magnitude
    sh = SLOPE["planted_to_ab_wfi07"]
    comp = dict(comp, bins_plant=comp["bins"], m50_plant=comp["m50"], shift=sh, bins=[[round(m + sh, 2), n, f] for m, n, f in comp["bins"]],
                m50=SLOPE["m50_field_median"], m50_wfi07=SLOPE["m50_wfi07"], m50_range=SLOPE["m50_range"], b_real=SLOPE.get("b_real"),
                b_plant=SLOPE.get("b_plant"), shift_signal=SLOPE.get("completeness_shift"))
if SLOPE.get("main"):
    comp["slope"] = dict(SLOPE["main"], other_ranges=SLOPE.get("other_ranges"))
withp = [o for o in objects if "r_par" in o]
for o in withp:   # parallax puts it near Neptune's distance: best value 26-35 AU and the interval's far end under 42 AU
    o["near_neptune"] = bool(26 <= o["r_par"] <= 35 and o["r_hi"] <= 42)
geo = load("results/geometry.json")
if geo and geo.get("neptune_L5_radec") and c0 is not None:      # which detector Neptune's L5 point falls on, as Roman sees it
    L5 = SkyCoord(*geo["neptune_L5_radec"], unit="deg")
    for r in rows:
        if r["corners"]:
            off = [c0.spherical_offsets_to(SkyCoord(c[0], c[1], unit="deg")) for c in r["corners"]]
            poly = [(a.deg, b.deg) for a, b in off]; pa, pb = c0.spherical_offsets_to(L5); pt = (pa.deg, pb.deg); hit = False
            for k in range(4):
                (x1, y1), (x2, y2) = poly[k], poly[(k + 1) % 4]
                if (y1 > pt[1]) != (y2 > pt[1]) and pt[0] < x1 + (pt[1] - y1) * (x2 - x1) / (y2 - y1): hit = not hit
            if hit:
                geo["neptune_L5_det"] = r["det"]
out = dict(center=[float(c0.ra.deg), float(c0.dec.deg)] if c0 else None, detectors=rows, objects=objects, prograde=prograde, completeness=comp,
           geometry=geo,
           totals=dict(detectors=len(rows), confirmed=len(objects), peaks=sum(r["peaks"] for r in rows), vetted=sum(r["vetted"] for r in rows),
                       mirror_peaks=sum(r["mirror_peaks"] for r in rows), mirror_noise=sum(r["mirror_noise"] for r in rows),
                       mirror_false=sum(r["mirror_false"] for r in rows), mirror_confirmed=sum(r["mirror_confirmed"] for r in rows),
                       mirror_unchecked=sum(r["mirror_false"] for r in rows if not r["mirror_checked"]),
                       left=sum(r["status"].get("left the detector", 0) for r in rows), not_confirmed=sum(r["status"].get("not confirmed", 0) for r in rows),
                       parallax=len(withp), near_ruled_out=sum(o["near"] == "ruled out" for o in withp),
                       near_disfavoured=sum(o["near"] == "disfavoured" for o in withp), near_undecided=sum(o["near"] == "not decided" for o in withp),
                       injections=sum(len(o["inj"]) for o in withp),
                       injections_covered=sum(lo <= t <= hi for o in withp for t, _, lo, hi in o["inj"]), prograde=len(prograde),
                       injections_failed=sum(o.get("plants_failed", 0) for o in withp),
                       par_flagged={q: sum(o.get("par_quality") == q for o in objects) for q in ("edge", "faint", "inconsistent")},
                       near_neptune=sum(o["near_neptune"] for o in withp)))
def clean(o):
    """NaN is not JSON: a WCS evaluated off the detector gives NaN; such points become null"""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


out = clean(out)                      # an epoch off the detector keeps a null position; the page draws the rest
json.dump(out, open(f"{page}/field.json", "w"), indent=0, allow_nan=False)
keys = ["id", "det", "x", "y", "ra", "dec", "utc", "mag", "mag_err", "mag_search", "nu146", "nu106", "nu158", "nu_later", "west", "across", "r_au", "r_par", "r_lo", "r_hi", "dchi_near", "near", "near_neptune"]
json.dump([{k: o.get(k) for k in keys} for o in objects], open("results/field_catalog.json", "w"), indent=1)
with open("results/field_catalog.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); [wr.writerow({k: o.get(k) for k in keys}) for o in objects]
pkeys = ["id", "det", "x", "y", "ra", "dec", "utc", "mag", "mag_err", "mag_search", "nu146", "nu_later", "east", "across", "speed", "r_par", "r_lo", "r_hi", "v_perp", "v_circ", "par_method"]
json.dump([{k: o.get(k) for k in pkeys} for o in prograde], open("results/prograde_catalog.json", "w"), indent=1)
print(json.dumps(out["totals"]))
for r in rows:
    print(f"{r['det']}: scale {r['nu_scale']} peaks {r['peaks']} vetted {r['vetted']} {r['status']} | mirrored {r['mirror_peaks']}, on real movers {r['mirror_on_real']}, "
          f"off them and vetted {r['mirror_false']}, of those confirmed {r['mirror_confirmed']}{'' if r['mirror_checked'] else ' (not yet checked)'}{' FLAG' if r['flag'] else ''}")
