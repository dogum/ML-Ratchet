"""Build the Blink guide page: inject the run's real numbers into guide_src.html and copy the few images it shows.

Usage (from experiments/blink): python pages/guide/build.py
Reads pages/field/field.json, results.json, results/geometry.json, results/count_slope.json, results/photometry_check.json,
pages/guide/drift_curve.json and, when present, results/run2/wfi02/curve_scan_mirror.json; writes pages/guide/index.html
and pages/guide/img/.
"""
import json, os, shutil

import numpy as np

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, "..", ".."))
F = json.load(open(f"{root}/pages/field/field.json")); R = json.load(open(f"{root}/results.json"))["run2"]
G = json.load(open(f"{root}/results/geometry.json")); DC = json.load(open(f"{here}/drift_curve.json"))
T = F["totals"]; objs = F["objects"]; P = [o for o in objs if o.get("r_par")]
r = np.array([o["r_par"] for o in P])
K = float(np.median([o["bend"]["at40"][0] * 40 for o in P if o.get("bend")]))
os.makedirs(f"{here}/img", exist_ok=True)
for f in ("o001.png", "p001.png", "p002.png"):
    if os.path.exists(f"{root}/pages/field/img/{f}"):
        shutil.copy(f"{root}/pages/field/img/{f}", f"{here}/img/{f}")
pick = lambda o, keys: {k: o.get(k) for k in keys}
keys = ("id", "det", "mag", "nu146", "nu_later", "west", "east", "across", "speed", "r_au", "r_par", "r_lo", "r_hi", "v_perp", "tw", "th", "par_quality")
SL = json.load(open(f"{root}/results/count_slope.json")); PH = json.load(open(f"{root}/results/photometry_check.json"))["summary"]
cs = f"{root}/results/run2/wfi02/curve_scan_mirror.json"
scan = json.load(open(cs))["scans"] if os.path.exists(cs) else None
D = dict(
    counts=dict(bucket_exposures=16051, programs=49, near_ecliptic=1672, f146=24, f146_kept=23, f106=48, f158=48, texp=294, hours=13.8,
                detectors=18, area=round(18 * 0.01529, 3), peaks=T["peaks"], vetted=T["vetted"], confirmed=T["confirmed"], left=T["left"],
                not_confirmed=T["not_confirmed"], mirror_peaks=T["mirror_peaks"], mirror_on_real=T["mirror_peaks"] - T["mirror_noise"],
                mirror_off=T["mirror_noise"], mirror_vetted=T["mirror_false"], mirror_confirmed=T["mirror_confirmed"], parallax=T["parallax"],
                ruled_out=T["near_ruled_out"], disfavoured=T["near_disfavoured"], undecided=T["near_undecided"],
                flagged=sum(T["par_flagged"].values()), plants=T["injections"], plants_in=T["injections_covered"], near_neptune=T["near_neptune"],
                density=round(T["confirmed"] / (18 * 0.01529)), median_r=round(float(np.median(r)), 1),
                q25=round(float(np.percentile(r, 25)), 1), q75=round(float(np.percentile(r, 75)), 1),
                noncircular=sum(1 for o in P if o.get("r_au") and (o["r_au"] > o["r_hi"] + 3 or o["r_au"] < o["r_lo"] - 3)),
                m50=round(F["completeness"]["m50"], 2), mag_min=round(min(o["mag"] for o in objs), 1), mag_max=round(max(o["mag"] for o in objs), 1)),
    completeness=F["completeness"]["bins"], mags=sorted(round(o["mag"], 2) for o in objs),
    ruler=[[round(o["bend"]["along"], 3), round(o["bend"]["err_along"], 3), o["mag"]] for o in P if o.get("bend")], K=round(K, 3),
    geometry=G, drift=DC["rows"], first=pick(objs[0], keys), prograde=[pick(o, keys) for o in F["prograde"]], p2_scan=scan,
    slope=dict(alpha=SL["main"]["alpha"], lo=SL["main"]["lo"], hi=SL["main"]["hi"], range=SL["main"]["range"], jwst=0.29))
first = objs[0]; pr = {o["id"]: o for o in F["prograde"]}
DELTA = {sc["file"]: sc["distance_au"] for sc in (scan or [])}                     # distance from Roman (AU), curved-track fits


def km(o, albedo):
    """diameter for V = F146 + 0.5 and the given albedo, at the parallax distance"""
    delta = DELTA.get(f"mirror_{round(o['x'])}_{round(o['y'])}.npz") or (o["r_par"] - 0.42)
    H = o["mag"] + 0.5 - 5 * np.log10(o["r_par"] * delta); return float(1329 / np.sqrt(albedo) * 10 ** (-H / 5))
fmt = lambda v, d=1: f"{v:,.{d}f}"
C = D["counts"]
C.update(first_mag=fmt(first["mag"], 2), first_r=fmt(first["r_par"], 0), first_lo=fmt(first["r_lo"], 0), first_hi=fmt(first["r_hi"], 0),
         first_circ=fmt(first["r_au"], 0), first_v=fmt(first.get("v_perp") or 0, 1), first_vc=fmt(29.78 / first["r_par"] ** 0.5, 1),
         p1_r=fmt(pr["P1"]["r_par"]), p1_lo=fmt(pr["P1"]["r_lo"]), p1_hi=fmt(pr["P1"]["r_hi"]), p1_v=fmt(pr["P1"]["v_perp"]), p1_vc=fmt(pr["P1"]["v_circ"]),
         p1_speed=fmt(pr["P1"]["speed"], 1), p2_r=fmt(pr["P2"]["r_par"]), p2_lo=fmt(pr["P2"]["r_lo"]), p2_hi=fmt(pr["P2"]["r_hi"]),
         p2_v=fmt(pr["P2"]["v_perp"]), p2_vc=fmt(pr["P2"]["v_circ"]), p2_speed=fmt(pr["P2"]["speed"], 1), p2_snr=fmt(pr["P2"].get("f158_snr") or 0, 0),
         l5_sep=fmt(G["neptune_L5_sep_deg"]), l5_det=(F["geometry"].get("neptune_L5_det") or "").upper(),
         alpha=fmt(D["slope"]["alpha"], 2), alpha_lo=fmt(D["slope"]["lo"], 2), alpha_hi=fmt(D["slope"]["hi"], 2),
         plants_pct=fmt(100 * T["injections_covered"] / T["injections"], 0), area_s=fmt(18 * 0.01529, 2),
         b_real=fmt(SL["b_real"], 2), b_plant=fmt(SL["b_plant"], 2), fake_rec=fmt(PH["fake_recovered_masked"], 2),
         m50_1=fmt(F["completeness"]["m50"], 1), alpha_x=fmt(10 ** D["slope"]["alpha"], 1),
         mag_err_typ=fmt(float(np.median([o["mag_err"] for o in objs if o.get("mag_err")])), 1),
         p1_mag=fmt(pr["P1"]["mag"], 1), p2_mag=fmt(pr["P2"]["mag"], 1), p1_km=fmt(km(pr["P1"], 0.04), 0), p2_km=fmt(km(pr["P2"], 0.05), 1))
src = open(f"{here}/guide_src.html").read()
for k, v in C.items():
    src = src.replace("{{" + k + "}}", f"{v:,}" if isinstance(v, int) else str(v))
left = sorted(set(__import__("re").findall(r"\{\{(\w+)\}\}", src)))
if left:
    raise SystemExit(f"unfilled placeholders: {left}")
out = src.replace("__DATA__", json.dumps(D, separators=(",", ":")).replace("</", "<\\/"))
open(f"{here}/index.html", "w").write(out)
print(f"wrote {here}/index.html ({len(out) / 1024:.0f} KB); {len(D['ruler'])} ruler points, K = {K:.2f} px·AU")
