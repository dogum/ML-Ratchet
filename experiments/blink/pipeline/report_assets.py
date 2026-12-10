"""Build the run report's data: detector map, three-epoch images per object, table rows, controls, completeness.

Usage: python -I report_assets.py <f146 prep> <confirm prep> <rundir> <outjson>
"""
import base64, io, json, math, sys, warnings
import numpy as np
from scipy import ndimage as ndi
from PIL import Image

warnings.filterwarnings("ignore")
prep, cprep, run, outp = sys.argv[1:5]
ZP, CLIP, BRIGHT = 26.977, 4.0, 300.0
m146 = json.load(open(f"{prep}/meta.json")); cm = json.load(open(f"{cprep}/meta.json")); grid = json.load(open(f"{run}/grid.json"))
FR = [k for k, f in enumerate(m146["frames"]) if math.hypot(f["dx"] - float(np.median([g["dx"] for g in m146["frames"]])), f["dy"] - float(np.median([g["dy"] for g in m146["frames"]]))) <= 0.15]  # frames registered with the night (PREREG_run2: >0.15 px off is dropped)
mjd_ref = float(np.mean([m146["frames"][k]["mjd_mid"] for k in FR]))
t146 = np.array(grid["t_hours"])
objs = {(round(o["x"]), round(o["y"])): o for o in json.load(open(f"{run}/objects.json"))}
conf = json.load(open(f"{run}/confirmed.json"))


def kern(sig, r=3):
    g = np.array([0.5 * (math.erf((i + 0.5) / (sig * math.sqrt(2))) - math.erf((i - 0.5) / (sig * math.sqrt(2)))) for i in range(-r, r + 1)])
    return g / g.sum()


def png(arr, lo=-0.3, scale=6.0):
    s = np.clip(arr / scale, lo, 1)
    v = np.where(s >= 0, 238 - 222 * s, 238 + (255 - 238) * (-s / abs(lo)))
    im = Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)); b = io.BytesIO(); im.save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


# ---- detector map: median template, binned 4x, negative ----
H = W = 4088; tmpl = np.zeros((H, W), np.float32)
for y0 in range(0, H, 512):
    y1 = min(H, y0 + 512)
    sci = np.stack([np.load(f"{prep}/sci_{k:02d}.npy", mmap_mode="r")[y0:y1] for k in FR]).astype(np.float32)
    wgt = np.stack([np.load(f"{prep}/wgt_{k:02d}.npy", mmap_mode="r")[y0:y1] for k in FR])
    tmpl[y0:y1] = np.nan_to_num(np.nanmedian(np.where(wgt > 0, sci, np.nan), 0))
sky = float(np.median(tmpl)); errm = float(np.median([m146["frames"][k]["err_med"] for k in FR]))
b4 = tmpl[:4088 // 4 * 4, :4088 // 4 * 4].reshape(1022, 4, 1022, 4).mean((1, 3))
s = np.clip(np.arcsinh((b4 - sky) / (errm / 2) / 3) / np.arcsinh(400), 0, 1)
im = Image.fromarray((240 - 225 * s).astype(np.uint8)); buf = io.BytesIO(); im.save(buf, "JPEG", quality=80, optimize=True)
detector_map = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
del tmpl


class Band:
    def __init__(self, name, files, taus, sig, loader):
        self.name, self.files, self.tau, self.sig, self.loader = name, files, np.array(taus), sig, loader
        self.g = kern(sig); self.g2 = self.g ** 2


def load146(k, sl): return (np.load(f"{prep}/sci_{k:02d}.npy", mmap_mode="r")[sl].astype(np.float32), np.load(f"{prep}/wgt_{k:02d}.npy", mmap_mode="r")[sl].astype(np.float32))
def loadc(k, sl): return (np.load(f"{cprep}/sci_{k:02d}.npy", mmap_mode="r")[sl].astype(np.float32), np.load(f"{cprep}/wgt_{k:02d}.npy", mmap_mode="r")[sl].astype(np.float32))


bands = [Band("F146", FR, t146, 0.70, load146)]
for name, sig in (("F106", 0.65), ("F158", 0.70)):
    fr = [f for f in cm["frames"] if f["filter"] == name]
    bands.append(Band(name, [f["k"] for f in fr], [(f["mjd_mid"] - mjd_ref) * 24 for f in fr], sig, loadc))


def epoch_image(band, box, v, tau_e):
    """matched-filter significance image in reference pixels, every frame shifted so the object sits where it was at tau_e"""
    x0, x1, y0, y1 = box; m = int(math.ceil(max(abs(v[0]), abs(v[1])) * max(abs(band.tau - tau_e)))) + 6
    X0, X1, Y0, Y1 = max(0, x0 - m), min(W, x1 + m), max(0, y0 - m), min(H, y1 + m)
    sl = (slice(Y0, Y1), slice(X0, X1))
    sci, wgt = zip(*[band.loader(k, sl) for k in band.files]); sci = np.stack(sci); wgt = np.stack(wgt)
    n = len(band.files); tm = np.nan_to_num(np.nanmedian(np.where(wgt > 0, sci, np.nan), 0))
    sk = float(np.median(tm)); em = float(np.median(1 / np.sqrt(wgt[wgt > 0])))
    wgt[:, ndi.binary_dilation((tm - sk) > BRIGHT * em, iterations=3)] = 0
    st = np.sqrt(wgt / (1 + math.pi / (2 * n))); Z = np.clip((sci - tm) * st, -CLIP, CLIP)
    Ps = np.zeros((y1 - y0, x1 - x0)); Ph = np.zeros_like(Ps)
    for i in range(n):
        dx, dy = (int(round(v[0] * (band.tau[i] - tau_e))), int(round(v[1] * (band.tau[i] - tau_e))))
        psi = ndi.correlate1d(ndi.correlate1d(Z[i] * st[i], band.g, 0, mode="constant"), band.g, 1, mode="constant")
        phi = ndi.correlate1d(ndi.correlate1d(st[i] ** 2, band.g2, 0, mode="constant"), band.g2, 1, mode="constant")
        ya, xa = y0 - Y0 + dy, x0 - X0 + dx
        Ps += psi[ya:ya + (y1 - y0), xa:xa + (x1 - x0)]; Ph += phi[ya:ya + (y1 - y0), xa:xa + (x1 - x0)]
    return Ps / np.sqrt(np.maximum(Ph, 1e-12)) / 0.962


rows = []
order = sorted(conf, key=lambda c: -c["nu"])
dr = m146["drift"]; rs = np.array(sorted(int(k) for k in dr)); dl = np.array([dr[str(r)]["delta_au"] for r in rs])
for idx, c in enumerate(order, 1):
    o = objs[(round(c["x"]), round(c["y"]))]
    ox, oy, dvx, dvy = c["confirm_track"]
    v146 = np.array([c["vx"], c["vy"]]); v2 = v146 + [dvx, dvy]; p0 = np.array([c["x"], c["y"]]); p0b = p0 + [ox, oy]
    taus = [0.0] + [float(b.tau.mean()) for b in bands[1:]]
    pos = [p0] + [p0b + v2 * tt for tt in taus[1:]]
    xs = [p[0] for p in pos]; ys = [p[1] for p in pos]
    box = (int(max(0, min(xs) - 18)), int(min(W, max(xs) + 19)), int(max(0, min(ys) - 18)), int(min(H, max(ys) + 19)))
    imgs = []
    for b, tt, v in zip(bands, taus, [v146, v2, v2]):
        imgs.append(epoch_image(b, box, v, tt))
    comp = np.maximum.reduce(imgs)
    r = o["r_circ_au"]; delta = float(np.interp(r, rs, dl)) if r else None
    mag = o["mag"]; sizes = None
    if r:
        Hv = (mag + 0.5) - 5 * math.log10(r * delta)            # V roughly F146 + 0.5 for a reddish TNO
        sizes = [1329 / math.sqrt(p) * 10 ** (-Hv / 5) for p in (0.16, 0.08, 0.04)]
    rows.append(dict(id=idx, x=c["x"], y=c["y"], ra=o["ra"], dec=o["dec"], mag=mag, nu146=c["nu"],
                     nu106=c["per_band"]["F106"]["nu"], nu158=c["per_band"]["F158"]["nu"], nu_later=c["confirm_nu"],
                     null_p99=c["null_window_max_p99"], lon=o["rate_lon_arcsec_hr"], lat=o["rate_lat_arcsec_hr"], r=r, delta=delta,
                     size_km=sizes, box=box, pos=[[float(p[0]), float(p[1])] for p in pos], taus=taus,
                     epochs=[png(i) for i in imgs], composite=png(comp)))
    print(idx, f"({c['x']:.0f},{c['y']:.0f}) mag {mag:.2f} r {r:.1f} AU sizes {['%.0f' % s for s in sizes] if sizes else None} box {box[1]-box[0]}x{box[3]-box[2]}", flush=True)

mirror = json.load(open(f"{run}/../mirror/vetted.json"))
comp = json.load(open(f"{run}/../inject1/completeness.json"))
out = dict(
    epoch_utc="2026-09-30T17:24:54", field=dict(ra=303.454, dec=-20.110, lam=301.55, beta=-0.22, elong=114.5),
    frames=dict(f146=len(FR), f106=len(bands[1].files), f158=len(bands[2].files), texp=294, span_h=round(float(bands[2].tau.max() + 0.04), 1)),
    search=dict(paths=grid["paths"], hyp=grid["paths"] * 4088 * 4088, seconds=round(grid["seconds"]), nu_scale=grid["nu_scale"], threshold=6.5,
                candidates=len(json.load(open(f"{run}/candidates.json"))), vetted=sum(v["passed"] for v in json.load(open(f"{run}/vetted.json")))),
    mirror=dict(peaks=len(mirror), passed=sum(m["passed"] for m in mirror)),
    completeness=comp, detector_map=detector_map, objects=rows,
    fast=dict(x=308, y=2454, vx=18.0, vy=10.0, rate=2.24, lon=1.38, lat=1.77, nu=39.3),
    drift_lon={str(r): float(np.dot(dr[str(r)]["px_per_hr"], m146["ecl_dir_px"]) * 0.1089) for r in rs})
json.dump(out, open(outp, "w"))
print("wrote", outp, round(len(json.dumps(out)) / 1024), "KB")
