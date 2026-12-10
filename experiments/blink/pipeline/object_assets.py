"""Per-detector page assets, made before the frame arrays are deleted.

Usage: python -I object_assets.py <f146 prepdir> <confirm prepdir or -> <rundir> <out.json>

Writes the detector's median template (binned 8x, negative JPEG, data URI) and, for every confirmed object, three
epoch images (F146, F106, F158 stacks shifted to the object's position at each epoch) plus their composite.
"""
import base64, io, json, math, os, sys, warnings
import numpy as np
from scipy import ndimage as ndi
from PIL import Image

warnings.filterwarnings("ignore")
prep, cprep, run, outp = sys.argv[1:5]
CLIP, BRIGHT, SCALE = 4.0, 300.0, json.load(open(f"{run}/grid.json"))["nu_scale"]
m146 = json.load(open(f"{prep}/meta.json"))
FR = [k for k, f in enumerate(m146["frames"]) if math.hypot(f["dx"] - float(np.median([g["dx"] for g in m146["frames"]])), f["dy"] - float(np.median([g["dy"] for g in m146["frames"]]))) <= 0.15]
mjd_ref = float(np.mean([m146["frames"][k]["mjd_mid"] for k in FR])); H = W = 4088


def kern(sig, r=3):
    g = np.array([0.5 * (math.erf((i + 0.5) / (sig * math.sqrt(2))) - math.erf((i - 0.5) / (sig * math.sqrt(2)))) for i in range(-r, r + 1)])
    return g / g.sum()


def uri(im, fmt="PNG", **kw):
    b = io.BytesIO(); im.save(b, fmt, **kw); return f"data:image/{fmt.lower()};base64," + base64.b64encode(b.getvalue()).decode()


def png(arr, lo=-0.3, scale=6.0):
    s = np.clip(arr / scale, lo, 1); v = np.where(s >= 0, 238 - 222 * s, 238 + 17 * (-s / abs(lo)))
    return uri(Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)), optimize=True)


tm = np.zeros((H, W), np.float32)
for y0 in range(0, H, 512):
    y1 = min(H, y0 + 512)
    sci = np.stack([np.load(f"{prep}/sci_{k:02d}.npy", mmap_mode="r")[y0:y1] for k in FR]).astype(np.float32)
    wgt = np.stack([np.load(f"{prep}/wgt_{k:02d}.npy", mmap_mode="r")[y0:y1] for k in FR])
    tm[y0:y1] = np.nan_to_num(np.nanmedian(np.where(wgt > 0, sci, np.nan), 0))
sky = float(np.median(tm)); errm = float(np.median([m146["frames"][k]["err_med"] for k in FR]))
b8 = tm[:4088 // 8 * 8, :4088 // 8 * 8].reshape(511, 8, 511, 8).mean((1, 3))
s = np.clip(np.arcsinh((b8 - sky) / (errm / 2.8) / 3) / np.arcsinh(400), 0, 1)
out = dict(template=uri(Image.fromarray((240 - 225 * s).astype(np.uint8)), "JPEG", quality=78, optimize=True), objects=[])
del tm

conf = json.load(open(f"{run}/confirmed.json")) if os.path.exists(f"{run}/confirmed.json") else []
if conf and cprep != "-":
    cm = json.load(open(f"{cprep}/meta.json"))

    class Band:
        def __init__(self, name, ks, taus, sig, folder, f16):
            self.name, self.ks, self.tau, self.folder, self.f16 = name, ks, np.array(taus), folder, f16
            self.g = kern(sig); self.g2 = self.g ** 2

        def load(self, k, sl):
            return (np.load(f"{self.folder}/sci_{k:02d}.npy", mmap_mode="r")[sl].astype(np.float32),
                    np.load(f"{self.folder}/wgt_{k:02d}.npy", mmap_mode="r")[sl].astype(np.float32))

    t146 = (np.array([m146["frames"][k]["mjd_mid"] for k in FR]) - mjd_ref) * 24
    bands = [Band("F146", FR, t146, 0.70, prep, False)]
    for name, sig in (("F106", 0.65), ("F158", 0.70)):
        fr = [f for f in cm["frames"] if f["filter"] == name]
        bands.append(Band(name, [f["k"] for f in fr], [(f["mjd_mid"] - mjd_ref) * 24 for f in fr], sig, cprep, True))

    def epoch_image(band, box, v, tau_e):
        x0, x1, y0, y1 = box; m = int(math.ceil(max(abs(v[0]), abs(v[1])) * max(abs(band.tau - tau_e)))) + 6
        X0, X1, Y0, Y1 = max(0, x0 - m), min(W, x1 + m), max(0, y0 - m), min(H, y1 + m); sl = (slice(Y0, Y1), slice(X0, X1))
        sci, wgt = zip(*[band.load(k, sl) for k in band.ks]); sci = np.stack(sci); wgt = np.stack(wgt); n = len(band.ks)
        t = np.nan_to_num(np.nanmedian(np.where(wgt > 0, sci, np.nan), 0)); sk = float(np.median(t)); em = float(np.median(1 / np.sqrt(wgt[wgt > 0])))
        wgt[:, ndi.binary_dilation((t - sk) > BRIGHT * em, iterations=3)] = 0
        st = np.sqrt(wgt / (1 + math.pi / (2 * n))); Z = np.clip((sci - t) * st, -CLIP, CLIP)
        Ps = np.zeros((y1 - y0, x1 - x0)); Ph = np.zeros_like(Ps)
        for i in range(n):
            dx, dy = int(round(v[0] * (band.tau[i] - tau_e))), int(round(v[1] * (band.tau[i] - tau_e)))
            ya, xa = y0 - Y0 + dy, x0 - X0 + dx
            if ya < 0 or xa < 0 or ya + (y1 - y0) > Y1 - Y0 or xa + (x1 - x0) > X1 - X0: continue
            psi = ndi.correlate1d(ndi.correlate1d(Z[i] * st[i], band.g, 0, mode="constant"), band.g, 1, mode="constant")
            phi = ndi.correlate1d(ndi.correlate1d(st[i] ** 2, band.g2, 0, mode="constant"), band.g2, 1, mode="constant")
            Ps += psi[ya:ya + (y1 - y0), xa:xa + (x1 - x0)]; Ph += phi[ya:ya + (y1 - y0), xa:xa + (x1 - x0)]
        return Ps / np.sqrt(np.maximum(Ph, 1e-12)) / SCALE

    for c in conf:
        if not c.get("confirmed"): continue
        ox, oy, dvx, dvy = c["confirm_track"]
        v146 = np.array([c["vx"], c["vy"]]); v2 = v146 + [dvx, dvy]; p0 = np.array([c["x"], c["y"]]); p0b = p0 + [ox, oy]
        taus = [0.0] + [float(b.tau.mean()) for b in bands[1:]]
        pos = [p0] + [p0b + v2 * tt for tt in taus[1:]]
        xs = [p[0] for p in pos]; ys = [p[1] for p in pos]
        box = (int(max(0, min(xs) - 18)), int(min(W, max(xs) + 19)), int(max(0, min(ys) - 18)), int(min(H, max(ys) + 19)))
        imgs = [epoch_image(b, box, v, tt) for b, tt, v in zip(bands, taus, [v146, v2, v2])]
        out["objects"].append(dict(x=c["x"], y=c["y"], pos=[[float(p[0]), float(p[1])] for p in pos], taus=taus,
                                   epochs=[png(i) for i in imgs], composite=png(np.maximum.reduce(imgs))))
json.dump(out, open(outp, "w"))
print("assets:", len(out["objects"]), "objects,", round(os.path.getsize(outp) / 1024), "KB")
