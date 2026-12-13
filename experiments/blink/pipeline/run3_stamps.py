"""Small, aligned F146, F106 and F158 significance images for the offline review page."""
import base64
from pathlib import Path
import sys

import asdf
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import astrometry as A
from run3_search import inputs, load_planes, read, save
from run3_east import predict, CORRECTIONS, DISTANCES

SIDE = 41


def image(numerator, denominator, xy, offset=(0, 0)):
    """Each track's actual time sequence, shifted to the centre. No model image is added."""
    h = SIDE//2
    y, x = np.mgrid[-h:h+1, -h:h+1]
    signal, weight = np.zeros_like(x, float), np.zeros_like(x, float)
    for i, (u, v) in enumerate(xy-np.array(offset)):
        coords = [y+v, x+u]
        signal += ndi.map_coordinates(numerator[i], coords, order=1, mode="constant")
        weight += ndi.map_coordinates(denominator[i], coords, order=1, mode="constant")
    s = np.divide(signal, np.sqrt(weight), out=np.zeros_like(signal), where=weight > 0)
    # Robust contrast per stack. Keep numeric scores separately for comparisons.
    bg = s[(weight > 0) & (x*x + y*y > 100)]
    if not len(bg):
        return None
    z = (s - np.median(bg)) / max(1e-6, 1.4826*np.median(abs(bg-np.median(bg))))
    pixels = np.where(weight > 0, np.clip(45 + z*26, 0, 255), 0).astype("u1")
    return base64.b64encode(pixels.tobytes()).decode()


def later(frames, folder, c, ref, wcs):
    band = frames[0]["filter"]
    if not c["per_band"].get(band):
        return None
    t = np.array([f["mjd_mid"] for f in frames])
    v, pos = np.array([c["vx"], c["vy"]]), np.array([c["x"], c["y"]])
    if "distance_au" in c:
        paths, _ = predict(wcs, pos, v, ref, t)
        i = np.argmin(abs(DISTANCES-c["distance_au"]))
        j = np.argmin(np.linalg.norm(CORRECTIONS-c["correction"], axis=1))
        track = paths[i, j]
    else:
        p = np.array(c["per_band"][band]["track"])
        track = pos + p[:2] + (v+p[2:]) * ((t-ref)*24)[:, None]
    xy = np.array([np.r_[q, 1] @ f["affine"] for q, f in zip(track, frames)])
    x0, y0 = np.maximum(0, np.floor(xy.min(0)).astype(int)-22)
    x1, y1 = np.minimum(4088, np.ceil(xy.max(0)).astype(int)+23)
    if x1 <= x0 or y1 <= y0:
        return None
    def extract(key):
        return np.stack([np.load(folder/f"{key}_{f['k']:02d}.npy", mmap_mode="r")[y0:y1, x0:x1]
                         for f in frames]).astype("f")
    s, w = extract("sci"), extract("wgt")
    common = np.nanmedian(np.where(w > 0, s, np.nan), 0)
    w[:, ~np.isfinite(common)] = 0
    scale = np.sqrt(w/(1+np.pi/(2*len(frames))))
    z = np.clip((s-np.nan_to_num(common))*scale, -4, 4)
    return image(z*scale, scale*scale, xy, (x0, y0))


def run(det, root):
    prep, meta, keep, t, _ = inputs(det)
    folder = Path("work/prep")/f"confirm_{det}"
    conf = read(folder/"meta.json")
    ref = np.mean([meta["frames"][i]["mjd_mid"] for i in keep])
    A.load_observer("results/observer.json")
    p, w, _ = load_planes(root/"frames")
    rows = []
    with asdf.open(prep/"wcs"/conf["reference"]) as f:
        for direction in ("west", "east"):
            for c in read(root/"real"/direction/"confirmed.json"):
                if not c["confirmed"]:
                    continue
                xy = [c["x"], c["y"]] + t[:, None] * [c["vx"], c["vy"]]
                tiles = [image(p, w, xy)]
                for name in ("F106", "F158"):
                    frames = [g for g in conf["frames"] if g["filter"] == name]
                    tiles.append(later(frames, folder, c, ref, f.tree["roman"]["wcs_l2"]))
                rows.append(dict(direction=direction, x=c["x"], y=c["y"], images=tiles))
    save(root/"stamps.json", dict(side=SIDE, objects=rows))


if __name__ == "__main__":
    det = sys.argv[1]
    run(det, Path("work/run3")/det)
