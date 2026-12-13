"""Run 3 search on full F146 frames. All large arrays stay in work/. See PREREG_run3.md."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import compare, fingerprint
from run3_physics import empirical_psf, grid, inject, kernel, planes, plants, registration, templates

BACKEND = os.environ.get("BLINK_BACKEND", "metal")
if BACKEND == "cuda":
    import cuda_stack as accelerator
elif BACKEND == "metal":
    import metal_stack as accelerator
else:
    raise ValueError("BLINK_BACKEND must be metal or cuda")

SIZE = 4088
ROWS = 512
MODES = ("real", "shuffle", "plants")
DIRECTIONS = ("west", "east")


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def gate():
    cpu, gpu = Path("work/baseline/wfi07"), Path("work")/BACKEND/"wfi07"
    if read(gpu/"grid.json").get("backend") != BACKEND or read(cpu/"grid.json").get("backend", "cpu") != "cpu":
        raise ValueError(f"Need independent Run 2 CPU and {BACKEND} WFI07 searches")
    compare(cpu)
    return dict(compare(gpu, cpu), backend=BACKEND)


def inputs(det):
    prep = Path("work/prep") / f"f146_{det}"
    meta = read(prep/"meta.json")
    fr = meta["frames"]
    if len(fr) != 24 or any(f"_{det}_f146_" not in f["file"] for f in fr):
        raise ValueError("Need all 24 F146 frames of the selected detector")
    if meta["bad_mask_bits"] != read("results/run1/f146_wfi07_meta.json")["bad_mask_bits"]:
        raise ValueError("DQ mask changed")
    keep = registration(fr)
    mjd = np.array([fr[i]["mjd_mid"] for i in keep])
    t = (mjd - mjd.mean()) * 24
    seconds = np.array([fr[i]["texp"] for i in keep])
    if np.ptp(seconds) > 1e-6:
        raise ValueError("Commuting the trail filter requires equal exposures")
    return prep, meta, keep, t, seconds


def prepare(det, out, planted):
    prep, meta, keep, t, seconds = inputs(det)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"ready.json").exists():
        if read(out/"ready.json")["input_hash"] != fingerprint(prep/"meta.json"):
            raise ValueError("Frame metadata changed. Choose a fresh output directory.")
        return
    selections = templates(t)
    def frames(kind):
        return [np.load(prep/f"{kind}_{i:02d}.npy", mmap_mode="r") for i in keep]
    sci, wgt = frames("sci"), frames("wgt")
    k = int(np.argmin(abs(keep - 5)))
    psf, stars = empirical_psf(sci[k], wgt[k], meta["frames"][keep[k]])
    np.save(out/"psf.npy", psf)
    zp = read("results/zeropoints.json")[det]["F146"]["zp"]
    fake = plants(meta, zp, 1083+int(det[-2:])) if planted else []
    if fake:
        save(out/"injected.json", fake)
    def array(name, shape):
        return np.lib.format.open_memmap(out/f"{name}.npy", "w+", dtype="f4", shape=shape)
    psi, phi = [array(key, (len(t), SIZE, SIZE)) for key in ("psi", "phi")]
    sky = array("sky", (SIZE, SIZE))
    start = time.monotonic()
    for a in range(0, SIZE, 128):
        b = min(a+128, SIZE)
        lo, hi = max(0, a-3), min(b+3, SIZE)
        s, w = [np.stack([m[lo:hi] for m in frames]) for frames in (sci, wgt)]
        if planted:
            inject(s, t, seconds, psf, fake, lo)
        num, den, level = planes(s, w, selections)
        psi[:, a:b] = num[:, a-lo:b-lo]
        phi[:, a:b] = den[:, a-lo:b-lo]
        sky[a:b] = level[a-lo:b-lo]
        if b % ROWS == 0 or b == SIZE:
            print(out, "template rows", b, round(time.monotonic()-start, 1), "s", flush=True)
    for mm in (psi, phi, sky):
        mm.flush()
    save(out/"ready.json", dict(input_hash=fingerprint(prep/"meta.json"), detector=det, zero_point=zp,
                               stars=stars, kept=keep.tolist(), templates=[s.tolist() for s in selections],
                               t_hours=t.tolist(), seconds=seconds.tolist(), planted=len(fake)))


def load_planes(folder):
    return [np.load(folder/f"{key}.npy", mmap_mode="r") for key in ("psi", "phi", "sky")]


def noise_sample(psi, phi, shifts, oy, h, floor, k):
    # One path at a time. Same GPU operator, without the maximum over paths.
    nu, _, _ = accelerator.stack(psi, phi, shifts[None], oy, h, floor, k[None])
    v = nu[np.isfinite(nu)]
    if not len(v):
        raise ValueError("Empty noise probe")
    return float(1.4826*np.median(np.abs(v-np.median(v))))


def peaks(nu, which, cells):
    z = np.nan_to_num(nu, nan=-1e9)
    peak = (z == ndi.maximum_filter(z, 7)) & (z >= 6.5)
    peak[:8] = peak[-8:] = False
    peak[:, :8] = peak[:, -8:] = False
    rows = []
    for y, x in zip(*np.nonzero(peak)):
        vx, vy = cells[which[y, x]]
        rows.append(dict(x=int(x), y=int(y), vx=vx, vy=vy, nu=float(z[y, x])))
    return sorted(rows, key=lambda r: -r["nu"])


def search(det, root, mode, direction):
    out = root/mode/direction
    out.mkdir(parents=True, exist_ok=True)
    if (out/"grid.json").exists():
        return
    prep, meta, keep, t, seconds = inputs(det)
    folder = root/("injected" if mode == "plants" else "frames")
    psi, phi, _ = load_planes(folder)
    psf = np.load(folder/"psf.npy")
    cells = grid(meta["ecl_dir_px"], direction == "east")
    perm = np.random.default_rng(1083).permutation(len(t)) if mode == "shuffle" else np.arange(len(t))
    shifts = np.rint(cells[:, None, :]*t[perm][None, :, None]).astype(np.int32)
    filters = np.stack([np.pad(k, (13-len(k))//2) for k in (kernel(psf, v, seconds[0]) for v in cells)]).astype("f")
    pad = int(abs(shifts).max()) + 6
    samples = []
    best, which = np.empty((SIZE, SIZE), dtype="f"), np.empty((SIZE, SIZE), dtype="i2")
    start = time.monotonic()
    for a in range(0, SIZE, ROWS):
        b = min(SIZE, a+ROWS)
        chunk = out/f"rows_{a}.npz"
        if not chunk.exists():
            lo, hi = max(0, a-pad), min(SIZE, b+pad)
            p, q = np.ascontiguousarray(psi[:, lo:hi]), np.ascontiguousarray(phi[:, lo:hi])
            # Half the nominal stack weight. K² sets the filter-dependent inverse variance.
            sampled = q[:, ::9, ::11]
            nominal = np.median(sampled[sampled > 0])
            floor = .5*len(t)*nominal*np.sum(filters**2, axis=(1, 2))
            probes = [noise_sample(p, q, shifts[i], a-lo, b-a, floor[i], filters[i])
                      for i in (0, len(cells)//3, 2*len(cells)//3)]
            score, index, _ = accelerator.stack(p, q, shifts, a-lo, b-a, floor, filters)
            del p, q
            np.savez(out/"pending.npz", score=score, index=index, probes=probes)
            (out/"pending.npz").replace(chunk)
        with np.load(chunk) as c:
            best[a:b], which[a:b] = c["score"], c["index"]
            samples.extend(c["probes"].tolist())
        print(det, mode, direction, "rows", b, round(time.monotonic()-start, 1), "s", flush=True)
    scale = float(np.median(samples))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid significance scale")
    candidates = peaks(best/scale, which, cells)
    save(out/"candidates.json", candidates)
    save(out/"grid.json", dict(paths=len(cells), frames=len(t), permutation=perm.tolist(),
                               nu_scale=scale, nu_scale_samples=samples, threshold=6.5,
                               trailed=int((np.linalg.norm(cells, axis=1) > 12).sum())))
    print(det, mode, direction, "scale", scale, "peaks", len(candidates), flush=True)


def run(det, root):
    parity = gate()
    root.mkdir(parents=True, exist_ok=True)
    if (root/"gate.json").exists():
        old = read(root/"gate.json")
        if old.get("backend", "metal") != BACKEND or old["map_sha256"] != parity["map_sha256"]:
            raise ValueError("GPU or WFI07 reference changed since the checkpoint")
    save(root/"gate.json", parity)
    for mode in MODES:
        prepare(det, root/("injected" if mode == "plants" else "frames"), mode == "plants")
        for direction in DIRECTIONS:
            search(det, root, mode, direction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", choices=[f"wfi{i:02d}" for i in range(1, 19)])
    d = parser.parse_args().detector
    run(d, Path("work/run3")/d)
