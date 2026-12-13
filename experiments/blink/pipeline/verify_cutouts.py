"""Verify Blink's two Run 2 archives and restore just their catalogue cutouts under work/."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def check(data, name):
    with np.load(io.BytesIO(data), allow_pickle=False) as cut:
        cand = json.loads(str(cut["cand"]))
        xy = f"_{round(cand['x'])}_{round(cand['y'])}.npz"
        if not name.endswith(xy):
            raise ValueError(f"{name}: wrong candidate")
        arrays = {k: cut[k] for k in cut.files}  # read every inner member and check its CRC
        if not np.array_equal(arrays["band"], ["F146"] * 24 + ["F106"] * 48 + ["F158"] * 48):
            raise ValueError(f"{name}: expected 24 + 48 + 48 frames")
        if not np.all(np.diff(arrays["mjd"]) > 0) or arrays["A"].shape != (120, 3, 2):
            raise ValueError(f"{name}: malformed times or registration")
        for key in ("obj", "star"):
            s, w = arrays[key + "_sci"], arrays[key + "_wgt"]
            if s.shape != w.shape or len(s) != 120 or (w < 0).any() or not np.isfinite(w).all():
                raise ValueError(f"{name}: invalid {key} weights")
            if not np.isfinite(s[w > 0]).all():
                raise ValueError(f"{name}: non-finite unmasked pixels")
        if arrays["star_sci"].shape != (120, len(arrays["star_xy"]), 15, 15):
            raise ValueError(f"{name}: invalid reference-star stamps")
        return list(arrays["obj_sci"].shape[1:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", nargs=2, type=Path)
    p.add_argument("--restore", action="store_true", help="restore missing NPZs, never replace a different file")
    p.add_argument("--out", type=Path, default=Path("work/cutouts.json"))
    args = p.parse_args()
    field = json.loads(Path("pages/field/field.json").read_text())
    expected = {}
    for group, tag in (("objects", "main"), ("prograde", "mirror")):
        for o in field[group]:
            base = f"{tag}_{round(o['x'])}_{round(o['y'])}.npz"
            expected[f"cutouts/{o['det']}/{base}"] = o["id"]
            if o["id"] == "P2":
                expected[f"cutouts/wfi02_p2/{base}"] = "P2"
    members, parts = {}, []
    for archive in args.archives:
        with archive.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        with ZipFile(archive) as z:
            names = []
            for info in z.infolist():
                path = info.filename
                if info.is_dir() or path == "cutouts/README.txt":
                    z.read(info)
                    continue
                if path not in expected or path in members or info.file_size > 64_000_000:
                    raise ValueError(f"Unexpected archive member: {path}")
                data = z.read(info)
                shape = check(data, path)
                names.append(path)
                members[path] = dict(id=expected[path], shape=shape, sha256=hashlib.sha256(data).hexdigest())
                dest = Path("work") / path
                if not dest.resolve().is_relative_to(Path("work/cutouts").resolve()):
                    raise ValueError(path)
                if dest.exists():
                    if dest.read_bytes() != data:
                        raise ValueError(f"Existing file differs: {dest}")
                elif args.restore:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as f:
                        f.write(data)
            parts.append(dict(sha256=digest, bytes=archive.stat().st_size, files=len(names)))
    if expected.keys() != members.keys():
        raise ValueError(f"Missing: {expected.keys() - members.keys()}")
    summary = dict(archives=parts, files=len(members), objects=len(set(expected.values())),
                   frames_per_file=120, detectors=len(field["detectors"]))
    print(json.dumps(summary, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary, members=members), indent=1) + "\n")


if __name__ == "__main__":
    main()
