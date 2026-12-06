"""Download the ETH Zurich intersection dataset into shared/traffic/data/raw/zurich/ (git-ignored).

Source: Genser et al., ETH Research Collection, doi 10.3929/ethz-b-000556642 (18.55 MB zip, 538 MB of CSV).
Licence: In Copyright - Non-Commercial Use Permitted (rightsstatements.org InC-NC 1.0). Not redistributed here.
The bitstream URL is the repository's documented DSpace 7 REST endpoint.

    python shared/traffic/trafficdata/fetch.py
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "zurich"
URL = ("https://www.research-collection.ethz.ch/server/api/core/bitstreams/"
       "611d6186-2b01-4bc2-94ef-9ea414581a27/content")
ZIP = "Traffic_Signal_Control_Dataset.zip"
MD5 = "20fc99bd494a03eb56ce6d20b23b8048"  # as published by the repository


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    z = RAW / ZIP
    if not z.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, z)
    md5 = hashlib.md5(z.read_bytes()).hexdigest()
    if md5 != MD5:
        raise SystemExit(f"md5 mismatch: {md5} != {MD5}")
    with zipfile.ZipFile(z) as f:
        for m in f.namelist():
            if "/" in m or "\\" in m or m.startswith("."):
                raise SystemExit(f"unexpected member {m!r}")
        f.extractall(RAW)
    print("ok:", ", ".join(sorted(p.name for p in RAW.glob("*.csv"))))


if __name__ == "__main__":
    main()
