"""Build the SignalPilot env for the browser: sp_wasm.c (sp_lib.c + two helpers) -> one standalone WebAssembly module.

    python shared/traffic/wasm/build.py        # -> site/public/instruments/signalpilot/sp_env.wasm, wasm/build.json

Needs emscripten's `emcc` on PATH (or EMCC=/path/to/emcc). The site build and CI do not have it, so the built module
is committed next to the instrument's other data, and npm test checks it against the Python harness bit for bit.

Flags, and why:
  -O2 -ffp-contract=off   as the Python harness's build (puffer/spenv.py): no fused multiply-add. WebAssembly has no
                          scalar FMA instruction anyway, and its f64 +, -, *, / and sqrt are IEEE 754, as on x86-64.
  -sSTANDALONE_WASM --no-entry
                          no JavaScript glue: the page instantiates the module itself (instruments/signalpilot/env.ts)
                          and calls _initialize once. The module imports nothing.
  -sMALLOC=emmalloc       the small allocator; sp_alloc and sp_free are the only callers (two blocks per env).
  -sFILESYSTEM=0          no stdio.
Memory is fixed at emscripten's default 16 MiB, no growth: an env is about 360 kB, and the page holds three.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = HERE / "sp_wasm.c"
DEPS = [SRC, HERE.parent / "puffer" / "signalpilot" / "sp_lib.c", HERE.parent / "puffer" / "signalpilot" / "sp_core.h",
        HERE.parent / "puffer" / "signalpilot" / "sp_site.h", HERE.parent / "trafficsim" / "trafficsim.h"]
OUT = ROOT / "site" / "public" / "instruments" / "signalpilot" / "sp_env.wasm"
FLAGS = ["-O2", "-ffp-contract=off", "-std=c99", "-sSTANDALONE_WASM", "--no-entry", "-sMALLOC=emmalloc",
         "-sFILESYSTEM=0", "-sEXPORTED_FUNCTIONS=_malloc,_free"]


def emcc() -> str:
    exe = os.environ.get("EMCC") or shutil.which("emcc") or shutil.which("emcc.bat")
    if not exe:
        raise SystemExit("emcc not found: install emsdk (https://emscripten.org) and source emsdk_env, or set EMCC")
    return exe


def version(exe: str) -> str:
    r = subprocess.run([exe, "--version"], capture_output=True, text=True)
    return r.stdout.splitlines()[0].strip() if r.returncode == 0 and r.stdout else "unknown"


def build(out: Path = OUT) -> dict:
    exe = emcc()
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([exe, *FLAGS, "-o", str(out), str(SRC)], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0 or not out.exists():
        raise SystemExit(f"emcc failed:\n{r.stdout}\n{r.stderr}")
    b = out.read_bytes()
    rec = {
        "what": "SignalPilot env (TrafficSim p1, shield v3) for the browser; built by shared/traffic/wasm/build.py",
        "emcc": version(exe),
        "flags": FLAGS,
        "sources": [str(d.relative_to(ROOT)).replace("\\", "/") for d in DEPS],
        "source_sha256": {str(d.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(d.read_bytes()).hexdigest()
                          for d in DEPS},
        "output": str(out.relative_to(ROOT)).replace("\\", "/"),
        "bytes": len(b),
        "gzip_bytes": len(gzip.compress(b, 9, mtime=0)),
        "sha256": hashlib.sha256(b).hexdigest(),
    }
    (HERE / "build.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    return rec


def stale() -> list[str]:
    """Sources changed since build.json was written (the committed module would no longer be theirs)."""
    p = HERE / "build.json"
    if not p.exists():
        return ["build.json missing"]
    rec = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for d in DEPS:
        k = str(d.relative_to(ROOT)).replace("\\", "/")
        if rec["source_sha256"].get(k) != hashlib.sha256(d.read_bytes()).hexdigest():
            out.append(k)
    if OUT.exists() and hashlib.sha256(OUT.read_bytes()).hexdigest() != rec["sha256"]:
        out.append(rec["output"])
    return out


if __name__ == "__main__":
    if "--check" in sys.argv:
        s = stale()
        print("up to date" if not s else "stale: " + ", ".join(s))
        raise SystemExit(1 if s else 0)
    rec = build()
    print(f"{rec['output']}: {rec['bytes']:,} B, {rec['gzip_bytes']:,} B gzipped ({rec['emcc']})")
