"""Build the TrafficSim shared library for the Python harness.

    python shared/traffic/trafficsim/build.py           # -> trafficsim/_build/ts_lib.dll (Windows) or ts_lib.so

Windows: MSVC (found with vswhere), /O2 /fp:precise, no /arch:AVX2 (so no FMA contraction).
Linux/macOS: cc -O2 -ffp-contract=off -fPIC -shared.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "_build"
SRC = [HERE / "ts_lib.c"]


def lib_path() -> Path:
    return OUT / ("ts_lib.dll" if sys.platform == "win32" else "ts_lib.so")


def _vcvars() -> Path | None:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        r = subprocess.run([str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
                           capture_output=True, text=True)
        p = Path(r.stdout.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if p.exists():
            return p
    return None


def build(force: bool = False) -> Path:
    out = lib_path()
    deps = SRC + [HERE / "trafficsim.h"]
    if out.exists() and not force and all(out.stat().st_mtime >= d.stat().st_mtime for d in deps):
        return out
    OUT.mkdir(exist_ok=True)
    if sys.platform == "win32":
        vc = _vcvars()
        if vc is None:
            raise RuntimeError("MSVC not found (install Visual Studio Build Tools with the C++ workload)")
        bat = OUT / "build.bat"
        lines = [f'@call "{vc}" >nul',
                 f'cl /nologo /O2 /fp:precise /LD /Fe:"{out}" ' + " ".join(f'"{s}"' for s in SRC)]
        bat.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))
        r = subprocess.run(["cmd", "/d", "/c", str(bat)], capture_output=True, text=True, cwd=OUT)
    else:
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
        r = subprocess.run([cc, "-O2", "-ffp-contract=off", "-fPIC", "-shared", "-o", str(out),
                            *map(str, SRC), "-lm"], capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(f"build failed:\n{r.stdout}\n{r.stderr}")
    return out


if __name__ == "__main__":
    print(build(force=True))
