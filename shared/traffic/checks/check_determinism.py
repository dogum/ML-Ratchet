"""Check: the same inputs give the same detector trace, bit for bit, across compilers, platforms and front ends.

Input: the Zurich site, 4 h of mixed traffic (cars, bikes, heavy vehicles, trams; desired speeds spread +-10 %),
and signal commands recorded from the stage controller under random stage requests (seed 7). p1: the default site
(east flare, tram lanes, the southbound junction speed), the p1 classes (loops see 18 m of a tram) and both tram
platforms, so the trace covers every p1 path (feeder lanes, merges, stops).
Builds of trafficsim/ts_trace.c, the C driver:
  - Windows, MSVC /O2 /fp:precise and MSVC /Od, and, through WSL2 Ubuntu if present, gcc -O2 and -O0;
  - Linux or macOS, the local `cc` at -O2 and -O0 (-ffp-contract=off).
Plus the Python harness (ctypes over ts_lib), compared on the detector trace, signals and exit times.
At least two native builds must run, or the script stops without writing: one implementation alone proves nothing.
The record is determinism.json on Windows (the reference machine) and determinism_<platform>.json elsewhere.

Written before the first run:
  TARGET: every build's output file has the same sha256, and the Python harness matches it byte for byte.
  Not covered here: macOS and the browser (emscripten) build, which this machine cannot run. Recorded as open.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import shutil
import subprocess
import sys

import numpy as np

from _common import HERE, trafficsim as ts, tram_stops, write
from trafficsim import build as tsbuild, sites

WORK = HERE.parent / "work" / "determinism"
SRC = HERE.parent / "trafficsim" / "ts_trace.c"
T = 4 * 3600


def make_input(seed=7):
    rng = np.random.default_rng(seed)
    site = sites.zurich()
    plan, _ = sites.zurich_plan()
    arrs = []
    for m, mv in enumerate(site.moves):
        if "tram" in mv["name"]:
            t = np.cumsum(rng.exponential(600, 40))
            arrs.append(ts.arrivals(t[t < T], m, ts.P1_CLASSES[ts.TRAM]))
            continue
        q = rng.uniform(100, 450) / 3600
        t = np.cumsum(rng.exponential(1 / q, int(q * T * 1.3) + 10))
        t = t[t < T]
        kinds = rng.choice([ts.CAR, ts.BIKE, ts.HEAVY], size=len(t), p=[0.8, 0.12, 0.08])
        for k in (ts.CAR, ts.BIKE, ts.HEAVY):
            c = ts.P1_CLASSES[k]
            sel = t[kinds == k]
            arrs.append(ts.arrivals(sel, m, c, np.clip(rng.normal(c.v0f_mean, 0.1 * c.v0f_mean, len(sel)), 0.3, 1.5)))
    arr = tram_stops(np.concatenate(arrs), site, rng)
    arr = arr[np.argsort(arr["t"], kind="stable")]
    # signal commands: the stage controller under random requests, recorded
    sim = ts.Sim(site)
    Z = ts.TSStageState()
    cmds = np.zeros((T, len(site.groups)), np.int32)
    calls = 0
    for k in range(T):
        for g in (10, 11):
            if rng.random() < 1 / 90:
                calls ^= 1 << g
        req = -1 if rng.random() < 0.8 else int(rng.integers(plan.n_stages))
        sim.L.tsx_stage_control(sim.ptr, C.byref(plan), C.byref(Z), req, calls)
        sim.L.tsx_cmds(sim.ptr, cmds[k].ctypes.data_as(C.c_void_p))
        sim.L.tsx_step(sim.ptr)
    return site, arr, cmds


def write_input(path, site, arr, cmds):
    cfg = site.config()
    with open(path, "wb") as f:
        f.write(b"TSIN")
        f.write(np.int32(3).tobytes())   # input format 3 (p1): TSConfig.lane_up; TSArrival stops and det_len
        f.write(bytes(cfg))
        f.write(np.int32(len(arr)).tobytes())
        f.write(np.ascontiguousarray(arr).tobytes())
        f.write(np.int32(len(cmds)).tobytes())
        f.write(np.int32(cmds.shape[1]).tobytes())
        f.write(np.ascontiguousarray(cmds, np.int32).tobytes())


def msvc_build(out, opt):
    vc = tsbuild._vcvars()
    bat = WORK / f"b{opt[1:]}.bat"
    bat.write_bytes((f'@call "{vc}" >nul\r\ncl /nologo {opt} /fp:precise /Fe:"{out}" "{SRC}"\r\n').encode())
    r = subprocess.run(["cmd", "/d", "/c", str(bat)], capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)


def cc_build(out, opt):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("no C compiler (cc, gcc or clang) on PATH")
    r = subprocess.run([cc, opt, "-ffp-contract=off", "-std=c99", "-o", str(out), str(SRC), "-lm"],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    ver = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.splitlines()
    return ver[0].strip() if ver else cc


def wsl_path(p):
    p = str(p).replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def python_trace(site, arr, cmds):
    sim = ts.Sim(site)
    sim.add_arrivals(arr)
    nd, ng = len(site.dets), len(site.groups)
    buf = bytearray()
    for k in range(len(cmds)):          # one step at a time, to interleave records exactly as the driver does
        da, dn, sg = sim.run(cmds[k:k + 1], record_sig=True)
        buf += da[0, :nd].tobytes() + dn[0, :nd].tobytes() + sg[0].tobytes()
        for r in sim._recs:
            for row in r:
                buf += np.int32(row["id"]).tobytes() + np.float64(row["t_exit"]).tobytes() + \
                    np.int32(row["stops"]).tobytes()
        sim._recs = []
    c = sim.counters()
    buf += np.array([c["t"], c["entered"], c["exited"], c["min_gap"], c["emergency"], c["forced"]],
                    np.float64).tobytes()
    return bytes(buf)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    site, arr, cmds = make_input()
    inp = WORK / "in.bin"
    write_input(inp, site, arr, cmds)
    results = {}
    if sys.platform == "win32":
        for opt in ("/O2", "/Od"):
            exe = WORK / f"ts_trace_msvc{opt[1:]}.exe"
            msvc_build(exe, opt)
            out = WORK / f"out_msvc{opt[1:]}.bin"
            subprocess.run([str(exe), str(inp), str(out)], check=True)
            results[f"windows msvc {opt} /fp:precise"] = sha(out)
        if shutil.which("wsl"):
            for opt in ("-O2", "-O0"):
                out = WORK / f"out_gcc{opt[1:]}.bin"
                cmd = (f"cd /tmp && gcc {opt} -ffp-contract=off -std=c99 -o ts_trace_{opt[1:]} "
                       f"'{wsl_path(SRC)}' -lm && ./ts_trace_{opt[1:]} '{wsl_path(inp)}' '{wsl_path(out)}' "
                       f"&& gcc --version | head -1")
                r = subprocess.run(["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc", cmd], capture_output=True,
                                   text=True)
                if r.returncode:
                    results[f"linux gcc {opt}"] = f"failed: {r.stderr[-300:]}"
                else:
                    results[f"linux gcc {opt} -ffp-contract=off ({r.stdout.strip()})"] = sha(out)
    else:
        osname = "macos" if sys.platform == "darwin" else sys.platform
        for opt in ("-O2", "-O0"):
            exe = WORK / f"ts_trace_cc{opt[1:]}"
            try:
                ver = cc_build(exe, opt)
            except RuntimeError as e:
                results[f"{osname} cc {opt}"] = f"failed: {str(e)[-300:]}"
                continue
            out = WORK / f"out_cc{opt[1:]}.bin"
            subprocess.run([str(exe), str(inp), str(out)], check=True)
            results[f"{osname} cc {opt} -ffp-contract=off ({ver})"] = sha(out)
    native = [k for k, v in results.items() if not str(v).startswith("failed")]
    if len(native) < 2:
        raise SystemExit(f"only {len(native)} native build(s) ran ({results}); determinism not checked, nothing written")
    py = python_trace(site, arr, cmds)
    (WORK / "out_python.bin").write_bytes(py)
    results["python harness (ctypes)"] = hashlib.sha256(py).hexdigest()
    hashes = set(results.values())
    out = {
        "scenario": f"Zurich, {T // 3600} h, {len(arr)} arrivals (cars, bikes, heavy, trams), stage controller "
                    "under random requests",
        "target": "identical sha256 for every build and the Python harness",
        "output_bytes": len(py), "builds": results,
        "not_covered": "the browser (emscripten) build; macOS unless this record is determinism_macos.json",
        "pass": len(hashes) == 1 and not any(str(v).startswith("failed") for v in hashes),
    }
    name = "determinism" if sys.platform == "win32" else f"determinism_{'macos' if sys.platform == 'darwin' else sys.platform}"
    print(write(name, out))
    for k, v in results.items():
        print(f"  {k}: {v[:16]}")
    print("  pass:", out["pass"])


if __name__ == "__main__":
    main()
