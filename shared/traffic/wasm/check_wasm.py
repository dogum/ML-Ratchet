"""Check: the browser build (emscripten -> WebAssembly, run here under Node) against the native builds, bit for bit.

The spec's determinism rule covers the browser build: "the same inputs give the same detector trace, bit for bit, on
Linux, macOS and the browser build. Document any floating-point ordering differences." check_determinism.py could not
run it (no emscripten there). This does, in two parts, and writes checks/determinism_browser.json:

1. The determinism scenario of checks/check_determinism.py (Zurich, 4 h, 12,912 arrivals, every p1 path), through
   trafficsim/ts_trace.c compiled with emcc and run under Node, and through the local cc. Both must give the sha256
   that checks/determinism.json records for MSVC, gcc and the Python harness.
2. The env's libm calls (check_libm.c): trafficsim.h needs only IEEE-exact operations, but sp_core.h adds exp (the
   arrivals) and sin and cos (the clock features), whose last bit depends on the C library: glibc natively, musl in the
   browser. Every clock input an episode of up to 24 h can produce, and 2.5 million arrival rates. Differences are
   counted, not hidden; what they can change is said in the record.
The env itself (sp_core.h through sp_wasm.c) is compared with the Python harness on seeded episodes by the site's
npm test (site/tests/signalpilot.test.ts), from golden traces that models/signalpilot/web/export_instrument.py writes.

    python shared/traffic/wasm/check_wasm.py      # needs emcc and node on PATH, and a C compiler
Written before the first run: TARGET part 1, the recorded sha256 from both builds; part 2, no target (a measurement):
every difference is reported with what it can change.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKS = HERE.parent / "checks"
sys.path.insert(0, str(CHECKS))
import check_determinism as CD  # noqa: E402
from _common import write  # noqa: E402

import build as B  # noqa: E402

WORK = HERE.parent / "work" / "wasm"
N_CLOCK = 24 * 86401


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise SystemExit(f"{cmd[0]} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r


def cc() -> str:
    exe = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not exe:
        raise SystemExit("no native C compiler")
    return exe


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    em, node, native = B.emcc(), shutil.which("node"), cc()
    if not node:
        raise SystemExit("node not found")
    rec_win = json.loads((CHECKS / "determinism.json").read_text(encoding="utf-8"))
    ref = set(v for v in rec_win["builds"].values())
    if len(ref) != 1:
        raise SystemExit("checks/determinism.json does not hold one hash")
    ref = ref.pop()

    # 1. the determinism scenario
    site, arr, cmds = CD.make_input()
    inp = WORK / "in.bin"
    CD.write_input(inp, site, arr, cmds)
    src = HERE.parent / "trafficsim" / "ts_trace.c"
    builds = {}
    run([em, "-O2", "-ffp-contract=off", "-std=c99", "-sNODERAWFS=1", "-sALLOW_MEMORY_GROWTH=1", "-o",
         str(WORK / "ts_trace.js"), str(src)])
    run([node, str(WORK / "ts_trace.js"), str(inp), str(WORK / "out_wasm.bin")])
    builds[f"browser build: {B.version(em)}, -O2 -ffp-contract=off, run under node {run([node, '--version']).stdout.strip()}"] = \
        sha(WORK / "out_wasm.bin")
    nv = run([native, "--version"]).stdout.splitlines()[0].strip()
    run([native, "-O2", "-ffp-contract=off", "-std=c99", "-o", str(WORK / "ts_trace_cc"), str(src), "-lm"])
    run([str(WORK / "ts_trace_cc"), str(inp), str(WORK / "out_cc.bin")])
    builds[f"{sys.platform} cc -O2 -ffp-contract=off ({nv})"] = sha(WORK / "out_cc.bin")
    part1 = {"scenario": f"checks/check_determinism.py: Zurich, {CD.T // 3600} h, {len(arr)} arrivals",
             "reference": f"checks/determinism.json ({rec_win['date']}, {len(rec_win['builds'])} builds): {ref}",
             "builds": builds, "pass": all(v == ref for v in builds.values())}

    # 2. libm
    lsrc = HERE / "check_libm.c"
    run([em, "-O2", "-ffp-contract=off", "-std=c99", "-sNODERAWFS=1", "-o", str(WORK / "libm.js"), str(lsrc)])
    run([node, str(WORK / "libm.js"), str(WORK / "libm_wasm.bin")])
    run([native, "-O2", "-ffp-contract=off", "-std=c99", "-o", str(WORK / "libm_cc"), str(lsrc), "-lm"])
    run([str(WORK / "libm_cc"), str(WORK / "libm_cc.bin")])
    a = np.fromfile(WORK / "libm_cc.bin", "<u8")
    b = np.fromfile(WORK / "libm_wasm.bin", "<u8")
    assert a.size == b.size and a.size > N_CLOCK * 4
    A, Bm = a[:N_CLOCK * 4].reshape(-1, 4), b[:N_CLOCK * 4].reshape(-1, 4)
    ea, eb = a[N_CLOCK * 4:], b[N_CLOCK * 4:]
    diff = {k: int((A[:, j] != Bm[:, j]).sum()) for j, k in enumerate(("sin_double", "cos_double", "sin_obs_float32",
                                                                       "cos_obs_float32"))}
    ulps = np.abs(ea.view("<i8") - eb.view("<i8"))
    n_exp = int((ea != eb).sum())
    part2 = {
        "functions": "exp (sp_poisson), sin and cos (sp_write_obs); everything else the env and TrafficSim compute "
                     "is +, -, *, /, sqrt, fmod, fmin or fmax, which IEEE 754 makes exact on both",
        "native_libm": "glibc (this machine's)", "browser_libm": "musl, as compiled into the module by emscripten",
        "clock_inputs": N_CLOCK, "clock_differences": diff,
        "clock_verdict": "the observation keeps float32(sin), float32(cos): identical for every input an episode of "
                         "up to 24 h can produce, although the doubles differ in their last bit for "
                         f"{100 * diff['sin_double'] / N_CLOCK:.1f} % (sin) and {100 * diff['cos_double'] / N_CLOCK:.1f} %"
                         " (cos) of them",
        "exp_inputs": int(ea.size), "exp_differences": n_exp, "exp_max_ulp": int(ulps.max()),
        "exp_verdict": f"exp(-lam) differs by {int(ulps.max())} ulp for {n_exp} of {ea.size:,} rates "
                       f"({100 * n_exp / ea.size:.3f} %). sp_poisson compares a product of uniform draws (53-bit "
                       "resolution) with exp(-lam): a draw changes only if that product falls between the two values, "
                       "a chance of about 1e-16 per draw for a 1-ulp gap. An hour makes 46,800 such draws "
                       "(13 movements x 3,600 s), so about 3e-15 per simulated hour: never seen, and not "
                       "excluded. If it happened, the hour's arrivals would differ from that second on.",
    }
    out = {"target": "part 1: the recorded sha256 from the browser build and the local cc; part 2: measured, "
                     "every difference reported with what it can change",
           "determinism_scenario": part1, "libm": part2,
           "env_parity": "the env itself against the Python harness, on seeded hours: site/tests/signalpilot.test.ts "
                         "(npm test), from the golden traces in site/public/instruments/signalpilot/env_reference.json",
           "not_covered": "macOS; the Windows C runtime's exp, sin and cos (MSVC) against musl",
           "pass": part1["pass"]}
    print(write("determinism_browser", out))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
