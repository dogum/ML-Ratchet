"""Python harness for the SignalPilot env (signalpilot/sp_core.h through sp_lib.c, ctypes).

The same C the PufferLib build compiles in and the browser build runs. Python only drives it: checks, banks,
baselines. It builds the library on first use (MSVC on Windows, cc elsewhere), like trafficsim/build.py.

    from spenv import Env
    env = Env(seed=1000, hour=8, weekend=0)
    obs, mask = env.reset()
    obs, mask, reward, done = env.step(0)
"""
from __future__ import annotations

import ctypes as C
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "signalpilot" / "sp_lib.c"
DEPS = [SRC, HERE / "signalpilot" / "sp_core.h", HERE / "signalpilot" / "sp_site.h",
        HERE.parent / "trafficsim" / "trafficsim.h"]
OUT = HERE / "_build"
sys.path.insert(0, str(HERE.parent))
from trafficsim import build as _tsbuild  # noqa: E402


class SPConfig(C.Structure):
    _fields_ = [("episode_s", C.c_int), ("hour", C.c_int), ("weekend", C.c_int),
                ("scale_lo", C.c_double), ("scale_hi", C.c_double), ("crawl_v", C.c_double),
                ("w_queue", C.c_double), ("w_cap", C.c_double), ("soft_cap_s", C.c_double),
                ("max_wait_s", C.c_double), ("max_wait_tram_s", C.c_double), ("tram_checkin_m", C.c_double),
                ("tram_north_m", C.c_double)]


class SPStats(C.Structure):
    _fields_ = [("episode_return", C.c_double), ("episode_length", C.c_double),
                ("delay_sum", C.c_double), ("n_exit", C.c_long),
                ("tram_delay_sum", C.c_double), ("n_tram_exit", C.c_long),
                ("stops", C.c_long), ("overrides", C.c_long), ("shield_forced", C.c_long), ("illegal", C.c_long),
                ("refused", C.c_long), ("max_wait", C.c_double), ("conflicts", C.c_long),
                ("ig_violations", C.c_long)]


def lib_path() -> Path:
    return OUT / ("sp_lib.dll" if sys.platform == "win32" else "sp_lib.so")


def build(force: bool = False) -> Path:
    out = lib_path()
    if out.exists() and not force and all(out.stat().st_mtime >= d.stat().st_mtime for d in DEPS):
        return out
    OUT.mkdir(exist_ok=True)
    if sys.platform == "win32":
        vc = _tsbuild._vcvars()
        if vc is None:
            raise RuntimeError("MSVC not found (install Visual Studio Build Tools with the C++ workload)")
        bat = OUT / "build.bat"
        bat.write_bytes((f'@call "{vc}" >nul\r\ncl /nologo /O2 /fp:precise /LD /Fe:"{out}" "{SRC}"\r\n').encode("ascii"))
        r = subprocess.run(["cmd", "/d", "/c", str(bat)], capture_output=True, text=True, cwd=OUT)
    else:
        cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
        r = subprocess.run([cc, "-O2", "-ffp-contract=off", "-fPIC", "-shared", "-o", str(out), str(SRC), "-lm"],
                           capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(f"build failed:\n{r.stdout}\n{r.stderr}")
    return out


_lib = None


def lib():
    global _lib
    if _lib is None:
        L = C.CDLL(str(build()))
        for name, st in (("config", SPConfig), ("stats", SPStats)):
            got = getattr(L, f"spx_sizeof_{name}")()
            if got != C.sizeof(st):
                raise RuntimeError(f"struct {name}: C {got} B, ctypes {C.sizeof(st)} B")
        L.spx_physics.restype = C.c_char_p
        L.spx_create.restype = C.c_void_p
        L.spx_create.argtypes = [C.POINTER(SPConfig), C.c_ulonglong]
        for f in ("spx_destroy", "spx_reset"):
            getattr(L, f).argtypes = [C.c_void_p]
        L.spx_step.argtypes = [C.c_void_p, C.c_int]
        L.spx_obs.restype = C.POINTER(C.c_float)
        L.spx_obs.argtypes = [C.c_void_p]
        L.spx_mask.restype = C.POINTER(C.c_ubyte)
        L.spx_mask.argtypes = [C.c_void_p]
        L.spx_reward.restype = C.c_float
        L.spx_time.restype = C.c_double
        L.spx_scale.restype = C.c_double
        L.spx_pushed.restype = C.c_double
        L.spx_pushed.argtypes = [C.c_void_p]
        for f in ("spx_reward", "spx_done", "spx_queued", "spx_stage", "spx_target", "spx_time", "spx_hour0",
                  "spx_weekend", "spx_scale"):
            getattr(L, f).argtypes = [C.c_void_p]
        L.spx_stats.argtypes = [C.c_void_p, C.POINTER(SPStats)]
        L.spx_signals.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
        L.spx_loops.argtypes = [C.c_void_p, C.POINTER(C.c_ubyte)]
        L.spx_waits.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
        L.spx_set_external.argtypes = [C.c_void_p, C.c_int]
        L.spx_push_arrivals.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
        L.spx_drain_records.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
        L.spx_waiting.argtypes = [C.c_void_p]
        L.spx_vehicles.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_int]
        _lib = L
    return _lib


def default_config(**over) -> SPConfig:
    c = SPConfig()
    lib().spx_default_config(C.byref(c))
    for k, v in over.items():
        setattr(c, k, v)
    return c


class Env:
    """One intersection. Actions: 0 hold, k = request stage k-1. Observations: float32 [obs_size]."""

    def __init__(self, seed: int, **config):
        self.L = lib()
        self.cfg = default_config(**config)
        self.ptr = self.L.spx_create(C.byref(self.cfg), seed)
        if not self.ptr:
            raise MemoryError("spx_create")
        self.obs_size, self.n_act = self.L.spx_obs_size(), self.L.spx_n_act()
        self.n_groups, self.n_det = self.L.spx_n_groups(), self.L.spx_n_det()

    def __del__(self):
        if getattr(self, "ptr", None):
            self.L.spx_destroy(self.ptr)
            self.ptr = None

    def _om(self):
        o = np.ctypeslib.as_array(self.L.spx_obs(self.ptr), (self.obs_size,)).copy()
        m = np.ctypeslib.as_array(self.L.spx_mask(self.ptr), (self.n_act,)).copy()
        return o, m

    def reset(self):
        self.L.spx_reset(self.ptr)
        self._recs = []   # replay exits belong to one episode (Codex review of PR 41)
        return self._om()

    def step(self, action: int):
        self.L.spx_step(self.ptr, int(action))
        o, m = self._om()
        return o, m, float(self.L.spx_reward(self.ptr)), bool(self.L.spx_done(self.ptr))

    def stats(self) -> dict:
        s = SPStats()
        self.L.spx_stats(self.ptr, C.byref(s))
        return {k: getattr(s, k) for k, _ in SPStats._fields_}

    # replay mode (devgate_january.py) ------------------------------------------------------------------------
    def set_external(self, on: bool = True) -> None:
        """Arrivals come from push(), not generator g1; exit records are kept for records(). Set before reset()."""
        self.L.spx_set_external(self.ptr, int(on))
        self._recs = []

    def push(self, arr) -> int:
        """Push arrivals (trafficsim ARR_DTYPE, in time order) into the simulator's buffer."""
        a = np.ascontiguousarray(arr)
        return self.L.spx_push_arrivals(self.ptr, a.ctypes.data_as(C.c_void_p), len(a)) if len(a) else 0

    def waiting(self) -> int:
        """Arrivals in the simulator's buffer (due or not yet due); it holds 1,024."""
        return self.L.spx_waiting(self.ptr)

    def drain(self) -> None:
        from trafficsim import REC_DTYPE
        out = np.zeros(1024, REC_DTYPE)
        n = self.L.spx_drain_records(self.ptr, out.ctypes.data_as(C.c_void_p), 1024)
        if n:
            self._recs.append(out[:n].copy())

    def records(self):
        from trafficsim import REC_DTYPE
        return np.concatenate(self._recs) if self._recs else np.zeros(0, REC_DTYPE)

    def waits(self) -> list:
        """Seconds each group has been called and not green; -1 when not called."""
        w = (C.c_double * self.n_groups)()
        self.L.spx_waits(self.ptr, w)
        return list(w)

    def state(self) -> dict:
        sig = (C.c_int * self.n_groups)()
        occ = (C.c_ubyte * self.n_det)()
        self.L.spx_signals(self.ptr, sig)
        self.L.spx_loops(self.ptr, occ)
        return {"t": self.L.spx_time(self.ptr), "stage": self.L.spx_stage(self.ptr),
                "target": self.L.spx_target(self.ptr), "queued": self.L.spx_queued(self.ptr),
                "signals": list(sig), "loops": list(occ), "hour0": self.L.spx_hour0(self.ptr),
                "weekend": self.L.spx_weekend(self.ptr), "scale": self.L.spx_scale(self.ptr),
                "pushed": int(self.L.spx_pushed(self.ptr))}
