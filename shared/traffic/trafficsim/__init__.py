"""TrafficSim Python harness. The physics lives only in trafficsim.h; this module builds it, loads it with ctypes and
feeds it arrivals and signal commands. It is the harness, not a second implementation.

    from trafficsim import Sim, sites
    cfg = sites.single_lane()
    sim = Sim(cfg)
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass, field

import numpy as np

from . import build as _build

VERSION = "trafficsim-physics-p1"
MAX_LANES, MAX_MOVES, MAX_GROUPS, MAX_DET, MAX_STAGES = 24, 32, 16, 16, 8
RED, RED_AMBER, GREEN, AMBER = 0, 1, 2, 3
APPROACH, EXIT, FEED = 0, 1, 2
CAR, BIKE, TRAM, HEAVY = 0, 1, 2, 3


class TSConfig(C.Structure):
    _fields_ = [("n_lanes", C.c_int), ("n_moves", C.c_int), ("n_groups", C.c_int), ("n_det", C.c_int),
                ("lane_kind", C.c_int * MAX_LANES), ("lane_len", C.c_double * MAX_LANES),
                ("lane_vmax", C.c_double * MAX_LANES), ("lane_up", C.c_int * MAX_LANES),
                ("move_from", C.c_int * MAX_MOVES), ("move_to", C.c_int * MAX_MOVES),
                ("move_group", C.c_int * MAX_MOVES), ("move_box", C.c_double * MAX_MOVES),
                ("move_vturn", C.c_double * MAX_MOVES),
                ("det_lane", C.c_int * MAX_DET), ("det_x0", C.c_double * MAX_DET), ("det_len", C.c_double * MAX_DET),
                ("amber_s", C.c_double), ("red_amber_s", C.c_double), ("b_comf", C.c_double),
                ("b_safe", C.c_double), ("b_max", C.c_double)]


class TSArrival(C.Structure):
    _fields_ = [("t", C.c_double), ("move", C.c_int), ("kind", C.c_int), ("len", C.c_double), ("v0f", C.c_double),
                ("T", C.c_double), ("s0", C.c_double), ("a", C.c_double), ("b", C.c_double),
                ("stop_x", C.c_double), ("stop_until", C.c_double), ("stop_dwell", C.c_double),
                ("det_len", C.c_double), ("stop_exit", C.c_int)]


class TSRecord(C.Structure):
    _fields_ = [("id", C.c_int), ("move", C.c_int), ("kind", C.c_int), ("stops", C.c_int),
                ("t_arr", C.c_double), ("t_enter", C.c_double), ("t_stopline", C.c_double),
                ("t_exit", C.c_double), ("v0f", C.c_double)]


class TSPlan(C.Structure):
    _fields_ = [("n_stages", C.c_int), ("stage_groups", C.c_uint * MAX_STAGES),
                ("ig", (C.c_int * MAX_GROUPS) * MAX_GROUPS), ("min_green", C.c_int * MAX_GROUPS),
                ("on_call", C.c_uint)]


class TSStageState(C.Structure):
    _fields_ = [("stage", C.c_int), ("target", C.c_int), ("overrides", C.c_long), ("conflicts", C.c_long),
                ("ig_violations", C.c_long)]


_lib = None


def lib():
    global _lib
    if _lib is None:
        L = C.CDLL(str(_build.build()))
        for name, st in [("config", TSConfig), ("arrival", TSArrival), ("record", TSRecord), ("plan", TSPlan),
                         ("stagestate", TSStageState)]:
            got = getattr(L, f"ts_sizeof_{name}")()
            if got != C.sizeof(st):
                raise RuntimeError(f"struct {name}: C {got} B, ctypes {C.sizeof(st)} B")
        L.ts_version.restype = C.c_char_p
        L.tsx_free_flow_time.restype = C.c_double
        L.tsx_run_cmds.restype = C.c_int
        L.tsx_free_flow_time.argtypes = [C.POINTER(TSConfig), C.c_int, C.c_double, C.c_double, C.c_double,
                                         C.c_double]
        L.tsx_stage_control.argtypes = [C.c_void_p, C.POINTER(TSPlan), C.POINTER(TSStageState), C.c_int, C.c_uint]
        _lib = L
    return _lib


# ---------------------------------------------------------------- vehicle classes (p0: textbook values)

@dataclass
class VehClass:
    """IDM parameters. p0 uses textbook urban values (Treiber & Kesting 2013, Table 11.2 'city traffic')."""
    kind: int
    len: float          # m
    T: float            # s, desired time headway
    s0: float           # m, jam distance
    a: float            # m/s^2, maximum acceleration
    b: float            # m/s^2, comfortable deceleration
    v0f_mean: float = 1.0   # desired speed / speed limit
    v0f_sd: float = 0.0
    det_len: float = 0.0    # m of the vehicle (from the front) that loops see; 0 = all of it (p1)


P0_CLASSES = {
    CAR: VehClass(CAR, 4.5, 1.0, 2.0, 1.0, 1.5, 1.0, 0.0),
    BIKE: VehClass(BIKE, 1.8, 1.0, 1.0, 1.0, 1.5, 0.45, 0.0),
    TRAM: VehClass(TRAM, 36.0, 1.5, 3.0, 1.0, 1.2, 1.0, 0.0),
    HEAVY: VehClass(HEAVY, 12.0, 1.5, 2.0, 0.6, 1.2, 1.0, 0.0),
}

# p1: calibrated on January only (shared/traffic/P1_PLAN.md logs every rung). Trams: southbound free passes over d2
# (7,230 in January) last 2.455 s on average at 8.17 m/s (d2 -> d3, 49 m). Read as the logged rows are (a second is
# occupied at its end, or when a vehicle arrives in it: checks/_common.py LOOP_READING), a simulated pass matches
# when the loop sees 18 m of the tram, not its 36 m body (p1c fitted 11 m under p0's any-substep reading).
P1_CLASSES = {
    CAR: P0_CLASSES[CAR],   # p1m: faster launches (a 1.5-4.0) fit the twin's discharge but fail the Webster and SUMO
                            # checks; the textbook car stays (sites.ZURICH_EAST_FLARE, rungs/fit_discharge__p1m.json)
    BIKE: P0_CLASSES[BIKE],
    TRAM: VehClass(TRAM, 36.0, 1.5, 3.0, 1.0, 1.2, 1.0, 0.0, det_len=18.0),
    HEAVY: P0_CLASSES[HEAVY],
}


@dataclass
class Site:
    """Network geometry: lanes, movements, groups, loops. Lists are indexed by id."""
    name: str
    lanes: list[dict]                 # {name, kind, len, vmax, up (p1: the feeder upstream of an approach lane)}
    moves: list[dict]                 # {name, from, to, group, box, vturn}
    groups: list[str]
    dets: list[dict] = field(default_factory=list)   # {name, lane, x0, len}
    amber_s: float = 3.0
    red_amber_s: float = 1.0
    b_comf: float = 2.5
    b_safe: float = 4.0
    b_max: float = 9.0

    def config(self) -> TSConfig:
        c = TSConfig()
        c.n_lanes, c.n_moves, c.n_groups, c.n_det = len(self.lanes), len(self.moves), len(self.groups), len(self.dets)
        for i in range(MAX_LANES):
            c.lane_up[i] = -1
        for i, l in enumerate(self.lanes):
            c.lane_kind[i] = l["kind"]; c.lane_len[i] = l["len"]; c.lane_vmax[i] = l["vmax"]  # noqa: E702
            c.lane_up[i] = l.get("up", -1)
        for i, m in enumerate(self.moves):
            c.move_from[i] = m["from"]; c.move_to[i] = m["to"]; c.move_group[i] = m["group"]  # noqa: E702
            c.move_box[i] = m["box"]; c.move_vturn[i] = m.get("vturn", 0.0)  # noqa: E702
        for i, d in enumerate(self.dets):
            c.det_lane[i] = d["lane"]; c.det_x0[i] = d["x0"]; c.det_len[i] = d["len"]  # noqa: E702
        c.amber_s, c.red_amber_s, c.b_comf, c.b_safe, c.b_max = (self.amber_s, self.red_amber_s, self.b_comf,
                                                                 self.b_safe, self.b_max)
        return c


ARR_DTYPE = np.dtype([("t", "f8"), ("move", "i4"), ("kind", "i4"), ("len", "f8"), ("v0f", "f8"), ("T", "f8"),
                      ("s0", "f8"), ("a", "f8"), ("b", "f8"), ("stop_x", "f8"), ("stop_until", "f8"),
                      ("stop_dwell", "f8"), ("det_len", "f8"), ("stop_exit", "i4")], align=True)
REC_DTYPE = np.dtype([("id", "i4"), ("move", "i4"), ("kind", "i4"), ("stops", "i4"), ("t_arr", "f8"),
                      ("t_enter", "f8"), ("t_stopline", "f8"), ("t_exit", "f8"), ("v0f", "f8")], align=True)
COUNTERS = ["t", "step", "pushed", "entered", "exited", "present", "queued", "refused", "lost", "rec_dropped",
            "emergency", "ledger_ok", "min_gap", "forced"]


def arrivals(t, move, cls: VehClass, v0f=None) -> np.ndarray:
    """Build an arrival array for one vehicle class."""
    t = np.asarray(t, float)
    a = np.zeros(len(t), ARR_DTYPE)
    a["t"] = t; a["move"] = move; a["kind"] = cls.kind; a["len"] = cls.len  # noqa: E702
    a["v0f"] = cls.v0f_mean if v0f is None else v0f
    a["T"] = cls.T; a["s0"] = cls.s0; a["a"] = cls.a; a["b"] = cls.b  # noqa: E702
    a["det_len"] = cls.det_len
    return a


class Sim:
    """One simulation. Arrivals are fed in time order; the harness keeps the C buffer topped up."""

    def __init__(self, site: Site):
        self.L = lib()
        self.site = site
        self.cfg = site.config()
        self.buf = np.zeros(self.L.ts_sizeof_sim(), np.uint8)
        self.ptr = self.buf.ctypes.data_as(C.c_void_p)
        self.L.tsx_init(self.ptr, C.byref(self.cfg))
        self.ng, self.nd = len(site.groups), len(site.dets)
        self._pending = np.zeros(0, ARR_DTYPE)
        self._recs: list[np.ndarray] = []
        self.overflow = 0                       # steps in which due arrivals did not fit the C buffer

    # arrivals ------------------------------------------------------------
    def add_arrivals(self, arr: np.ndarray) -> None:
        a = np.concatenate([self._pending, arr.astype(ARR_DTYPE)])
        self._pending = a[np.argsort(a["t"], kind="stable")]

    def _feed(self, horizon: float) -> bool:
        """Push every pending arrival due by `horizon`. Returns False if they did not all fit (the C buffer holds
        1,024 arrivals, including those waiting outside the network). The caller then steps one second at a time,
        so results never depend on how the harness chunks the run."""
        if len(self._pending) == 0:
            return True
        cnt = self.counters()
        room = 1024 - int(cnt["queued"])
        k = int(np.searchsorted(self._pending["t"], horizon, side="right"))
        fits = k <= room
        k = min(k, room)
        if k > 0:
            chunk = np.ascontiguousarray(self._pending[:k])
            self.L.tsx_push_arrivals(self.ptr, chunk.ctypes.data_as(C.c_void_p), k)
            self._pending = self._pending[k:]
        return fits

    # stepping --------------------------------------------------------------
    def run(self, cmd: np.ndarray, record_det: bool = True, record_sig: bool = False, chunk: int = 60):
        """Run len(cmd) decision steps with per-step group commands (int [n, n_groups]).
        Returns (det_any, det_now, sig) arrays (None where not recorded)."""
        cmd = np.ascontiguousarray(cmd, dtype=np.int32)
        n = len(cmd)
        da = np.zeros((n, max(1, self.nd)), np.uint8) if record_det else None
        dn = np.zeros((n, max(1, self.nd)), np.uint8) if record_det else None
        sg = np.zeros((n, self.ng), np.int8) if record_sig else None
        P = lambda a, k: None if a is None else a[k:].ctypes.data_as(C.c_void_p)  # noqa: E731
        k = 0
        while k < n:
            m = min(chunk, n - k)
            if not self._feed(self.time + m):
                m = 1
                if not self._feed(self.time + 1.0):
                    self.overflow += 1          # more than 1,024 arrivals due and waiting: results not exact
            done = self.L.tsx_run_cmds(self.ptr, cmd[k:].ctypes.data_as(C.c_void_p), m, P(da, k), P(dn, k),
                                       P(sg, k))   # stops early if the exit-record buffer could overflow
            self._drain()
            k += done
        return da, dn, sg

    def step(self, cmd) -> None:
        c = np.ascontiguousarray(cmd, dtype=np.int32)
        if not self._feed(self.time + 1.0):
            self.overflow += 1
        self.L.tsx_set_cmd(self.ptr, c.ctypes.data_as(C.c_void_p))
        self.L.tsx_step(self.ptr)
        self._drain()

    def force_signal(self, g: int, state: int) -> None:
        self.L.tsx_force_signal(self.ptr, g, state)

    def _drain(self) -> None:
        out = np.zeros(1024, REC_DTYPE)
        while True:
            n = self.L.tsx_drain_records(self.ptr, out.ctypes.data_as(C.c_void_p), 1024)
            if n:
                self._recs.append(out[:n].copy())
            if n < 1024:
                break

    # queries ---------------------------------------------------------------
    def counters(self) -> dict:
        out = np.zeros(len(COUNTERS))
        self.L.tsx_counters(self.ptr, out.ctypes.data_as(C.c_void_p))
        return dict(zip(COUNTERS, out.tolist()))

    @property
    def time(self) -> float:
        return self.counters()["t"]

    def records(self) -> np.ndarray:
        return np.concatenate(self._recs) if self._recs else np.zeros(0, REC_DTYPE)

    def vehicles(self) -> np.ndarray:
        out = np.zeros((1024, 8))
        n = self.L.tsx_vehicles(self.ptr, out.ctypes.data_as(C.c_void_p), 1024)
        return out[:n]

    def signals(self) -> tuple[np.ndarray, np.ndarray]:
        s = np.zeros(self.ng, np.int32)
        t = np.zeros(self.ng)
        self.L.tsx_signals(self.ptr, s.ctypes.data_as(C.c_void_p), t.ctypes.data_as(C.c_void_p))
        return s, t

    def free_flow_time(self, move: int, v0f: float, cls: VehClass) -> float:
        return self.L.tsx_free_flow_time(C.byref(self.cfg), move, v0f, cls.a, cls.b, cls.len)

    def delays(self, classes=P0_CLASSES) -> np.ndarray:
        """Control delay of every exited vehicle: travel time from scheduled arrival minus free-flow time, s."""
        r = self.records()
        cache: dict = {}
        ff = np.empty(len(r))
        for i, (m, k, f) in enumerate(zip(r["move"], r["kind"], r["v0f"])):
            key = (int(m), int(k), round(float(f), 4))
            if key not in cache:
                cache[key] = self.free_flow_time(int(m), float(f), classes[int(k)])
            ff[i] = cache[key]
        return (r["t_exit"] - r["t_arr"]) - ff
