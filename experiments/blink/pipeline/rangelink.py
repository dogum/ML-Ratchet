"""Could a Blink track be a catalogued TNO or Centaur on a poorly known orbit? Linkage by ranging, no covariances.

Usage (from experiments/blink; MPC observations cached in work/known/mpc by link_orbits.mpc_obs):
    python -I pipeline/rangelink.py [--bodies work/known/rangelink_bodies.json] [--out results/known_links.json] [--jobs 4]

Each track's one-night fit fixes its position and angular rate; its distance is known within the fit's
Delta chi^2 <= 9 range and its radial velocity not at all. onenight.states turns that into orbits on a grid
(distances on the fit's grid, 41 radial velocities up to 98% of escape speed). For a catalogued body every such
orbit is carried back to the body's MPC observation times (two-body about the solar-system barycentre, with
the planets' masses added to the Sun's, light time applied) and compared with them. The best grid orbit then
starts a six-parameter fit to all the data (two-body). Pairs whose joint fit is within 120" rms of everything go
to the n-body fit of link_orbits.py, which decides. This needs no orbit covariance: if no orbit through the track
passes through a body's archived positions, that body is not the track, whatever its catalogue orbit says.

Which bodies: every TNO and Centaur in JPL's database with orbit quality code 4 or worse (sbdb_query), less those
codes 4-7 whose nominal position on this night is more than 0.6 deg + 3 x the code's per-decade runoff from the
field, those whose nominal distance from Roman is outside 1/1.6-1.6 x every track's distance range, and those
whose H gives F146 (taken as V - 0.6) more than 1.5 mag from every track at the track's distance. Pairs are
formed only with tracks passing both of the last two tests (build_bodies; list kept in work/known/rangelink_bodies.json).
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onenight as N                                     # noqa: E402
import link_orbits as L                                  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
AU, DAY, CKMS = 1.495978707e8, 86400.0, 299792.458
GM_TOT = 1.32712440018e11 * (1 + sum(L.GM[b] for b in L.GM if b != "sun") / L.GM["sun"])   # km^3/s^2, Sun + planets
MAXOBS = 30


def sun_bary():
    from astropy.coordinates import get_body_barycentric_posvel, solar_system_ephemeris
    from astropy.time import Time
    with solar_system_ephemeris.set("builtin"):
        p, v = get_body_barycentric_posvel("sun", Time(L.T0, format="jd", scale="tdb"))
    return p.xyz.to("km").value, v.xyz.to("km/s").value


def track_grid(inp, S0):
    """barycentric (X km, V km/s) grid for one track, with its D and v_r index"""
    st, _ = N.states(inp, nvr=41); st = [s for s in st if s[3] == "bound"]
    X = np.array([s[0] for s in st]) + S0[0]; V = np.array([s[1] for s in st]) + S0[1]
    return X, V, np.array([s[2] for s in st])


def kepler(X, V, dt):
    """onenight.propagate about the barycentre, stopping once Kepler's equation is solved to 1e-13 rad"""
    r0 = np.linalg.norm(X, axis=-1); v2 = (V ** 2).sum(-1); aa = 1 / (2 / r0 - v2 / GM_TOT)
    n = np.sqrt(GM_TOT / aa ** 3); rv = (X * V).sum(-1)
    ecosE0 = 1 - r0 / aa; esinE0 = rv / np.sqrt(GM_TOT * aa); e = np.hypot(ecosE0, esinE0); E0 = np.arctan2(esinE0, ecosE0)
    M = E0 - esinE0 + n * dt; k = np.floor((M + np.pi) / (2 * np.pi)); Mw = M - 2 * np.pi * k
    lo, hi = np.full_like(Mw, -np.pi), np.full_like(Mw, np.pi); E = np.where(e < 0.8, Mw, np.sign(Mw) * np.pi * 0.9)
    for _ in range(100):
        f_ = E - e * np.sin(E) - Mw
        if np.abs(f_).max() < 1e-13:
            break
        lo = np.where(f_ < 0, E, lo); hi = np.where(f_ > 0, E, hi)
        En = E - f_ / (1 - e * np.cos(E)); E = np.where((En > lo) & (En < hi), En, 0.5 * (lo + hi))
    E = E + 2 * np.pi * k; dE = E - E0
    f = 1 - aa / r0 * (1 - np.cos(dE)); g = dt - (dE - np.sin(dE)) / n
    return f[:, None] * X + g[:, None] * V


def prop(X, V, dt):
    """barycentric two-body; unbound rows come back as NaN"""
    a_inv = 2 / np.linalg.norm(X, axis=-1) - (V ** 2).sum(-1) / GM_TOT; ok = a_inv > 0; P = np.full_like(X, np.nan)
    if ok.any():
        P[ok] = kepler(X[ok], V[ok], dt[ok])
    return P


def model(X, V, tdb, Opos):
    """RA, Dec (rad) of orbits (k) at observation times (n), seen from Opos (n x 3 km); returns k x n"""
    k, n = len(X), len(tdb); dt = np.tile((tdb - L.T0) * DAY, k)
    Xr, Vr = np.repeat(X, n, 0), np.repeat(V, n, 0)
    P = prop(Xr, Vr, dt).reshape(k, n, 3); D = np.linalg.norm(P - Opos, axis=-1)
    P = prop(Xr, Vr, dt - np.nan_to_num(D.ravel()) / CKMS).reshape(k, n, 3); d = P - Opos
    return np.arctan2(d[..., 1], d[..., 0]), np.arcsin(d[..., 2] / np.linalg.norm(d, axis=-1))


def resid(ra, de, ora, ode):
    return np.concatenate([((ra - ora + np.pi) % (2 * np.pi) - np.pi) * np.cos(ode), de - ode], -1) * 206264.806


def subsample(obs):
    if len(obs) <= MAXOBS:
        return obs
    idx = np.unique(np.r_[0, len(obs) - 1, np.linspace(0, len(obs) - 1, MAXOBS - 2).round().astype(int)])
    return [obs[i] for i in idx]


G = {}


def init(bodies_tracks):
    G.update(bodies_tracks)


def one_body(des):
    try:
        return _one_body(des)
    except Exception as err:                               # noqa: BLE001 (reported per body, never fatal to the run)
        return dict(body=des, status=f"failed: {type(err).__name__}: {err}"[:300])


def _one_body(des):
    """all pairs for one body: coarse grid, then a two-body fit from the best node"""
    try:
        obs = subsample(sorted(G.get("obs", {}).get(des) or L.mpc_obs(des), key=lambda o: o["jd_utc"]))
    except Exception as err:                               # noqa: BLE001
        return dict(body=des, status=f"no MPC observations: {err}"[:200])
    if len(obs) < 2:
        return dict(body=des, status="fewer than 2 usable MPC observations")
    from astropy.time import Time
    jd = np.array([o["jd_utc"] for o in obs]); tdb = Time(jd, format="jd", scale="utc").tdb.jd
    Ob = L.sites([o["code"] for o in obs], jd) * AU; ora = np.radians([o["ra"] for o in obs]); ode = np.radians([o["dec"] for o in obs])
    sig = np.array([o["sig"] for o in obs]); out = []
    for tid in G["pairs"][des]:
        T = G["tracks"][tid]; X, V, Dg = T["grid"]
        try:
            ra, de = model(X, V, tdb, Ob)
        except ValueError:
            continue
        r = resid(ra, de, ora, ode); rms = np.sqrt(np.mean(r ** 2, 1)); j = int(np.argmin(rms))
        # six-parameter two-body fit to the body's positions and the track's three
        allt = np.r_[tdb, T["tdb"]]; allO = np.vstack([Ob, T["O"]]); allra = np.r_[ora, T["ra"]]; allde = np.r_[ode, T["de"]]
        m = len(T["ra"]); w = 1 / np.r_[sig, np.full(m, L.SIG_OURS)]; sc = np.r_[np.full(3, 1e4), np.full(3, 1e-3)]

        def f(p):
            x = p * sc; a, b = model(x[None, :3], x[None, 3:], allt, allO)
            r_ = resid(a[0], b[0], allra, allde) * np.r_[w, w]
            return np.where(np.isfinite(r_), r_, 1e9)

        def jac(p):                                        # forward differences, the 7 orbits in one call
            hh = 1e-6 * np.maximum(np.abs(p), 1.0); Pm = np.vstack([p] + [p + np.eye(6)[k] * hh[k] for k in range(6)]) * sc
            a, b = model(Pm[:, :3], Pm[:, 3:], allt, allO); r_ = resid(a, b, allra, allde) * np.r_[w, w]
            J = (r_[1:] - r_[0]) / hh[:, None]
            return np.where(np.isfinite(J), J, 0.0).T
        fit = least_squares(f, np.r_[X[j], V[j]] / sc, jac=jac, method="lm", max_nfev=200, xtol=1e-10, ftol=1e-10)
        rr = fit.fun / np.r_[w, w]; n = len(obs)
        cat = np.r_[rr[:n], rr[n + m:2 * n + m]]; ours = np.hypot(rr[n:n + m], rr[2 * n + m:])
        out.append(dict(track=tid, grid_rms_arcsec=round(float(rms[j]), 1), grid_D=round(float(Dg[j]), 2),
                        fit_cat_rms=round(float(np.sqrt(np.mean(cat ** 2))), 2), fit_ours_max=round(float(ours.max()), 3),
                        fit_state=(fit.x * sc).tolist()))
    return dict(body=des, status="ok", n_obs=len(G.get("obs", {}).get(des) or L.mpc_obs(des)), n_used=len(obs), arc_days=round(float(jd.max() - jd.min()), 1),
                first=Time(jd.min(), format="jd").iso[:10], pairs=out)


def build_bodies():
    """the catalogue screens described above; returns [{des, code, H, D_now, sep_deg, arc_d, n_obs}]"""
    import orbit_clouds as oc
    rows = []
    for c in ("tno", "cen"):
        d = json.load(open(f"{root}/work/known/sbdb_{c}.json")); rows += [dict(zip(d["fields"], r)) for r in d["data"]]
    O = json.load(open(f"{root}/results/observer.json"))["frames"]; m = np.array([f["mjd_utc"] for f in O])
    obs = np.array([np.interp(L.T0_UTC.mjd, m, [f["helio_au"][k] for f in O]) for k in range(3)])
    F = json.load(open(f"{root}/pages/field/field.json")); C0 = F["center"]; T = F["objects"]
    mags = np.array([t["mag"] for t in T]); Dt = np.array([t.get("r_par") or 40 for t in T])
    Dl = np.array([t.get("r_lo") or 10 for t in T]); Dh = np.array([t.get("r_hi") or 100 for t in T])
    run = {4: 6.3 / 60, 5: 28 / 60, 6: 2.1, 7: 9.2}; out = []
    for r in rows:
        try:
            code = int(r["condition_code"])
        except (TypeError, ValueError):
            code = 9
        if code < 4:
            continue
        try:
            e, q, i, om, w, tp, H = (float(r[k]) for k in ("e", "q", "i", "om", "w", "tp", "H"))
        except (TypeError, ValueError):
            continue
        if e >= 1:
            continue
        ra, de, D, _ = oc.apparent(np.array([[e, q, tp, om, w, i]]), L.T0, obs)
        sep = float(N.sep_deg(ra[0], de[0], *C0))
        if code <= 7 and sep > 0.6 + 3 * run[code]:
            continue
        okm = np.abs(H + 5 * np.log10(Dt * (Dt + 1)) - 0.6 - mags) <= 1.5; okd = (D[0] >= Dl / 1.6) & (D[0] <= Dh * 1.6)
        if (okm & okd).any():
            out.append(dict(des=r["pdes"], name=r["full_name"].strip(), code=code, H=H, D_now=round(float(D[0]), 2), sep_deg=round(sep, 2),
                            arc_d=float(r["data_arc"] or 0), n_obs=int(r["n_obs_used"] or 0)))
    return out


def build_tracks(S0):
    """every track with a distance profile: grid orbits, observation times (TDB), Roman (km), positions (rad)"""
    from astropy.time import Time
    inputs, objs, _ = N.load(select=lambda o: True, select_flagged=lambda c: True); tr = {}
    for inp in inputs:
        o = objs[inp["id"]]; ok = [k for k, q in enumerate(o["sky"]) if None not in q]     # stops with a position
        jd = L.T0_UTC.jd + np.array(o["taus"])[ok] / 24
        tr[inp["id"]] = dict(grid=track_grid(inp, S0), tdb=Time(jd, format="jd", scale="utc").tdb.jd, O=L.roman(jd) * AU,
                             ra=np.radians([o["sky"][k][0] for k in ok]), de=np.radians([o["sky"][k][1] for k in ok]),
                             mag=o["mag"], D=(inp["lo"], inp["D"], inp["hi"]), det=o["det"])
    return tr, inputs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bodies", default=f"{root}/work/known/rangelink_bodies.json")
    ap.add_argument("--out", default=f"{root}/work/known/rangelink_stage1.json"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--only", default=""); a = ap.parse_args()
    S0 = sun_bary(); tr, _ = build_tracks(S0)
    print(len(tr), "tracks with a distance profile;", sum(len(t["grid"][2]) for t in tr.values()), "grid orbits", flush=True)
    B = build_bodies() if not os.path.exists(a.bodies) else json.load(open(a.bodies))
    json.dump(B, open(a.bodies, "w")); B = B[:a.limit] if a.limit else B
    if a.only:
        B = [b for b in B if b["des"] in a.only.split(",")]
    pairs = {}
    for b in B:
        ids = []
        for tid, t in tr.items():
            f146 = b["H"] + 5 * math.log10(t["D"][1] * (t["D"][1] + 1)) - 0.6
            if abs(f146 - t["mag"]) <= 1.5 and t["D"][0] / 1.6 <= b["D_now"] <= t["D"][2] * 1.6:
                ids.append(tid)
        if ids:
            pairs[b["des"]] = ids
    print(len(pairs), "bodies,", sum(len(v) for v in pairs.values()), "pairs", flush=True)
    t0 = time.time(); ck = a.out + ".partial.jsonl"; res = []          # checkpoint: one line per finished body
    if os.path.exists(ck):
        for ln in open(ck):
            try:
                res.append(json.loads(ln))
            except ValueError:
                pass                                       # a line cut off by a restart
    done = {r["body"] for r in res}; todo = [d for d in pairs if d not in done]
    print(len(done), "bodies from the checkpoint,", len(todo), "to go", flush=True)
    with Pool(a.jobs, initializer=init, initargs=(dict(tracks=tr, pairs=pairs),)) as P, open(ck, "a") as fo:
        for k, r in enumerate(P.imap_unordered(one_body, todo, chunksize=4)):
            res.append(r); fo.write(json.dumps(r) + "\n"); fo.flush()
            if k % 100 == 0:
                print(k, len(todo), f"{time.time() - t0:.0f}s", flush=True)
    json.dump(dict(n_tracks=len(tr), n_bodies=len(pairs), results=res), open(a.out, "w"))
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
