"""Can one orbit fit a catalogued body's observations and a Blink track? An n-body linkage fit.

Usage (from experiments/blink; network to data.minorplanetcenter.net and ssd-api.jpl.nasa.gov):
    python -I pipeline/link_orbits.py --body "2020 KO54" --tracks 1,23 [--out results/links/2020_KO54.json]
    python -I pipeline/link_orbits.py --check "2010 RF43"     # fit a well-observed body, compare with Horizons

Model:
  * Parameters: the body's barycentric position and velocity (ICRS, au, au/day) at Blink's reference epoch,
    2026-09-30T17:24:54.276 UTC.
  * Forces: REBOUND, IAS15, Sun plus Jupiter, Saturn, Uranus and Neptune; the inner planets' masses are added to the
    Sun, placed at their common barycentre. Planet and Earth states come from JPL's DE440s
    (work/ephem/de440s.bsp, from ssd.jpl.nasa.gov, read with jplephem 2.22); without it, from ERFA's analytic
    theories, which put Neptune 110,000 km off.
  * Observations: the MPC's OBS80 records (satellite, radar and roving lines dropped), with each site's position
    from the MPC's observatory table and Earth from ERFA epv00; our three Roman positions (F146, F106, F158
    stacks), with Roman's barycentric position from the frames' ephemeris (results/observer.json).
    Positions are astrometric: the body where it was when the light left it, minus the observer, no aberration.
  * Weights: MPC positions 0.15" (2010 and later), 0.3" (2000-2009), 0.6" (1990s), 1.0" before; ours 0.05"
    (centroids 0.003-0.006"; the rest allows for the WCS). No outlier rejection, no debiasing.
  * Fit: Levenberg-Marquardt (scipy least_squares), started from the cloud sample nearest the track (orbit_clouds),
    then once more with light time from the fitted orbit.
A link is plausible when the joint fit's residuals on our three positions are at the noise and the catalogue
observations fit no worse than alone: Delta chi^2 (joint minus catalogue-only) has 6 more data and 0 more
parameters, so it is compared with chi^2 on 6 degrees of freedom. A short catalogue arc can let many tracks link;
the output says how many did.
"""
import argparse, json, math, os, sys, time, urllib.parse, urllib.request, warnings

import numpy as np
import rebound
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orbit_clouds as oc                                # noqa: E402

warnings.filterwarnings("ignore")
from astropy.utils import iers                           # noqa: E402
iers.conf.auto_download = False; iers.conf.iers_degraded_accuracy = "ignore"
from astropy.time import Time                            # noqa: E402
from astropy.coordinates import EarthLocation, get_body_barycentric_posvel, solar_system_ephemeris   # noqa: E402
import astropy.units as u                                # noqa: E402

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
CACHE = f"{root}/work/known"; os.makedirs(f"{CACHE}/mpc", exist_ok=True)
AU_KM, C = 1.495978707e8, 173.1446326846693
GM = dict(sun=2.9591220828559115e-4, jupiter=2.825345909524226e-07, saturn=8.459715185680659e-08,
          uranus=1.292024916781969e-08, neptune=1.524358900784276e-08,
          mercury=4.912480450364760e-11, venus=7.243452486162703e-10, earth=8.887692446707102e-10, mars=9.549548695550771e-11)
T0_UTC = Time(61313.725628, format="mjd", scale="utc"); T0 = T0_UTC.tdb.jd
SIG_OURS = 0.05
EPH = f"{root}/work/ephem/de440s.bsp"                  # JPL DE440s (jplephem); ERFA's analytic theories if absent
EPH = EPH if os.path.exists(EPH) else "builtin"


def fetch(url, path, data=None):
    if not os.path.exists(path):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="GET" if data else None)
        for k in range(5):                                  # the MPC resets a connection now and then
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    body = r.read()
                break
            except OSError:
                if k == 4:
                    raise
                time.sleep(3 * (k + 1))
        open(path, "wb").write(body); time.sleep(0.3)
    return json.load(open(path))


def mpc_obs(desig):
    d = fetch("https://data.minorplanetcenter.net/api/get-obs", f"{CACHE}/mpc/{desig.replace(' ', '_')}.json",
              json.dumps({"desigs": [desig], "output_format": ["OBS80"]}).encode())
    rows = []
    for ln in d[0]["OBS80"].splitlines():
        if len(ln) < 80 or ln[14] in "SsRrVvXx":
            continue
        y, mo, dd = int(ln[15:19]), int(ln[20:22]), float(ln[23:32])
        t = Time(f"{y:04d}-{mo:02d}-01", scale="utc").jd + dd - 1
        h, m_, s = (float(v) for v in ln[32:44].split()); ra = 15 * (h + m_ / 60 + s / 3600)
        sg = -1 if ln[44] == "-" else 1; dg, dm, ds = (float(v) for v in ln[45:56].split()); de = sg * (dg + dm / 60 + ds / 3600)
        sig = 0.15 if y >= 2010 else 0.3 if y >= 2000 else 0.6 if y >= 1990 else 1.0
        if ln[14] in "PA ":                                 # photographic plates, or no note: old
            sig = max(sig, 1.0) if y < 1990 else sig
        rows.append(dict(jd_utc=t, ra=ra, dec=de, sig=sig, code=ln[77:80], mag=ln[65:70].strip(), band=ln[70]))
    return rows


def sites(codes, jd_utc):
    tab = fetch("https://data.minorplanetcenter.net/api/obscodes", f"{CACHE}/mpc/obscodes.json", b"{}")
    t = Time(jd_utc, format="jd", scale="utc")
    with solar_system_ephemeris.set(EPH):
        E = get_body_barycentric_posvel("earth", t)[0].xyz.to(u.au).value.T
    out = np.zeros_like(E)
    for c in set(codes):
        o = tab[c]; k = np.array([cc == c for cc in codes])
        if o.get("rhocosphi") in (None, "", "0.000000") and o.get("rhosinphi") in (None, "", "0.000000"):
            continue                                         # geocentre (500) or unknown: Earth's centre
        lon = math.radians(float(o["longitude"])); R = 6378.137
        loc = EarthLocation.from_geocentric(float(o["rhocosphi"]) * R * math.cos(lon), float(o["rhocosphi"]) * R * math.sin(lon),
                                            float(o["rhosinphi"]) * R, unit=u.km)
        g = loc.get_gcrs_posvel(t[k])[0].xyz.to(u.au).value.T; out[k] = g
    return E + out


def roman(jd_utc):
    O = json.load(open(f"{root}/results/observer.json"))["frames"]; m = np.array([f["mjd_utc"] for f in O]) + 2400000.5
    return np.array([[np.interp(t, m, [f["bary_km"][k] for f in O]) / AU_KM for k in range(3)] for t in jd_utc])


def planets():
    t = Time(T0, format="jd", scale="tdb"); st = {}
    with solar_system_ephemeris.set(EPH):
        for b in GM:
            p, v = get_body_barycentric_posvel(b, t); st[b] = (p.xyz.to(u.au).value, v.xyz.to(u.au / u.day).value)
    inner = ["sun", "mercury", "venus", "earth", "mars"]; m = sum(GM[b] for b in inner)
    P = sum(GM[b] * st[b][0] for b in inner) / m; V = sum(GM[b] * st[b][1] for b in inner) / m
    return [(m, P, V)] + [(GM[b], *st[b]) for b in ("jupiter", "saturn", "uranus", "neptune")]


PL = None


def positions(X, t_emit):
    """barycentric positions at TDB times t_emit for state rows X (k x 6) at T0; test particles, one integration"""
    global PL
    PL = PL or planets(); out = np.zeros((len(X), len(t_emit), 3))
    for sgn in (-1, 1):
        idx = [i for i in np.argsort(t_emit * sgn) if (t_emit[i] - T0) * sgn >= 0]
        if not idx:
            continue
        sim = rebound.Simulation(); sim.G = 1.0; sim.integrator = "ias15"
        for m, p, v in PL:
            sim.add(m=m, x=p[0], y=p[1], z=p[2], vx=v[0], vy=v[1], vz=v[2])
        for x in X:
            sim.add(m=0, x=x[0], y=x[1], z=x[2], vx=x[3], vy=x[4], vz=x[5])
        sim.N_active = len(PL); sim.t = 0.0
        for i in idx:
            sim.integrate(t_emit[i] - T0, exact_finish_time=1)
            for j in range(len(X)):
                pj = sim.particles[len(PL) + j]; out[j, i] = (pj.x, pj.y, pj.z)
    return out


class Problem:
    def __init__(self, obs_pos, t_tdb, ra, dec, sig):
        self.O, self.t, self.ra, self.dec, self.sig = obs_pos, t_tdb, np.radians(ra), np.radians(dec), sig
        self.tau = np.zeros(len(t_tdb))

    def model(self, X):
        P = positions(X, self.t - self.tau)
        d = P - self.O; D = np.linalg.norm(d, axis=-1)
        return np.arctan2(d[..., 1], d[..., 0]), np.arcsin(d[..., 2] / D), D

    def resid(self, x):
        ra, de, _ = self.model(x[None]); ra, de = ra[0], de[0]
        dra = ((ra - self.ra + np.pi) % (2 * np.pi) - np.pi) * np.cos(self.dec) * 206264.806; dde = (de - self.dec) * 206264.806
        return np.concatenate([dra / self.sig, dde / self.sig])

    def jac(self, x):                                     # finite differences, all perturbed copies in one integration
        h = np.array([1e-7, 1e-7, 1e-7, 1e-9, 1e-9, 1e-9]) * max(1.0, np.linalg.norm(x[:3]))
        X = np.vstack([x] + [x + np.eye(6)[k] * h[k] for k in range(6)])
        ra, de, _ = self.model(X)
        r = [np.concatenate([((ra[k] - self.ra + np.pi) % (2 * np.pi) - np.pi) * np.cos(self.dec), de[k] - self.dec]) * 206264.806
             for k in range(7)]
        return np.stack([(r[k + 1] - r[0]) / h[k] for k in range(6)], 1) / np.concatenate([self.sig, self.sig])[:, None]

    def fit(self, x0):
        for _ in range(2):                                # light time from the current orbit, then once more
            _, _, D = self.model(x0[None]); self.tau = D[0] / C
            r = least_squares(self.resid, x0, jac=self.jac, method="lm", xtol=1e-12, ftol=1e-12, max_nfev=200); x0 = r.x
        return r


def nightly(jd_utc, f_alone, f_joint, sig, m):
    """Night-binned test. Positions from one night are often reduced together (shift-and-stack, a per-night fit),
    so their errors are not independent. Residuals (arcsec) are averaged per night and per coordinate; the
    per-night error comes from the catalogue-only fit's night means (sum of squares over 2 x nights - 6), at
    least 0.03"; 0.1" when there are 3 nights or fewer. Returns the night-binned
    Delta chi^2 (catalogue part, joint minus alone, plus our m positions at SIG_OURS) and its pieces.
    f_alone: 2n normalised residuals; f_joint: 2(n+m), ours after the catalogue in each coordinate."""
    n = len(jd_utc); night = np.floor(np.asarray(jd_utc) - 0.5 + 0.3).astype(int)     # civil nights, any longitude
    a = f_alone * np.r_[sig, sig]; j = f_joint * np.r_[sig, np.full(m, SIG_OURS), sig, np.full(m, SIG_OURS)]
    ja = np.r_[j[:n], j[n + m:2 * n + m]]; ours = np.r_[j[n:n + m], j[2 * n + m:]]
    nights = np.unique(night); A, J = [], []
    for c in range(2):
        for nt in nights:
            k = np.where(night == nt)[0]; A.append(a[c * n + k].mean()); J.append(ja[c * n + k].mean())
    A, J = np.array(A), np.array(J); dof = len(A) - 6
    sn = max(0.03, float(np.sqrt(np.sum(A ** 2) / dof))) if dof > 0 else 0.1   # too few nights to tell: 0.1"
    d = float(np.sum(J ** 2 - A ** 2) / sn ** 2 + np.sum((ours / SIG_OURS) ** 2))
    return dict(n_nights=len(nights), sigma_night=round(sn, 3), dchi2_nights=round(d, 2),
                night_rms_alone=round(float(np.sqrt(np.mean(A ** 2))), 3), night_rms_joint=round(float(np.sqrt(np.mean(J ** 2))), 3))


def joint_fit(obs, tr, x0_km):
    """n-body fits of a body's observations alone and jointly with a track's positions (tr: O km, tdb, ra and de in
    radians, as rangelink.build_tracks gives them); x0: barycentric km, km/s at T0 (rangelink's two-body fit)"""
    from astropy.time import Time
    jd = np.array([o["jd_utc"] for o in obs]); tm = Time(jd, format="jd", scale="utc").tdb.jd
    Om = sites([o["code"] for o in obs], jd); sg = np.array([o["sig"] for o in obs])
    ra = np.array([o["ra"] for o in obs]); de = np.array([o["dec"] for o in obs])
    x0 = np.r_[np.array(x0_km[:3]) / AU_KM, np.array(x0_km[3:]) * 86400.0 / AU_KM]
    J = Problem(np.vstack([Om, tr["O"] / AU_KM]), np.r_[tm, tr["tdb"]], np.r_[ra, np.degrees(tr["ra"])], np.r_[de, np.degrees(tr["de"])],
                  np.r_[sg, np.full(len(tr["ra"]), SIG_OURS)])
    rj = J.fit(x0); A = Problem(Om, tm, ra, de, sg); ra_ = A.fit(rj.x)
    n, m = len(obs), len(tr["ra"]); f = rj.fun
    ours = np.hypot(f[n:n + m], f[2 * n + m:]) * SIG_OURS
    _, _, Dj = J.model(rj.x[None]); rh = float(np.linalg.norm(positions(rj.x[None], np.array([T0]))[0, 0] - planets()[0][1]))
    return dict(**nightly(jd, ra_.fun, f, sg, m), D_track=[float(Dj[0, n]), rh], a_e_i=[round(v, 4) for v in elements_bary(rj.x)], chi2=round(float(np.sum(f ** 2)), 2), chi2_alone=round(float(np.sum(ra_.fun ** 2)), 2),
                dchi2=round(float(np.sum(f ** 2) - np.sum(ra_.fun ** 2)), 2), ours_max=round(float(ours.max()), 3),
                cat_rms=round(float(np.sqrt(np.mean((np.r_[f[:n], f[n + m:2 * n + m]] * np.r_[sg, sg]) ** 2))), 3))


def state_from_elements(X):
    """two-body barycentric-ish state at T0 (heliocentric two-body plus the Sun's barycentric offset): a start only"""
    h = 1e-3; P0 = oc.state(X, T0); P1 = oc.state(X, T0 + h); V = (P1 - oc.state(X, T0 - h)) / (2 * h)
    sun = planets()[0]
    return np.hstack([P0 + sun[1], V + sun[2]])


def sbdb(desig):
    q = urllib.parse.urlencode({"sstr": desig, "cov": "mat", "full-prec": "1", "phys-par": "1"})
    return fetch(f"https://ssd-api.jpl.nasa.gov/sbdb.api?{q}", f"{CACHE}/sbdb/{desig.replace(' ', '_').replace('/', '_')}.json")


def track_obs(tid):
    F = json.load(open(f"{root}/pages/field/field.json")); o = next(o for o in F["objects"] + F.get("prograde", []) if o["id"] == tid)
    jd = T0_UTC.jd + np.array(o["taus"]) / 24
    return o, jd, np.array([p[0] for p in o["sky"]]), np.array([p[1] for p in o["sky"]])


def run_body(desig, tids, n_cloud, seed):
    obs = mpc_obs(desig); jd = np.array([o["jd_utc"] for o in obs])
    Om = sites([o["code"] for o in obs], jd); tm = Time(jd, format="jd", scale="utc").tdb.jd
    ra = np.array([o["ra"] for o in obs]); de = np.array([o["dec"] for o in obs]); sg = np.array([o["sig"] for o in obs])
    rec = sbdb(desig); _, x, Cm = oc.elements_from_sbdb(rec); code = int(rec["orbit"].get("condition_code") or 9)
    H = next((float(p["value"]) for p in rec.get("phys_par", []) if p["name"] == "H"), None)
    alone = Problem(Om, tm, ra, de, sg); ra_ = alone.fit(state_from_elements(x[None])[0])
    c_alone = float(np.sum(ra_.fun ** 2))
    res = dict(body=desig, code=code, H=H, n_obs=len(obs), arc_days=round(float(jd.max() - jd.min()), 1),
               first=Time(jd.min(), format="jd").iso[:10], last=Time(jd.max(), format="jd").iso[:10],
               catalogue_only=dict(chi2=round(c_alone, 2), dof=2 * len(obs) - 6, rms_arcsec=round(float(np.sqrt(np.mean((ra_.fun * np.r_[sg, sg]) ** 2))), 3)),
               links=[])
    _, _, D0 = alone.model(ra_.x[None]); pr = Problem(roman([T0_UTC.jd]), np.array([T0]), np.zeros(1), np.zeros(1), np.ones(1))
    pr.tau = np.array([0.0]); r0, d0, Dn = pr.model(ra_.x[None])
    res["catalogue_only"]["predicted_t0"] = dict(ra=round(float(np.degrees(r0[0, 0]) % 360), 5), dec=round(float(np.degrees(d0[0, 0])), 5), D_au=round(float(Dn[0, 0]), 3))
    rng = np.random.default_rng(seed); S, _ = oc.sample(x, Cm * (16.0 if code >= 8 else 1.0), n_cloud, rng)
    Ro = None
    for tid in tids:
        o, tj, tra, tde = track_obs(tid)
        if Ro is None:
            Ro = roman(tj)
        rc, dc, Dc, _ = oc.apparent(S, T0, roman([T0_UTC.jd])[0] - planets()[0][1], None)
        k = int(np.argmin(oc_sep(rc, dc, tra[0], tde[0])))
        starts = [state_from_elements(S[k:k + 1])[0], ra_.x]
        best = None
        for x0 in starts:
            P = Problem(np.vstack([Om, Ro]), np.r_[tm, Time(tj, format="jd", scale="utc").tdb.jd], np.r_[ra, tra], np.r_[de, tde],
                        np.r_[sg, np.full(3, SIG_OURS)])
            try:
                r = P.fit(x0)
            except Exception as err:                       # noqa: BLE001 (a diverging start is reported, not fatal)
                print("  start failed:", err); continue
            if best is None or r.cost < best[0].cost:
                best = (r, P)
        r, P = best; n = len(obs); f = r.fun
        ours = np.hypot(f[n:n + 3] * SIG_OURS, f[2 * n + 3:2 * n + 6] * SIG_OURS)
        cat = np.r_[f[:n], f[n + 3:2 * n + 3]]; dchi = float(np.sum(f ** 2) - c_alone)
        _, _, Dl = P.model(r.x[None]); Vp = None
        if H is not None:
            rh = np.linalg.norm(positions(r.x[None], np.array([T0]))[0, 0] - planets()[0][1]); Vp = round(H + 5 * math.log10(rh * Dl[0, -2]), 2)
        a_, e_, i_ = elements_bary(r.x)
        L = dict(track=tid, det=o["det"], track_F146=o.get("mag"), track_D=[o.get("r_lo"), o.get("r_par"), o.get("r_hi")],
                 chi2=round(float(np.sum(f ** 2)), 2), dchi2=round(dchi, 2), p_6dof=float(f"{chi2d.sf(max(dchi, 0), 6):.3g}"),
                 ours_resid_arcsec=[round(float(v), 3) for v in ours], catalogue_rms_arcsec=round(float(np.sqrt(np.mean((cat * np.r_[sg, sg]) ** 2))), 3),
                 D_au=round(float(Dl[0, -2]), 3), V_pred=Vp, a=round(a_, 3), e=round(e_, 4), i=round(i_, 3), nfev=int(r.nfev))
        L.update(nightly(jd, ra_.fun, f, sg, 3)); L["p_nights_6dof"] = float(f"{chi2d.sf(max(L['dchi2_nights'], 0), 6):.3g}")
        res["links"].append(L); print(json.dumps(L), flush=True)
    return res


def oc_sep(ra1, de1, ra2, de2):
    r1, d1, r2, d2 = map(np.radians, (ra1, de1, ra2, de2))
    return np.arccos(np.clip(np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2), -1, 1))


def elements_bary(x):
    """barycentric osculating a, e, i (ecliptic) at T0, for reporting"""
    mu = sum(m for m, _, _ in PL); E = np.array([[1, 0, 0], [0, math.cos(oc.EPS), math.sin(oc.EPS)], [0, -math.sin(oc.EPS), math.cos(oc.EPS)]])
    r, v = E @ x[:3], E @ x[3:]; h = np.cross(r, v); R = np.linalg.norm(r)
    a = 1 / (2 / R - v @ v / mu); e = np.linalg.norm(np.cross(v, h) / mu - r / R)
    return float(a), float(e), float(math.degrees(math.acos(h[2] / np.linalg.norm(h))))


def check(desig):
    """fit a well-observed body's MPC observations, predict its geocentric position at T0, compare with Horizons"""
    obs = mpc_obs(desig); jd = np.array([o["jd_utc"] for o in obs])
    Om = sites([o["code"] for o in obs], jd); tm = Time(jd, format="jd", scale="utc").tdb.jd
    rec = sbdb(desig); _, x, _ = oc.elements_from_sbdb(rec)
    P = Problem(Om, tm, np.array([o["ra"] for o in obs]), np.array([o["dec"] for o in obs]), np.array([o["sig"] for o in obs]))
    r = P.fit(state_from_elements(x[None])[0]); sg = np.r_[P.sig, P.sig]
    with solar_system_ephemeris.set(EPH):
        E = get_body_barycentric_posvel("earth", T0_UTC)[0].xyz.to(u.au).value
    G = Problem(E[None], np.array([T0]), np.zeros(1), np.zeros(1), np.ones(1)); _, _, D = G.model(r.x[None]); G.tau = D[0] / C
    ra, de, D = G.model(r.x[None]); ra, de = float(np.degrees(ra[0, 0]) % 360), float(np.degrees(de[0, 0]))
    q = urllib.parse.urlencode({"format": "json", "COMMAND": (f"'{rec['object']['des']};'" if rec["object"]["des"].isdigit() else f"'DES={rec['object']['des']};'"), "EPHEM_TYPE": "OBSERVER", "CENTER": "'500@399'",
                                "TLIST": f"'{T0_UTC.jd:.8f}'", "TLIST_TYPE": "JD", "TIME_TYPE": "UT", "QUANTITIES": "'1'", "ANG_FORMAT": "DEG", "EXTRA_PREC": "YES"})
    h = fetch(f"https://ssd.jpl.nasa.gov/api/horizons.api?{q}", f"{CACHE}/horizons_{desig.replace(' ', '_')}.json")["result"]
    line = h.split("$$SOE")[1].split("$$EOE")[0].strip().split()
    hra, hde = float(line[-2]), float(line[-1])
    sep = float(np.degrees(oc_sep(ra, de, hra, hde))) * 3600
    out = dict(body=desig, n_obs=len(obs), arc_days=round(float(jd.max() - jd.min()), 1), rms_arcsec=round(float(np.sqrt(np.mean((r.fun * sg) ** 2))), 3),
               chi2_per_dof=round(float(np.sum(r.fun ** 2)) / (2 * len(obs) - 6), 2), predicted=[round(ra, 6), round(de, 6)], horizons=[hra, hde],
               difference_arcsec=round(sep, 3), D_au=round(float(D[0, 0]), 3))
    print(json.dumps(out)); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--body"); ap.add_argument("--tracks", default="")
    ap.add_argument("--check"); ap.add_argument("--out"); ap.add_argument("--n", type=int, default=200000); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.check:
        res = check(a.check)
    else:
        res = run_body(a.body, [int(t) for t in a.tracks.split(",") if t], a.n, a.seed)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
