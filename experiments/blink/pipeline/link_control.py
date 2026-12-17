"""Positive control and false-link rate for rangelink.py: well-observed TNOs made 'lost', with a planted track.

Usage (from experiments/blink; network to the MPC and JPL on first use, cached in work/known):
    python -I pipeline/link_control.py [--out results/link_control.json]

For each TNO or Centaur with orbit quality code 2 or better whose position on Blink's night is within 12 deg of
the field and 18-65 AU from Roman (13 bodies):
  1. Truth: JPL Horizons' barycentric positions (its own orbit, full force model) at the three stops of a Blink
     track (0, 4.86 and 10.71 h after the reference epoch), seen from Roman, plus 0.03" of Gaussian noise.
     (--truth model uses our own n-body fit to all its MPC observations instead.)
  2. A planted track there: the true distance with a parallax-fit profile chi^2 = (ln D/D_true / 0.14)^2 (the width
     of object 20's), and the true heliocentric velocity across the line of sight.
  3. Its archive cut to 28 days: the 28-day window with the most observations among those starting 2014-2021
     (and, where one exists, a second window at least two years away from the first).
  4. rangelink's search against the planted track and all 118 real tracks, magnitudes ignored. Then the n-body
     fit (link_orbits) from each two-body solution that passes rangelink's cut.
The planted track should link; the real tracks are other bodies, so every real link is a false link. The fraction
of real tracks that link per body is the false-link rate a 28-day arc gives here.
"""
import argparse, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onenight as N                                     # noqa: E402
import link_orbits as L                                  # noqa: E402
import rangelink as R                                    # noqa: E402

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
BODIES = ["15810", "556416", "2014 OJ394", "413666", "2016 NY210", "583751", "556068", "2014 JE80", "55576", "95626",
          "671593", "523712", "728216"]
TAUS = [0.0, 4.8638591067137895, 10.713084801165678]
CUT2 = dict(cat_rms=2.0, ours_max=1.0)                   # two-body cut for the n-body step (arcsec)


def horizons_vectors(des, tdb):
    """barycentric ICRF positions (au) from JPL Horizons at TDB Julian dates"""
    import urllib.parse
    q = urllib.parse.urlencode({"format": "json", "COMMAND": f"'{des};'" if des.isdigit() else f"'DES={des};'", "EPHEM_TYPE": "VECTORS",
                                "CENTER": "'500@0'", "REF_PLANE": "FRAME", "REF_SYSTEM": "ICRF", "TLIST": " ".join(f"'{t:.9f}'" for t in tdb),
                                "TLIST_TYPE": "JD", "TIME_TYPE": "TDB", "VEC_TABLE": "1", "OUT_UNITS": "AU-D", "CSV_FORMAT": "YES"})
    h = L.fetch(f"https://ssd.jpl.nasa.gov/api/horizons.api?{q}", f"{L.CACHE}/horizons_vec_{des.replace(' ', '_')}.json")["result"]
    rows = [r.split(",") for r in h.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()]
    return np.array([[float(r[2]), float(r[3]), float(r[4])] for r in rows])


def windows(obs):
    jd = np.array(sorted(o["jd_utc"] for o in obs)); y = lambda t: 2000 + (t - 2451544.5) / 365.25   # noqa: E731
    best = []
    for t in jd:
        if 2014 <= y(t) < 2022:
            best.append((int(((jd >= t) & (jd < t + 28)).sum()), t))
    best.sort(reverse=True); out = []
    for k, t in best:
        if k >= 4 and all(abs(t - u) > 730 for u in out):
            out.append(t)
        if len(out) == 2:
            break
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{root}/results/link_control.json")
    ap.add_argument("--truth", choices=["horizons", "model"], default="horizons"); a = ap.parse_args()
    from astropy.time import Time
    rng = np.random.default_rng(20261216)
    S0 = R.sun_bary(); tr, inputs = R.build_tracks(S0)
    grid_D = [D for D, _ in inputs[0]["curve"]]
    jd3 = L.T0_UTC.jd + np.array(TAUS) / 24; tdb3 = Time(jd3, format="jd", scale="utc").tdb.jd; Ro = L.roman(jd3)
    results = []
    for des in BODIES:
        full = sorted(L.mpc_obs(des), key=lambda o: o["jd_utc"])
        jd = np.array([o["jd_utc"] for o in full]); tm = Time(jd, format="jd", scale="utc").tdb.jd
        P = L.Problem(L.sites([o["code"] for o in full], jd), tm, np.array([o["ra"] for o in full]), np.array([o["dec"] for o in full]),
                      np.array([o["sig"] for o in full]))
        rec = L.sbdb(des); _, x, _ = L.oc.elements_from_sbdb(rec); truth = P.fit(L.state_from_elements(x[None])[0]).x
        T = L.Problem(Ro, tdb3, np.zeros(3), np.zeros(3), np.ones(3)); _, _, D = T.model(truth[None]); T.tau = D[0] / L.C
        ra, de, D = T.model(truth[None]); ra, de, Dt = np.degrees(ra[0]) % 360, np.degrees(de[0]), float(D[0, 0])
        if a.truth == "horizons":                         # JPL's own full-force positions at the emission times
            Pb = horizons_vectors(rec["object"]["des"], tdb3 - D[0] / L.C); d = Pb - Ro
            ra_m, de_m = ra, de; ra = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360; de = np.degrees(np.arcsin(d[:, 2] / np.linalg.norm(d, axis=1)))
            model_vs_horizons = float(np.max(np.degrees(L.oc_sep(ra, de, ra_m, de_m))) * 3600)
        else:
            model_vs_horizons = None
        ra = ra + rng.normal(0, 0.03, 3) / 3600 / np.cos(np.radians(de)); de = de + rng.normal(0, 0.03, 3) / 3600
        u, e1, e2 = N.basis(ra[0], de[0]); vh = (truth[3:] * R.AU / R.DAY) - S0[1]          # heliocentric km/s (approx.)
        inp = dict(id="planted", radec=[ra[0], de[0]], D=Dt, th=[0.0, 0.0, float(vh @ e1), float(vh @ e2)],
                   curve=[[g, (math.log(g / Dt) / 0.14) ** 2] for g in grid_D])
        tracks = dict(tr); tracks["planted"] = dict(grid=R.track_grid(inp, S0), tdb=tdb3, O=Ro * R.AU, ra=np.radians(ra), de=np.radians(de))
        for t0 in windows(full):
            cut = [o for o in full if t0 <= o["jd_utc"] < t0 + 28]; key = f"{des}@{Time(t0, format='jd').iso[:10]}"
            R.G.clear(); R.init(dict(tracks=tracks, pairs={key: list(tracks)}, obs={key: cut}))
            r = R._one_body(key)
            if r["status"] != "ok":
                results.append(dict(body=des, window=key, status=r["status"])); continue
            passed = [p for p in r["pairs"] if p["fit_cat_rms"] < CUT2["cat_rms"] and p["fit_ours_max"] < CUT2["ours_max"]]
            nb = {}
            for p in passed:
                try:
                    nb[p["track"]] = L.joint_fit(cut, tracks[p["track"]], p["fit_state"])
                except Exception as err:                       # noqa: BLE001
                    nb[p["track"]] = dict(error=str(err)[:120])
            pl = next(p for p in r["pairs"] if p["track"] == "planted")
            real_nb = {t: v for t, v in nb.items() if t != "planted" and "dchi2" in v}
            out = dict(body=des, window=key, n_obs=len(cut), D_true=round(Dt, 2), truth=a.truth,
                       model_vs_horizons_arcsec=None if model_vs_horizons is None else round(model_vs_horizons, 3),
                       planted=dict(two_body={k: v for k, v in pl.items() if k != "fit_state"}, nbody=nb.get("planted")),
                       real_tracks_tested=len(r["pairs"]) - 1, real_pass_two_body=len(passed) - (pl in passed),
                       real_nbody={str(t): v for t, v in real_nb.items()},
                       real_link_p01=sum(1 for v in real_nb.values() if v["dchi2"] < 16.8 and v["ours_max"] < 0.2),
                       real_link_nights_p01=sum(1 for v in real_nb.values() if v["dchi2_nights"] < 16.8))
            results.append(out); print(json.dumps({k: v for k, v in out.items() if k != "real_nbody"}), flush=True)
    json.dump(dict(note=__doc__.split("\n\n")[1].replace("\n", " "), cut_two_body=CUT2, results=results), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
