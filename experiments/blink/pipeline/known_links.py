"""Ranked list of possible identities between Blink tracks and catalogued TNOs and Centaurs (n-body verdicts).

Usage (from experiments/blink, after rangelink.py; MPC observations cached in work/known/mpc):
    python -I pipeline/known_links.py [--stage1 work/known/rangelink_stage1.json] [--out results/known_links.json]

Every pair whose two-body fit in rangelink.py came within 2" rms of the body's observations and 1" of our three
positions is refitted with link_orbits.joint_fit (n-body, DE440s, all of the body's MPC observations). The
verdict uses the night-binned test (link_orbits.nightly), because positions from one night are often reduced
together; it was calibrated on planted tracks (link_control.py, results/link_control.json):
  link       night-binned Delta chi^2 below 16.8 (p > 0.01 on 6 dof) and every one of our positions within 0.2"
  tension    Delta chi^2 16.8-36 (p 1e-4 to 0.01)
  rejected   otherwise
A link from a body seen on 3 nights or fewer is marked weak. In the control, one-night arcs linked to 1, 5 and
11 real tracks (other bodies) by chance; arcs of 2 or 3 nights linked to none in 11 trials, too few to rely on. The predicted F146 is V - 0.6 from the body's H (JPL), at the fit's distances,
phase ignored; a difference of more than 1.5 mag is noted, not used.
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool

from scipy.stats import chi2 as chi2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import link_orbits as L                                  # noqa: E402
import rangelink as R                                    # noqa: E402

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, ".."))
CUT2 = dict(cat_rms=2.0, ours_max=1.0)
G = {}


def init(g):
    G.update(g)


def verdict(r):
    if r["dchi2_nights"] < 16.8 and r["ours_max"] < 0.2:
        return "link"
    return "tension" if r["dchi2_nights"] < 36.0 else "rejected"


def one(job):
    des, p = job; t = G["tracks"][p["track"]]; b = G["bodies"][des]
    try:
        obs = sorted(L.mpc_obs(des), key=lambda o: o["jd_utc"]); r = L.joint_fit(obs, t, p["fit_state"])
    except Exception as err:                               # noqa: BLE001
        return dict(body=des, track=p["track"], status=f"failed: {type(err).__name__}: {err}"[:200])
    D = r.pop("D_track", None)
    f146 = None if D is None else round(b["H"] + 5 * math.log10(D[0] * D[1]) - 0.6, 2)
    return dict(body=des, name=b["name"], code=b["code"], H=b["H"], n_obs=len(obs), track=p["track"], det=t["det"],
                track_F146=t["mag"], F146_pred=f146, mag_diff=None if f146 is None else round(t["mag"] - f146, 2),
                two_body=dict(cat_rms=p["fit_cat_rms"], ours_max=p["fit_ours_max"]),
                p_nights=float(f"{chi2d.sf(max(r['dchi2_nights'], 0), 6):.3g}"), verdict=verdict(r), weak=r["n_nights"] <= 3, **r)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage1", default=f"{root}/work/known/rangelink_stage1.json")
    ap.add_argument("--out", default=f"{root}/results/known_links.json"); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args()
    st = json.load(open(a.stage1)); bodies = {b["des"]: b for b in json.load(open(f"{root}/work/known/rangelink_bodies.json"))}
    jobs = [(r["body"], p) for r in st["results"] if r.get("status") == "ok" for p in r["pairs"]
            if p["fit_cat_rms"] < CUT2["cat_rms"] and p["fit_ours_max"] < CUT2["ours_max"]]
    status = {}
    for r in st["results"]:
        k = r.get("status", "?").split(":")[0]; status[k] = status.get(k, 0) + 1
    n_pairs = sum(len(r.get("pairs", [])) for r in st["results"])
    print(len(jobs), "pairs for the n-body step, of", n_pairs, flush=True)
    tr, _ = R.build_tracks(R.sun_bary()); t0 = time.time(); out = []
    with Pool(a.jobs, initializer=init, initargs=(dict(tracks=tr, bodies=bodies),)) as P:
        for k, r in enumerate(P.imap_unordered(one, jobs, chunksize=1)):
            out.append(r)
            if k % 25 == 0:
                print(k, len(jobs), f"{time.time() - t0:.0f}s", flush=True)
    order = {"link": 0, "tension": 1, "rejected": 2}
    out.sort(key=lambda r: (order.get(r.get("verdict"), 3), r.get("weak", True), r.get("dchi2_nights", 1e9)))
    summary = dict(bodies_searched=st["n_bodies"], body_status=status, pairs_two_body=n_pairs, pairs_n_body=len(jobs),
                   links=sum(r.get("verdict") == "link" for r in out), links_strong=sum(r.get("verdict") == "link" and not r["weak"] for r in out),
                   tension=sum(r.get("verdict") == "tension" for r in out))
    json.dump(dict(note=__doc__.split("\n\n")[1].replace("\n", " "), summary=summary, pairs=out), open(a.out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
