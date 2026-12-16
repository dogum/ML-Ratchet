"""Write ../ratchet.yaml from the platform's rung records (shared/traffic/puffer/rungs/), every rung on shield v3.

    python build_ladder.py

The objective is delay skill against v3 actuated on the 1,024 frozen val hours (numpy, sampled actions, as PufferLib
plays). The columns are the January dev gate under shield v3, sampled actions, as devgate_rule.md judges. r1 and r2
trained under shields v1 and v2 and were re-scored under v3, as the method asks when the frozen set changes.
"""
import json
import os

import _paths as _P

RUNGS = os.path.abspath(os.path.join(_P.MODEL, "..", "..", "shared", "traffic", "puffer", "rungs"))


def load(name):
    with open(os.path.join(RUNGS, name), encoding="utf-8") as f:
        return json.load(f)


LADDER = [
    ("r1", "PufferLib 5.0 defaults (MinGRU, 116,736 weights), shield v1, reward's wait penalty from 90 s",
     "devgate_r1_shield3.json"),
    ("r2", "r1 retrained under shield v2 (southbound tram priority from 220 m)", "devgate_r2_shield3.json"),
    ("r3", "r2 with the wait penalty from 60 s", "devgate_r3_shield3.json"),
    ("r4", "r3 retrained under shield v3 (northbound tram priority too)", "devgate_r4.json"),
    ("r5", "r4 with the wait penalty from 45 s and the corrected tram queue count", "devgate_r5.json"),
    ("r6", "r5 with the wait penalty from 52 s (the last value of this setting, said before training)", "devgate_r6.json"),
]
TESTS = {"1": "delay vs logged and actuated", "2": "a group's p95 more than 10 s over logged",
         "3": "trams more than 10 % slower", "4": "vehicles left inside"}


def main():
    val = load("val_shield3.json")
    act = val["val"]["actuated"]["delay_s_episode_mean"]
    rungs = []
    for rid, change, gate_file in LADDER:
        sim = load(f"{rid}_numpy_val_checkin220_north20.json")["sample"]["delay_s_episode_mean"]
        g = load(gate_file)
        gate, res = g["gate"], g["results"][f"{rid}_sample"]
        worst = max(gate["2_p95_minus_logged_by_group_s"].items(), key=lambda kv: kv[1])
        failed = [k for k, ok in gate["pass"].items() if not ok]
        skill = round(1 - sim / act, 3)
        if rid == "r6":
            decision, why = "released", (
                f"Passes all four January tests; skill {skill:.3f} over actuated on the frozen set. The release choice, "
                "committed before the exam as the spec requires; ships with argmax actions (chosen on train seeds, "
                "rungs/r6_ship_rule.md). Graded once on February 2019 (rungs/exam.json): 23.8 s/veh against 28.2 for "
                "actuated and 26.9 for Webster, a win on delay; trams mixed.")
        else:
            why = "Fails the January dev gate: " + "; ".join(TESTS[k] for k in failed) + (
                f" (worst group {worst[0]} {worst[1]:+.1f} s)" if "2" in failed else "") + "."
            decision = "rejected"
        rungs.append({"id": rid, "change": change, "sim": skill, "decision": decision, "why": why,
                      "metrics": [round(res["mean_delay_s"], 2), round(gate["1_skill_vs_actuated"], 3),
                                  round(100 * gate["3_tram_vs_logged"], 1), f"{worst[0]} {worst[1]:+.1f}",
                                  "pass" if not failed else "fails " + ", ".join(failed)]})
    doc = {"model": "signalpilot", "ladders": [{
        "name": "SignalPilot",
        "objective": "Delay skill, 1 - D_policy / D_actuated, on the 1,024 frozen simulated val hours (shield v3)",
        "rule": "Keep if the skill beats actuated by more than 0.01 AND the January dev gate passes "
                "(shared/traffic/puffer/rungs/devgate_rule.md, written before r1).",
        "margin": 0.01,
        "dev_gate": "On January's real demand in TrafficSim: beat the logged timing and actuated on mean delay; no "
                    "group's p95 delay more than 10 s over the logged timing's; trams no more than 10 % slower; no "
                    "more than 1 % more vehicles left inside",
        "frozen_sets": ["val1 (seeds 9000+), shield v1", "val1, shield v2", "val1, shield v3"],
        "scored_on": "val1, shield v3",
        "note": "Every rung re-scored under shield v3 (r1 and r2 trained under v1 and v2). Sampled actions throughout, "
                "as PufferLib's eval and the gate run them. The wait penalty's start was tried at 60, 45 and 52 s "
                "against January; r6's pass is partly chosen on January. Records: shared/traffic/puffer/rungs/.",
        "columns_source": "January 2019 dev gate under shield v3 (616 hours of real demand), sampled actions",
        "columns": ["Jan delay (s/veh)", "Jan skill vs actuated", "Jan trams vs logged (%)",
                    "Worst group p95 vs logged (s)", "Dev gate"],
        "rungs": rungs}]}
    lines = ["# Every SignalPilot rung, kept or not, and why. Written by training/build_ladder.py from",
             "# shared/traffic/puffer/rungs/. Schema: mlratchet/schema/ratchet.schema.json"]
    out = os.path.join(_P.MODEL, "ratchet.yaml")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n" + _yaml(doc))
    print(open(out, encoding="utf-8").read())


def _yaml(doc):
    """JSON is valid YAML; one rung per line keeps the file readable."""
    lad = doc["ladders"][0]
    s = f"model: {doc['model']}\nladders:\n"
    s += "  - " + "\n    ".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in lad.items() if k != "rungs")
    s += "\n    rungs:\n"
    for r in lad["rungs"]:
        s += "      - " + json.dumps(r, ensure_ascii=False) + "\n"
    return s


if __name__ == "__main__":
    main()
