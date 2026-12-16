# Training: SignalPilot

SignalPilot is built on the traffic platform, `shared/traffic`. The simulator, the environment, the training
launcher's config, the scoring scripts and every rung's rule and record live there, as run:

| Step | Where | Writes |
|---|---|---|
| Data gate, January/February split | `shared/traffic/trafficdata/` (`GATE.md`, `splits.json`) | committed |
| TrafficSim physics p1 and its checks | `shared/traffic/trafficsim/`, `shared/traffic/checks/` | `checks/*.json` |
| January twin test | `shared/traffic/checks/twin_january.py` | `checks/twin_january__trafficsim-physics-p1.json` |
| The env (C, PufferLib 5.0) and its checks | `shared/traffic/puffer/signalpilot/`, `checks/check_env.py` | `checks/env.json` |
| Train a rung (RTX 3080, WSL2, PufferLib `64e4570`) | `puffer/train_rung.sh <rung> [overrides]` with `signalpilot.ini`; rule first in `puffer/rungs/<rung>_rule.md` | `shared/traffic/work/puffer/<rung>/` (git-ignored) |
| Frozen set: 1,024 val hours | `puffer/score_val.py` (baselines), `puffer/score_policy.py` (numpy, sampled and argmax) | `puffer/rungs/val_shield3.json`, `<rung>_numpy_val_*.json` |
| Dev gate on January's real demand | `puffer/devgate_january.py`, rule `puffer/rungs/devgate_rule.md` | `puffer/rungs/devgate_<rung>.json` |
| Tripwire (clairvoyant reference) | `puffer/oracle.py`, rules `tripwire_rule.md`, `tripwire_r6_rule.md` | `tripwire*.json` |

Here, in this folder:
- `export_weights.py`: the PufferLib checkpoint to `../signalpilot_weights.npz`, unchanged, with a parity check
  against the platform's numpy port.
- `make_examples.py`: the demo's examples (`shared/traffic/puffer/rungs/r6_ship_rule.md`).
- `_paths.py`: this model's work folder (`../work/`, git-ignored).

The rung log, with every number, is `shared/traffic/README.md`; `../ratchet.yaml` is the ladder.
