# Examples

Three **simulated** val hours, not real data. The exam has run (16 Dec 2026, on February 2019), but its hours are not
here. The raw Zurich data's licence (InC-NC) does not allow redistributing it, and an exam hour's observations are
rebuilt from those rows. Real exam examples would need a script that rebuilds them from the fetched data on your own
machine. That script is not written yet.

One val hour per time-of-day stratum by start hour (morning 6-9 h, daytime 10-15 h, evening 16-19 h), drawn with
`numpy.random.default_rng(2026)` from that stratum's episodes in seed order, never by result
(`shared/traffic/puffer/rungs/r6_ship_rule.md`; built by `training/make_examples.py`).

Each `.npz` holds what the shipped policy saw and did every second while it drove TrafficSim for that hour: `obs`
(3,600 x 137), `mask` (3,600 x 6) and `actions` (3,600), and a JSON `meta` entry with the seed, the hour, and the
hour's outcome for SignalPilot and for actuated control (shield v3, tuned as in `rungs/val_shield3.json`) on the
same arrivals.
