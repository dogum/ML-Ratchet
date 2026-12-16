# Examples

Until the exam: three **simulated** val hours, not real data. February 2019 is read once, by the exam, and its hours
replace these afterwards. The raw Zurich data's licence (InC-NC) does not allow redistributing it, so real examples
will be aggregates or a fetch script.

One val hour per time-of-day stratum by start hour (morning 6-9 h, daytime 10-15 h, evening 16-19 h), drawn with
`numpy.random.default_rng(2026)` from that stratum's episodes in seed order, never by result
(`shared/traffic/puffer/rungs/r6_ship_rule.md`; built by `training/make_examples.py`).

Each `.npz` holds what the shipped policy saw and did every second while it drove TrafficSim for that hour: `obs`
(3,600 x 137), `mask` (3,600 x 6) and `actions` (3,600), and a JSON `meta` entry with the seed, the hour, and the
hour's outcome for SignalPilot and for actuated control (shield v3, tuned as in `rungs/val_shield3.json`) on the
same arrivals.
