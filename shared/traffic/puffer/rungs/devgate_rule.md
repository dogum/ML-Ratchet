# SignalPilot dev gate on January's real demand (rule written 11 Dec 2026, before the gate was built or run)

The spec: "Dev gate (January's real demand, in TrafficSim): beat both the logged-timing replay and the actuated
emulation on mean delay; do not worsen the 95th-percentile group wait by more than a margin stated before the first
rung." r1 has already run, so this margin is stated after r1's simulated-hour results but before any January replay.

The replay (puffer/devgate_january.py): every January day segment the twin test uses (active control only), cut to
start on a whole clock hour. Each segment's arrivals are rebuilt from that day's real loops with the twin's rules
(checks/twin_january.py rebuild, p1 options). The same arrivals then meet each controller in the same simulator:
- logged: January's real signal timings, replayed second by second, as in the twin test;
- actuated: puffer/baselines.py, gap 6 s and maxima x3, as tuned on train seeds;
- January fixed: puffer/baselines.py;
- r1: the numpy port (mingru_np.py), sampling its actions as PufferLib's eval does. Argmax is reported, not gated.
Delay is each car's and bicycle's travel time from its scheduled arrival minus its free-flow time, counted for
vehicles that arrive after the first 15 minutes of a segment and leave before it ends. Vehicles still inside at the
end are counted and reported for each controller.

r1 passes only if all four hold:
1. **Mean delay:** delay skill at least 0.01 against the logged replay and against actuated (1 - D_r1 / D_other).
2. **Group waits:** for every signal group with cars or bicycles, r1's 95th-percentile vehicle delay is no more than
   10 s above the logged replay's. (The spec's "95th-percentile group wait", measured per vehicle so that the logged
   replay, which has no call logic, is measured the same way.)
3. **Trams:** r1's mean tram delay is no more than 10 % above the logged replay's.
4. **Nothing hidden:** r1 leaves no more vehicles inside at segment ends than the logged replay plus 1 %.

Caveat stated now: the demand is rebuilt from loops that saw the real controller's queues, and the west and south
approaches have no working loop (priors). A controller that differs from the real one meets demand shaped by the
real one. This is the spec's gate, not proof for the street.
