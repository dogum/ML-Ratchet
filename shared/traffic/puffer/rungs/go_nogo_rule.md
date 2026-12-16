# SignalPilot go/no-go rule (written 11 Dec 2026, before reading r1's validation numbers)

The owner approved one short training round and a go/no-go (10 Dec 2026). This rule decides it.

What I had already seen when I wrote it:
- r1's numbers on its own training seeds: delay 14.3 s, tram delay 25.1 s, mean worst wait 85 s.
- A 6-episode sanity check of the baselines on validation seeds: actuated 18.3 s delay, 17.5 s tram delay, 69.5 s
  mean worst wait; January-fixed 21.5 s; hold 50.5 s.

The test: 1,024 one-hour simulated episodes on validation seeds (9000 * 1000003 + i), the same for every
controller. The actuated baseline's gap is tuned on train seeds (1000 * 1000003 + i, 128 episodes). This is not
the spec's frozen val1 bank (not built yet), and February is not read.

Go only if all three hold:
1. **Delay.** r1's delay skill against the actuated controller, 1 − D_r1 / D_actuated on per-episode mean delay, is
   at least 0.05. The spec's ladder margin is 0.01; "clearly beats" asks for 5 %.
2. **No starving.** r1's mean per-episode worst group wait is no more than 10 s above the actuated controller's.
   (The spec's 95th-percentile group wait needs per-group waits, which PufferLib's eval does not log.)
3. **Trams.** r1's mean tram delay is no more than 10 % above the actuated controller's. Zurich gives trams
   priority; a controller that buys car delay with tram delay is not one the city would run.

If 1 fails: no-go. Recommend stopping here and merging the groundwork (TrafficSim p1, the env, the checks).
If 1 holds and 2 or 3 fails: no-go for r1 as it is. Say what a reward rung would have to fix, and let the owner choose.
