# Shield v2: southbound tram priority (written 11 Dec 2026, before any run with it)

The spec: "the shield enforces tram priority as the real controller does". The env's shield (v1) only capped a
calling tram's wait at 90 s. The January dev gate found r1 holding southbound trams (33.9 s against 24.5 s for the
logged timing), so v1 falls short of the spec. This is an env fix, not a training rung.

What v2 does, fixed before it runs:
- A southbound tram (sg12's movement) within 220 m of its stop line checks in. 220 m is loop d1's position, where
  the real controller first sees it; it is not tuned.
- While one is checked in, the shield keeps a stage that serves its group, or asks for the serving stage that serves
  the most other called groups. That request passes the same transition check as every other request.
- The max-wait rule still comes first, so no group waits past its cap for a tram.
- Northbound trams are unchanged: they stand at a platform over their loop while they call.
- `tram_checkin_m = 0` turns it off: that is r1's env, and every record made before v2 used it.

How it is scored:
- The baselines are re-tuned under v2 on train seeds as before (`score_val.py --tram-checkin 220`); nothing is tuned
  on January or the val hours.
- r1 is scored under v2 on the val hours and on January with the dev gate's rule unchanged (`devgate_rule.md`).
  r1 never trained with v2, so this is a diagnostic: it says how much of r1's tram failure the shield removes and
  what it costs in delay. It is not r1's verdict; that stays the v1 record (`devgate_r1.json`, fail).
- The south-car failure (sg6, no loop) is not the shield's job and is expected to remain.
