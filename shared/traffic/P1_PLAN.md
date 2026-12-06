# TrafficSim physics p1: plan

Written 6 Dec 2026 after the p0 twin test failed (`README.md`, `checks/twin_january__trafficsim-physics-p0.json`;
the p0.1 and p0.2 re-runs, with loops fixed at the stop line and crossing rears followed, fail the same way).
Calibrate on January only. Keep p1 only if the twin test improves; re-run every p0 check on p1.

## Geometry (from the twin test)

1. **South leg: split cars from the tram track.** Real d6, d7 (northbound approach) and d8 (southbound exit) pulse
   about 14 times an hour, the same as the trams. p1 gives the northbound tram (sg11) its own approach lane carrying
   d6 and d7, and the southbound tram its own exit carrying d8. sg6's cars and sg3's bicycles use separate lanes
   with no loops.
2. **East approach: two stop-line lanes.** Fig. 3 draws arrows 4 and 5 side by side, as the west exit has two
   lanes. p1 tries a flare: one lane upstream of d5, two at the stop line. Needs a multi-lane loop (d5 spans the
   single section) or a short sorting zone. Test both one and two lanes against d5's occupancy (real 0.062).
3. **Lane and turn shares from January ratios.** The westbound exit is fed only by sg4 (and maybe sg5) on the
   east-west side, and only by sg2 and sg6 on the north-south side: the two sides are never green together. In
   January, with a 3 s lag, d9 sees 1,457 pulses a day after east-west greens and 328 after north-south greens; d10
   507 and 217. About 600 of d9's 2,393 daily pulses fall in neither window (vehicles clearing during intergreens),
   so the attribution needs a window, not a fixed lag. The paper's table (sg4 E->W, sg5 E->N) does not fit the
   data: d9 rises when sg5 is green too (369/h with sg1+sg4+sg5 green vs 272/h with sg1+sg4). Fit the shares; do
   not trust the table.
4. **d1** (220 m up the southbound track) gives 160 pulses a day with a 33 s median length, half of d2's 323. It is
   not a simple passage loop (perhaps a priority check-in, or on one line only). p1 leaves d1 out of the twin score
   and says why, unless its behaviour can be explained.

## Driver behaviour (the spec's p1 list)

5. **Queue discharge and start-up loss.** There are no stop-line car loops. The best evidence is the west-exit pulse
   train after an east-west green when d5 showed a queue: in January only 2,365 of 44,894 cycles (5 %) had d5
   occupied for 3 of the last 5 s of red. The exit onset rate then plateaus at about 0.25 vehicles/s on both lanes
   together from 4 s after green. That mixes in sg5 and bicycles, so it is a lower bound on saturation flow. Fit IDM
   a and T to it, and compare with the textbook 1,634 veh/h and 5.9 s start-up loss.
6. **Desired-speed spread** from upstream loop pairs: d2 -> d3 (trams, 49 m) works directly. Cars have no loop pair
   on one lane; the west-exit loops give speeds only from pulse length, which 1 s resolution blurs. Expect to fit
   trams only, and keep the car spread a prior.
7. **Bicycles.** d4 and d5 count "MPT, Bike" together. 1 s pulses cannot tell them apart. Keep the share a prior and
   test how much the twin test moves with it (0, 20, 40 %).

## Then

- Re-run the twin test on p1 (same tolerances; they do not move). If it passes, p1 is the physics for the banks.
- The undetected west approach (sg1) stays a prior in every version. The card must say so.
