# SignalPilot data gate (Step 0)

Run 6 Dec 2026, before any simulator code, from January 2019 only. The spec is `docs/signalpilot-spec.md`.
Scripts: `fetch.py`, `zurich.py`, `infer_site.py`. Outputs: `site_zurich.json`, `splits.json`.

**Result: the gate passes for Zurich.** All five items hold. Three findings change the plan, and the owner should
read them first:

1. **The licence forbids redistribution.** Raw data stays out of git and off the site. The "Run the lights"
   instrument cannot replay a raw Zurich morning without the authors' permission.
2. **Two of the four car approaches have no working detector.** The west approach (sg1, the main eastbound
   movement) has none at all. The south approach's loops (d6, d7) see trams, not cars. Their demand in the twin test
   and the exam comes from a prior, not from February's real traffic.
3. **No out-of-site exam.** Hamburg is a single 31.5 GB zip with no detector positions. Brockton has no
   phase/detector assignments.

## The data

- Four CSVs, 1 s rows: `time`, `d1`-`d10` (loop occupancy 0/1), `sg1`-`sg12` (signal state).
- January: 2,657,978 rows, 1 Jan 05:37:15 to 31 Jan 23:59:57, 185 s missing (one gap). February: 2,418,444 rows,
  28 days, 325 s missing (one gap, 15/16 Feb at midnight). The article says the last February file has 12 days; it
  has 13 (16-28 Feb).
- **Undocumented signal code 8.** Besides 0 (red, red-amber or amber) and 1 (green), every vehicle and pedestrian
  group shows 8 on all 30 January nights from 01:00 to 05:00 (median 14,372 s), and once for 1,571 s on 15 Jan from
  13:39. Trams never show it. We read 8 as "signals off" (night flashing amber) and simulate only active control:
  83.7 % of January rows, 25.8 days.
- Times are local (CET). The paper does not say; the nightly switch-off at 01:00-05:00 and the 15-16 h detector peak
  fit local time.

## Item 1. Licence: recorded (pass)

"In Copyright - Non-Commercial Use Permitted" (InC-NC 1.0), from the ETH item record. No right to redistribute.
`fetch.py` downloads the 19.4 MB zip and checks the published md5. Details in `SOURCES.md`.

## Item 2. Stage table and intergreens from January: inferred (pass)

**Conflicts.** Two groups conflict if they were green together for less than 1 % of the smaller group's January
green time. The rule was written before the counts were read. Ten conflicting pairs did share a few green seconds
(1 to 163 s in a month, against 125,000 to 1,155,000 green seconds per group). They are logged as glitches in
`glitch_overlap_s`.

**Stages** are the maximal sets of compatible groups. There are five:

| Stage | Groups | What runs | Share of active time with only these groups green |
|---|---|---|---|
| EW | 1, 4, 5, 8, 10 | East-west cars and bikes, pedestrians on the north and south legs | 49.7 % |
| NS | 2, 3, 6, 7, 9, 11 | North and south approaches, northbound tram, pedestrians on the west and east legs | 36.3 % |
| Tram S | 7, 9, 11, 12 | Southbound tram (and northbound), pedestrians west and east | 20.8 % |
| Ped | 8, 9, 10 | Pedestrians only | 24.0 % |
| Tram S' | 8, 9, 12 | Southbound tram with pedestrians north and east | 6.7 % |

The shares overlap because pedestrian-only seconds fit several stages. 4.0 % of active seconds have no group green at all
(intergreens). The real controller serves every vehicle and pedestrian group every cycle: 1,742-1,743 greens per
active day each. The east-west onset-to-onset cycle is 45 s (5th percentile), 48 s (median) and 63 s (95th).
Trams get 386 (sg11) and 346 (sg12) greens per active day.

**Intergreens.** For each conflicting pair i -> j: the time from the end of green of i to the start of green of j,
over every transition within 120 s. The design value is the smallest gap seen in at least max(20, 0.1 % of n)
transitions; rarer, shorter gaps are glitches. Each pair has about 44,860 transitions (8,900-22,800 for trams), and
0 to 34 of them per pair fall below the design value. The value includes the 3 s amber, which the data codes as red.
Selected vehicle values (all 70 pairs are in `site_zurich.json`):

| From -> to | s | From -> to | s |
|---|---|---|---|
| 1 -> 2 | 7 | 2 -> 1 | 15 |
| 1 -> 6 | 8 | 6 -> 1 | 15 |
| 4 -> 2 | 5 | 2 -> 4 | 17 |
| 5 -> 6 | 10 | 6 -> 5 | 14 |
| 7 (ped) -> 1 | 11 | 9 (ped) -> 4 | 11 |
| 1 -> 11 (tram) | 10 | 12 (tram) -> 4 | 7 |

These are the shortest gaps the real controller used, not the safety minimum it was allowed. Vehicle groups on the
NS side end several seconds before their pedestrians do, so 2 -> 1 (15 s) is longer than 7 -> 1 (11 s). The shield
uses the observed values, which never lets the policy switch faster than the real controller ever did. Eight pairs
have a value of 0-1 s (for example ped 7 -> ped 8, tram 12 -> bike 3, car 1 -> tram 12). Their conflict points
are far apart or they are sequenced on one lane; the shield still enforces the logged value.

**Minimum greens** (same rule on green durations, s): sg1 6, sg2 5, sg3 9, sg4 6, sg5 5, sg6 5, sg7 14, sg8 7,
sg9 13, sg10 10, sg11 6, sg12 9.

## Item 3. Detectors mapped (pass, with a large gap)

Positions from the article's Table 2 and lanes from its Fig. 3. Upstream distances are from the stop line;
downstream ones are from the pedestrian crossing. Pulses are per active day in January.

| Loop | Position | Lane (Fig. 3) | Paper says | Pulses/day | Median pulse | What it responds to (daytime, 3 s after green) |
|---|---|---|---|---|---|---|
| d1 | 220 m up | N leg, southbound tram track | tram, sg12 | 160 | 33 s | Long presence pulses; tram call |
| d2 | 50 m up | N leg, southbound tram track | tram, sg12 | 323 | 2 s | sg12 green: 119 onsets/h |
| d3 | 1 m up | N leg, tram stop line | tram, sg12 | 325 | 3 s | sg12 green: 191/h |
| d4 | 18 m up | N leg, southbound car/bike lane | cars, bikes; sg2, sg3 | 1,382 | 1 s | NS side green: 86-95/h, else 56-68/h |
| d5 | 43 m up | E leg, westbound approach | cars, bikes; sg4, sg5 | 3,546 | 1 s | Flat 174-215/h (43 m upstream sees arrivals) |
| d6 | 2 m up | S leg, northbound tram track | cars, trams, bikes; sg6, sg11 | 330 | 5 s | NS green with tram: 208/h; without tram: 15/h |
| d7 | 15 m up | S leg, northbound tram track | cars, trams, bikes; sg6, sg11 | 328 | 28 s | Long presence pulses; tram call |
| d8 | 50 m down | S leg, southbound exit on the track | cars, trams, bikes | 326 | 4 s | Trams leaving south |
| d9 | 10 m down | W leg, westbound exit, inner lane | cars, bikes | 2,554 | 1 s | sg4 (E->W) green: 220-369/h; sg1 alone: 1/h |
| d10 | 10 m down | W leg, westbound exit, outer lane | cars, bikes | 1,092 | 1 s | sg4 or sg6 green: 70-128/h; sg1 alone: 1/h |

**Movements without a working detector, and how they are handled:**

- **sg1 (west approach, eastbound cars and bikes): no detector.** Arrivals from a prior, served on recall, as the
  real controller does (it gives sg1 green every cycle). Nothing in the data measures this flow, not even the exit
  loops, which are on the westbound side.
- **sg6 (south approach cars): effectively no detector.** d6 and d7 sit on the tram track and pulse about 330 times
  a day, the same as the trams. With no tram, d6 sees about 2 vehicles an hour. Prior plus recall. The westbound
  exit loops (d9, d10) see the S->W share. TrafficSim p1 can use them to bound it.
- **sg3 (bikes north to south):** shares d4 with sg2; split from a prior.
- **sg7-sg10 (pedestrians): no push-button data.** On recall with the minimum greens above, as logged (every
  cycle).
- **Trams:** d1-d3 (southbound) and d6-d7 (northbound) give the tram calls, which are replayed as logged.

What this means for the exam: February's real demand drives the north approach (d4), the east approach (d5) and
the trams. The west and south approaches are simulated from January-fitted priors. The card must say so.

## Item 4. `splits.json` frozen (pass)

Dev = January 2019 (both January files, 31 calendar days). Exam = February 2019 (both February files, 28 days).
Split by period; no day is in both. The file records each CSV's sha256 and the bank seeds (train1 1000+, sel1 7000+,
val1 9000+). February has been read only to count its rows and days; no February signal or detector value has been
looked at.

## Item 5. Out-of-site exam: none (decided 6 Dec 2026, before any training)

- **Hamburg (OPARA, doi 10.25532/OPARA-466).** Licence CC BY 4.0 (source data: dl-de/by-2-0). One zip of 31.49 GB,
  164.5 GB of CSV, far over the 500 MB ask-first limit. The page lists no intersections, no detector positions and
  no signal-group-to-detector assignments. Even after the download, it would fail item 3.
- **Brockton (NTL, doi 10.21949/q4x5-8w68).** City material CC BY 4.0. Its README says the events need "the vendor
  code definitions and intersection phase/detector assignments", and it does not include them. Recovering them is
  the "SignalDetective" idea, not a gate item.

The owner may reverse this before the first training run, for example by approving the Hamburg download to look for
one intersection with documented loops. After that, the choice is frozen.

## Data quirks for TrafficSim

- Signal code 0 hides amber. The simulator models red-amber 1 s and amber 3 s (constants, per the article) inside the
  logged red.
- Loops report presence per second, not counts. A queue standing on a loop merges into one long pulse.
- d5 is 43 m upstream, so it measures arrivals, not discharge. d4 is 18 m upstream; stop-line discharge headways
  can only come from d3/d6 (trams) or the exit loops d9/d10 (10 m past the crossing).
