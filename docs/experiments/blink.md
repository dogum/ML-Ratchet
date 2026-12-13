# Blink: moving objects beyond Neptune in Roman's public data

*Discovery experiment, 9–13 Dec 2026. Scripts, pages and raw results: [`experiments/blink/`](../../experiments/blink/).
Rules fixed before the first real search: [`PREREG.md`](../../experiments/blink/PREREG.md).*

The Roman Space Telescope puts its calibrated frames in a public bucket within days, with no account and no
proprietary period. Blink asks a plain question of those frames: what is moving in them that nobody has found yet?
The method is shift-and-stack, the one that found the dwarf-planet candidate TESS TNO-2 in TESS data: subtract
everything that holds still, then add the frames back up along every straight path a distant body could take,
so a source too faint for any single frame rises out of the noise.

Nothing is trained yet. The search is classical, and its controls (an initial mirrored search,
injected synthetic movers, confirmation in independent frames) are the exam a future vetting model would face.

## Run 3 · 18 detectors

**The search recovered 115 of 118 earlier westward tracks (97.46%) and passed the
[95% test](../../experiments/blink/PREREG_run3.md).** It used a different template for each
exposure, tested 3,600 artificial movers and widened the eastward grid to 60 pixels per hour.
The [141 confirmed tracks](../../experiments/blink/results/run3/catalog.csv) include 117
westward and 24 eastward signals. Two westward and 22 eastward tracks have no Run 2 counterpart.
See the [118 recovery decisions](../../experiments/blink/results/run3/recovery.csv) for the misses.

The [interactive review](../../experiments/blink/pages/review/index.html) maps the tracks and
plots the three surviving shuffled controls. Each passed close to a bright real track during
the later observations. The one position within 8″ of a JPL prediction has the opposite sign
of declination motion. These signals need follow-up for identification.

The median westward 50% recovery point was F146 28.17 AB. Using each detector’s measured
sensitivity gives a count slope of 0.404 (0.362–0.447), about 2.54 times as many per magnitude.
See the [full results and limits](../../experiments/blink/RESULTS.md) and
[run instructions](../../experiments/blink/README.md).

## Verdict, run 1

**Nine moving objects on one detector, all confirmed hours later in other filters.** Program 1083 spent the night of
30 Sep – 1 Oct 2026 on a field sitting on the ecliptic (λ 300.9°, β 0.0°): 24 F146 frames of 294 s, then 48 F106
and 48 F158. On detector WFI07 the search tried 191 paths at each of 16.7 M start pixels (3.2 billion tries, 136 s).
12 peaks cleared 6.5σ; 9 passed vetting; all 9 reappeared where predicted 3 to 13 hours later, at 12–91σ combined,
where the same check at random places reaches about 3.6σ at the 99th percentile.

**They drift like Kuiper Belt objects.** All nine move west at 0.65–0.97″/hr along the ecliptic, which at 114.5° from
the Sun means 36–64 AU on circular orbits; five sit at 41–46 AU. F146 magnitudes run 25.9 to 28.2, roughly 10–80 km
across for albedos 0.16–0.04 (the search's own magnitudes; run 2 found they read faint).

**The controls hold.** The mirrored search (prograde, where no bound body beyond 15 AU can move here) found 15 peaks
over the bar, every one sitting on a real mover. Injected movers built from the measured PSF are recovered down to
F146 ≈ 27.4 and half the time at 27.85.

**What failed or is missing.** The later field-wide JPL check includes these nine objects. Exposure 1 was dropped for a 0.28 px registration offset. Roman's jump detection flags the
cores of bright movers, so they look like rings in single frames. Distances assume circular orbits.

## Verdict, run 2: the whole field

**118 moving objects on 18 detectors, every one seen again hours later in other filters.** Same search, same rules
([`PREREG_run2.md`](../../experiments/blink/PREREG_run2.md), written before any new detector was searched): 150 peaks
over 6.5σ, 134 passed vetting, 118 reappeared where predicted, 7 had left the detector, 9 did not reappear. That is
about 430 per square degree down to F146 ≈ 28.3 AB, where the search finds half. For scale, JWST's deepest search for
these bodies (Eduardo et al. 2026) found 27 in 0.05 deg², 1.1° off the ecliptic and about 0.6 magnitudes fainter.

**Distances from one night.** One night's drift rate has two readings here: 0.81″/hr is either about 45 AU or about
8 AU on a circular orbit. Roman's own acceleration around the Sun, about 6 mm/s², separates them: it makes a distant
object's drift speed up overnight by an amount that shrinks with distance (1.6 px at the middle stop for 8 AU,
0.3 px for 40 AU). Measured to a few hundredths of a pixel against nearby stars, it gives 107 distances. The middle
half sit 34–53 AU from the Sun; the 8 AU reading is ruled out at 3σ or more for 78 of them. Copies of every object
planted at 8, 20 and 45 AU come back unbiased (median recovered/true 0.996–1.005), and 81% land inside their 1σ
interval. 25 objects are not on circular orbits: the brightest reads 43 AU by the circular rule and 27 AU by
parallax, inside Neptune's orbit and moving faster than a circular orbit there.

**The field sits on Neptune's L5.** As Roman saw it that night, Neptune's trailing Lagrange point fell on detector
WFI12, 0.2° from the field centre. Twelve objects sit near Neptune's distance. One night cannot tell an L5 Trojan
from a Plutino; their orbits will.

**The control found two real bodies.** The mirrored search, along paths drifting east, is a false-alarm count only
for bodies beyond about 6 AU. Of its 5 peaks that passed vetting off any westward mover, 3 did not reappear and 2
did, both on WFI02. P1 is 5.8 AU from the Sun by parallax, faster than a circular orbit there: an eccentric
orbit, like a Centaur's or a comet's, about 2 km across. P2's last stop had faded on a straight-line track; near
bodies' tracks curve overnight, and stacked along curved tracks for each trial distance it comes back at 50σ. It is
4.1 AU from the Sun, slower than a circular orbit there, on a line of sight 178° from Jupiter: probably a Hilda,
under a kilometre across.

**The brightness scale was off, and fixing it changed a result.** A first fit of the count slope gave 0.76, far
steeper than JWST's 0.29. It fitted the search's magnitudes with the planted movers' completeness, and both were
wrong. The search's median template keeps part of each slow mover's own light (18% median), and its 4σ per-pixel clip
caps the bright ones, so its measurement misses 0.29 mag of light, up to 1.9 at the bright end. And one zero point,
26.977, had been used on all 18 detectors; the frames' own keywords give 26.95–27.36 (the sky, uniform once each
detector's conversion is applied, confirms them). Re-measured on stacks whose template leaves the object out (checked
with a fake mover beside each object: 0.997 recovered), with each detector's zero point, the brightest object is
F146 23.8. Planted movers read 0.64 mag faint in the search, so for real objects the depth is F146 28.3 AB, not 27.85.
With both fixed the slope is 0.36 (0.32–0.40), close to JWST's. A first look at near-infrared colours: F106 − F158
for the 24 best-measured objects has median −0.11, about the Sun's.

**What failed or is missing.** A [JPL cross-check](../../experiments/blink/results/known_objects.json) found no match within 8″ for any of the 120 tracks. A short orbit arc can leave large position errors, so their discovery status remains open. The first parallax pass rejected nearly every reference star on a χ² cut that bright stars always fail,
and planted copies were corrected for a registration error they never had; both were caught by the planted copies
coming back biased, and fixed. Running a second detector's download beside a search ran the workspace out of memory.

## Next

Compare the three misses with the original measurements and test how often the shuffled
paths collect light from actual movers. Before assigning orbits, compare uncertain catalogue
predictions with the measured motion and look for other Roman visits to this field.
Calibrated colours and an injection-trained vetting model remain open questions.
See [How Blink works](../../experiments/blink/pages/guide/index.html) and
[the updated roadmap](../../experiments/blink/ROADMAP.md).
