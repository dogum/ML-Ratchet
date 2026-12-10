# Blink: moving objects beyond Neptune in Roman's public data

*Discovery experiment, started 9-10 Dec 2026. Scripts, pages and raw results: [`experiments/blink/`](../../experiments/blink/).
Rules fixed before the first real search: [`PREREG.md`](../../experiments/blink/PREREG.md).*

The Roman Space Telescope puts its calibrated frames in a public bucket within days, with no account and no
proprietary period. Blink asks a plain question of those frames: what is moving in them that nobody has found yet?
The method is shift-and-stack, the one that found the dwarf-planet candidate TESS TNO-2 in TESS data: subtract
everything that holds still, then add the frames back up along every straight path a distant body could take,
so a source too faint for any single frame rises out of the noise.

Nothing is trained yet. The search is classical, and its controls (a mirrored search where nothing real can move,
injected synthetic movers, confirmation in independent frames) are the exam a future vetting model would face.

## Verdict, run 1

**Nine moving objects on one detector, all confirmed hours later in other filters.** Program 1083 spent the night of
30 Sep – 1 Oct 2026 on a field sitting on the ecliptic (λ 300.9°, β 0.0°): 24 F146 frames of 294 s, then 48 F106
and 48 F158. On detector WFI07 the search tried 191 paths at each of 16.7 M start pixels (3.2 billion tries, 136 s).
12 peaks cleared 6.5σ; 9 passed vetting; all 9 reappeared where predicted 3 to 13 hours later, at 12–91σ combined,
where the same check at random places reaches about 3.6σ at the 99th percentile.

**They drift like Kuiper Belt objects.** All nine move west at 0.65–0.97″/hr along the ecliptic, which at 114.5° from
the Sun means 36–64 AU on circular orbits; five sit at 41–46 AU. F146 magnitudes run 25.9 to 28.2, roughly 10–80 km
across for albedos 0.16–0.04.

**The controls hold.** The mirrored search (prograde, where no bound body beyond 15 AU can move here) found 15 peaks
over the bar, every one sitting on a real mover. Injected movers built from the measured PSF are recovered down to
F146 ≈ 27.4 and half the time at 27.85.

**What failed or is missing.** The known-object check could not run: JPL's identification service is unreachable
from the cloud workspace. Exposure 1 was dropped for a 0.28 px registration offset. Roman's jump detection flags the
cores of bright movers, so they look like rings in single frames. Distances assume circular orbits.

## Next

The other 17 detectors of the same night, the known-object check from a machine that can reach JPL, the early bulge
fields of program 1054, and a vetting model trained only on injections.
