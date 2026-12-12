# SignalPilot tripwire rule (written 11 Dec 2026, before the clairvoyant reference was built or run)

The spec: "a clairvoyant reference on the frozen set, a rolling-horizon search over stage sequences that knows the
true future arrivals. If a causal rung beats it by more than its stated tolerance, the ladder stops for an audit:
either a look-ahead leak or a simulator exploit."

The reference (puffer/oracle): every second the stage can change, it copies the whole simulator, including its
random stream, so the copy sees exactly the arrivals that will come. It tries holding and each allowed stage, runs
each copy ahead with the tuned actuated controller, and takes the option with the fewest vehicles stopped or crawling
over the horizon (the training reward). It reads things no real controller has: the future and the queues.

Tolerance: **the tripwire fires if r1's mean delay is more than 5 % below the reference's on the same episodes.**
5 % because the reference is a search, not the optimum: a causal policy can come close to it, and could edge past it
where the search's horizon is too short. A larger lead means r1 knows something it should not, or the simulator
rewards something the real road would not.

If it fires, no more rungs until the audit explains it. If the reference turns out weaker than the actuated
controller it searches from, the reference is broken, not the tripwire passed.
