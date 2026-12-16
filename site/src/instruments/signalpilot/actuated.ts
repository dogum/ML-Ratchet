// Actuated control in the browser: a port of shared/traffic/puffer/baselines.py `Actuated`, with shield v3's tuning
// (rungs/val_shield3.json: gap 8 s, maximum greens x3; the parameters come from the exporter). No DOM.
// Gap-out / max-out with tram priority. A main stage runs its minimum, then stays green while its loop saw a vehicle
// within the last `gap` seconds, up to its maximum. A calling tram that the stage does not serve ends it at its
// minimum. The tram stage holds until no tram calls or its January 95th-percentile green has run.
// It reads what a real controller has: the stage, the loops and the tram calls. site/tests/signalpilot.test.ts checks
// it against the Python class on golden runs, action by action.
import type { Env } from './env.ts';

export interface ActuatedParams { gap_s: number; min_green_s: [number, number]; max_green_s: [number, number]; tram_max_s: number }

const NS = 0, EW = 1, TRAMS = 2;                 // stages, 0-indexed as in sp_site.h
const STAGE_LOOP = [3, 4];                       // d4 calls sg2, sg3 (stage NS); d5 calls sg4, sg5 (stage EW)
const SG11 = 10, SG12 = 11;
const SERVES: Record<number, number[]> = { 0: [1, 2, 5, 6, 8, 10], 1: [0, 3, 4, 7, 9], 2: [6, 8, 10, 11], 3: [7, 8, 9], 4: [7, 8, 11] };

export class Actuated {
  private p: ActuatedParams;
  private stage: number | null = null;
  private t = 0;                                 // s since the current stage settled
  private sinceAct = [99, 99];
  private prevOcc: Uint8Array | null = null;
  private lastMain = EW;
  constructor(p: ActuatedParams) { this.p = p; }

  private observe(env: Env): [boolean, boolean, boolean] {
    const occ = env.loops();
    for (const k of [NS, EW]) {
      const d = STAGE_LOOP[k];
      const on = occ[d] && !(this.prevOcc && this.prevOcc[d]);
      this.sinceAct[k] = on || occ[d] ? 0 : this.sinceAct[k] + 1;
    }
    this.prevOcc = occ;
    const stage = env.stage(), settled = stage === env.target();
    if (settled && stage !== this.stage) {
      this.stage = stage;
      this.t = 0;
      if (stage === NS || stage === EW) this.lastMain = stage;
    } else if (settled) this.t += 1;
    const w = env.waits();
    return [settled, w[SG11] >= 0, w[SG12] >= 0];
  }

  private next(tram12: boolean) {
    if (tram12 && this.stage !== TRAMS && this.stage !== 4) return TRAMS;
    if (this.stage === EW) return NS;
    if (this.stage === NS) return EW;
    return this.lastMain === EW ? NS : EW;
  }

  private request(mask: ArrayLike<number>, k: number) { return mask[k + 1] ? k + 1 : 0; }

  /** This second's action (0 hold, k request stage k - 1), given the env and its action mask. */
  act(env: Env, mask: ArrayLike<number>): number {
    const [settled, tram11, tram12] = this.observe(env);
    if (!settled || this.stage === null) return 0;
    const k = this.stage, t = this.t;
    if (k === NS || k === EW) {
      if (t < this.p.min_green_s[k]) return 0;
      const tramWaiting = (tram12 && !SERVES[k].includes(SG12)) || (tram11 && !SERVES[k].includes(SG11));
      if (!tramWaiting && t < this.p.max_green_s[k] && this.sinceAct[k] < this.p.gap_s) return 0;
      return this.request(mask, this.next(tram12));
    }
    if ((tram11 || tram12) && t < this.p.tram_max_s) return 0;
    return this.request(mask, this.next(false));
  }
}
