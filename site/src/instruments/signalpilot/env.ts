// TrafficSim's SignalPilot env in the browser: sp_env.wasm, built by shared/traffic/wasm/build.py from the same C the
// Python harness (shared/traffic/puffer/spenv.py) loads: trafficsim.h, sp_core.h, sp_site.h, through sp_lib.c. No DOM.
// The module is standalone (it imports nothing): instantiate it, call _initialize once, then make envs.
// site/tests/signalpilot.test.ts checks it against the Python harness bit for bit.

export const OBS = 137, N_ACT = 6, N_GROUPS = 12, N_DET = 10, MAX_VEH = 768, N_STAGES = 5;

/** SPStats, in field order (sp_core.h; sp_wasm.c spw_stats writes them as doubles). */
export const STATS = ['episode_return', 'episode_length', 'delay_sum', 'n_exit', 'tram_delay_sum', 'n_tram_exit', 'stops',
  'overrides', 'shield_forced', 'illegal', 'refused', 'max_wait', 'conflicts', 'ig_violations'] as const;
export type Stats = Record<(typeof STATS)[number], number>;

interface Exports {
  memory: WebAssembly.Memory;
  _initialize(): void;
  malloc(n: number): number;
  free(p: number): void;
  spx_obs_size(): number; spx_n_act(): number; spx_n_groups(): number; spx_n_det(): number;
  spw_create(hour: number, weekend: number, scale: number, seedLo: number, seedHi: number): number;
  spx_destroy(e: number): void;
  spx_reset(e: number): void;
  spx_step(e: number, a: number): void;
  spx_obs(e: number): number;
  spx_mask(e: number): number;
  spx_reward(e: number): number;
  spx_done(e: number): number;
  spx_queued(e: number): number;
  spx_stage(e: number): number;
  spx_target(e: number): number;
  spx_time(e: number): number;
  spx_hour0(e: number): number;
  spx_weekend(e: number): number;
  spx_scale(e: number): number;
  spx_waiting(e: number): number;
  spx_signals(e: number, out: number): void;
  spx_loops(e: number, out: number): void;
  spx_waits(e: number, out: number): void;
  spx_vehicles(e: number, out: number, max: number): number;
  spw_stats(e: number, out: number): void;
  spw_signal_times(e: number, out: number): void;
  spw_vehicles(e: number, out: number, max: number): number;
  spw_outside(e: number, out: number): void;
}

export interface SimModule { x: Exports; scratch: number; vbuf: number }

/** Instantiate sp_env.wasm (bytes from fetch or readFile). */
export async function loadSim(bytes: ArrayBuffer | Uint8Array): Promise<SimModule> {
  const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const instance = await WebAssembly.instantiate(await WebAssembly.compile(src as BufferSource), {});
  const x = instance.exports as unknown as Exports;
  x._initialize();
  if (x.spx_obs_size() !== OBS || x.spx_n_act() !== N_ACT || x.spx_n_groups() !== N_GROUPS || x.spx_n_det() !== N_DET)
    throw new Error('sp_env.wasm: unexpected sizes');
  // memory is fixed (no growth), so these views of it stay valid
  return { x, scratch: x.malloc(64 * 8), vbuf: x.malloc(7 * MAX_VEH * 4) };
}

export interface EnvOpts {
  /** clock hour the hour starts at, 0-23; -1 = drawn from the seed */
  hour: number;
  /** 0 weekday, 1 weekend; -1 = drawn */
  weekend: number;
  /** demand scale; < 0 = drawn from the seed within January's 5-95 % range */
  scale: number;
  /** up to 2^53 */
  seed: number;
}

/** One intersection: the env with sp_default_config (shield v3), as spenv.Env(seed, hour=..., weekend=...). */
export class Env {
  readonly m: SimModule;
  readonly ptr: number;
  readonly opts: EnvOpts;
  constructor(m: SimModule, o: EnvOpts) {
    this.m = m;
    this.opts = o;
    const lo = o.seed % 2 ** 32, hi = Math.floor(o.seed / 2 ** 32);
    this.ptr = m.x.spw_create(o.hour, o.weekend, o.scale, lo >>> 0, hi >>> 0);
    if (!this.ptr) throw new Error('spw_create: out of memory');
  }
  destroy() { this.m.x.spx_destroy(this.ptr); }
  reset() { this.m.x.spx_reset(this.ptr); }
  /** 0 holds the stage; k requests stage k - 1. The mask and the shield apply. */
  step(a: number) { this.m.x.spx_step(this.ptr, a); }
  private get buf() { return this.m.x.memory.buffer; }
  /** views into the module's memory: valid until the next step */
  obs(): Float32Array { return new Float32Array(this.buf, this.m.x.spx_obs(this.ptr), OBS); }
  mask(): Uint8Array { return new Uint8Array(this.buf, this.m.x.spx_mask(this.ptr), N_ACT); }
  reward() { return this.m.x.spx_reward(this.ptr); }
  done() { return this.m.x.spx_done(this.ptr) !== 0; }
  queued() { return this.m.x.spx_queued(this.ptr); }
  stage() { return this.m.x.spx_stage(this.ptr); }
  target() { return this.m.x.spx_target(this.ptr); }
  time() { return this.m.x.spx_time(this.ptr); }
  hour0() { return this.m.x.spx_hour0(this.ptr); }
  weekend() { return this.m.x.spx_weekend(this.ptr); }
  scale() { return this.m.x.spx_scale(this.ptr); }
  /** arrivals in the buffer, due or not yet due (those due are held outside a full lane) */
  waiting() { return this.m.x.spx_waiting(this.ptr); }
  signals(): Int32Array { this.m.x.spx_signals(this.ptr, this.m.scratch); return new Int32Array(this.buf, this.m.scratch, N_GROUPS).slice(); }
  /** the loops as the controller reads them this second (0/1) */
  loops(): Uint8Array { this.m.x.spx_loops(this.ptr, this.m.scratch); return new Uint8Array(this.buf, this.m.scratch, N_DET).slice(); }
  /** seconds each group has been called and not green; -1 when not called */
  waits(): Float64Array { this.m.x.spx_waits(this.ptr, this.m.scratch); return new Float64Array(this.buf, this.m.scratch, N_GROUPS).slice(); }
  signalTimes(): Float64Array { this.m.x.spw_signal_times(this.ptr, this.m.scratch); return new Float64Array(this.buf, this.m.scratch, N_GROUPS).slice(); }
  statsArray(): Float64Array { this.m.x.spw_stats(this.ptr, this.m.scratch); return new Float64Array(this.buf, this.m.scratch, STATS.length).slice(); }
  stats(): Stats {
    const a = this.statsArray();
    return Object.fromEntries(STATS.map((k, i) => [k, a[i]])) as Stats;
  }
  /** lane, s (m), v (m/s), length (m), kind (0 car, 1 bike, 2 tram) per vehicle: a view, valid until the next step */
  vehicles(): Float32Array {
    const n = this.m.x.spx_vehicles(this.ptr, this.m.vbuf, MAX_VEH);
    return new Float32Array(this.buf, this.m.vbuf, 5 * n);
  }
}

/** For drawing: lane, s, v, length, kind, move, id per vehicle (7 floats each): a view, valid until the next step. */
export function drawVehicles(env: Env): Float32Array {
  const n = env.m.x.spw_vehicles(env.ptr, env.m.vbuf, MAX_VEH);
  return new Float32Array(env.m.x.memory.buffer, env.m.vbuf, 7 * n);
}

/** For drawing: arrivals due but held outside each lane's full entry. */
export function outside(env: Env): Int32Array {
  env.m.x.spw_outside(env.ptr, env.m.scratch);
  return new Int32Array(env.m.x.memory.buffer, env.m.scratch, 15).slice();
}

/** Mean control delay so far, s per car or bicycle that has left the network (the score's D). */
export const delayPerVeh = (s: Stats) => (s.n_exit > 0 ? s.delay_sum / s.n_exit : NaN);
