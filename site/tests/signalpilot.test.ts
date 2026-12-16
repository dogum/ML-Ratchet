// SignalPilot's "Run the lights" against Python, bit for bit (guardrail 4 of docs/signalpilot-spec.md):
//  - the browser simulator (sp_env.wasm) against the Python harness (shared/traffic/puffer/spenv.py) on seeded hours:
//    every observation, mask, loop, signal, wait, reward, vehicle position and the episode stats;
//  - the actuated port against baselines.Actuated (shield v3 tuning), action by action, in closed loop;
//  - the network port driving the browser simulator against numpy driving the harness, in closed loop;
//  - the three example hours: the simulator regenerates the recorded observations from the recorded actions, and the
//    network's most likely action is compared with numpy's at each of the 10,800 decisions.
// Golden runs: site/public/instruments/signalpilot/env_reference.json (models/signalpilot/web/export_instrument.py).
// Run: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, type Hash } from 'node:crypto';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parsePack, type PackManifest } from '../src/lib/nn/pack.ts';
import { loadSim, Env, type SimModule } from '../src/instruments/signalpilot/env.ts';
import { loadNet, Policy, type Net, type WMeta } from '../src/instruments/signalpilot/net.ts';
import { Actuated, type ActuatedParams } from '../src/instruments/signalpilot/actuated.ts';

const here = dirname(fileURLToPath(import.meta.url));
const dir = join(here, '..', 'public', 'instruments', 'signalpilot');
const have = existsSync(join(dir, 'env_reference.json'));

interface Run {
  name: string; seed: number; hour: number; weekend: number; scale: number; driver: string; actions: string;
  checkpoints: string[]; sha256: string; records: number; stats: number[];
}
interface Ref { checkpoint_every: number; stats_fields: string[]; runs: Run[]; examples: { file: string; seed: number; actions: string; checkpoints: string[]; sha256: string }[] }

function pack(name: string) {
  const m = JSON.parse(readFileSync(join(dir, `${name}.json`), 'utf-8')) as PackManifest;
  const b = readFileSync(join(dir, `${name}.bin`));
  return parsePack<any>(m, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}
const bytes = (a: ArrayBufferView) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

/** One record, as export_instrument.py's Recorder writes it (little-endian; typed arrays here are little-endian). */
function record(env: Env, h: Hash) {
  h.update(bytes(env.obs()));
  h.update(env.mask());
  h.update(env.loops());
  h.update(bytes(env.signals()));
  h.update(bytes(env.waits()));
  h.update(bytes(Float32Array.of(env.reward())));
  h.update(bytes(Int32Array.of(env.stage(), env.target(), env.queued(), env.done() ? 1 : 0)));
  h.update(bytes(Float64Array.of(env.time())));
  const v = env.vehicles();
  h.update(bytes(Int32Array.of(v.length / 5)));
  h.update(bytes(v));
}

let sim: SimModule, net: Net, ref: Ref, params: ActuatedParams;

function replay(r: Run): { cps: string[]; sha: string; stats: number[]; firstMismatch: number; records: number } {
  const env = new Env(sim, { hour: r.hour, weekend: r.weekend, scale: r.scale, seed: r.seed });
  env.reset();
  const h = createHash('sha256'), cps: string[] = [];
  let n = 0, k = 0, firstMismatch = -1;
  const add = () => { record(env, h); if (n % ref.checkpoint_every === 0) cps.push(h.copy().digest('hex').slice(0, 16)); n++; };
  add();
  const act = r.driver === 'actuated' ? new Actuated(params) : null;
  const pol = r.driver === 'signalpilot' ? new Policy(net) : null;
  while (!env.done()) {
    const want = Number(r.actions[k]);
    let a = want;
    if (act) a = act.act(env, env.mask());
    if (pol) a = pol.act(env.obs(), env.mask()).action;
    if (a !== want && firstMismatch < 0) firstMismatch = k;
    env.step(a);
    k++;
    add();
  }
  const stats = Array.from(env.statsArray());
  env.destroy();
  return { cps, sha: h.digest('hex'), stats, firstMismatch, records: n };
}

if (have) {
  test('signalpilot: setup', async () => {
    sim = await loadSim(readFileSync(join(dir, 'sp_env.wasm')));
    ref = JSON.parse(readFileSync(join(dir, 'env_reference.json'), 'utf-8')) as Ref;
    net = loadNet(pack('weights') as any);
    params = (pack('examples').meta as { actuated: ActuatedParams }).actuated;
    assert.equal(net.meta.n_weights, 116736);
  });

  test('signalpilot: the committed sp_env.wasm is the one shared/traffic/wasm/build.py recorded, within budget', () => {
    const wasm = readFileSync(join(dir, 'sp_env.wasm'));
    const rec = JSON.parse(readFileSync(join(here, '..', '..', 'shared', 'traffic', 'wasm', 'build.json'), 'utf-8'));
    assert.equal(createHash('sha256').update(wasm).digest('hex'), rec.sha256);
    const gz = gzipSync(wasm, { level: 9 }).length;
    const total = readdirSync(dir).reduce((s, f) => s + statSync(join(dir, f)).size, 0);
    console.log(`  sp_env.wasm ${wasm.length.toLocaleString('en-US')} B, ${gz.toLocaleString('en-US')} B gzipped; instrument folder ${(total / 1e6).toFixed(2)} MB`);
    assert.ok(gz <= 300 * 1024, `wasm ${gz} B gzipped > 300 KB`);
    assert.ok(total <= 5e6, `instrument ${total} B > 5 MB`);
  });

  test('signalpilot: browser simulator, actuated port and network match Python bit for bit on the golden runs', () => {
    for (const r of ref.runs) {
      const t0 = performance.now();
      const got = replay(r);
      const ms = performance.now() - t0;
      const cp = got.cps.findIndex((c, i) => c !== r.checkpoints[i]);
      console.log(`  ${r.name}: ${got.records} records, ${cp < 0 && got.sha === r.sha256 ? 'identical' : `differs from record ${cp * ref.checkpoint_every}`}, `
        + `${r.driver === 'actuated' || r.driver === 'signalpilot' ? `actions ${got.firstMismatch < 0 ? 'all equal' : `first differ at ${got.firstMismatch} s`}, ` : ''}${ms.toFixed(0)} ms`);
      assert.equal(got.firstMismatch, -1, `${r.name}: the ${r.driver} action differs from Python's at ${got.firstMismatch} s`);
      assert.equal(cp, -1, `${r.name}: first differing checkpoint covers records ${cp * ref.checkpoint_every}-${(cp + 1) * ref.checkpoint_every - 1}`);
      assert.equal(got.sha, r.sha256, `${r.name}: final hash`);
      assert.equal(got.records, r.records);
      for (let i = 0; i < r.stats.length; i++) assert.equal(got.stats[i], r.stats[i], `${r.name}: ${ref.stats_fields[i]}`);
    }
  });

  test('signalpilot: the three example hours (3,600 decisions each) regenerate exactly; argmax matches numpy', () => {
    let same = 0, total = 0;
    for (const e of ref.examples) {
      const env = new Env(sim, { hour: -1, weekend: -1, scale: -1, seed: e.seed });
      env.reset();
      const pol = new Policy(net);
      const h = createHash('sha256'), cps: string[] = [];
      let n = 0, s = 0;
      for (let k = 0; k < e.actions.length; k++) {
        const o = env.obs(), m = env.mask();
        h.update(bytes(o));
        h.update(m);
        if (k % ref.checkpoint_every === 0) cps.push(h.copy().digest('hex').slice(0, 16));
        const a = pol.act(o, m).action, want = Number(e.actions[k]);
        if (a === want) s++;
        n++;
        env.step(want);   // the recorded action, so the hour stays the recorded one whatever the port chose
      }
      env.destroy();
      const cp = cps.findIndex((c, i) => c !== e.checkpoints[i]);
      console.log(`  ${e.file}: observations ${cp < 0 && h.digest('hex') === e.sha256 ? 'identical' : `differ from ${cp * ref.checkpoint_every} s`}; argmax matches numpy at ${s} of ${n} decisions`);
      assert.equal(cp, -1, `${e.file}: regenerated observations differ`);
      same += s; total += n;
    }
    console.log(`  example hours: ${same} of ${total} decisions match numpy exactly`);
    assert.equal(same, total);
  });

  test('signalpilot: speed (one env alone; one page hour: three controllers in lockstep)', () => {
    const env = new Env(sim, { hour: 8, weekend: 0, scale: -1, seed: 1 });
    env.reset();
    let t0 = performance.now();
    while (!env.done()) env.step(0);
    const one = performance.now() - t0;
    env.destroy();
    const envs = [0, 1, 2].map(() => new Env(sim, { hour: 8, weekend: 0, scale: -1, seed: 1 }));
    envs.forEach((e) => e.reset());
    const pol = new Policy(net), act = new Actuated(params);
    t0 = performance.now();
    while (!envs[0].done()) {
      envs[0].step(0);
      envs[1].step(pol.act(envs[1].obs(), envs[1].mask()).action);
      envs[2].step(act.act(envs[2], envs[2].mask()));
    }
    const page = performance.now() - t0;
    envs.forEach((e) => e.destroy());
    console.log(`  env alone: ${Math.round(3600 / one * 1000).toLocaleString('en-US')} steps/s (${one.toFixed(0)} ms an hour); `
      + `a page hour (you + SignalPilot + actuated): ${page.toFixed(0)} ms`);
  });
}
