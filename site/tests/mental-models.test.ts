// The real-data dial on the Mental models page shows measured evidence from the Water Temperature Dial under
// each stop. Keep the two lists in step: one evidence entry per stop, each naming arms and saying something.
// Run: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { STOPS, STOP_EVIDENCE, DIAL_WTEMP } from '../src/lib/mental-models.ts';

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..');

test('mental models: one Water Temperature Dial entry per dial stop', () => {
  assert.equal(STOP_EVIDENCE.length, STOPS.length);
  for (const [i, e] of STOP_EVIDENCE.entries()) {
    assert.ok(e.arms.length > 1, `stop ${i}: no arms`);
    assert.ok(e.text.length > 60, `stop ${i}: evidence too short`);
    assert.match(e.text, /°C/, `stop ${i}: evidence without a measured number`);
  }
});

test('mental models: stops 3 to 6 are marked measured, stops 0 to 2 keep their repository status', () => {
  assert.deepEqual(STOPS.map((s) => s.st), ['y', 'y', 'y', 'm', 'm', 'm', 'm']);
});

test('mental models: the Water Temperature Dial write-up exists once merged', { skip: !existsSync(join(root, 'docs', 'experiments')) }, () => {
  assert.match(DIAL_WTEMP.run, /^\d{8}T\d{6}$/);
  assert.ok(existsSync(join(root, DIAL_WTEMP.doc)), `${DIAL_WTEMP.doc} missing: merge docs/experiments first`);
});
