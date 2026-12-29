'use strict';
// Runs against a C test double built with `cc`.
// Skips only where the C fixture is unsupported (non-Linux) or no compiler exists.
// On Linux with a compiler, a missing koffi or a compile error FAILS the suite.
const test = require('node:test');
const assert = require('node:assert');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

let skip = false;
let tmp;
if (process.platform !== 'linux') {
  skip = `C fixture unsupported on ${process.platform}`;
} else {
  let hasCc = true;
  try {
    execFileSync('cc', ['--version'], { stdio: 'ignore' });
  } catch (e) {
    if (e.code !== 'ENOENT') throw e; // cc exists but is broken: fail loudly
    hasCc = false;
    skip = 'no C compiler (cc) found';
  }
  if (hasCc) {
    require('koffi'); // throws -> suite fails if dependency missing
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'melstride-node-'));
    const lib = path.join(tmp, 'libfake.so');
    execFileSync('cc', ['-shared', '-fPIC', '-o', lib, path.join(__dirname, 'fake_melstride.c')], { stdio: 'inherit' });
    process.env.MELSTRIDE_FFI_LIBRARY = lib;
  }
}
test.after(() => {
  if (tmp) fs.rmSync(tmp, { recursive: true, force: true });
});

const { Session, MelstrideError } = require('..');

test('open, transcribe, close', { skip }, async () => {
  const s = await Session.open('tiny');
  assert.strictEqual(await s.transcribeWav('/a.wav'), 'héllo from /a.wav');
  await s.close();
  await s.close(); // idempotent
  await assert.rejects(s.transcribeWav('/a.wav'), /closed/);
});

test('C errors surface with code and message', { skip }, async () => {
  await assert.rejects(Session.open('bad'), (e) => e instanceof MelstrideError && e.code === 2 && e.message === 'bad model');
  const s = await Session.open('tiny');
  await assert.rejects(s.transcribeWav('/missing.wav'), (e) => e.code === 3 && e.message === 'no such file');
  await s.close();
});

test('rejects bad input before touching C', { skip }, async () => {
  await assert.rejects(Session.open('a\0b'), TypeError);
  await assert.rejects(Session.open(''), TypeError);
  const s = await Session.open('tiny');
  await assert.rejects(s.transcribeWav('x\0y'), TypeError);
  await s.close();
});

test('does not block the event loop', { skip }, async () => {
  const s = await Session.open('tiny');
  let ticks = 0;
  const t = setInterval(() => ticks++, 20);
  await s.transcribeWav('/slow.wav'); // fake sleeps 300 ms
  clearInterval(t);
  assert.ok(ticks >= 5, `only ${ticks} ticks`);
  await s.close();
});

test('close waits for queued calls', { skip }, async () => {
  const s = await Session.open('tiny');
  const p = s.transcribeWav('/slow.wav');
  await s.close();
  assert.match(await p, /slow/);
});

test('missing/relative MELSTRIDE_FFI_LIBRARY is rejected', async () => {
  const saved = process.env.MELSTRIDE_FFI_LIBRARY;
  try {
    process.env.MELSTRIDE_FFI_LIBRARY = 'relative/lib.so';
    await assert.rejects(Session.open('tiny'), /absolute path/);
    delete process.env.MELSTRIDE_FFI_LIBRARY;
    await assert.rejects(Session.open('tiny'), /absolute path/);
  } finally {
    if (saved !== undefined) process.env.MELSTRIDE_FFI_LIBRARY = saved;
  }
});
