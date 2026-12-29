'use strict';
// One worker owns one MelstrideSession. Messages are handled in order, so the
// C contract (no concurrent use or close per session) holds by construction.
const { parentPort, workerData } = require('node:worker_threads');

let koffi, fn, session = null;

function load() {
  koffi = require('koffi');
  const lib = koffi.load(workerData.library);
  fn = {
    abi: lib.func('uint32_t melstride_abi_version()'),
    open: lib.func('int32_t melstride_open(const char *model, _Out_ void **out, _Out_ void **error)'),
    transcribe: lib.func('int32_t melstride_transcribe_wav(void *session, const char *path, _Out_ void **text, _Out_ void **error)'),
    close: lib.func('void melstride_close(void *session)'),
    free: lib.func('void melstride_string_free(void *s)'),
  };
  const abi = fn.abi();
  if (abi !== 1) throw new Error(`unsupported melstride ABI version ${abi} (expected 1)`);
}

// Copy a C string out, then release it with the library's own allocator.
function take(ptr) {
  if (!ptr) return null;
  try { return koffi.decode(ptr, 'char', -1); } finally { fn.free(ptr); }
}

function call(f, ...args) {
  const out = [null], err = [null];
  const code = f(...args, out, err);
  const e = take(err[0]);
  const v = take(out[0]);
  if (code !== 0) throw Object.assign(new Error(e || `melstride error ${code}`), { code });
  return v;
}

const ops = {
  open({ model }) {
    if (!fn) load();
    const out = [null], err = [null];
    const code = fn.open(model, out, err);
    const e = take(err[0]);
    if (code !== 0) throw Object.assign(new Error(e || `melstride_open failed (${code})`), { code });
    session = out[0];
  },
  transcribe({ path }) {
    return call((p, o, e) => fn.transcribe(session, p, o, e), path);
  },
  close() {
    if (session) fn.close(session);
    session = null;
  },
};

parentPort.on('message', ({ id, op, ...args }) => {
  try {
    parentPort.postMessage({ id, result: ops[op](args) });
  } catch (e) {
    parentPort.postMessage({ id, error: { message: e.message, code: e.code } });
  }
});
