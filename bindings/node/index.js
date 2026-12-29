'use strict';
const { Worker } = require('node:worker_threads');
const path = require('node:path');

class MelstrideError extends Error {
  constructor(message, code) {
    super(message);
    this.name = 'MelstrideError';
    this.code = code; // non-zero C status, or undefined for binding-level errors
  }
}

function checkString(name, s) {
  if (typeof s !== 'string' || s.length === 0) throw new TypeError(`${name} must be a non-empty string`);
  if (s.includes('\0')) throw new TypeError(`${name} must not contain NUL`);
}

class Session {
  #worker;
  #pending = new Map();
  #nextId = 0;
  #closed = false;
  #dead = null;

  constructor(worker) {
    this.#worker = worker;
    worker.on('message', ({ id, result, error }) => {
      const p = this.#pending.get(id);
      this.#pending.delete(id);
      if (error) p.reject(new MelstrideError(error.message, error.code));
      else p.resolve(result);
    });
    const die = (err) => {
      this.#dead = err;
      for (const p of this.#pending.values()) p.reject(err);
      this.#pending.clear();
    };
    worker.on('error', (e) => die(new MelstrideError(`worker failed: ${e.message}`)));
    worker.on('exit', (c) => die(new MelstrideError(`worker exited (${c})`)));
    worker.unref(); // an idle session must not keep the process alive
  }

  /** Open a session. Requires MELSTRIDE_FFI_LIBRARY = absolute path to libmelstride_ffi. */
  static async open(model) {
    checkString('model', model);
    const library = process.env.MELSTRIDE_FFI_LIBRARY;
    if (!library || !path.isAbsolute(library)) {
      throw new MelstrideError('MELSTRIDE_FFI_LIBRARY must be set to an absolute path');
    }
    const s = new Session(new Worker(path.join(__dirname, 'worker.js'), { workerData: { library } }));
    try {
      await s.#send('open', { model });
    } catch (e) {
      s.#closed = true;
      await s.#worker.terminate();
      throw e;
    }
    return s;
  }

  #send(op, args) {
    if (this.#dead) return Promise.reject(this.#dead);
    return new Promise((resolve, reject) => {
      const id = this.#nextId++;
      this.#pending.set(id, { resolve, reject });
      this.#worker.ref(); // keep the loop alive while a call is in flight
      this.#worker.postMessage({ id, op, ...args });
    }).finally(() => { if (this.#pending.size === 0) this.#worker.unref(); });
  }

  /** Transcribe a WAV file; resolves to the text. Calls run one at a time, in order. */
  async transcribeWav(wavPath) {
    checkString('path', wavPath);
    if (this.#closed) throw new MelstrideError('session is closed');
    return this.#send('transcribe', { path: wavPath });
  }

  /** Close after queued calls finish. Idempotent. */
  async close() {
    if (this.#closed) return;
    this.#closed = true;
    try {
      await this.#send('close', {});
    } finally {
      await this.#worker.terminate();
    }
  }
}

module.exports = { Session, MelstrideError };
