# melstride (Node.js)

Non-blocking Node.js binding for the Melstride C ABI v1 (`bindings/c/include/melstride.h`, library `melstride_ffi`).

Each `Session` owns one `worker_threads` Worker that loads the library with [koffi](https://koffi.dev) 2.x and
makes the blocking C calls, so the main event loop never stalls. Requests to a session run one at a time, in
order, which satisfies the C rule "no concurrent use or close per session". Use several sessions for parallelism.

Why koffi and not `node:ffi`: `node:ffi` is not stable across Node versions; koffi 2.x is, and ships prebuilt binaries.

## Use

```js
const { Session } = require('melstride');
const session = await Session.open('/path/to/model');
console.log(await session.transcribeWav('/path/to/audio.wav'));
await session.close();
```

Set `MELSTRIDE_FFI_LIBRARY` to the **absolute** path of `libmelstride_ffi` (`.so` / `.dylib` / `.dll`). It is
required, with no search path, so a stray library in the cwd cannot be loaded.

- `Session.open(model)`: resolves to a `Session`. Rejects with `MelstrideError` (`.code` = C status) on failure.
- `session.transcribeWav(path)`: resolves to the text. Failures reject with `MelstrideError`.
- `session.close()`: waits for queued calls, calls `melstride_close`, stops the worker. Idempotent.
- Strings must be non-empty and contain no NUL (`TypeError` otherwise). Text and error strings are copied into JS
  and freed with `melstride_string_free`. The ABI version must be 1.
- Forgetting `close()` leaks the native session (the worker is `unref`'d, so it does not hold the process open).

## Test and run

```sh
npm install        # installs koffi
npm test           # builds a C test double with `cc`; skips if koffi or cc is missing
MELSTRIDE_FFI_LIBRARY=/abs/libmelstride_ffi.so node example.js <model> <file.wav>
```
