'use strict';
// MELSTRIDE_FFI_LIBRARY=/abs/path/libmelstride_ffi.so node example.js <model> <file.wav>
const { Session } = require('.');

(async () => {
  const [model, wav] = process.argv.slice(2);
  if (!model || !wav) throw new Error('usage: node example.js <model> <file.wav>');
  const session = await Session.open(model);
  try {
    console.log(await session.transcribeWav(wav));
  } finally {
    await session.close();
  }
})().catch((e) => { console.error(e.message); process.exit(1); });
