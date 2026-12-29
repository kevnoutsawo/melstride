# melstride-audio

Audio decoding, resampling, and normalization utilities for
[Melstride](https://github.com/kevnoutsawo/melstride).

> **Pre-release (`0.1.0-alpha.1`):** This is an internal supporting crate for
> [`melstride`](https://crates.io/crates/melstride). Most users should depend
> on `melstride` directly rather than using this crate standalone. APIs may
> change before `0.1.0`.

## Features

- Default: WAV decoding/encoding (`hound`), mono downmixing, and linear
  resampling to 16 kHz mono `AudioBuffer`.
- `formats`: optional MP3 and FLAC decoding via `symphonia`.

## Licensing

Licensed under the [Apache License, Version 2.0](https://github.com/kevnoutsawo/melstride/blob/main/LICENSE).
See [NOTICE](https://github.com/kevnoutsawo/melstride/blob/main/NOTICE) for
retained copyright and attribution notices.
