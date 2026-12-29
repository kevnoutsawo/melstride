# melstride-polish

LLM text cleanup and chat backends (`PassthroughBackend`, `OllamaBackend`,
`LmStudioBackend`, `CloudPolishBackend`, and optional `LlamaCppBackend`) for
[Melstride](https://github.com/kevnoutsawo/melstride).

> **Pre-release (`0.1.0-alpha.2`):** This is an internal supporting crate for
> [`melstride`](https://crates.io/crates/melstride). Most users should depend
> on `melstride` directly rather than using this crate standalone. APIs may
> change before `0.1.0`.

## Features

- Default: passthrough and HTTP backends (Ollama, LM Studio, OpenAI-compatible
  cloud endpoints).
- `llama-cpp`: optional in-process local GGUF inference via `llama-cpp-2`.

## Licensing

Licensed under the [Apache License, Version 2.0](https://github.com/kevnoutsawo/melstride/blob/main/LICENSE).
See [NOTICE](https://github.com/kevnoutsawo/melstride/blob/main/NOTICE) for
retained copyright and attribution notices.
