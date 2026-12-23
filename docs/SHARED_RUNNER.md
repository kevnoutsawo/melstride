> Historical engineering record from the Miril workspace. For current names, configuration and supported features see the [Melstride API](API.md).

# Shared runner infrastructure and Whisper migration

Status: Implemented on Linux CPU. Original design brief follows.

## Goal

Finish the reusable infrastructure established by Parakeet, then route daemon
Whisper models through it. Shared supervision and transport must be independent
of the particular model family. Future runtime and capability adapters reuse this
foundation without duplicating process management or scheduling.

## Architecture boundary

Extract a small common process/transport component (for example `RunnerProcess`)
from `mirild::runner` where necessary. It owns spawn/discovery, the startup
handshake, request IDs and pending responses, whole-frame writes, cancellation,
deadlines, stderr capture, health/crash notification, and bounded shutdown/reaping.
Keep transcription input/output conversion in a thin `RunnerTranscriber` adapter.
Retain existing scheduler ownership of leases, priority, placement, residency and
memory accounting. Do not build a second scheduler or a speculative plugin system.

Core framing and control/error/metadata contracts remain reusable. Current
transcription payloads stay typed. Separate common process mechanics from them
without inventing unimplemented TTS/chat/enhancement messages. If wire changes
are necessary, version and validate them; otherwise preserve protocol version 1.
Future cloud adapters reuse routing/accounting policies, not local process IPC.

## Whisper migration

Inspect transcribe.cpp 0.6.0 support for existing whisper.cpp `.bin` models. Use
the same `miril-runner-transcribe` execution loop and supervisor as Parakeet;
retain model-specific loading and capability metadata inside the runner adapter.
Preserve all existing `whisper:*` references, pinned URLs, hashes and local files.
Inspect runtime dispatch in `serve::model_loader`: remove the daemon's local
Whisper in-process execution path after migration. Keep desktop `miril-ui`'s
in-process backend until Phase 6; do not change that client in this slice.

Preserve language configuration/auto detection, response formats, timestamp
semantics, preload, keep_alive, cancellation, error mapping and Server-Timing.
Respect real runtime capabilities instead of claiming unsupported features.
If the existing weights are incompatible, report evidence and the smallest
compatible migration; do not silently download replacement weights or fake
success. Keep unsupported registry/runtime errors explicit.

## Validation

See [runner review](RUNNER_REVIEW_FOLLOWUP.md) and [measurements](ROADMAP.md).
