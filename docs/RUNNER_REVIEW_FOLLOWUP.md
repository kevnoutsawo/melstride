> Historical engineering record from the Miril workspace. For current names, configuration and supported features see the [Melstride API](API.md).

# Runner final-review follow-up

The four findings from the final review were addressed and integrated locally.

## Changes

1. A shared cancellation flag is set on request drop and write timeout. The
   detached writer checks it while holding stdin, before beginning the frame.
   A cancelled request either never starts writing or finishes its complete frame
   before cancellation can follow it. Partial-frame protection is preserved.
2. Pending-request registration checks runner health under the pending-map lock.
   Teardown marks the runner dead before draining that same map, preventing
   requests from registering after the final failure notification.
3. Forced shutdown sends the kill signal before closing stdin, drains pending
   requests, and bounds the child exit wait to 500 ms. A child still waiting on
   the kernel is owned by a background reaper. Protocol-error cleanup uses the
   same bounded reaping helper. The kernel hang itself cannot safely be
   reproduced here; existing tests exercise userspace freezes.
4. Cold-load lease delivery and failed-delivery retention fallback now happen
   under one loaded-map lock. Returned unused leases are dropped after releasing
   that lock, avoiding recursive locking and protecting subsequent callers'
   retention settings.

## Validation

- New unit regression: inspect the actual pipe frames after dropping a request
  before stdin access; only Cancel may appear, never Transcribe or PCM.
- New unit regression: a registration waiting behind teardown cannot enter the
  already-drained pending map; its response channel closes immediately.
- Existing scheduler cancellation/retention and subprocess lifecycle tests pass.
- `cargo build --workspace`: passed.
- `cargo test --workspace`: passed; existing ignored tests remain ignored.
- `cargo clippy --workspace --all-targets -- -D warnings`: passed.
- Changed Rust files formatted; whitespace checks pass.

No new latency claim: real-model and GPU benchmarks were not rerun.
