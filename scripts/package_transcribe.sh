#!/usr/bin/env bash
# Build the transcribe runner without the Kestrel long-form port, then verify the binary.
# Usage: [MAX_GLIBC=2.35] [TRANSCRIBE_CPU=baseline] bash scripts/package_transcribe.sh NEW_OUTPUT_DIR
# Same settings as package.sh. Parakeet checkpoints with a VAD head reject audio
# longer than one segment with "input too long"; other models are unaffected.
# Test: package.sh NEW_DIR transcribe in a fresh CARGO_TARGET_DIR gives a stock runner;
# `package_transcribe.sh --verify NEW_DIR/melstride-runner-transcribe` must reject it.
set -euo pipefail

die() { printf 'package_transcribe.sh: %s\n' "$*" >&2; exit 1; }

verify() {
  local symbols
  symbols=$(nm -C -- "$1") || die "nm failed for $1"
  # Without this, a stripped binary would pass the next check.
  [[ $symbols == *'transcribe::parakeet::run_one_shot_inner('* ]] ||
    die 'Parakeet symbols not found; cannot verify a stripped binary'
  [[ $symbols != *'parakeet::longform::'* ]] || die 'binary contains parakeet::longform symbols'
  # Strings still tell the two versions of model.cpp apart if functions are inlined.
  grep -aFq -- 'parakeet: long-form segmentation is omitted from this build' "$1" ||
    die 'binary lacks the replacement long-form error'
  if grep -aFq -- 'parakeet long-form: %d scan blocks' "$1"; then
    die 'binary contains the original long-form driver'
  fi
  printf 'Verified: %s has no parakeet::longform code\n' "$1"
}

command -v nm >/dev/null || die 'missing required tool: nm'
if [[ ${1:-} == --verify ]]; then
  (( $# == 2 )) || die 'usage: package_transcribe.sh --verify RUNNER'
  verify "$2"
  exit
fi
(( $# == 1 )) || die 'usage: package_transcribe.sh NEW_OUTPUT_DIR'

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
hook=$scripts/omit_kestrel.cmake
hash=$(sha256sum < "$hook")
# Cargo reruns the native build only when this variable changes, so include the
# hook's hash. CMake itself ignores OMIT_KESTREL_SHA256.
export TRANSCRIBE_CMAKE_ARGS="${TRANSCRIBE_CMAKE_ARGS:+$TRANSCRIBE_CMAKE_ARGS }\"-DCMAKE_PROJECT_transcribe_INCLUDE=$hook\" -DOMIT_KESTREL_SHA256=${hash%% *}"

bash "$scripts/package.sh" "$1" transcribe
verify "$1/melstride-runner-transcribe"
