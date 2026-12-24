#!/usr/bin/env bash
# Build and stage standalone runner binaries (Linux x86_64). Publishes nothing.
# Usage: [MAX_GLIBC=2.35] [TRANSCRIBE_CPU=baseline] bash scripts/package.sh NEW_OUTPUT_DIR {transcribe|llama|onnx}...
# TRANSCRIBE_CPU is x86-64-v3 (default) or baseline (generic x86_64, no AVX requirement).
# MAX_GLIBC fails the run if a staged binary needs a newer glibc.
# Test: MAX_GLIBC=2.0 must fail, MAX_GLIBC=99.0 must pass, MAX_GLIBC=abc must fail before building.
set -euo pipefail

die() { printf 'package.sh: %s\n' "$*" >&2; exit 1; }

[[ $(uname -s)-$(uname -m) == Linux-x86_64 ]] || die 'Linux x86_64 only'
(( $# >= 2 )) || die 'usage: package.sh NEW_OUTPUT_DIR {transcribe|llama|onnx}...'
max_glibc=${MAX_GLIBC:-}
[[ -z $max_glibc || $max_glibc =~ ^[0-9]+(\.[0-9]+)+$ ]] || die "invalid MAX_GLIBC: $max_glibc"
case ${TRANSCRIBE_CPU:=x86-64-v3} in
  x86-64-v3) v3_flags=ON ;;
  baseline) v3_flags=OFF ;;
  *) die "invalid TRANSCRIBE_CPU: $TRANSCRIBE_CPU (want x86-64-v3 or baseline)" ;;
esac
[[ -n $1 ]] || die 'output directory is empty'
out=$1
[[ $out == /* ]] || out=$PWD/$out
shift
[[ ! -e $out && ! -L $out ]] || die "output already exists: $out"

# Without these features, llama and onnx compile as stubs.
declare -A features=([transcribe]='' [llama]=llama-cpp [onnx]=onnx)
declare -A seen=()
for name in "$@"; do
  case $name in
    transcribe|llama|onnx) ;;
    *) die "unknown runner: $name" ;;
  esac
  [[ -z ${seen[$name]:-} ]] || die "duplicate runner: $name"
  seen[$name]=1
done

# A prebuilt library bypasses all CMake instruction-set limits below.
if [[ -n ${seen[transcribe]:-} && -v TRANSCRIBE_DIR ]]; then
  die 'unset TRANSCRIBE_DIR: prebuilt libraries bypass portable CPU settings'
fi
for tool in cargo jq ldd readelf; do
  command -v "$tool" >/dev/null || die "missing required tool: $tool"
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ $(rustc -vV | grep "^host: ") == "host: x86_64-unknown-linux-gnu" ]] || die "GNU Linux host required"

# The packaged transcribe runner must not inherit the build host's CPU features:
# a native build on an AVX-512 CI host dies with SIGILL on CPUs without it.
# Target x86-64-v3 unless TRANSCRIBE_CPU=baseline. Every flag is explicit so a stale CMake cache cannot keep an
# old value, and ours come last so they win over a caller's TRANSCRIBE_CMAKE_ARGS.
if [[ -n ${seen[transcribe]:-} ]]; then
  # The build script applies CMAKE_ARGS after TRANSCRIBE_CMAKE_ARGS, so it could undo the pins.
  [[ -z ${CMAKE_ARGS:-} ]] || die 'unset CMAKE_ARGS: it can override the portable CPU baseline (use TRANSCRIBE_CMAKE_ARGS)'
  cpu_args=(-DGGML_NATIVE=OFF)
  for flag in SSE42 AVX AVX2 BMI2 FMA F16C; do
    cpu_args+=("-DGGML_$flag=$v3_flags")
  done
  for flag in AVX_VNNI AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16 AMX_TILE AMX_INT8 AMX_BF16; do
    cpu_args+=("-DGGML_$flag=OFF")
  done
  # Only the transcribe build script reads this variable.
  export TRANSCRIBE_CMAKE_ARGS="${TRANSCRIBE_CMAKE_ARGS:+$TRANSCRIBE_CMAKE_ARGS }${cpu_args[*]}"
fi

declare -A outputs=()

# One cargo call per runner keeps feature unification from crossing runners.
for name in "$@"; do
  bin=melstride-runner-$name
  args=(--locked --release -p "$bin" --bin "$bin")
  [[ -z ${features[$name]} ]] || args+=(--features "${features[$name]}")
  outputs[$name]=$(cargo build "${args[@]}" --message-format=json-render-diagnostics |
    jq -ser --arg bin "$bin" '.[] | select(.reason == "compiler-artifact" and .target.name == $bin and .executable) | .executable')
  [[ -x ${outputs[$name]} ]] || die "missing executable for $bin"
done

# Plain mkdir fails if the directory appeared during the build.
mkdir -- "$out"

for name in "$@"; do
  bin=melstride-runner-$name
  install -m 755 -- "${outputs[$name]}" "$out/$bin"
  # Check the staged copy, so libraries found only beside the build output fail.
  libs=$(LC_ALL=C env -u LD_LIBRARY_PATH ldd "$out/$bin") || die "ldd failed for $bin: $libs"
  if [[ $libs == *'not found'* || $libs == *"$(dirname -- "${outputs[$name]}")/"* ]]; then
    printf '%s\n' "$libs" >&2
    die "$bin has missing or build-tree-only libraries"
  fi

  info=$(LC_ALL=C readelf --version-info -- "$out/$bin") || die "readelf failed for $bin"
  # GLIBC_ABI_DT_RELR has no number but needs glibc 2.36. Other named versions
  # sort after numbers, so they land in $glibc and fail the format check.
  glibc=$(sed -n '/Name: GLIBC_/{s/.*Name: GLIBC_\([^ ]*\).*/\1/;s/^ABI_DT_RELR$/2.36/;p;}' <<<"$info" |
    LC_ALL=C sort -V | tail -n 1) || die "cannot parse glibc versions for $bin"
  [[ $glibc =~ ^[0-9]+(\.[0-9]+)+$ ]] || die "cannot determine required glibc for $bin: ${glibc:-none found}"
  printf '%s requires glibc >= %s\n' "$bin" "$glibc"
  if [[ -n $max_glibc ]]; then
    printf '%s\n' "$glibc" "$max_glibc" | LC_ALL=C sort -V -C ||
      die "$bin requires glibc $glibc, above MAX_GLIBC=$max_glibc"
  fi
done

printf 'Staged in %s:\n' "$out"
printf '  melstride-runner-%s\n' "$@"
# ort uses load-dynamic, so ldd cannot see this dependency.
[[ -z ${seen[onnx]:-} ]] || printf 'Note: the onnx runner needs libonnxruntime.so at run time (pass --runtime or install onnxruntime).\n' >&2
