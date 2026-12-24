#!/usr/bin/env bash
# Build melstride-runner-transcribe variants for local benchmarks (Linux x86_64, offline).
# Usage: [PGO_TRAIN=EXECUTABLE] bash scripts/benchmark_builds.sh NEW_OUT {gcc-11|gcc-13|clang|native|lto|pgo}...
# Output: NEW_OUT/VARIANT/runner and toolchain.txt, next to the build trees. Nothing is deleted.
# gcc-13 is the portable baseline; every other variant changes one thing from it.
# Compilers resolve through PATH, so shims work.
# PGO_TRAIN gets the instrumented runner path as its only argument. The runner must
# exit normally: killing it with a signal loses the profile.
set -euo pipefail

die() { printf 'benchmark_builds.sh: %s\n' "$*" >&2; exit 1; }

# Sets cc and cxx for a variant.
pick_compiler() {
  case $1 in
    gcc-11) cc=gcc-11 cxx=g++-11 ;;
    clang) cc=clang cxx=clang++ ;;
    gcc-13|native|lto|pgo) cc=gcc-13 cxx=g++-13 ;;
    *) die "unknown variant: $1" ;;
  esac
}

[[ $(uname -s)-$(uname -m) == Linux-x86_64 ]] || die 'Linux x86_64 only'
(( $# >= 2 )) && [[ -n $1 ]] || die 'usage: benchmark_builds.sh NEW_OUT {gcc-11|gcc-13|clang|native|lto|pgo}...'
out=$(realpath -m -- "$1")
shift
# The path ends up in CMAKE_C_FLAGS, which is split on whitespace.
[[ $out =~ ^[A-Za-z0-9_./+@:-]+$ ]] || die "unsupported characters in path: $out"

# Check everything before the first long build.
tools=(cargo rustc cmake jq ld.bfd gcc-13)
declare -A seen=()
for variant in "$@"; do
  pick_compiler "$variant"
  [[ -z ${seen[$variant]:-} ]] || die "duplicate variant: $variant"
  seen[$variant]=1
  tools+=("$cc" "$cxx")
done
for tool in "${tools[@]}"; do
  command -v "$tool" >/dev/null || die "missing required tool: $tool"
done
if [[ -n ${seen[pgo]:-} ]]; then
  [[ -f ${PGO_TRAIN:-} && -x $PGO_TRAIN ]] || die 'pgo needs PGO_TRAIN=EXECUTABLE'
  train=$(realpath -- "$PGO_TRAIN")
fi

# CMake would silently add these to the pinned flags.
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
export CARGO_NET_OFFLINE=true
unset TRANSCRIBE_CMAKE_ARGS CMAKE_ARGS


cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
bin=melstride-runner-transcribe
manifest=$(cargo metadata --locked --offline --format-version 1 --filter-platform x86_64-unknown-linux-gnu |
  jq -er '[.packages[] | select(.name == "transcribe-cpp-sys") | .manifest_path] |
    if length == 1 then .[0] else error("expected one transcribe-cpp-sys package") end')
src=${manifest%/*}
mkdir -- "$out"

# build PHASE [CMAKE_ARG...]: uses root, cc, cxx, opts and link; sets exe.
build() {
  local phase=$1 prefix=$root/prefix-$1
  shift
  local args=(
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_INSTALL_LIBDIR=lib
    -DTRANSCRIBE_INSTALL=ON -DTRANSCRIBE_BUILD_TESTS=OFF -DTRANSCRIBE_BUILD_EXAMPLES=OFF
    -DTRANSCRIBE_BUILD_TOOLS=OFF -DTRANSCRIBE_BUILD_SHARED=OFF -DTRANSCRIBE_USE_OPENMP=OFF
    -DTRANSCRIBE_USE_SYSTEM_BLAS=OFF -DGGML_CCACHE=OFF "${opts[@]}" "$@"
  )
  printf 'Building %s (%s)\n' "$variant" "$phase" >&2
  printf '## cmake arguments (%s)\n%s\n' "$phase" "${args[*]}" >>"$root/toolchain.txt"
  CC=$cc CXX=$cxx cmake -S "$src" -B "$root/build" "${args[@]}"
  cmake --build "$root/build" -j4
  cmake --install "$root/build" --prefix "$prefix"
  # Unique prefixes force a native relink while reusing Rust dependencies.
  exe=$(TRANSCRIBE_DIR=$prefix cargo rustc --locked --release \
    -p "$bin" --bin "$bin" --message-format=json-render-diagnostics -- "${link[@]}" |
    jq -r --arg bin "$bin" 'select(.reason == "compiler-artifact" and .target.name == $bin and .executable) | .executable')
  [[ -x $exe ]] || die "missing executable for $variant ($phase)"
}

for variant in "$@"; do
  root=$out/$variant
  mkdir -- "$root"
  pick_compiler "$variant"
  opts=(-DGGML_NATIVE=OFF)
  for flag in SSE42 AVX AVX2 BMI2 FMA F16C; do opts+=("-DGGML_$flag=ON"); done
  # Use one linker driver for every variant, including GCC LTO and libgcov.
  link=(-Clinker=gcc-13 -Clink-arg=-fuse-ld=bfd -Clink-arg=-flto=4)
  case $variant in
    native) opts=(-DGGML_NATIVE=ON) ;;
    lto)
      opts+=(-DGGML_LTO=ON)
      # rustc cannot index slim GCC LTO objects, so give GNU ld the archives directly.
      link+=(-Clink-arg=-Wl,--start-group)
      for lib in ggml ggml-cpu ggml-base; do link+=("-Clink-arg=$root/prefix-release/lib/lib$lib.a"); done
      link+=(-Clink-arg=-Wl,--end-group -Clink-arg=-lstdc++ -Clink-arg=-lm)
      ;;
    pgo) link+=(-Clink-arg=-lgcov) ;;
  esac

  {
    for tool in "$cc" "$cxx" gcc-13 ld.bfd cmake cargo; do
      printf '## %s: %s\n' "$tool" "$(command -v "$tool")"
      "$tool" --version
    done
    printf '## rustc\n'
    rustc -vV
    printf '## source: %s\n## RUSTFLAGS: %s\n## link arguments\n%s\n' "$src" "${RUSTFLAGS:-}" "${link[*]}"
  } >"$root/toolchain.txt"

  if [[ $variant == pgo ]]; then
    data=$root/data
    mkdir -- "$data"
    flags="-fprofile-generate=$data -fprofile-update=atomic"
    build generate "-DCMAKE_C_FLAGS=$flags" "-DCMAKE_CXX_FLAGS=$flags"
    "$train" "$exe" || die 'PGO training failed'
    [[ -n $(find "$data" -type f -name '*ggml*.gcda' -size +0 -print -quit) ]] || die "no GGML profile data in $data"
    # Same build directory: GCC finds profiles by object path.
    flags="-fprofile-use=$data -Wno-missing-profile -fprofile-correction"
    build use "-DCMAKE_C_FLAGS=$flags" "-DCMAKE_CXX_FLAGS=$flags"
  else
    build release
  fi
  install -m 755 -- "$exe" "$root/runner"
done

printf 'Built:\n'
for variant in "$@"; do printf '  %s/%s/runner\n' "$out" "$variant"; done
