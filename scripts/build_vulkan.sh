#!/usr/bin/env bash
# Build an opt-in Vulkan-enabled melstride-runner-transcribe (Linux x86_64)
# with portable CPU flags and the Kestrel long-form port excluded, then verify it.
#
# CPU builds remain the default (scripts/package_transcribe.sh); this script is
# strictly opt-in and publishes nothing.
#
# Usage:
#   [MAX_GLIBC=2.35] [TRANSCRIBE_CPU=baseline] [VULKAN_PREFIX=DIR] \
#     bash scripts/build_vulkan.sh NEW_OUTPUT_DIR
#   [MAX_GLIBC=2.35] bash scripts/build_vulkan.sh --verify RUNNER
#
# Prerequisites:
#   cargo, rustc (x86_64-unknown-linux-gnu), cmake >= 3.19, glslc, jq, ldd,
#   readelf, nm, Vulkan headers/loader (libvulkan-dev / libvulkan.so.1), and
#   SPIRV-Headers (system-installed or under VULKAN_PREFIX / CMAKE_PREFIX_PATH).
#
# TRANSCRIBE_CPU is x86-64-v3 (default) or baseline (generic x86_64, no AVX).
# MAX_GLIBC fails the run if the staged binary requires a newer glibc.
# VULKAN_PREFIX optionally points to a local unpacked prefix (e.g. /path/to/usr)
# supplying cmake, glslc, SPIRV-Headers, Vulkan headers, and the link-time
# libvulkan.so without root or system installs.
# On Ubuntu 22.04 (glibc 2.35), scripts/setup_vulkan_toolchain_jammy.sh creates
# such a prefix from pinned LunarG packages, because Jammy's own packages lack
# glslc and ship Vulkan headers too old for the ggml shaders.
# The runner links the user's libvulkan.so.1 at run time and ships no Vulkan files.
set -euo pipefail

die() { printf 'build_vulkan.sh: %s\n' "$*" >&2; exit 1; }

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

check_glibc() {
  local runner=$1 max_glibc=$2 info glibc
  info=$(LC_ALL=C readelf --version-info -- "$runner") || die "readelf failed for $runner"
  # GLIBC_ABI_DT_RELR has no number but needs glibc 2.36. Other named versions
  # sort after numbers, so they land in $glibc and fail the format check.
  glibc=$(sed -n '/Name: GLIBC_/{s/.*Name: GLIBC_\([^ ]*\).*/\1/;s/^ABI_DT_RELR$/2.36/;p;}' <<<"$info" |
    LC_ALL=C sort -V | tail -n 1) || die "cannot parse glibc versions for $runner"
  [[ $glibc =~ ^[0-9]+(\.[0-9]+)+$ ]] || die "cannot determine required glibc for $runner: ${glibc:-none found}"
  printf 'melstride-runner-transcribe (vulkan) requires glibc >= %s\n' "$glibc"
  if [[ -n $max_glibc ]]; then
    printf '%s\n' "$glibc" "$max_glibc" | LC_ALL=C sort -V -C ||
      die "$runner requires glibc $glibc, above MAX_GLIBC=$max_glibc"
  fi
}

# A shipped binary must not reveal the builder's home, cargo cache, checkout or
# toolchain prefix. The build remaps these (see below); this proves it did.
check_no_build_paths() {
  local runner=$1 build_dir=$2 path
  for path in "${HOME:-}" "${CARGO_HOME:-}" "${VULKAN_PREFIX:-}" "$(dirname -- "$scripts")" "$build_dir"; do
    # Skip empty values and bare "/" (matches every path).
    [[ -n ${path//\//} ]] || continue
    if grep -aFq -- "${path%/}/" "$runner"; then
      die "$runner embeds a build path under $path"
    fi
  done
}

# The runner links the user's loader, which may be older than the SDK it was built
# against. Every vk* function it imports must exist in the loader that ldd resolves
# (on the Jammy build host, Ubuntu's 1.3.204 loader, the oldest we support).
check_loader_symbols() {
  local runner=$1 libs=$2 loader missing
  loader=$(sed -n 's/^[[:space:]]*libvulkan\.so\.1 => \([^ ]*\) .*/\1/p' <<<"$libs")
  [[ -f $loader ]] || die "cannot locate the libvulkan.so.1 that $runner resolves to"
  missing=$(comm -23 \
    <(nm -D --undefined-only -- "$runner" | awk '$1 == "U" && $2 ~ /^vk/ {print $2}' | LC_ALL=C sort -u) \
    <(nm -D --defined-only -- "$loader" | awk '$2 ~ /^[TW]$/ {print $3}' | LC_ALL=C sort -u)) ||
    die "cannot compare Vulkan symbols with $loader"
  [[ -z $missing ]] || die "$runner imports Vulkan functions missing from $loader: ${missing//$'\n'/ }"
}

verify_runner() {
  local runner=$1 max_glibc=$2 build_dir=${3:-} libs
  [[ -f $runner ]] || die "runner not found: $runner"
  bash "$scripts/package_transcribe.sh" --verify "$runner"
  # Check with LD_LIBRARY_PATH cleared so build-prefix or build-tree-only
  # libraries fail verification.
  libs=$(LC_ALL=C env -u LD_LIBRARY_PATH ldd -- "$runner") || die "ldd failed for $runner: $libs"
  if [[ $libs == *'not found'* ]]; then
    printf '%s\n' "$libs" >&2
    die "$runner has missing shared libraries"
  fi
  if [[ -n $build_dir && $libs == *"$build_dir/"* ]]; then
    printf '%s\n' "$libs" >&2
    die "$runner links build-tree-only libraries under $build_dir"
  fi
  if [[ -n ${VULKAN_PREFIX:-} && $libs == *"${VULKAN_PREFIX%/}/"* ]]; then
    printf '%s\n' "$libs" >&2
    die "$runner links build-prefix libraries under $VULKAN_PREFIX"
  fi
  [[ $libs == *'libvulkan.so.1'* ]] ||
    die "$runner does not link libvulkan.so.1 (not a Vulkan build)"
  check_loader_symbols "$runner" "$libs"
  check_glibc "$runner" "$max_glibc"
  check_no_build_paths "$runner" "$build_dir"
  printf 'Verified: %s links libvulkan.so.1 and excludes parakeet::longform\n' "$runner"
}

[[ $(uname -s)-$(uname -m) == Linux-x86_64 ]] || die 'Linux x86_64 only'

max_glibc=${MAX_GLIBC:-}
[[ -z $max_glibc || $max_glibc =~ ^[0-9]+(\.[0-9]+)+$ ]] || die "invalid MAX_GLIBC: $max_glibc"

if [[ ${1:-} == --verify ]]; then
  (( $# == 2 )) || die 'usage: build_vulkan.sh --verify RUNNER'
  for tool in ldd nm readelf; do
    command -v "$tool" >/dev/null || die "missing required tool: $tool"
  done
  verify_runner "$2" "$max_glibc"
  exit 0
fi

(( $# == 1 )) || die 'usage: build_vulkan.sh NEW_OUTPUT_DIR'
[[ -n $1 ]] || die 'output directory is empty'

case ${TRANSCRIBE_CPU:=x86-64-v3} in
  x86-64-v3) v3_flags=ON ;;
  baseline) v3_flags=OFF ;;
  *) die "invalid TRANSCRIBE_CPU: $TRANSCRIBE_CPU (want x86-64-v3 or baseline)" ;;
esac

out=$1
[[ $out == /* ]] || out=$PWD/$out
[[ ! -e $out && ! -L $out ]] || die "output already exists: $out"

# Prebuilt libraries or CMAKE_ARGS can override portable CPU and Kestrel pins.
if [[ -v TRANSCRIBE_DIR ]]; then
  die 'unset TRANSCRIBE_DIR: prebuilt libraries bypass portable CPU and Vulkan settings'
fi
[[ -z ${CMAKE_ARGS:-} ]] || die 'unset CMAKE_ARGS: it can override portable CPU and Kestrel settings (use TRANSCRIBE_CMAKE_ARGS)'

# Optional local unpacked prefix for build tools and extracted Vulkan loader
# (cmake, glslc, SPIRV-Headers, Vulkan headers, libvulkan.so).
vulkan_libdirs=()
if [[ -n ${VULKAN_PREFIX:-} ]]; then
  [[ -d $VULKAN_PREFIX ]] || die "VULKAN_PREFIX directory does not exist: $VULKAN_PREFIX"
  VULKAN_PREFIX=$(cd -- "$VULKAN_PREFIX" && pwd -P)
  prefix=$VULKAN_PREFIX
  if [[ ! -d $prefix/bin && -d $prefix/usr/bin ]]; then
    prefix=$prefix/usr
  elif [[ ! -d $prefix/lib && ! -d $prefix/lib/x86_64-linux-gnu && -d $prefix/usr/lib ]]; then
    prefix=$prefix/usr
  fi
  [[ -d $prefix/bin ]] && export PATH="$prefix/bin:$PATH"
  for libdir in "$prefix/lib/x86_64-linux-gnu" "$prefix/lib"; do
    [[ -d $libdir ]] || continue
    vulkan_libdirs+=("$libdir")
  done
  if (( ${#vulkan_libdirs[@]} > 0 )); then
    vulkan_lib_path=$(IFS=:; printf '%s' "${vulkan_libdirs[*]}")
    export LD_LIBRARY_PATH="$vulkan_lib_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LIBRARY_PATH="$vulkan_lib_path${LIBRARY_PATH:+:$LIBRARY_PATH}"
  fi
  export CMAKE_PREFIX_PATH="$prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
fi

for tool in cargo rustc cmake glslc jq ldd nm readelf sha256sum; do
  command -v "$tool" >/dev/null || die "missing required tool: $tool"
done

cmake_ver=$(cmake --version | awk 'NR==1 {print $3}')
[[ $cmake_ver =~ ^[0-9]+(\.[0-9]+)+$ ]] || die "cannot parse cmake version: ${cmake_ver:-empty}"
printf '%s\n' '3.19' "$cmake_ver" | LC_ALL=C sort -V -C ||
  die "CMake 3.19 or newer is required (found $cmake_ver)"

glslc --version >/dev/null || die 'glslc failed to run (check libshaderc / LD_LIBRARY_PATH)'

cd -- "$scripts/.."
[[ $(rustc -vV | grep "^host: ") == "host: x86_64-unknown-linux-gnu" ]] || die 'GNU Linux host required'

hook=$scripts/omit_kestrel.cmake
[[ -f $hook ]] || die "missing Kestrel exclusion hook: $hook"
hash=$(sha256sum < "$hook")

# Keep CPU codegen portable across x86-64 hosts (never tune to the build host)
# and exclude Kestrel via CMAKE_PROJECT_transcribe_INCLUDE.
cpu_args=(-DGGML_NATIVE=OFF)
for flag in SSE42 AVX AVX2 BMI2 FMA F16C; do
  cpu_args+=("-DGGML_$flag=$v3_flags")
done
for flag in AVX_VNNI AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16 AMX_TILE AMX_INT8 AMX_BF16; do
  cpu_args+=("-DGGML_$flag=OFF")
done

# Map the builder's directories to fixed names in Rust panic locations and in C++
# __FILE__ strings, so the binary carries no home, cargo or checkout path.
remaps=("${CARGO_HOME:-${HOME:?HOME is not set}/.cargo}=/cargo" "$(pwd -P)=/src")
[[ -z ${VULKAN_PREFIX:-} ]] || remaps+=("${VULKAN_PREFIX%/}=/vulkan-toolchain")
rust_flags=()
cc_flags=()
for map in "${remaps[@]}"; do
  rust_flags+=("--remap-path-prefix=$map")
  cc_flags+=("-ffile-prefix-map=$map")
done
# Pass explicit native search paths to rustc so rust-lld resolves -lvulkan from
# an extracted VULKAN_PREFIX without relying on system libvulkan-dev.
if (( ${#vulkan_libdirs[@]} > 0 )); then
  for libdir in "${vulkan_libdirs[@]}"; do
    rust_flags+=("-L" "native=$libdir")
  done
fi
if [[ -n ${CARGO_ENCODED_RUSTFLAGS:-} ]]; then
  # Cargo ignores RUSTFLAGS while this is set, so extend it (0x1f separates flags).
  CARGO_ENCODED_RUSTFLAGS+=$(printf '\x1f%s' "${rust_flags[@]}")
  export CARGO_ENCODED_RUSTFLAGS
elif [[ -z ${RUSTFLAGS:-} ]]; then
  # Prefer CARGO_ENCODED_RUSTFLAGS when RUSTFLAGS is unset so paths with spaces survive.
  CARGO_ENCODED_RUSTFLAGS=$(IFS=$'\x1f'; printf '%s' "${rust_flags[*]}")
  export CARGO_ENCODED_RUSTFLAGS
else
  export RUSTFLAGS="$RUSTFLAGS ${rust_flags[*]}"
fi
export CFLAGS="${CFLAGS:+$CFLAGS }${cc_flags[*]}" CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }${cc_flags[*]}"

export TRANSCRIBE_CMAKE_ARGS="${TRANSCRIBE_CMAKE_ARGS:+$TRANSCRIBE_CMAKE_ARGS }\"-DCMAKE_PROJECT_transcribe_INCLUDE=$hook\" -DOMIT_KESTREL_SHA256=${hash%% *} ${cpu_args[*]}"

bin=melstride-runner-transcribe
exe=$(cargo build --locked --release -p "$bin" --bin "$bin" --features vulkan \
  --message-format=json-render-diagnostics |
  jq -ser --arg bin "$bin" '.[] | select(.reason == "compiler-artifact" and .target.name == $bin and .executable) | .executable')
[[ -x $exe ]] || die "missing executable for $bin"

# Plain mkdir fails if the directory appeared during the build.
mkdir -- "$out"
install -m 755 -- "$exe" "$out/$bin"

verify_runner "$out/$bin" "$max_glibc" "$(dirname -- "$exe")"

printf 'Staged Vulkan runner (%s) in %s:\n' "$TRANSCRIBE_CPU" "$out"
printf '  %s\n' "$out/$bin"
printf 'Run with: MELSTRIDE_VULKAN_DEVICE=0 %s --model MODEL --backend vulkan\n' "$out/$bin"
