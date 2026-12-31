#!/usr/bin/env bash
# Unpack a pinned LunarG Vulkan SDK 1.4.313 build toolchain into a private prefix
# on Ubuntu 22.04 (Jammy), without root, apt, or any system change.
#
# Why: Jammy's own packages lack glslc, and its Vulkan headers (1.3.204) and
# SPIRV-Headers (1.3.216) are too old for the ggml Vulkan shaders. LunarG's
# Jammy repository ships shaderc (glslc), Vulkan headers, the loader's dev
# files and SPIRV-Headers. Each .deb is fetched over HTTPS and checked against
# the SHA-256 pinned below before it is unpacked with dpkg-deb -x.
#
# This only supplies BUILD tools. The Vulkan loader copied here is used to link
# and is never shipped: the runner links the user's libvulkan.so.1 at run time.
#
# Usage:  bash scripts/setup_vulkan_toolchain_jammy.sh PREFIX
#         VULKAN_PREFIX=PREFIX MAX_GLIBC=2.35 TRANSCRIBE_CPU=baseline \
#           bash scripts/build_vulkan.sh OUT_DIR
# Needs: curl, dpkg-deb, sha256sum. DEB_CACHE=DIR keeps downloads between runs.
set -euo pipefail

die() { printf 'setup_vulkan_toolchain_jammy.sh: %s\n' "$*" >&2; exit 1; }

base=https://packages.lunarg.com/vulkan
# sha256  path under $base (from dists/jammy/main/binary-amd64/Packages.gz)
debs=(
  '587b2d8e79416b394170ab61557c98765570cd153730f819a917866d78f45e1a pool/main/v/vulkan-headers/vulkan-headers_1.4.313.0~rc1-1lunarg22.04-1_all.deb'
  '0fc9b0587059230743433cdbfd5723dd16b2c13b4a05f397ae45047033f4ddd5 pool/main/v/vulkan-loader/libvulkan1_1.4.313.0~rc1-1lunarg22.04-1_amd64.deb'
  '93a2c6795f08263a66a1a54bf0f8b0627cc7d4c622b11a701ef670ac9c5d6f89 pool/main/v/vulkan-loader/libvulkan-dev_1.4.313.0~rc1-1lunarg22.04-1_amd64.deb'
  '9c72f6ccca5125cfb91bb0161d8841cc54059303cdb6c022d1f464c36029df7a pool/main/s/spirv-headers/spirv-headers_1.6.1+1.4.313.0~rc1-1lunarg22.04-1_all.deb'
  '53a024e2939e13e86caa49930450f38fdfbc528e129d8ecffc142d7e5ff27d5c pool/main/s/shaderc/shaderc_2025.2~rc1-1lunarg22.04-1_amd64.deb'
)

(( $# == 1 )) && [[ -n $1 ]] || die 'usage: setup_vulkan_toolchain_jammy.sh PREFIX'
[[ $(uname -s)-$(uname -m) == Linux-x86_64 ]] || die 'Linux x86_64 only'
for tool in curl dpkg-deb sha256sum; do
  command -v "$tool" >/dev/null || die "missing required tool: $tool"
done

prefix=$1
[[ $prefix == /* ]] || prefix=$PWD/$prefix
pins=$(printf '%s\n' "${debs[@]}" | sha256sum)
if [[ -f $prefix/.melstride-toolchain && $(<"$prefix/.melstride-toolchain") == "$pins" ]]; then
  printf 'Toolchain already present in %s\n' "$prefix"
else
  [[ ! -e $prefix ]] || die "prefix exists but is not this toolchain: $prefix"
  work=$(mktemp -d)
  trap 'rm -rf -- "$work"' EXIT
  cache=${DEB_CACHE:-$work}
  mkdir -p -- "$cache" "$work/root"
  for entry in "${debs[@]}"; do
    sum=${entry%% *}
    path=${entry#* }
    file=$cache/${path##*/}
    if [[ ! -f $file ]] || ! printf '%s  %s\n' "$sum" "$file" | sha256sum --check --status; then
      # --proto =https and --fail refuse redirects to plain HTTP and error pages.
      curl --proto '=https' --tlsv1.2 --fail --silent --show-error --location \
        --retry 3 --connect-timeout 20 --max-time 300 -o "$file.part" -- "$base/$path"
      mv -- "$file.part" "$file"
    fi
    printf '%s  %s\n' "$sum" "$file" | sha256sum --check --status ||
      die "SHA-256 mismatch for ${path##*/}"
    dpkg-deb -x "$file" "$work/root"
  done
  # Only after everything verified and unpacked: publish the prefix atomically.
  printf '%s' "$pins" > "$work/root/.melstride-toolchain"
  mkdir -p -- "$(dirname -- "$prefix")"
  mv -- "$work/root" "$prefix"
fi

# build_vulkan.sh accepts the prefix root or its usr/ directory.
glslc=$prefix/usr/bin/glslc
[[ -x $glslc ]] || die "glslc missing from $prefix/usr/bin"
LD_LIBRARY_PATH="$prefix/usr/lib/x86_64-linux-gnu" "$glslc" --version | head -n 1
[[ -f $prefix/usr/include/vulkan/vulkan.hpp ]] || die 'vulkan.hpp missing'
[[ -f $prefix/usr/lib/x86_64-linux-gnu/libvulkan.so ]] || die 'libvulkan.so link missing'
printf 'Ready. Build with:\n  VULKAN_PREFIX=%s MAX_GLIBC=2.35 TRANSCRIBE_CPU=baseline bash scripts/build_vulkan.sh OUT_DIR\n' "$prefix"
