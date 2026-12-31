#!/usr/bin/env bash
# Stage the Linux x86_64 release files from already checked runners. Publishes nothing.
# Usage: bash scripts/stage_release.sh RUNNER_DIR NEW_OUTPUT_DIR
# RUNNER_DIR holds melstride-runner-transcribe (baseline), -x86-64-v3 and the
# opt-in -vulkan runner. The Vulkan runner is a separate catalog entry
# (transcribe-vulkan): it is installed only on request, never by a CPU install.
# The CLI is built last because it embeds the size and SHA-256 of every runner.
set -euo pipefail

tag=v0.1.0-alpha.3
base_url=https://github.com/kevnoutsawo/melstride/releases/download/$tag
max_glibc=2.35

die() { printf 'stage_release.sh: %s\n' "$*" >&2; exit 1; }

(( $# == 2 )) || die 'usage: stage_release.sh RUNNER_DIR NEW_OUTPUT_DIR'
runners=$(realpath -e -- "$1")
out=$(realpath -m -- "$2")
[[ ! -e $out ]] || die "output already exists: $out"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Installed runners are stored per engine version and never replaced. An alpha
# reporting the final version would block that release from installing its own.
metadata=$(cargo metadata --locked --no-deps --format-version 1)
version=$(jq -r '.packages[] | select(.name == "melstride") | .version' <<<"$metadata")
[[ v$version == "$tag" ]] || die "workspace version $version does not match $tag; update Cargo.toml and Cargo.lock"

for runner in "$runners"/melstride-runner-transcribe{,-x86-64-v3}; do
  bash scripts/package_transcribe.sh --verify "$runner"
done
# Kestrel exclusion, libvulkan.so.1 link, glibc ceiling and no builder paths.
MAX_GLIBC=$max_glibc bash scripts/build_vulkan.sh --verify "$runners/melstride-runner-transcribe-vulkan"
cpu_sum=$(sha256sum < "$runners/melstride-runner-transcribe")
[[ $cpu_sum != "$(sha256sum < "$runners/melstride-runner-transcribe-vulkan")" ]] ||
  die 'the Vulkan runner is identical to the CPU runner'
mkdir -p -- "$out"
install -m 755 -- "$runners"/melstride-runner-transcribe{,-x86-64-v3,-vulkan} "$out/"
install -m 644 -- LICENSE NOTICE "$out/"
[[ -s THIRD_PARTY_NOTICES.md ]] || die 'missing or empty third-party notices'
grep -Fq 'The Linux alpha runners exclude the Kestrel-derived Parakeet segmenter.' THIRD_PARTY_NOTICES.md ||
  die 'notices must identify the excluded Parakeet segmenter'
if grep -Fq 'src/arch/parakeet/longform.cpp' THIRD_PARTY_NOTICES.md; then
  die 'notices list the excluded Parakeet segmenter as a bundled source'
fi
install -m 644 -- THIRD_PARTY_NOTICES.md "$out/"

embedded=crates/melstride/backends.json
backup=$(mktemp)
cp -- "$embedded" "$backup"
trap 'cp -- "$backup" "$embedded"; rm -f -- "$backup"' EXIT
python3 -B scripts/catalog.py "$out" --base-url "$base_url" > "$out/backends.json"
# Exactly these entries, so a stray runner file can never ship in the catalog.
jq -e '.[0].runners | keys == ["transcribe", "transcribe-vulkan", "transcribe-x86-64-v3"]' \
  "$out/backends.json" >/dev/null || die 'catalog must list transcribe, transcribe-x86-64-v3 and transcribe-vulkan'
cp -- "$out/backends.json" "$embedded"
cargo build --locked --release -p melstride --bin melstride
cli=$out/melstride
install -m 755 -- "$(jq -r .target_directory <<<"$metadata")/release/melstride" "$cli"

python3 -c 'import pathlib, sys
catalog, cli = (pathlib.Path(p).read_bytes() for p in sys.argv[1:])
sys.exit(catalog not in cli)' "$out/backends.json" "$cli" || die 'CLI does not embed the staged catalog'
[[ $("$cli" --version) == "melstride $version" ]] || die 'CLI reports the wrong version'

# package.sh applies the same glibc check to the runners.
libs=$(LC_ALL=C ldd "$cli") || die "ldd failed: $libs"
[[ $libs != *'not found'* ]] || die "missing libraries: $libs"
info=$(LC_ALL=C readelf --version-info -- "$cli")
glibc=$(sed -n '/Name: GLIBC_/{s/.*Name: GLIBC_\([^ ]*\).*/\1/;s/^ABI_DT_RELR$/2.36/;p;}' <<<"$info" |
  LC_ALL=C sort -V | tail -n 1)
[[ $glibc =~ ^[0-9]+(\.[0-9]+)+$ ]] || die "cannot determine required glibc: ${glibc:-none found}"
printf '%s\n' "$glibc" "$max_glibc" | LC_ALL=C sort -V -C || die "CLI requires glibc $glibc, above $max_glibc"
printf 'melstride requires glibc >= %s\n' "$glibc"

# Bare file names, so users can run sha256sum -c beside the downloads.
sums=$(cd -- "$out" && sha256sum -- *)
printf '%s\n' "$sums" > "$out/SHA256SUMS"
printf 'Staged %s in %s:\n%s\n' "$tag" "$out" "$sums"
