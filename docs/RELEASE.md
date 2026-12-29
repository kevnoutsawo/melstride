# Release checklist: manual alpha

## Alpha.2

`v0.1.0-alpha.2` reuses the alpha.1 file names with the new version: Linux x64
files, a Windows x64 `.zip` and a macOS arm64 `.tar.gz`, all unsigned. The text
users see is [RELEASE_NOTES.md](../RELEASE_NOTES.md). Stop at any failed check;
record commit, hashes and results. The steps below stage and verify the files.

- [ ] Set the workspace version to `0.1.0-alpha.2` in `Cargo.toml` and
      `Cargo.lock`. Packaging reads this version: `scripts/native_package.py`
      names the archives from it, and `scripts/catalog.py` writes it into the
      Linux catalog.
- [ ] Update every place that still pins `v0.1.0-alpha.1`: the `tag` in
      `scripts/stage_release.sh` (it also builds the runner URLs from it), the
      `RELEASE_TAG`, `SOURCE_SHA` and asset names in
      `.github/workflows/native-alpha.yml`, and the artifact name in
      `.github/workflows/packages.yml`. A stale tag makes the Linux CLI embed
      alpha.1 download URLs, which would break the on-demand runner install.
- [ ] Linux x64: stage as in sections 2 and 3 below. Files: `melstride`,
      `melstride-runner-transcribe`, `melstride-runner-transcribe-x86-64-v3`,
      `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `backends.json`,
      `SHA256SUMS`. Run `sha256sum -c SHA256SUMS` on the staged directory.
- [ ] Windows x64 and macOS arm64: on a native host of each, run
      `python scripts/native_package.py`, then
      `python scripts/native_smoke.py dist/<archive>`. Each archive holds one
      directory with the CLI, the runner, `LICENSE`, `NOTICE` and
      `THIRD_PARTY_NOTICES.md`, plus a sibling `.sha256` file. The smoke test
      needs network for the model pull and the sample.
- [ ] Upload the exact verified bytes. Never replace bytes under a published
      tag; fix forward with a new version.
- [ ] Re-read the claims in the notes against [MODELS.md](MODELS.md) and
      [STREAMING.md](STREAMING.md): 26 transcription variants, 18 experimental,
      6 of the 18 tried (Linux CPU, one short clip), streaming experimental and
      Rust only, Voxtral not realtime on the tested CPU.

## Alpha.1 checklist (history)

For `kevnoutsawo/melstride`, going from private to public. Target:
`v0.1.0-alpha.1`, Linux x86-64 CPU transcription (published earlier). Stop at any failed check.
Record commit, hashes and results. The sections below are the original alpha.1
steps, kept unchanged except for this heading; reuse them for alpha.2 with the
version changed.

## 1. Review before exposure
- [ ] Scan all branches, tags and history for secrets, personal data and internal
      notes. Revoke any leaked secret; deleting the file is not enough.
- [ ] Review issues, pull requests, comments, releases, wiki and attachments.
- [ ] Review GitHub Actions logs, summaries, caches and artifacts. On a public
      repository, any signed-in user can download remaining artifacts.
- [ ] Review all docs and code comments as public text.
- [ ] Check `LICENSE`, `NOTICE`, Rust dependency and native library licenses.
      Ship the required notices with the binaries.
- [ ] Check model terms in `crates/melstride-models/manifest.toml`. Weights are
      licensed separately; Llama and Gemma entries carry use restrictions.

## 2. Prepare the release commit
Both checks must pass before you start staging.

- [ ] Review [native attributions](LICENSING.md) and verify the notice generator
      against the release dependencies. Staging generates notices and stops if
      the file is missing or empty. Review the actual file before publication.
- [ ] Set the workspace version to `0.1.0-alpha.1` in `Cargo.toml`, update
      `Cargo.lock` and commit both. `scripts/stage_release.sh` rejects any other
      version. This keeps an alpha from occupying the runner directory of the
      final `0.1.0`.

## 3. Stage privately
- [ ] Use only the transcription packaging wrapper. Verify both binaries with
      `bash scripts/package_transcribe.sh --verify PATH`. Stock builds include
      the Kestrel port. Document the single-segment limit for VAD-head models.
- [ ] While the repository is private, run the `Candidate packages` workflow
      manually on the release commit. Pushes do not run the staging job.

The workflow uses stable Rust on Ubuntu 22.04. It builds and checks the runners
(glibc 2.35 ceiling, no AVX-512, startup), then `scripts/stage_release.sh`:

- copies the baseline and x86-64-v3 transcribe runners, `LICENSE`, `NOTICE` and
  `THIRD_PARTY_NOTICES.md`;
- writes `backends.json` with sizes, SHA-256 values and
  `v0.1.0-alpha.1` release URLs;
- builds the CLI with that catalog embedded, then restores the source
  `backends.json`. Do not edit it or build the CLI by hand;
- checks the CLI's version, embedded catalog, libraries and glibc requirement;
- writes `SHA256SUMS`.

The workflow then smoke-tests both runners with `whisper:tiny` and publishes
nothing.

- [ ] Before the 14-day expiry, download the artifact
      `melstride-v0.1.0-alpha.1-linux-x86_64-<commit SHA>`, not the runner
      candidates. From its root, run `sha256sum -c SHA256SUMS`.
- [ ] Keep these exact bytes. Do not rebuild between verification and upload.

No binary signing yet; say so in the release notes. SHA-256 detects changed or
damaged files. It does not prove who built them.

## 4. Rehearse privately
Private release URLs do not work anonymously, so use a local catalog.

- [ ] In the downloaded directory, restore executable bits (artifacts drop them):
      `chmod +x melstride melstride-runner-transcribe*`
- [ ] From a checkout of the release commit, run
      `python3 scripts/catalog.py <staged directory> > local-catalog.json`.
- [ ] On a clean machine or user account, copy only `melstride` into an empty
      directory and set `MELSTRIDE_BACKEND_CATALOG` to the absolute path of
      `local-catalog.json`. Keep the staged runners at the paths it lists.
- [ ] Run `melstride pull whisper:tiny`, then
      `melstride run whisper:tiny <file.wav>`. Repeat with a Parakeet model.
- [ ] Test a baseline and an x86-64-v3 CPU. The CLI installs only the
      transcribe variant that matches the CPU.
- [ ] Disconnect the network and repeat `run`; also test `serve`. Cached models
      and runners must work. Uncached downloads must fail with a clear error.

## 5. Approval and publication
- [ ] Draft notes: alpha status, platform, glibc floor, no signing, known limits,
      SHA-256 values and rollback steps.
- [ ] **Get explicit approval from the repository owner before changing
      visibility.** Present the commit, assets and findings of sections 1-4.
- [ ] After approval, make the repository public and publish every staged file,
      unchanged, as prerelease `v0.1.0-alpha.1` on the release commit.
- [ ] From a clean environment with no GitHub sign-in or catalog override, verify
      downloaded SHA-256 values, then repeat first pull and offline use.

## 6. Rollback
- [ ] Remove or mark the bad release and say why. Revoke exposed credentials.
- [ ] Never replace bytes under a published tag: installed CLIs pin their hashes.
      Ship fixes under a new version and tag with a new catalog and CLI.
- [ ] Tell users to stop the server and remove the bad runner before replacing it;
      the CLI will not overwrite a different one. `melstride backend list` shows
      its path. Then run `melstride backend install transcribe`.
- [ ] Making the repository private again does not recall clones, forks or
      downloads, and it breaks anonymous runner installs.
