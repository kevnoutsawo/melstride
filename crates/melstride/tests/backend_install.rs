//! Verify CLI installation without changing a developer's real data directory.
//! Linux lets us isolate both config and data with XDG environment variables.
#![cfg(target_os = "linux")]

use melstride_models::compute_sha256;
use serde_json::json;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Runs whitespace-separated `args` from `dir`, with data, config and catalog inside it.
fn cli(dir: &Path, args: &str) -> Output {
    cli_with_env(env!("CARGO_BIN_EXE_melstride"), dir, args, &[])
}

fn cli_with_env(
    bin: impl AsRef<Path>,
    dir: &Path,
    args: &str,
    extra_env: &[(&str, &str)],
) -> Output {
    let mut cmd = Command::new(bin.as_ref());
    cmd.current_dir(dir)
        .env("XDG_DATA_HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join("config"))
        .env("MELSTRIDE_BACKEND_CATALOG", dir.join("catalog.json"))
        .env_remove("MELSTRIDE_VULKAN_DEVICE")
        // Nothing here may use the network, so send accidental requests to a dead proxy.
        .env("HTTPS_PROXY", "http://127.0.0.1:9")
        .env("HTTP_PROXY", "http://127.0.0.1:9")
        .args(args.split_whitespace());
    for &(k, v) in extra_env {
        if v.is_empty() && k == "MELSTRIDE_BACKEND_CATALOG" {
            cmd.env_remove(k);
        } else {
            cmd.env(k, v);
        }
    }
    cmd.output().unwrap()
}

fn isolated_cli_bin(dir: &Path) -> PathBuf {
    let bin_dir = dir.join("isolated-bin");
    fs::create_dir_all(&bin_dir).unwrap();
    let dst = bin_dir.join("melstride");
    fs::copy(env!("CARGO_BIN_EXE_melstride"), &dst).unwrap();
    fs::set_permissions(&dst, fs::Permissions::from_mode(0o700)).unwrap();
    dst
}

fn valid_short_wav() -> Vec<u8> {
    // 512 silent samples of 16 kHz mono PCM16, so the audio itself is valid.
    let mut wav = b"RIFF\x24\x04\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\
        \x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data\0\x04\0\0"
        .to_vec();
    wav.resize(44 + 1024, 0);
    wav
}

fn managed_root(dir: &Path) -> PathBuf {
    dir.join("melstride/runners")
        .join(env!("CARGO_PKG_VERSION"))
        .join(format!("linux-{}", std::env::consts::ARCH))
}

/// Creates a directory whose catalog can install every package from a local file.
fn setup(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("melstride-cli-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    let source = dir.join("source");
    fs::write(&source, b"test binary").unwrap();
    let vk_source = dir.join("source-vulkan");
    fs::write(&vk_source, b"test vulkan binary").unwrap();
    let package = json!({
        "source": source,
        "sha256": compute_sha256(&source).unwrap(),
        "bytes": source.metadata().unwrap().len()
    });
    let vk_package = json!({
        "source": vk_source,
        "sha256": compute_sha256(&vk_source).unwrap(),
        "bytes": vk_source.metadata().unwrap().len()
    });
    let catalog = json!({
        "engine": env!("CARGO_PKG_VERSION"),
        "os": "linux",
        "arch": std::env::consts::ARCH,
        "runners": {
            "transcribe": package,
            "transcribe-vulkan": vk_package,
            "llama": package,
            "onnx": package,
            "onnxruntime": package
        }
    });
    fs::write(dir.join("catalog.json"), catalog.to_string()).unwrap();
    dir
}

#[test]
fn isolated_cli_installs_only_the_requested_backend_and_reuses_it_offline() {
    let dir = std::env::temp_dir().join(format!("melstride-cli-install-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let source = dir.join("source");
    fs::write(&source, b"test binary").unwrap();
    let catalog = dir.join("catalog.json");
    let mut spec = json!({
        "engine":env!("CARGO_PKG_VERSION"),"os":"linux","arch":"wrong",
        "runners":{"transcribe":{
            "source":source, "sha256":compute_sha256(&source).unwrap(),
            "bytes":source.metadata().unwrap().len()
        }}
    });
    let invoke = || cli(&dir, "backend install transcribe");
    fs::write(&catalog, spec.to_string()).unwrap();
    let mismatch = invoke();
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("architecture"));
    assert!(!dir.join("melstride/runners").exists());
    spec["arch"] = json!(std::env::consts::ARCH);
    fs::write(&catalog, spec.to_string()).unwrap();
    let installed = invoke();
    assert!(installed.status.success(), "{installed:?}");
    fs::remove_file(source).unwrap();
    assert!(invoke().status.success());
    let root = managed_root(&dir);
    assert_eq!(
        fs::read(root.join("melstride-runner-transcribe")).unwrap(),
        b"test binary"
    );
    assert!(!root.join("melstride-runner-transcribe-vulkan").exists());
    assert!(!root.join("melstride-runner-onnx").exists());
    assert!(!root.join("melstride-runner-llama").exists());
    assert!(!root.join("libonnxruntime.so").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn onnxruntime_installs_alone_and_is_reused_offline() {
    let dir = setup("onnxruntime");
    let installed = cli(&dir, "backend install onnxruntime");
    assert!(installed.status.success(), "{installed:?}");
    fs::remove_file(dir.join("source")).unwrap();
    let reused = cli(&dir, "backend install onnxruntime");
    assert!(reused.status.success(), "{reused:?}");
    let root = managed_root(&dir);
    assert_eq!(
        fs::read(root.join("libonnxruntime.so")).unwrap(),
        b"test binary"
    );
    assert!(!root.join("melstride-runner-onnx").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn explicit_install_rejects_runner_dir_even_when_it_has_the_binary() {
    let dir = setup("runner-dir");
    let custom = dir.join("custom");
    fs::create_dir(&custom).unwrap();
    let runner = custom.join("melstride-runner-transcribe");
    fs::write(&runner, b"custom binary").unwrap();
    fs::set_permissions(&runner, fs::Permissions::from_mode(0o700)).unwrap();
    let config = dir.join("config/melstride");
    fs::create_dir_all(&config).unwrap();
    fs::write(
        config.join("config.toml"),
        format!("[daemon]\nrunner_dir = {custom:?}\n"),
    )
    .unwrap();

    let output = cli(&dir, "backend install transcribe");
    assert!(!output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("runner_dir"),
        "{output:?}"
    );
    assert!(!dir.join("melstride/runners").exists());
    assert_eq!(fs::read(runner).unwrap(), b"custom binary");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn invalid_run_and_vad_inputs_do_not_install_backends() {
    let dir = setup("invalid-inputs");
    // 512 silent samples of 16 kHz mono PCM16, so the audio itself is valid.
    let mut wav = b"RIFF\x24\x04\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\
        \x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data\0\x04\0\0"
        .to_vec();
    wav.resize(44 + 1024, 0);
    fs::write(dir.join("short.wav"), wav).unwrap();

    for args in [
        "run missing:unknown short.wav",
        "run qwen2.5:0.5b short.wav",
        "vad --model missing.onnx --wav short.wav",
        "vad --model source --runtime missing.so --wav short.wav",
    ] {
        let output = cli(&dir, args);
        assert!(!output.status.success(), "{args}: {output:?}");
        assert!(
            !dir.join("melstride/runners").exists(),
            "{args}: {output:?}"
        );
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn transcribe_vulkan_installs_alone_and_cpu_never_downloads_gpu_runner() {
    let dir = setup("vulkan-isolation");
    let bin = isolated_cli_bin(&dir);

    // CPU install with unreachable HTTPS transcribe-vulkan in catalog must never touch GPU runner.
    let cpu_source = dir.join("source");
    let cpu_only_catalog = json!({
        "engine": env!("CARGO_PKG_VERSION"),
        "os": "linux",
        "arch": std::env::consts::ARCH,
        "runners": {
            "transcribe": {
                "source": cpu_source,
                "sha256": compute_sha256(&cpu_source).unwrap(),
                "bytes": cpu_source.metadata().unwrap().len()
            },
            "transcribe-vulkan": {
                "source": "https://127.0.0.1:9/must-not-download-vulkan",
                "sha256": "a".repeat(64),
                "bytes": 123
            }
        }
    });
    fs::write(dir.join("cpu-catalog.json"), cpu_only_catalog.to_string()).unwrap();
    let cpu_install = cli_with_env(
        &bin,
        &dir,
        "backend install transcribe",
        &[(
            "MELSTRIDE_BACKEND_CATALOG",
            dir.join("cpu-catalog.json").to_str().unwrap(),
        )],
    );
    assert!(cpu_install.status.success(), "{cpu_install:?}");
    let root = managed_root(&dir);
    assert_eq!(
        fs::read(root.join("melstride-runner-transcribe")).unwrap(),
        b"test binary"
    );
    assert!(!root.join("melstride-runner-transcribe-vulkan").exists());

    // Now install transcribe-vulkan in a clean data dir and verify offline reuse + backend list.
    let vk_dir = setup("vulkan-only");
    let vk_bin = isolated_cli_bin(&vk_dir);
    let vk_install = cli_with_env(&vk_bin, &vk_dir, "backend install transcribe-vulkan", &[]);
    assert!(vk_install.status.success(), "{vk_install:?}");
    let vk_root = managed_root(&vk_dir);
    assert_eq!(
        fs::read(vk_root.join("melstride-runner-transcribe-vulkan")).unwrap(),
        b"test vulkan binary"
    );
    assert!(!vk_root.join("melstride-runner-transcribe").exists());

    // Remove source and re-run install offline: must verify existing file without downloading.
    fs::remove_file(vk_dir.join("source-vulkan")).unwrap();
    let vk_reuse = cli_with_env(&vk_bin, &vk_dir, "backend install transcribe-vulkan", &[]);
    assert!(vk_reuse.status.success(), "{vk_reuse:?}");

    let list = cli_with_env(&vk_bin, &vk_dir, "backend list", &[]);
    assert!(list.status.success(), "{list:?}");
    let stdout = String::from_utf8_lossy(&list.stdout);
    assert!(stdout.contains("transcribe  missing"), "{stdout}");
    assert!(
        stdout.contains("transcribe-vulkan") && stdout.contains("18 bytes"),
        "{stdout}"
    );

    fs::remove_dir_all(dir).unwrap();
    fs::remove_dir_all(vk_dir).unwrap();
}

#[test]
fn runner_dir_rejects_transcribe_vulkan_install() {
    let dir = setup("runner-dir-vulkan");
    let custom = dir.join("custom");
    fs::create_dir(&custom).unwrap();
    let config = dir.join("config/melstride");
    fs::create_dir_all(&config).unwrap();
    fs::write(
        config.join("config.toml"),
        format!("[daemon]\nrunner_dir = {custom:?}\n"),
    )
    .unwrap();

    let output = cli(&dir, "backend install transcribe-vulkan");
    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("runner_dir") && stderr.contains("transcribe-vulkan"),
        "{stderr}"
    );
    assert!(!dir.join("melstride/runners").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn vulkan_env_selects_vulkan_runner_exclusively_on_pull_run_and_offline_missing_driver() {
    let dir = setup("vulkan-pull-run");
    let bin = isolated_cli_bin(&dir);
    let cfg_dir = dir.join("config/melstride");
    fs::create_dir_all(&cfg_dir).unwrap();
    // Ensure `pull` never contacts any host daemon running on the default port.
    fs::write(cfg_dir.join("config.toml"), "[daemon]\nport = 9\n").unwrap();

    // Invalid MELSTRIDE_VULKAN_DEVICE must fail before installing anything on pull or run.
    fs::write(dir.join("short.wav"), valid_short_wav()).unwrap();
    let registry = melstride_models::ModelRegistry::with_default_models();
    let whisper_tiny = registry.resolve("whisper:tiny").unwrap();
    let dm = melstride_models::DownloadManager::new(dir.join("melstride/models"));
    let model_path = dm.model_path(whisper_tiny);
    fs::create_dir_all(model_path.parent().unwrap()).unwrap();
    fs::File::create(&model_path)
        .unwrap()
        .set_len(whisper_tiny.size_bytes)
        .unwrap();

    for (args, bad) in [
        ("pull whisper:tiny", "-1"),
        ("run whisper:tiny short.wav", "abc"),
    ] {
        let out = cli_with_env(&bin, &dir, args, &[("MELSTRIDE_VULKAN_DEVICE", bad)]);
        assert!(!out.status.success(), "{args} {bad}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("MELSTRIDE_VULKAN_DEVICE") && stderr.contains(bad),
            "{stderr}"
        );
        assert!(!dir.join("melstride/runners").exists());
    }

    // With MELSTRIDE_VULKAN_DEVICE=0, `pull` must select ONLY transcribe-vulkan (never CPU).
    let vk_stub = dir.join("vk-driver-missing-stub");
    fs::write(
        &vk_stub,
        "#!/bin/sh\necho 'melstride-runner-transcribe-vulkan: error while loading shared libraries: libvulkan.so.1: cannot open shared object file' >&2\nexit 127\n",
    )
    .unwrap();
    let pull_catalog = json!({
        "engine": env!("CARGO_PKG_VERSION"),
        "os": "linux",
        "arch": std::env::consts::ARCH,
        "runners": {
            "transcribe": {
                "source": "https://127.0.0.1:9/must-not-download-cpu",
                "sha256": "b".repeat(64),
                "bytes": 123
            },
            "transcribe-vulkan": {
                "source": vk_stub,
                "sha256": compute_sha256(&vk_stub).unwrap(),
                "bytes": vk_stub.metadata().unwrap().len()
            }
        }
    });
    fs::write(dir.join("pull-catalog.json"), pull_catalog.to_string()).unwrap();

    // `pull` installs transcribe-vulkan first, then fails verifying the sparse placeholder weights
    // (or attempting network on dead proxy), proving CPU runner was never downloaded.
    let _pull_out = cli_with_env(
        &bin,
        &dir,
        "pull whisper:tiny",
        &[
            ("MELSTRIDE_VULKAN_DEVICE", "0"),
            (
                "MELSTRIDE_BACKEND_CATALOG",
                dir.join("pull-catalog.json").to_str().unwrap(),
            ),
        ],
    );
    let root = managed_root(&dir);
    assert!(root.join("melstride-runner-transcribe-vulkan").is_file());
    assert!(!root.join("melstride-runner-transcribe").exists());

    // Recreate sparse model file if pull deleted mismatched placeholder.
    if !model_path.exists() {
        fs::create_dir_all(model_path.parent().unwrap()).unwrap();
        fs::File::create(&model_path)
            .unwrap()
            .set_len(whisper_tiny.size_bytes)
            .unwrap();
    }

    // Place a CPU runner beside it too, then delete catalogs & stub so nothing can download.
    let cpu_installed = root.join("melstride-runner-transcribe");
    fs::write(
        &cpu_installed,
        "#!/bin/sh\necho 'CPU RUNNER INVOKED' >&2\nexit 99\n",
    )
    .unwrap();
    fs::set_permissions(&cpu_installed, fs::Permissions::from_mode(0o700)).unwrap();
    fs::remove_file(dir.join("pull-catalog.json")).unwrap();
    fs::remove_file(dir.join("catalog.json")).unwrap();
    fs::remove_file(&vk_stub).unwrap();

    // Offline `run` with MELSTRIDE_VULKAN_DEVICE=0 must reuse installed Vulkan binary without
    // downloading, never fall back to CPU runner, and report a clear missing-driver error.
    let run_missing_driver = cli_with_env(
        &bin,
        &dir,
        "run whisper:tiny short.wav",
        &[
            ("MELSTRIDE_VULKAN_DEVICE", "0"),
            ("MELSTRIDE_BACKEND_CATALOG", ""),
        ],
    );
    assert!(!run_missing_driver.status.success());
    let stderr = String::from_utf8_lossy(&run_missing_driver.stderr);
    assert!(
        stderr.contains("Vulkan runtime/driver unavailable")
            && stderr.contains("refusing CPU fallback")
            && !stderr.contains("CPU RUNNER INVOKED"),
        "{stderr}"
    );

    // Removing the Vulkan binary while keeping CPU binary installed: offline `run` with
    // MELSTRIDE_VULKAN_DEVICE=0 must fail clearly without falling back to CPU or downloading.
    fs::remove_file(root.join("melstride-runner-transcribe-vulkan")).unwrap();
    let run_no_vk_bin = cli_with_env(
        &bin,
        &dir,
        "run whisper:tiny short.wav",
        &[
            ("MELSTRIDE_VULKAN_DEVICE", "0"),
            ("MELSTRIDE_BACKEND_CATALOG", ""),
        ],
    );
    assert!(!run_no_vk_bin.status.success());
    let stderr = String::from_utf8_lossy(&run_no_vk_bin.stderr);
    assert!(
        stderr.contains("transcribe-vulkan") && !stderr.contains("CPU RUNNER INVOKED"),
        "{stderr}"
    );

    fs::remove_dir_all(dir).unwrap();
}
