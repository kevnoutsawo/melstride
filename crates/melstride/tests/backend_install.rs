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
    Command::new(env!("CARGO_BIN_EXE_melstride"))
        .current_dir(dir)
        .env("XDG_DATA_HOME", dir)
        .env("XDG_CONFIG_HOME", dir.join("config"))
        .env("MELSTRIDE_BACKEND_CATALOG", dir.join("catalog.json"))
        // Nothing here may use the network, so send accidental requests to a dead proxy.
        .env("HTTPS_PROXY", "http://127.0.0.1:9")
        .args(args.split_whitespace())
        .output()
        .unwrap()
}

fn managed_root(dir: &Path) -> PathBuf {
    dir.join("melstride/runners")
        .join(env!("CARGO_PKG_VERSION"))
        .join(format!("linux-{}", std::env::consts::ARCH))
}

/// Creates a directory whose catalog can install every package from a local file.
fn setup(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("melstride-cli-{label}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let source = dir.join("source");
    fs::write(&source, b"test binary").unwrap();
    let package = json!({
        "source": source,
        "sha256": compute_sha256(&source).unwrap(),
        "bytes": source.metadata().unwrap().len()
    });
    let catalog = json!({
        "engine": env!("CARGO_PKG_VERSION"),
        "os": "linux",
        "arch": std::env::consts::ARCH,
        "runners": {
            "transcribe": package,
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
