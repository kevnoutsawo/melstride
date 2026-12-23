//! Verify CLI installation without changing a developer's real data directory.
//! Linux lets us isolate both config and data with XDG environment variables.
#![cfg(target_os = "linux")]

use melstride_models::compute_sha256;
use serde_json::json;
use std::fs;
use std::process::Command;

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
    let invoke = || {
        Command::new(env!("CARGO_BIN_EXE_melstride"))
            .env("XDG_DATA_HOME", &dir)
            .env("XDG_CONFIG_HOME", dir.join("config"))
            .env("MELSTRIDE_BACKEND_CATALOG", &catalog)
            .args(["backend", "install", "transcribe"])
            .output()
            .unwrap()
    };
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
    let root = dir
        .join("melstride/runners")
        .join(env!("CARGO_PKG_VERSION"))
        .join(format!("linux-{}", std::env::consts::ARCH));
    assert_eq!(
        fs::read(root.join("melstride-runner-transcribe")).unwrap(),
        b"test binary"
    );
    assert!(!root.join("melstride-runner-onnx").exists());
    assert!(!root.join("melstride-runner-llama").exists());
    assert!(!root.join("libonnxruntime.so").exists());
    fs::remove_dir_all(dir).unwrap();
}
