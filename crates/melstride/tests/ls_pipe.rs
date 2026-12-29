//! `melstride ls | head` must stop quietly when the reader closes the pipe.
#![cfg(target_os = "linux")]

use std::process::{Command, Stdio};

#[test]
fn ls_exits_cleanly_when_stdout_pipe_is_closed() {
    let dir = std::env::temp_dir().join(format!("melstride-ls-pipe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_melstride"))
        .arg("ls")
        .env("XDG_DATA_HOME", &dir)
        .env("XDG_CONFIG_HOME", dir.join("config"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Close the read end before the child prints (hardware detection runs first),
    // so its first write fails with EPIPE.
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert!(!stderr.contains("Broken pipe"), "{stderr}");
    assert!(out.status.success(), "{:?}\n{stderr}", out.status);
}
