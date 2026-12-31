//! Opt-in CPU thread calibration loaded from a local `tune_threads.py` profile.
//!
//! Callers must skip this lookup when the user set a thread count explicitly.

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::UNIX_EPOCH;

use crate::runner::{
    RunnerSpawnOptions, TRANSCRIBE_RUNNER_BIN, TranscribeRunnerSelection,
    resolve_transcribe_runner, runner_binary_path,
};
use serde_json::Value;

/// Called once per model load on a blocking worker. Explicit threads take precedence.
pub(crate) fn apply(opts: &mut RunnerSpawnOptions, model: &Path, automatic: bool) {
    let cpu_selected = matches!(
        resolve_transcribe_runner(&opts.backend),
        Ok(TranscribeRunnerSelection::Cpu)
    );
    if !automatic || !cpu_selected || std::env::var_os(PROFILE_ENV).is_none() {
        return;
    }
    if let Ok(runner) = runner_binary_path(opts.runner_dir.as_deref(), TRANSCRIBE_RUNNER_BIN)
        && let Some(count) = calibrated_threads(&runner, model)
    {
        opts.threads = count;
        opts.tiny_threads = None;
    }
}

const PROFILE_ENV: &str = "MELSTRIDE_THREAD_PROFILE";
const MAX_PROFILE_LEN: u64 = 1024 * 1024;

/// Returns the measured thread count for this runner/model pair, or `None` when
/// no profile is configured or it does not match the current files and machine.
pub(crate) fn calibrated_threads(runner: &Path, model: &Path) -> Option<u32> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let profile = load_profile(Path::new(&std::env::var_os(PROFILE_ENV)?))?;
    // Also honours cgroup quotas, unlike the tuner's affinity count: a profile
    // measured under a CPU quota is ignored rather than risking oversubscription.
    let cpus = std::thread::available_parallelism().ok()?.get();
    recommended_threads(&profile, runner, model, &cpu_model()?, cpus as u64)
}

fn load_profile(path: &Path) -> Option<Value> {
    if !path.is_absolute() {
        return None;
    }
    let metadata = fs::metadata(path).ok()?;
    if !metadata.is_file() || metadata.len() > MAX_PROFILE_LEN {
        return None;
    }
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn cpu_model() -> Option<String> {
    let cpuinfo = BufReader::new(File::open("/proc/cpuinfo").ok()?);
    cpuinfo.lines().map_while(Result::ok).find_map(|line| {
        let (key, value) = line.split_once(':')?;
        let value = value.trim();
        (key.trim() == "model name" && !value.is_empty()).then(|| value.to_owned())
    })
}

fn recommended_threads(
    profile: &Value,
    runner: &Path,
    model: &Path,
    cpu: &str,
    cpus: u64,
) -> Option<u32> {
    let matches = profile["cpu"].as_str() == Some(cpu)
        && profile["available_cpus"].as_u64() == Some(cpus)
        && stamp_matches(profile, "runner", runner)
        && stamp_matches(profile, "model", model);
    if !matches {
        return None;
    }
    let threads = profile["recommended_threads"].as_u64()?;
    if !(1..=cpus).contains(&threads) {
        return None;
    }
    u32::try_from(threads).ok()
}

fn stamp_matches(profile: &Value, kind: &str, path: &Path) -> bool {
    file_stamp(path).is_some_and(|stamp| {
        stamp
            .iter()
            .all(|(field, value)| profile[format!("{kind}_{field}")].as_str() == Some(value))
    })
}

/// Cheap file identity: canonical path, size and mtime, never the contents.
fn file_stamp(path: &Path) -> Option<[(&'static str, String); 3]> {
    let path = fs::canonicalize(path).ok()?;
    let metadata = fs::metadata(&path).ok()?;
    let mtime = metadata.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some([
        ("path", path.to_str()?.to_owned()),
        ("size", metadata.len().to_string()),
        ("mtime_ns", mtime.as_nanos().to_string()),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;

    const CPU: &str = "Test CPU";
    const CPUS: u64 = 8;

    struct Fixture {
        dir: PathBuf,
        runner: PathBuf,
        model: PathBuf,
        profile: Value,
    }

    impl Fixture {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "melstride-thread-profile-{}-{name}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            let runner = dir.join("runner");
            let model = dir.join("model");
            fs::write(&runner, "runner").unwrap();
            fs::write(&model, "model").unwrap();

            let mut profile = json!({
                "cpu": CPU,
                "available_cpus": CPUS,
                "recommended_threads": 4,
            });
            for (kind, path) in [("runner", &runner), ("model", &model)] {
                for (field, value) in file_stamp(path).unwrap() {
                    profile[format!("{kind}_{field}")] = json!(value);
                }
            }
            Self {
                dir,
                runner,
                model,
                profile,
            }
        }

        fn threads(&self, profile: &Value) -> Option<u32> {
            recommended_threads(profile, &self.runner, &self.model, CPU, CPUS)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn accepts_only_a_fully_matching_profile() {
        let fixture = Fixture::new("match");
        assert_eq!(fixture.threads(&fixture.profile), Some(4));

        for key in fixture.profile.as_object().unwrap().keys() {
            let mut profile = fixture.profile.clone();
            profile[key.as_str()] = json!("stale");
            assert_eq!(fixture.threads(&profile), None, "stale {key}");
            profile.as_object_mut().unwrap().remove(key);
            assert_eq!(fixture.threads(&profile), None, "missing {key}");
        }
    }

    #[test]
    fn rejects_out_of_range_threads() {
        let fixture = Fixture::new("range");
        for threads in [json!(0), json!(-1), json!(2.5), json!(CPUS + 1)] {
            let mut profile = fixture.profile.clone();
            profile["recommended_threads"] = threads;
            assert_eq!(fixture.threads(&profile), None);
        }
    }

    #[test]
    fn rejects_changed_or_missing_model() {
        let fixture = Fixture::new("changed");
        fs::write(&fixture.model, "a different model").unwrap();
        assert_eq!(fixture.threads(&fixture.profile), None);
        fs::remove_file(&fixture.model).unwrap();
        assert_eq!(fixture.threads(&fixture.profile), None);
    }

    #[test]
    fn loads_only_valid_json_from_absolute_files() {
        let fixture = Fixture::new("load");
        let path = fixture.dir.join("profile.json");
        assert_eq!(load_profile(&path), None);
        fs::write(&path, "not json").unwrap();
        assert_eq!(load_profile(&path), None);
        fs::write(&path, fixture.profile.to_string()).unwrap();
        assert_eq!(load_profile(&path).as_ref(), Some(&fixture.profile));
        assert_eq!(load_profile(&fixture.dir), None);
        assert_eq!(load_profile(Path::new("profile.json")), None);
    }
}
