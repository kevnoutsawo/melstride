//! Download manager: resumable, SHA-256-verified model downloads.
//!
//! Bytes land in `<file>.partial` and are hashed as they arrive (a resumed
//! download re-hashes the bytes already on disk first). Only a file whose
//! digest matches the manifest is renamed into place, so a final model file
//! is always a verified one.

use crate::types::{DownloadStatus, ModelInfo};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tracing::{debug, info};

/// Callback type for download progress updates.
/// Parameters: (bytes_downloaded, total_bytes_option).
pub type ProgressCallback = Box<dyn Fn(u64, Option<u64>) + Send>;

/// Manages downloading model files with integrity checks and resume support.
pub struct DownloadManager {
    /// Base directory where model files are stored.
    model_dir: PathBuf,
}

impl DownloadManager {
    /// Create a new download manager that stores models in the given directory.
    pub fn new(model_dir: PathBuf) -> Self {
        Self { model_dir }
    }

    /// Create a download manager using the platform-appropriate default directory.
    ///
    /// - Linux: `$XDG_DATA_HOME/melstride/models` or `~/.local/share/melstride/models`
    /// - macOS: `~/Library/Application Support/melstride/models`
    /// - Windows: `%APPDATA%/melstride/models`
    pub fn with_default_dir() -> Result<Self, DownloadError> {
        let data_dir = dirs::data_dir()
            .ok_or_else(|| DownloadError::Io("Could not determine data directory".into()))?;
        let model_dir = data_dir.join("melstride").join("models");
        Ok(Self { model_dir })
    }

    /// Return the base model directory.
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// Return the expected file path for a model.
    pub fn model_path(&self, model: &ModelInfo) -> PathBuf {
        let filename = url_to_filename(&model.download_url);
        self.model_dir.join(&model.id).join(filename)
    }

    fn partial_path(&self, model: &ModelInfo) -> PathBuf {
        let mut p = self.model_path(model).into_os_string();
        p.push(".partial");
        p.into()
    }

    /// Stable path outside the removable model directory.
    pub fn lock_path(&self, model: &ModelInfo) -> PathBuf {
        self.model_dir
            .join(".locks")
            .join(format!("{}.lock", model.id))
    }

    /// Take the model's advisory lock (`<file>.lock`, `flock`), so two
    /// processes (e.g. the `melstride` CLI and the daemon) never write the same
    /// partial file. The OS drops the lock if the holder dies, so a crash
    /// cannot leave a stale lock behind.
    fn lock(&self, model: &ModelInfo) -> Result<fs::File, DownloadError> {
        let path = self.lock_path(model);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(io_err)?;
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .map_err(io_err)?;
        // A child process spawned by any thread inherits this fd until it
        // execs, briefly keeping a just-released lock alive; retry for a
        // moment before calling it busy.
        let mut retries = 20; // x 25 ms
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(file),
                Err(fs::TryLockError::WouldBlock) if retries > 0 => {
                    retries -= 1;
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(fs::TryLockError::WouldBlock) => {
                    return Err(DownloadError::Busy(model.reference.clone()));
                }
                Err(fs::TryLockError::Error(e)) => return Err(io_err(e)),
            }
        }
    }

    /// Cheap installed check: the file exists with the manifest's exact size
    /// (any size > 0 for entries without a digest). Full hashing happens on
    /// download and in [`Self::verify`].
    pub fn is_downloaded(&self, model: &ModelInfo) -> bool {
        match fs::metadata(self.model_path(model)) {
            Ok(meta) if model.sha256.is_some() => meta.len() == model.size_bytes,
            Ok(meta) => meta.len() > 0,
            Err(_) => false,
        }
    }

    /// Hash the installed file and compare with the manifest digest.
    pub fn verify(&self, model: &ModelInfo) -> Result<(), DownloadError> {
        let Some(expected) = &model.sha256 else {
            return Ok(());
        };
        let actual = compute_sha256(&self.model_path(model))
            .map_err(|e| DownloadError::Io(e.to_string()))?;
        if actual != *expected {
            return Err(DownloadError::IntegrityMismatch {
                expected: expected.clone(),
                actual,
            });
        }
        Ok(())
    }

    /// Download a model file, with optional progress callback.
    ///
    /// Resumes a previous `.partial` via an HTTP Range request. Returns the
    /// path to the verified file. On a digest mismatch the partial file is
    /// deleted (it cannot be resumed into a valid file).
    pub fn download(
        &self,
        model: &ModelInfo,
        progress: Option<ProgressCallback>,
    ) -> Result<PathBuf, DownloadError> {
        self.download_cancellable(model, progress, &AtomicBool::new(false))
    }

    /// [`Self::download`] that stops with [`DownloadError::Cancelled`] once
    /// `cancel` is set (checked after every chunk). The partial file stays,
    /// so the next pull resumes where this one stopped.
    pub fn download_cancellable(
        &self,
        model: &ModelInfo,
        progress: Option<ProgressCallback>,
        cancel: &AtomicBool,
    ) -> Result<PathBuf, DownloadError> {
        let _lock = self.lock(model)?;
        let dest = self.model_path(model);
        let partial = self.partial_path(model);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(io_err)?;
        }

        // ureq's default User-Agent is generic ("ureq/x.y"); nothing about the
        // user is sent. No global timeout: multi-GB bodies take minutes.
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            .http_status_as_error(false)
            .build()
            .into();
        // Hold the same writer lock through every attempt, including backoff.
        let mut delays = [1, 2, 4].into_iter();
        let (hasher, downloaded) = loop {
            match transfer(&agent, model, &partial, &progress, cancel) {
                Ok(result) => break result,
                Err(AttemptError::Stop(error)) => return Err(error),
                Err(AttemptError::Retry(reason)) => {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(DownloadError::Cancelled);
                    }
                    let Some(seconds) = delays.next() else {
                        return Err(DownloadError::Network(reason));
                    };
                    info!(model = %model.reference, seconds, "retrying interrupted model download");
                    for _ in 0..seconds * 20 {
                        std::thread::sleep(Duration::from_millis(50));
                        if cancel.load(Ordering::Relaxed) {
                            return Err(DownloadError::Cancelled);
                        }
                    }
                }
            }
        };

        if let Some(expected) = &model.sha256 {
            let actual = hex::encode(hasher.finalize());
            if actual != *expected {
                let _ = fs::remove_file(&partial);
                return Err(DownloadError::IntegrityMismatch {
                    expected: expected.clone(),
                    actual,
                });
            }
            debug!(model = %model.reference, "sha256 verified");
        }
        fs::rename(&partial, &dest).map_err(io_err)?;
        info!(model = %model.reference, bytes = downloaded, "download complete");
        Ok(dest)
    }

    /// Delete a downloaded model (and any partial download).
    pub fn delete(&self, model: &ModelInfo) -> Result<(), DownloadError> {
        let _lock = self.lock(model)?;
        // Keep the zero-byte lock file stable across deletes and re-pulls.
        // Removing a locked file can split contenders across different inodes.
        for path in [self.model_path(model), self.partial_path(model)] {
            match fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(io_err(e)),
            }
        }
        if let Some(parent) = self.model_path(model).parent() {
            let _ = fs::remove_dir(parent); // Preserve any other files.
        }
        Ok(())
    }

    /// Get the current download status for a model.
    pub fn status(&self, model: &ModelInfo) -> DownloadStatus {
        if self.is_downloaded(model) {
            return DownloadStatus::Completed;
        }
        match fs::metadata(self.partial_path(model)) {
            Ok(meta) => DownloadStatus::InProgress {
                downloaded: meta.len(),
                total: Some(model.size_bytes),
            },
            Err(_) => DownloadStatus::Pending,
        }
    }
}

enum AttemptError {
    Retry(String),
    Stop(DownloadError),
}

impl From<DownloadError> for AttemptError {
    fn from(error: DownloadError) -> Self {
        Self::Stop(error)
    }
}

fn transfer(
    agent: &ureq::Agent,
    model: &ModelInfo,
    partial: &Path,
    progress: &Option<ProgressCallback>,
    cancel: &AtomicBool,
) -> Result<(Sha256, u64), AttemptError> {
    let existing = match fs::metadata(partial) {
        Ok(meta) => meta.len(),
        Err(e) if e.kind() == ErrorKind::NotFound => 0,
        Err(e) => return Err(io_err(e).into()),
    };
    info!(model = %model.reference, resume_from = existing, "downloading model");
    let mut req = agent.get(&model.download_url);
    if existing > 0 {
        req = req.header("Range", &format!("bytes={existing}-"));
    }
    let response = req.call().map_err(|e| match e {
        ureq::Error::Timeout(_)
        | ureq::Error::ConnectionFailed
        | ureq::Error::HostNotFound
        | ureq::Error::Io(_) => AttemptError::Retry(e.to_string()),
        _ => DownloadError::Network(e.to_string()).into(),
    })?;
    let status = response.status().as_u16();

    let mut hasher = Sha256::new();
    let (mut file, mut downloaded, total) = match status {
        206 => {
            // Resume: the digest must cover the bytes already on disk.
            hash_file_into(partial, &mut hasher).map_err(io_err)?;
            let total = parse_content_range_total(header(&response, "Content-Range"));
            let f = fs::OpenOptions::new()
                .append(true)
                .open(partial)
                .map_err(io_err)?;
            (Some(f), existing, total)
        }
        // The partial already holds the whole file.
        416 if existing > 0 => {
            hash_file_into(partial, &mut hasher).map_err(io_err)?;
            (None, existing, Some(existing))
        }
        200 => {
            let total = header(&response, "Content-Length").and_then(|v| v.parse().ok());
            (Some(fs::File::create(partial).map_err(io_err)?), 0, total)
        }
        408 | 500 | 502 | 503 | 504 if header(&response, "Retry-After").is_none() => {
            return Err(AttemptError::Retry(format!("HTTP {status}")));
        }
        s => {
            return Err(
                DownloadError::Network(format!("HTTP {s} from {}", model.download_url)).into(),
            );
        }
    };

    if let Some(file) = file.as_mut() {
        let mut reader = response.into_body().into_reader();
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = match reader.read(&mut buf) {
                Ok(n) => n,
                // Retryable per `Read::read`'s contract (sha256 still
                // guards against any resulting corruption).
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(AttemptError::Retry(e.to_string())),
            };
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n]).map_err(io_err)?;
            hasher.update(&buf[..n]);
            downloaded += n as u64;
            if let Some(cb) = &progress {
                cb(downloaded, total);
            }
            if cancel.load(Ordering::Relaxed) {
                info!(model = %model.reference, bytes = downloaded, "download cancelled; partial kept");
                return Err(DownloadError::Cancelled.into());
            }
        }
        // A clean EOF can still be premature. Keep the prefix for Range.
        if total.unwrap_or(model.size_bytes) > downloaded {
            return Err(AttemptError::Retry(format!(
                "incomplete body after {downloaded} bytes"
            )));
        }
        file.sync_all().map_err(io_err)?;
    }
    drop(file); // Close before renaming or deleting on Windows.

    Ok((hasher, downloaded))
}

fn io_err(e: std::io::Error) -> DownloadError {
    DownloadError::Io(e.to_string())
}

fn header<'a>(r: &'a ureq::http::Response<ureq::Body>, name: &str) -> Option<&'a str> {
    r.headers().get(name).and_then(|v| v.to_str().ok())
}

fn hash_file_into(path: &Path, hasher: &mut Sha256) -> Result<(), std::io::Error> {
    let mut file = fs::File::open(path)?;
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        hasher.update(&buf[..n]);
    }
}

/// Compute the SHA256 hex digest of a file.
pub fn compute_sha256(path: &Path) -> Result<String, std::io::Error> {
    let mut hasher = Sha256::new();
    hash_file_into(path, &mut hasher)?;
    Ok(hex::encode(hasher.finalize()))
}

/// Extract the total size from a Content-Range header value like "bytes 0-999/5000".
fn parse_content_range_total(header: Option<&str>) -> Option<u64> {
    let header = header?;
    let slash_pos = header.rfind('/')?;
    let total_str = &header[slash_pos + 1..];
    if total_str == "*" {
        return None;
    }
    total_str.parse::<u64>().ok()
}

/// Derive a filename from a URL (last path segment).
fn url_to_filename(url: &str) -> String {
    url.rsplit('/').next().unwrap_or("model.bin").to_string()
}

/// Errors that can occur during download operations.
#[derive(Debug, Clone)]
pub enum DownloadError {
    /// Network / HTTP error.
    Network(String),
    /// Filesystem I/O error.
    Io(String),
    /// SHA256 hash mismatch after download.
    IntegrityMismatch { expected: String, actual: String },
    /// Another process holds this model's download lock.
    Busy(String),
    /// Stopped by the caller; the partial download is kept for resuming.
    Cancelled,
}

impl std::fmt::Display for DownloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DownloadError::Network(msg) => write!(f, "Network error: {}", msg),
            DownloadError::Io(msg) => write!(f, "I/O error: {}", msg),
            DownloadError::Busy(m) => write!(f, "another process is downloading or deleting '{m}'"),
            DownloadError::Cancelled => {
                write!(f, "download cancelled (partial file kept for resume)")
            }
            DownloadError::IntegrityMismatch { expected, actual } => {
                write!(
                    f,
                    "Integrity check failed: expected SHA256 {}, got {}",
                    expected, actual
                )
            }
        }
    }
}

impl std::error::Error for DownloadError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_model;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    const BODY: &[u8] = b"pretend these are model weights, 46 bytes long";

    fn sha(b: &[u8]) -> String {
        hex::encode(Sha256::digest(b))
    }

    /// Minimal HTTP/1.1 file server. Honors `Range: bytes=N-` unless
    /// `ignore_range`; records each request's Range header.
    fn serve(ignore_range: bool) -> (String, Arc<Mutex<Vec<Option<String>>>>) {
        scripted(ignore_range, &[])
    }

    // Each action either truncates a valid body or returns an HTTP error.
    #[derive(Clone, Copy)]
    enum Action {
        Cut(usize),
        Status(u16),
    }

    fn scripted(
        ignore_range: bool,
        actions: &'static [Action],
    ) -> (String, Arc<Mutex<Vec<Option<String>>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/m/model.bin", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        std::thread::spawn(move || {
            for (index, stream) in listener.incoming().enumerate() {
                let mut stream = stream.unwrap();
                let mut range = None;
                for line in BufReader::new(&stream).lines() {
                    let line = line.unwrap();
                    if line.is_empty() {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        range = Some(v.trim_end_matches('-').parse::<usize>().unwrap());
                    }
                }
                log.lock().unwrap().push(range.map(|r| r.to_string()));
                let limit = match actions.get(index) {
                    Some(Action::Status(code)) => {
                        write!(stream,"HTTP/1.1 {code} Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                        continue;
                    }
                    Some(Action::Cut(n)) => *n,
                    None => BODY.len(),
                };
                let head = match range.filter(|_| !ignore_range) {
                    Some(start) if start >= BODY.len() => {
                        "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\n\r\n"
                            .to_string()
                    }
                    Some(start) => format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{}/{}\r\n\r\n",
                        BODY.len() - start,
                        BODY.len() - 1,
                        BODY.len()
                    ),
                    None => format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", BODY.len()),
                };
                stream.write_all(head.as_bytes()).unwrap();
                let start = match range.filter(|_| !ignore_range) {
                    Some(s) if s >= BODY.len() => continue,
                    Some(s) => s,
                    None => 0,
                };
                stream.write_all(&BODY[start..limit]).unwrap();
            }
        });
        (url, seen)
    }

    fn tmp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("melstride-dl-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn interrupted_download_retries_with_exact_offset() {
        for ignore_range in [false, true] {
            let (url, seen) = scripted(ignore_range, &[Action::Cut(10)]);
            let dm = DownloadManager::new(tmp_dir(&format!("retry-{ignore_range}")));
            let m = test_model(&url, Some(sha(BODY)), BODY.len() as u64);
            assert_eq!(fs::read(dm.download(&m, None).unwrap()).unwrap(), BODY);
            assert_eq!(*seen.lock().unwrap(), vec![None, Some("10".into())]);
            dm.delete(&m).unwrap();
        }
    }

    #[test]
    fn retry_budget_keeps_partial_for_next_pull() {
        use Action::*;
        let (url, seen) = scripted(false, &[Cut(8), Status(503), Cut(16), Status(502)]);
        let dm = DownloadManager::new(tmp_dir("retry-budget"));
        let m = test_model(&url, Some(sha(BODY)), BODY.len() as u64);
        assert!(matches!(
            dm.download(&m, None),
            Err(DownloadError::Network(_))
        ));
        assert_eq!(
            *seen.lock().unwrap(),
            vec![None, Some("8".into()), Some("8".into()), Some("16".into())]
        );
        assert_eq!(fs::read(dm.partial_path(&m)).unwrap(), &BODY[..16]);
        assert!(!dm.model_path(&m).exists());
        assert_eq!(fs::read(dm.download(&m, None).unwrap()).unwrap(), BODY);
        dm.delete(&m).unwrap();
    }

    #[test]
    fn permanent_http_error_stops_after_one_request() {
        let (url, seen) = scripted(false, &[Action::Status(404)]);
        let dm = DownloadManager::new(tmp_dir("no-retry"));
        let m = test_model(&url, Some(sha(BODY)), BODY.len() as u64);
        assert!(matches!(
            dm.download(&m, None),
            Err(DownloadError::Network(_))
        ));
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn cancellation_during_backoff_prevents_another_request() {
        let (url, seen) = scripted(false, &[Action::Status(503)]);
        let dm = DownloadManager::new(tmp_dir("backoff"));
        let m = test_model(&url, Some(sha(BODY)), BODY.len() as u64);
        let cancel = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let task = scope.spawn(|| dm.download_cancellable(&m, None, &cancel));
            while seen.lock().unwrap().is_empty() && !task.is_finished() {
                std::thread::sleep(Duration::from_millis(5));
            }
            cancel.store(true, Ordering::Relaxed);
            assert!(matches!(
                task.join().unwrap(),
                Err(DownloadError::Cancelled)
            ));
        });
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn download_verifies_sha_and_installs() {
        let (url, _) = serve(false);
        let dir = tmp_dir("ok");
        let dm = DownloadManager::new(dir.clone());
        let m = test_model(&url, Some(sha(BODY)), BODY.len() as u64);
        let path = dm.download(&m, None).unwrap();
        assert_eq!(fs::read(&path).unwrap(), BODY);
        assert!(dm.is_downloaded(&m) && !dm.partial_path(&m).exists());
        dm.verify(&m).unwrap();
        dm.delete(&m).unwrap();
        assert!(!dir.join("test-model").exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn sha_mismatch_rejects_and_discards() {
        let (url, _) = serve(false);
        let dir = tmp_dir("bad");
        let dm = DownloadManager::new(dir.clone());
        let m = test_model(&url, Some(sha(b"something else")), BODY.len() as u64);
        let err = dm.download(&m, None).unwrap_err();
        assert!(
            matches!(err, DownloadError::IntegrityMismatch { .. }),
            "{err}"
        );
        assert!(!dm.model_path(&m).exists() && !dm.partial_path(&m).exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn resumes_partial_with_range_and_hashes_whole_file() {
        for ignore_range in [false, true] {
            let (url, seen) = serve(ignore_range);
            let dir = tmp_dir(&format!("resume-{ignore_range}"));
            let dm = DownloadManager::new(dir.clone());
            let m = test_model(&url, Some(sha(BODY)), BODY.len() as u64);
            fs::create_dir_all(dm.model_path(&m).parent().unwrap()).unwrap();
            fs::write(dm.partial_path(&m), &BODY[..20]).unwrap();
            assert!(matches!(
                dm.status(&m),
                DownloadStatus::InProgress { downloaded: 20, .. }
            ));

            let progress: ProgressCallback = Box::new(|_, total| assert_eq!(total, Some(46)));
            let path = dm.download(&m, Some(progress)).unwrap();
            assert_eq!(fs::read(path).unwrap(), BODY, "ignore_range={ignore_range}");
            assert_eq!(seen.lock().unwrap()[0].as_deref(), Some("20"));
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn complete_partial_gets_416_and_is_finalized() {
        let (url, _) = serve(false);
        let dir = tmp_dir("416");
        let dm = DownloadManager::new(dir.clone());
        let m = test_model(&url, Some(sha(BODY)), BODY.len() as u64);
        fs::create_dir_all(dm.model_path(&m).parent().unwrap()).unwrap();
        fs::write(dm.partial_path(&m), BODY).unwrap();
        dm.download(&m, None).unwrap();
        assert!(dm.is_downloaded(&m));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cancel_keeps_partial_and_lock_excludes_other_writers() {
        let (url, _) = serve(false);
        let dir = tmp_dir("cancel");
        let dm = DownloadManager::new(dir.clone());
        let m = test_model(&url, Some(sha(BODY)), BODY.len() as u64);

        let cancel = AtomicBool::new(true);
        let err = dm.download_cancellable(&m, None, &cancel).unwrap_err();
        assert!(matches!(err, DownloadError::Cancelled), "{err}");
        assert!(dm.partial_path(&m).exists() && !dm.is_downloaded(&m));

        // Another holder of the lock (a second process in real life).
        let held = dm.lock(&m).unwrap();
        assert!(matches!(dm.download(&m, None), Err(DownloadError::Busy(_))));
        assert!(matches!(dm.delete(&m), Err(DownloadError::Busy(_))));
        drop(held);

        dm.download(&m, None).unwrap(); // resumes the kept partial
        assert!(dm.is_downloaded(&m));
        dm.delete(&m).unwrap();
        assert!(!dir.join("test-model").exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn url_to_filename_extracts_last_segment() {
        assert_eq!(
            url_to_filename("https://huggingface.co/repo/resolve/main/model.gguf"),
            "model.gguf"
        );
    }

    #[test]
    fn parse_content_range_total_works() {
        assert_eq!(
            parse_content_range_total(Some("bytes 0-999/5000")),
            Some(5000)
        );
        assert_eq!(parse_content_range_total(Some("bytes 0-999/*")), None);
        assert_eq!(parse_content_range_total(None), None);
    }

    #[test]
    fn sha256_of_known_content() {
        let dir = tmp_dir("sha");
        fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("test.txt");
        fs::write(&file_path, b"hello world").unwrap();
        assert_eq!(
            compute_sha256(&file_path).unwrap(),
            "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
        );
        let _ = fs::remove_dir_all(dir);
    }
}
