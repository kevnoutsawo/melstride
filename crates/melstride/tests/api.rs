//! Router-level tests with a fake transcription engine (no model download,
//! no network): security guard, body limits, routing errors, response
//! shapes, SSE, and the model-management endpoints.

use std::path::Path;
use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use melstride::scheduler::{LoadedProvider, Loader, Scheduler};
use melstride::security::Security;
use melstride::{AppState, POLISH_MODEL, Profile, router};
use melstride_core::capability::{
    BoxFuture, Capability, Chat, ChatMessage, ChatOptions, ChatRole, CostHint, Provider,
    ProviderDescriptor, ResultStream, RoutePolicy, Transcribe, TranscribeSession,
};
use melstride_core::config::RoutingConfig;
use melstride_core::{AudioBuffer, MelstrideError, Transcription, TranscriptionSegment};
use melstride_models::{DownloadManager, HardwareProfile, ModelInfo, ModelKind, ModelRegistry};
use melstride_polish::{PassthroughBackend, PolishChat, PolishContext};
use serde_json::Value;
use tower::ServiceExt;

struct FakeAsr(ProviderDescriptor);

impl Provider for FakeAsr {
    fn descriptor(&self) -> &ProviderDescriptor {
        &self.0
    }
}

impl Transcribe for FakeAsr {
    fn transcribe(
        &self,
        audio: AudioBuffer,
        language: Option<String>,
    ) -> BoxFuture<'_, Result<Transcription, MelstrideError>> {
        Box::pin(async move {
            Ok(Transcription {
                text: " hello world".into(),
                language: language.unwrap_or_else(|| "en".into()),
                segments: vec![TranscriptionSegment {
                    start: 0.0,
                    end: audio.duration_secs(),
                    text: " hello world".into(),
                }],
                audio_duration_secs: audio.duration_secs(),
                timings: None,
            })
        })
    }
    fn start_session(&self) -> TranscribeSession {
        unimplemented!()
    }
}

struct FakeChat(ProviderDescriptor);

impl Provider for FakeChat {
    fn descriptor(&self) -> &ProviderDescriptor {
        &self.0
    }
}

impl Chat for FakeChat {
    fn chat(&self, messages: Vec<ChatMessage>) -> ResultStream<String> {
        self.chat_with(messages, ChatOptions::default())
    }

    fn chat_with(&self, messages: Vec<ChatMessage>, options: ChatOptions) -> ResultStream<String> {
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let user = messages
            .into_iter()
            .rfind(|m| m.role == ChatRole::User)
            .map(|m| m.content)
            .unwrap_or_default();
        let pieces = ["gguf:", " ", user.as_str()];
        let limit = options.max_tokens.unwrap_or(16) as usize;
        for piece in pieces.into_iter().take(limit) {
            let _ = tx.try_send(Ok(piece.to_string()));
        }
        rx
    }
}

struct Fixture {
    app: axum::Router,
    state: Arc<AppState>,
    dir: std::path::PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn fixture(name: &str) -> Fixture {
    fixture_with_security(
        name,
        Profile::Desktop,
        Security::new(&[], &["http://localhost:5173".into()]),
    )
}

fn server_fixture(name: &str) -> Fixture {
    fixture_with_security(
        name,
        Profile::Server,
        Security::for_server(&[], &["http://localhost:5173".into()], Some("test-key")).unwrap(),
    )
}

/// whisper:tiny "installed" as a sparse file of the manifest's exact size.
fn fixture_with_security(name: &str, profile: Profile, security: Security) -> Fixture {
    let dir = std::env::temp_dir().join(format!("melstride-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let registry = ModelRegistry::with_default_models();
    let downloads = DownloadManager::new(dir.clone());
    let tiny = registry.resolve("whisper:tiny").unwrap();
    let path = downloads.model_path(tiny);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::File::create(&path)
        .unwrap()
        .set_len(tiny.size_bytes)
        .unwrap();

    let loader: Loader = Arc::new(|info: &ModelInfo, _: &Path| {
        if info.kind == ModelKind::Polish {
            Ok(LoadedProvider::chat(FakeChat(ProviderDescriptor {
                id: info.reference.clone(),
                capabilities: vec![Capability::Chat],
                streaming: true,
                local: true,
                cost_hint: CostHint::Free,
            })))
        } else {
            Ok(LoadedProvider::transcribe(FakeAsr(ProviderDescriptor {
                id: info.reference.clone(),
                capabilities: vec![Capability::Transcribe],
                streaming: false,
                local: true,
                cost_hint: CostHint::Free,
            })))
        }
    });
    let chat = PolishChat::new(
        Arc::new(PassthroughBackend::new()),
        PolishContext::default(),
        true,
        CostHint::Free,
    )
    .with_id(POLISH_MODEL);
    let state = Arc::new(AppState {
        profile,
        registry,
        downloads,
        hw: HardwareProfile::default(),
        scheduler: Scheduler::new(loader, Arc::new(|| 1 << 20), 0, None, 1),
        routing: RoutingConfig::default(),
        local_chat_available: melstride::serve::ChatAvailability::Fixed(true),
        preferred_asr: "whisper-tiny".into(),
        cloud_asr: None,
        chat: Some(Arc::new(chat)),
        pulls: Default::default(),
        max_upload_bytes: 64 * 1024,
        security,
    });
    Fixture {
        app: router(state.clone()),
        state,
        dir,
    }
}

fn wav(seconds: f32) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut out = std::io::Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut out, spec).unwrap();
    for i in 0..(16_000.0 * seconds) as i32 {
        w.write_sample(((i % 100) * 100) as i16).unwrap();
    }
    w.finalize().unwrap();
    out.into_inner()
}

fn multipart(fields: &[(&str, &str)], file: Option<&[u8]>) -> (String, Vec<u8>) {
    let b = "XbOuNdArY";
    let mut body = Vec::new();
    for (k, v) in fields {
        body.extend(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
                .as_bytes(),
        );
    }
    if let Some(f) = file {
        body.extend(
            format!(
                "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend(f);
        body.extend(b"\r\n");
    }
    body.extend(format!("--{b}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={b}"), body)
}

async fn send(
    app: &axum::Router,
    req: Request<Body>,
) -> (StatusCode, axum::http::HeaderMap, String) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let (status, headers) = (resp.status(), resp.headers().clone());
    let body = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, headers, String::from_utf8_lossy(&body).into_owned())
}

fn get(uri: &str) -> Request<Body> {
    Request::get(uri)
        .header(header::HOST, "127.0.0.1:7342")
        .body(Body::empty())
        .unwrap()
}

fn post_json(uri: &str, json: Value) -> Request<Body> {
    Request::post(uri)
        .header(header::HOST, "localhost")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json.to_string()))
        .unwrap()
}

fn transcribe_req(fields: &[(&str, &str)], file: Option<&[u8]>) -> Request<Body> {
    let (ct, body) = multipart(fields, file);
    Request::post("/v1/audio/transcriptions")
        .header(header::HOST, "localhost:7342")
        .header(header::CONTENT_TYPE, ct)
        .body(Body::from(body))
        .unwrap()
}

#[tokio::test]
async fn server_startup_fails_without_a_usable_environment_key() {
    // Scope environment changes to each child so parallel tests keep their own settings.
    let f = fixture("server-startup");
    for key in [None, Some(""), Some(" \t "), Some("invalid secret")] {
        let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_melstride"));
        cmd.args(["serve", "--profile", "server", "--bind", "127.0.0.1:0"])
            .env("HOME", &f.dir)
            .env("XDG_CONFIG_HOME", &f.dir)
            .env("APPDATA", &f.dir)
            .env_remove("MELSTRIDE_API_KEY")
            .kill_on_drop(true);
        if let Some(key) = key {
            cmd.env("MELSTRIDE_API_KEY", key);
        }
        let output = tokio::time::timeout(std::time::Duration::from_secs(10), cmd.output())
            .await
            .expect("server should exit before listening")
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("MELSTRIDE_API_KEY"));
        assert!(!stderr.contains("invalid secret"));
        assert!(!String::from_utf8_lossy(&output.stdout).contains("invalid secret"));
    }
}

#[tokio::test]
async fn server_requires_bearer_before_dispatch_on_every_route() {
    let f = server_fixture("server-routes");
    for &(method, path) in melstride::openapi::ROUTES {
        let req = Request::builder()
            .method(method.to_ascii_uppercase().as_str())
            .uri(path)
            .header(header::HOST, "localhost")
            .body(Body::empty())
            .unwrap();
        let (status, headers, body) = send(&f.app, req).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
        assert_eq!(headers[header::WWW_AUTHENTICATE], "Bearer");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["error"]["type"],
            "unauthorized"
        );
        assert!(!body.contains("test-key"));
    }

    let mut req = get("/openapi.json");
    req.headers_mut()
        .insert(header::AUTHORIZATION, "bEaReR test-key".parse().unwrap());
    let (status, _, body) = send(&f.app, req).await;
    assert_eq!(status, StatusCode::OK);
    assert!(!body.contains("test-key"));
    let doc: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(doc["security"], serde_json::json!([{ "bearerAuth": [] }]));
    assert_eq!(
        doc["components"]["securitySchemes"]["bearerAuth"]["scheme"],
        "bearer"
    );
    for &(method, path) in melstride::openapi::ROUTES {
        assert_eq!(
            doc["paths"][path][method]["responses"]["401"]["$ref"],
            "#/components/responses/Unauthorized"
        );
    }
}

#[tokio::test]
async fn server_rejects_invalid_or_ambiguous_credentials_and_missing_configuration() {
    let f = server_fixture("server-credentials");
    for value in [
        "Basic test-key",
        "test-key",
        "Bearer",
        "Bearer ",
        "Bearer test-ke",
        "Bearer Test-key",
        "Bearer test-key extra",
        "Bearer test-key, Bearer test-key",
    ] {
        let mut req = get("/healthz");
        req.headers_mut()
            .insert(header::AUTHORIZATION, value.parse().unwrap());
        let (status, _, body) = send(&f.app, req).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert!(!body.contains("test-key"));
    }
    let mut req = get("/healthz");
    req.headers_mut()
        .append(header::AUTHORIZATION, "Bearer test-key".parse().unwrap());
    req.headers_mut()
        .append(header::AUTHORIZATION, "Bearer other".parse().unwrap());
    assert_eq!(send(&f.app, req).await.0, StatusCode::UNAUTHORIZED);

    let unconfigured =
        fixture_with_security("server-no-key", Profile::Server, Security::new(&[], &[]));
    let mut req = get("/healthz");
    req.headers_mut()
        .insert(header::AUTHORIZATION, "Bearer test-key".parse().unwrap());
    assert_eq!(
        send(&unconfigured.app, req).await.0,
        StatusCode::UNAUTHORIZED
    );
}

#[tokio::test]
async fn server_keeps_host_origin_and_preflight_checks_before_authentication() {
    let f = server_fixture("server-cors");
    let origin = "http://localhost:5173";
    for (host, site) in [
        ("evil.example", origin),
        ("localhost", "https://evil.example"),
    ] {
        for method in ["GET", "OPTIONS"] {
            let req = Request::builder()
                .method(method)
                .uri("/v1/models")
                .header(header::HOST, host)
                .header(header::ORIGIN, site)
                .body(Body::empty())
                .unwrap();
            assert_eq!(send(&f.app, req).await.0, StatusCode::FORBIDDEN);
        }
    }
    let req = Request::options("/v1/models")
        .header(header::HOST, "localhost")
        .header(header::ORIGIN, origin)
        .header(header::ACCESS_CONTROL_REQUEST_METHOD, "GET")
        .header(header::ACCESS_CONTROL_REQUEST_HEADERS, "authorization")
        .body(Body::empty())
        .unwrap();
    let (status, headers, _) = send(&f.app, req).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert_eq!(headers[header::ACCESS_CONTROL_ALLOW_ORIGIN], origin);
    assert!(
        headers[header::ACCESS_CONTROL_ALLOW_HEADERS]
            .to_str()
            .unwrap()
            .contains("authorization")
    );

    for (auth, expected) in [
        ("Bearer wrong", StatusCode::UNAUTHORIZED),
        ("Bearer test-key", StatusCode::OK),
    ] {
        let mut req = get("/v1/models");
        req.headers_mut()
            .insert(header::ORIGIN, origin.parse().unwrap());
        req.headers_mut()
            .insert(header::AUTHORIZATION, auth.parse().unwrap());
        let (status, headers, body) = send(&f.app, req).await;
        assert_eq!(status, expected);
        assert_eq!(headers[header::ACCESS_CONTROL_ALLOW_ORIGIN], origin);
        assert!(!body.contains("wrong"));
    }
}

#[tokio::test]
async fn host_guard_blocks_dns_rebinding() {
    let f = fixture("host");
    assert_eq!(send(&f.app, get("/healthz")).await.0, StatusCode::OK);
    for host in ["evil.com", "localhost.evil.com", "127.0.0.1.nip.io:7342"] {
        let req = Request::get("/healthz")
            .header(header::HOST, host)
            .body(Body::empty())
            .unwrap();
        assert_eq!(send(&f.app, req).await.0, StatusCode::FORBIDDEN, "{host}");
    }
    let no_host = Request::get("/healthz").body(Body::empty()).unwrap();
    assert_eq!(send(&f.app, no_host).await.0, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn cross_origin_requests_are_refused_unless_allowlisted() {
    let f = fixture("cors");
    // A "simple" multipart POST from a web page: refused before any work.
    let mut req = transcribe_req(&[], Some(&wav(0.2)));
    req.headers_mut()
        .insert(header::ORIGIN, "https://evil.example".parse().unwrap());
    assert_eq!(send(&f.app, req).await.0, StatusCode::FORBIDDEN);

    let mut req = get("/v1/models");
    req.headers_mut()
        .insert(header::ORIGIN, "http://localhost:5173".parse().unwrap());
    let (status, headers, _) = send(&f.app, req).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers[header::ACCESS_CONTROL_ALLOW_ORIGIN],
        "http://localhost:5173"
    );

    let preflight = Request::options("/v1/chat/completions")
        .header(header::HOST, "localhost")
        .header(header::ORIGIN, "http://localhost:5173")
        .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
        .body(Body::empty())
        .unwrap();
    let (status, headers, _) = send(&f.app, preflight).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(
        headers[header::ACCESS_CONTROL_ALLOW_METHODS]
            .to_str()
            .unwrap()
            .contains("POST")
    );
}

#[tokio::test]
async fn transcription_formats_and_timing() {
    let f = fixture("asr");
    let audio = wav(1.0);
    let (status, headers, body) = send(
        &f.app,
        transcribe_req(&[("model", "whisper-1")], Some(&audio)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["text"],
        "hello world"
    );
    assert!(
        headers["server-timing"]
            .to_str()
            .unwrap()
            .contains("asr;dur=")
    );

    let (_, _, text) = send(
        &f.app,
        transcribe_req(&[("response_format", "text")], Some(&audio)),
    )
    .await;
    assert_eq!(text, "hello world");

    let (_, _, body) = send(
        &f.app,
        transcribe_req(
            &[
                ("model", "whisper:tiny"),
                ("response_format", "verbose_json"),
            ],
            Some(&audio),
        ),
    )
    .await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["model"], "whisper:tiny");
    assert_eq!(v["language"], "en"); // config default
    assert!((v["duration"].as_f64().unwrap() - 1.0).abs() < 0.01);
    assert_eq!(v["segments"][0]["text"], "hello world");

    // Request language reaches the provider.
    let (_, _, body) = send(
        &f.app,
        transcribe_req(
            &[("language", "FR"), ("response_format", "verbose_json")],
            Some(&audio),
        ),
    )
    .await;
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["language"],
        "fr"
    );

    // Loaded and reported by /api/ps, kept (default keep_alive = forever here).
    let (_, _, ps) = send(&f.app, get("/api/ps")).await;
    let ps: Value = serde_json::from_str(&ps).unwrap();
    assert_eq!(ps["models"][0]["name"], "whisper:tiny");
    assert!(ps["models"][0]["expires_at"].is_null());
}

#[tokio::test]
async fn transcription_request_errors() {
    let f = fixture("asr-err");
    let audio = wav(0.2);
    type Case<'a> = (
        &'a [(&'a str, &'a str)],
        Option<&'a [u8]>,
        StatusCode,
        &'a str,
    );
    let cases: [Case; 8] = [
        (
            &[("language", "klingon")],
            Some(&audio),
            StatusCode::BAD_REQUEST,
            "language",
        ),
        (
            &[("response_format", "srt")],
            Some(&audio),
            StatusCode::BAD_REQUEST,
            "not supported",
        ),
        (&[], None, StatusCode::BAD_REQUEST, "missing 'file'"),
        (
            &[],
            Some(b"ID3 mp3 bytes"),
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "WAV",
        ),
        (
            &[("model", "whisper:base")],
            Some(&audio),
            StatusCode::NOT_FOUND,
            "not pulled",
        ),
        (
            &[("model", "openai-whisper-api")],
            Some(&audio),
            StatusCode::NOT_FOUND,
            "not available",
        ),
        (
            &[("model", "llama3.2:1b")],
            Some(&audio),
            StatusCode::BAD_REQUEST,
            "not a transcription",
        ),
        (
            &[("keep_alive", "soon")],
            Some(&audio),
            StatusCode::BAD_REQUEST,
            "keep_alive",
        ),
    ];
    for (fields, file, want, msg) in cases {
        let (status, _, body) = send(&f.app, transcribe_req(fields, file)).await;
        assert_eq!(status, want, "{fields:?}: {body}");
        assert!(body.contains(msg), "{fields:?}: {body}");
        // OpenAI error envelope.
        assert!(serde_json::from_str::<Value>(&body).unwrap()["error"]["message"].is_string());
    }
}

#[tokio::test]
async fn body_limits() {
    let f = fixture("limits");
    let big = vec![0u8; 100 * 1024]; // over the fixture's 64 KiB upload cap
    let (status, _, _) = send(&f.app, transcribe_req(&[], Some(&big))).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);

    let huge = "x".repeat(2 * 1024 * 1024); // over the 1 MiB JSON cap
    let req = post_json(
        "/v1/chat/completions",
        serde_json::json!({"model": POLISH_MODEL, "messages": [{"role": "user", "content": huge}]}),
    );
    assert_eq!(send(&f.app, req).await.0, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn chat_completions_plain_and_sse() {
    let f = fixture("chat");
    let body = |stream: bool, model: &str| {
        serde_json::json!({
            "model": model, "stream": stream,
            "messages": [{"role": "system", "content": "be terse"}, {"role": "user", "content": "um hello there"}],
        })
    };
    let (status, _, resp) = send(
        &f.app,
        post_json("/v1/chat/completions", body(false, POLISH_MODEL)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    let v: Value = serde_json::from_str(&resp).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "um hello there");
    assert_eq!(v["object"], "chat.completion");

    let (status, headers, sse) = send(
        &f.app,
        post_json("/v1/chat/completions", body(true, POLISH_MODEL)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        headers[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let events: Vec<&str> = sse
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(events.last(), Some(&"[DONE]"));
    let first: Value = serde_json::from_str(events[0]).unwrap();
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(first["choices"][0]["delta"]["content"], "um hello there");
    let finish: Value = serde_json::from_str(events[events.len() - 2]).unwrap();
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");

    let (status, _, resp) = send(
        &f.app,
        post_json("/v1/chat/completions", body(false, "llama3.2:1b")),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{resp}");
    assert!(resp.contains("not pulled"), "{resp}");

    // Registered transcription model passed to chat completions -> 400.
    let (status, _, resp) = send(
        &f.app,
        post_json("/v1/chat/completions", body(false, "whisper:tiny")),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{resp}");
    assert!(resp.contains("not a chat model"), "{resp}");

    // Parameter validation errors -> 400.
    for invalid in [
        serde_json::json!({"model": "", "messages": [{"role": "user", "content": "hi"}]}),
        serde_json::json!({"model": POLISH_MODEL, "messages": []}),
        serde_json::json!({"model": POLISH_MODEL, "max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]}),
        serde_json::json!({"model": POLISH_MODEL, "temperature": 2.5, "messages": [{"role": "user", "content": "hi"}]}),
        serde_json::json!({"model": POLISH_MODEL, "keep_alive": "soon", "messages": [{"role": "user", "content": "hi"}]}),
    ] {
        let (status, _, err_body) = send(&f.app, post_json("/v1/chat/completions", invalid)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{err_body}");
    }

    // Install sparse `qwen2.5:0.5b` and route explicit registered GGUF chat model
    // (exact reference, bare name, plain JSON, SSE streaming, /v1/models, /api/ps).
    let qwen = f.state.registry.resolve("qwen2.5:0.5b").unwrap();
    let qwen_path = f.state.downloads.model_path(qwen);
    std::fs::create_dir_all(qwen_path.parent().unwrap()).unwrap();
    std::fs::File::create(&qwen_path)
        .unwrap()
        .set_len(qwen.size_bytes)
        .unwrap();

    let (_, _, models_body) = send(&f.app, get("/v1/models")).await;
    let model_ids: Vec<String> = serde_json::from_str::<Value>(&models_body).unwrap()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert!(
        model_ids.contains(&"qwen2.5:0.5b".to_string()),
        "{models_body}"
    );

    let (status, headers, resp) = send(
        &f.app,
        post_json("/v1/chat/completions", body(false, "qwen2.5")),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    assert!(
        headers["server-timing"]
            .to_str()
            .unwrap()
            .contains("chat;dur=")
    );
    let v: Value = serde_json::from_str(&resp).unwrap();
    assert_eq!(v["model"], "qwen2.5:0.5b");
    assert_eq!(
        v["choices"][0]["message"]["content"],
        "gguf: um hello there"
    );

    let (status, _, sse) = send(
        &f.app,
        post_json("/v1/chat/completions", body(true, "qwen2.5:0.5b")),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{sse}");
    let events: Vec<&str> = sse
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(events.last(), Some(&"[DONE]"));
    assert!(events.len() >= 4, "expected streamed chunks: {sse}");
    let c0: Value = serde_json::from_str(events[0]).unwrap();
    assert_eq!(c0["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(c0["choices"][0]["delta"]["content"], "gguf:");

    let (_, _, ps_body) = send(&f.app, get("/api/ps")).await;
    let ps: Value = serde_json::from_str(&ps_body).unwrap();
    assert_eq!(ps["models"][0]["name"], "qwen2.5:0.5b");
    assert_eq!(ps["models"][0]["details"]["capability"], "chat");

    let (status, _, _) = send(
        &f.app,
        post_json("/v1/chat/completions", body(false, "gpt-4o")),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let bad = post_json(
        "/v1/chat/completions",
        serde_json::json!({"model": POLISH_MODEL}),
    );
    assert_eq!(send(&f.app, bad).await.0, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn routing_policy_is_enforced_per_capability() {
    let f = fixture("policy");
    let state = Arc::new(AppState {
        routing: RoutingConfig {
            transcribe: RoutePolicy::Cloud,
            chat: RoutePolicy::Cloud,
        },
        registry: ModelRegistry::with_default_models(),
        downloads: DownloadManager::new(f.dir.clone()),
        scheduler: f.state.scheduler.clone(),
        chat: f.state.chat.clone(),
        security: f.state.security.clone(),
        local_chat_available: melstride::serve::ChatAvailability::Fixed(true),
        preferred_asr: String::new(),
        pulls: Default::default(),
        hw: HardwareProfile::default(),
        cloud_asr: None,
        profile: Profile::Desktop,
        max_upload_bytes: 1 << 20,
    });
    let app = router(state);
    // Cloud-only policy, local model named explicitly: refused, not substituted.
    let (status, _, body) = send(
        &app,
        transcribe_req(&[("model", "whisper:tiny")], Some(&wav(0.2))),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    let (status, _, _) = send(&app, transcribe_req(&[], Some(&wav(0.2)))).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let req = post_json(
        "/v1/chat/completions",
        serde_json::json!({"model": POLISH_MODEL, "messages": [{"role": "user", "content": "x"}]}),
    );
    assert_eq!(send(&app, req).await.0, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn model_management() {
    let f = fixture("models");
    let (_, _, models) = send(&f.app, get("/v1/models")).await;
    let ids: Vec<String> = serde_json::from_str::<Value>(&models).unwrap()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids, ["whisper:tiny", POLISH_MODEL]);

    // Load it, then delete: unloaded and file removed.
    send(&f.app, transcribe_req(&[], Some(&wav(0.2)))).await;
    assert_eq!(f.state.scheduler.resident().len(), 1);
    let del = |m: &str| {
        Request::delete("/api/delete")
            .header(header::HOST, "localhost")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::json!({ "model": m }).to_string()))
            .unwrap()
    };
    // Another process (e.g. `melstride pull`) holding a model's flock -> 409.
    let hold = |r: &str| {
        let lock_path = f
            .state
            .downloads
            .lock_path(f.state.registry.resolve(r).unwrap());
        std::fs::create_dir_all(lock_path.parent().unwrap()).unwrap();
        let held = std::fs::File::create(lock_path).unwrap();
        held.try_lock().unwrap();
        held
    };
    let held = hold("whisper:tiny");
    assert_eq!(
        send(&f.app, del("whisper:tiny")).await.0,
        StatusCode::CONFLICT
    );
    drop(held);
    let held = hold("whisper:base"); // lock is taken before any network I/O
    let (status, _, _) = send(
        &f.app,
        post_json(
            "/api/pull",
            serde_json::json!({"model": "whisper:base", "stream": false}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    drop(held);
    assert_eq!(send(&f.app, del("whisper:tiny")).await.0, StatusCode::OK);
    assert!(f.state.scheduler.resident().is_empty());
    let tiny = f.state.registry.resolve("whisper:tiny").unwrap();
    assert!(!f.state.downloads.model_path(tiny).exists());
    let (status, _, body) = send(&f.app, del("whisper:tiny")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(serde_json::from_str::<Value>(&body).unwrap()["error"].is_string()); // Ollama shape

    // Ollama-style `curl -d '{...}'`: no JSON Content-Type, still parsed.
    let no_ctype = Request::post("/api/pull")
        .header(header::HOST, "localhost")
        .body(Body::from(r#"{"model":"nope:1"}"#))
        .unwrap();
    let (status, _, _) = send(&f.app, no_ctype).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // A pull already in flight is refused (no network touched).
    f.state.pulls.lock().unwrap().insert("whisper:base".into());
    let (status, _, _) = send(
        &f.app,
        post_json("/api/pull", serde_json::json!({"model": "whisper:base"})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
}

#[tokio::test]
async fn every_documented_route_is_served() {
    let f = fixture("routes");
    for (method, path) in melstride::openapi::ROUTES {
        let req = Request::builder()
            .method(method.to_uppercase().as_str())
            .uri(*path)
            .header(header::HOST, "localhost")
            .body(Body::empty())
            .unwrap();
        let status = send(&f.app, req).await.0;
        assert!(
            status != StatusCode::NOT_FOUND && status != StatusCode::METHOD_NOT_ALLOWED,
            "{method} {path} -> {status}"
        );
    }
    let (_, _, doc) = send(&f.app, get("/openapi.json")).await;
    let doc: Value = serde_json::from_str(&doc).unwrap();
    assert_eq!(doc["openapi"], "3.1.0");
    assert!(doc.get("security").is_none());
}
