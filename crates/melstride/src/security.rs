//! Host and Origin allowlists, plus bearer authentication for the server profile.
//!
//! A web page can make the browser send requests to `127.0.0.1:<port>`.
//! Two checks stop it from using the API:
//!
//! - **Host**: a rebinding attack points the attacker's DNS name at
//!   127.0.0.1, so the browser treats the daemon as same-origin, but the
//!   Host header still carries the attacker's name. Only loopback names
//!   (plus configured ones) are served.
//! - **Origin**: browsers attach `Origin` to cross-site requests, including
//!   "simple" multipart POSTs that skip CORS preflight. Any request with an
//!   Origin outside the allowlist is refused outright (not merely left
//!   without CORS headers), so a page cannot even trigger work blindly.
//!   Native clients (curl, SDKs) send no Origin and are unaffected.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::{AppState, Profile};

#[derive(Clone, Default)]
pub struct Security {
    hosts: Arc<Vec<String>>,
    origins: Arc<Vec<String>>,
    key_digest: Option<[u8; 32]>,
}

impl Security {
    /// `extra_hosts` adds to the loopback names; `origins` are exact
    /// `scheme://host[:port]` strings (no wildcards).
    pub fn new(extra_hosts: &[String], origins: &[String]) -> Self {
        let mut hosts: Vec<String> = ["localhost", "127.0.0.1", "[::1]"]
            .into_iter()
            .map(String::from)
            .collect();
        hosts.extend(extra_hosts.iter().map(|h| normalize_host(h)));
        Self {
            hosts: Arc::new(hosts),
            origins: Arc::new(
                origins
                    .iter()
                    .map(|o| o.trim_end_matches('/').to_ascii_lowercase())
                    .collect(),
            ),
            key_digest: None,
        }
    }

    /// Reject unusable secrets at startup. Never include the value in errors.
    pub fn for_server(
        extra_hosts: &[String],
        origins: &[String],
        api_key: Option<&str>,
    ) -> Result<Self, &'static str> {
        let key = api_key
            .filter(|key| !key.trim().is_empty())
            .ok_or("server profile requires a nonblank MELSTRIDE_API_KEY")?;
        // RFC 6750 section 2.1 permits trailing '=' padding only.
        let token = key.trim_end_matches('=');
        if token.is_empty()
            || !token
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-._~+/".contains(&b))
        {
            return Err("MELSTRIDE_API_KEY must be a valid Bearer token");
        }
        Ok(Self {
            key_digest: Some(Sha256::digest(key.as_bytes()).into()),
            ..Self::new(extra_hosts, origins)
        })
    }

    fn accepts_bearer(&self, headers: &HeaderMap) -> bool {
        // A manually constructed server state without credentials must fail closed too.
        let Some(expected) = &self.key_digest else {
            return false;
        };
        let mut values = headers.get_all(header::AUTHORIZATION).iter();
        let Some((scheme, token)) = values
            .next()
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split_once(' '))
        else {
            return false;
        };
        if values.next().is_some() || !scheme.eq_ignore_ascii_case("Bearer") {
            return false;
        }
        // Compare fixed-size digests so even a length mismatch takes the same comparison.
        let presented: [u8; 32] = Sha256::digest(token.trim_start_matches(' ').as_bytes()).into();
        bool::from(expected.ct_eq(&presented))
    }

    pub fn host_allowed(&self, host_header: &str) -> bool {
        let h = normalize_host(host_header);
        self.hosts.contains(&h)
    }

    pub fn origin_allowed(&self, origin: &str) -> bool {
        let o = origin.to_ascii_lowercase();
        self.origins.contains(&o)
    }
}

/// Lowercase, drop the port and a trailing dot; IPv6 literals keep brackets.
fn normalize_host(h: &str) -> String {
    let h = h.trim().to_ascii_lowercase();
    let host = if h.starts_with('[') {
        match h.find(']') {
            Some(end) => h[..=end].to_string(),
            None => h,
        }
    } else if h.matches(':').count() > 1 {
        format!("[{h}]") // bare IPv6 in config
    } else {
        h.split(':').next().unwrap_or_default().to_string()
    };
    host.trim_end_matches('.').to_string()
}

fn deny(msg: &'static str) -> Response {
    (
        StatusCode::FORBIDDEN,
        [(header::CONTENT_TYPE, "application/json")],
        format!(r#"{{"error":{{"message":"{msg}","type":"forbidden"}}}}"#),
    )
        .into_response()
}

pub async fn guard(State(state): State<Arc<AppState>>, mut req: Request, next: Next) -> Response {
    let sec = &state.security;
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .or_else(|| req.uri().authority().map(|a| a.to_string()));
    if !host.is_some_and(|h| sec.host_allowed(&h)) {
        return deny("host not allowed (add it to [daemon] allowed_hosts)");
    }

    let origin = req.headers().get(header::ORIGIN).cloned();
    if let Some(o) = &origin {
        if !o.to_str().is_ok_and(|o| sec.origin_allowed(o)) {
            return deny("origin not allowed (add it to [daemon] cors_origins)");
        }
        if req.method() == Method::OPTIONS {
            return preflight(o.clone());
        }
    }

    let mut resp = if state.profile == Profile::Server && !sec.accepts_bearer(req.headers()) {
        (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Bearer")],
            axum::Json(serde_json::json!({
                "error": { "message": "Bearer authentication required", "type": "unauthorized" }
            })),
        )
            .into_response()
    } else {
        if state.profile == Profile::Server {
            req.headers_mut().remove(header::AUTHORIZATION);
        }
        next.run(req).await
    };
    if let Some(o) = origin {
        let h = resp.headers_mut();
        h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, o);
        h.append(header::VARY, HeaderValue::from_static("Origin"));
    }
    resp
}

fn preflight(origin: HeaderValue) -> Response {
    (
        StatusCode::NO_CONTENT,
        [
            (header::ACCESS_CONTROL_ALLOW_ORIGIN, origin),
            (
                header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST, DELETE"),
            ),
            (
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static("content-type, authorization, x-melstride-priority"),
            ),
            (
                header::ACCESS_CONTROL_MAX_AGE,
                HeaderValue::from_static("600"),
            ),
            (header::VARY, HeaderValue::from_static("Origin")),
        ],
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_rejects_missing_blank_and_invalid_keys_without_echoing_them() {
        for key in [None, Some(""), Some("  \t\n"), Some("\u{2003}")] {
            let err = Security::for_server(&[], &[], key).err().unwrap();
            assert!(err.contains("MELSTRIDE_API_KEY"));
        }
        for key in ["secret with spaces", "secret\n", "secret=more", "==="] {
            let err = Security::for_server(&[], &[], Some(key)).err().unwrap();
            assert!(!err.contains(key));
        }
        assert!(Security::for_server(&[], &[], Some("aB09-._~+/==")).is_ok());
    }

    #[test]
    fn host_allowlist() {
        let s = Security::new(&["melstride.lan".into(), "::2".into()], &[]);
        for ok in [
            "localhost",
            "localhost:7342",
            "LOCALHOST.",
            "127.0.0.1:7342",
            "[::1]:7342",
            "[::1]",
            "melstride.lan:80",
            "[::2]:1",
        ] {
            assert!(s.host_allowed(ok), "{ok} refused");
        }
        for bad in [
            "evil.com",
            "localhost.evil.com",
            "127.0.0.1.nip.io",
            "127.0.0.2",
            "0.0.0.0",
            "",
            "[::1",
            "attacker.melstride.lan",
        ] {
            assert!(!s.host_allowed(bad), "{bad} allowed");
        }
    }

    #[test]
    fn origin_allowlist_is_exact() {
        let s = Security::new(&[], &["http://localhost:5173/".into()]);
        assert!(s.origin_allowed("http://localhost:5173"));
        assert!(!s.origin_allowed("http://localhost:5174"));
        assert!(!s.origin_allowed("null"));
        assert!(!Security::default().origin_allowed("http://localhost:5173"));
    }
}
