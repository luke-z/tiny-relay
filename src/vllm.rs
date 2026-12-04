//! Endpoints answered directly by tiny-relay:
//! - `/healthz`, `/livez` (local process liveness for Kubernetes probes)
//! - `/readyz` (at least one upstream healthy)
//! - `/health`, `/ping` (vLLM-compatible: every configured alias has a healthy upstream)
//! - `/v1/models` (vLLM model cards with alias IDs, cached 10 s)
//! - `/metrics` (merged Prometheus exposition)

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use bytes::Bytes;
use futures_util::future::join_all;
use http::{
    HeaderValue, Request, StatusCode,
    header::{AUTHORIZATION, CONTENT_TYPE},
};
use http_body_util::BodyExt;
use indexmap::IndexMap;
use serde_json::{Value, json};

use crate::{
    body::RelayBody,
    config::{Config, Upstream},
    log_warn,
    proxy::{HttpClient, ProxyResponse, empty_response, text_response},
};

const CARDS_TTL: Duration = Duration::from_secs(10);
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

type Cards = Option<Arc<Vec<Value>>>;

#[derive(Default)]
pub struct CardCache(Mutex<HashMap<String, (Instant, Cards)>>);

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

async fn probe_get(
    client: &HttpClient,
    upstream: &Upstream,
    bearer: Option<&HeaderValue>,
    path: &str,
) -> Option<(Option<HeaderValue>, Bytes)> {
    let uri = upstream.build_uri(path).ok()?;
    let mut builder = Request::get(uri);
    if let Some(bearer) = bearer {
        builder = builder.header(AUTHORIZATION, bearer.clone());
    }
    let req = builder.body(RelayBody::empty()).ok()?;
    let resp = match tokio::time::timeout(PROBE_TIMEOUT, client.request(req)).await {
        Ok(Ok(r)) => r,
        Ok(Err(err)) => {
            log_warn!("{}{path}: {err}", upstream.url);
            return None;
        }
        Err(_) => {
            log_warn!("{}{path}: timed out", upstream.url);
            return None;
        }
    };
    if !resp.status().is_success() {
        log_warn!("{}{path}: status {}", upstream.url, resp.status().as_u16());
        return None;
    }
    let content_type = resp.headers().get(CONTENT_TYPE).cloned();
    let body = tokio::time::timeout(PROBE_TIMEOUT, resp.into_body().collect())
        .await
        .ok()?
        .ok()?
        .to_bytes();
    Some((content_type, body))
}

impl CardCache {
    async fn cards(
        &self,
        client: &HttpClient,
        upstream: &Upstream,
        bearer: Option<&HeaderValue>,
    ) -> Cards {
        {
            let cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((at, cards)) = cache.get(upstream.url.as_ref())
                && at.elapsed() < CARDS_TTL
            {
                return cards.clone();
            }
        }
        let fetched = probe_get(client, upstream, bearer, "/v1/models")
            .await
            .and_then(|(_, b)| serde_json::from_slice::<Value>(&b).ok())
            .and_then(|list| list.get("data")?.as_array().cloned())
            .map(Arc::new);
        let mut cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let entry = cache
            .entry(upstream.url.to_string())
            .or_insert((Instant::now(), None));
        let cards = fetched.or_else(|| entry.1.clone());
        *entry = (Instant::now(), cards.clone());
        cards
    }
}

pub fn livez() -> ProxyResponse {
    text_response(StatusCode::OK, "text/plain; charset=utf-8", Bytes::from_static(b"ok\n"))
}

pub async fn models(client: &HttpClient, cache: &CardCache, config: &Config) -> ProxyResponse {
    let servers = config.servers();
    let lists: HashMap<&str, Cards> = join_all(servers.iter().map(|(upstream, bearer)| async {
        (
            upstream.url.as_ref(),
            cache.cards(client, upstream, bearer.as_ref()).await,
        )
    }))
    .await
    .into_iter()
    .collect();

    let created = unix_now();
    let data: Vec<Value> = config
        .models
        .values()
        .map(|route| {
            let served = route.upstreams.iter().find_map(|upstream| {
                let cards = lists.get(upstream.url.as_ref())?.as_ref()?;
                cards
                    .iter()
                    .find(|card| card["id"] == route.upstream_model.as_ref())
                    .cloned()
            });
            let mut card = served.unwrap_or_else(|| {
                json!({
                    "id": "",
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm",
                    "root": route.upstream_model.as_ref(),
                    "parent": null,
                    "max_model_len": null,
                    "permission": [],
                })
            });
            card["id"] = json!(route.alias.as_ref());
            card["created"] = json!(created);
            card
        })
        .collect();

    json_response(StatusCode::OK, &json!({"object": "list", "data": data}))
}

pub fn query_param(query: Option<&str>, key: &str) -> Option<String> {
    let query = query?;
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if k == key {
            return Some(percent_decode(v));
        }
    }
    None
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub async fn health(
    client: &HttpClient,
    config: &Config,
    query: Option<&str>,
    require_all: bool,
) -> ProxyResponse {
    if let Some(alias) = query_param(query, "model").filter(|s| !s.is_empty()) {
        let Some(route) = config.models.get(&alias) else {
            return model_not_found(config, &alias);
        };
        let results = join_all(route.upstreams.iter().map(|upstream| async {
            probe_get(client, upstream, route.bearer.as_ref(), "/health")
                .await
                .is_some()
        }))
        .await;
        return if results.into_iter().any(|ok| ok) {
            empty_response(StatusCode::OK)
        } else {
            empty_response(StatusCode::SERVICE_UNAVAILABLE)
        };
    }

    let servers = config.servers();
    let healthy: HashMap<&str, bool> = join_all(servers.iter().map(|(upstream, bearer)| async {
        (
            upstream.url.as_ref(),
            probe_get(client, upstream, bearer.as_ref(), "/health")
                .await
                .is_some(),
        )
    }))
    .await
    .into_iter()
    .collect();

    let ok = if require_all {
        config.models.values().all(|route| {
            route
                .upstreams
                .iter()
                .any(|u| healthy.get(u.url.as_ref()) == Some(&true))
        })
    } else {
        healthy.values().any(|&up| up)
    };

    if ok {
        empty_response(StatusCode::OK)
    } else {
        empty_response(StatusCode::SERVICE_UNAVAILABLE)
    }
}

#[derive(Default)]
struct Family {
    header: Vec<String>,
    samples: Vec<String>,
}

pub async fn metrics(client: &HttpClient, config: &Config, query: Option<&str>) -> ProxyResponse {
    let scoped_route = match query_param(query, "model").filter(|s| !s.is_empty()) {
        Some(alias) => match config.models.get(&alias) {
            Some(route) => Some(route),
            None => return model_not_found(config, &alias),
        },
        None => None,
    };

    let servers: Vec<(Arc<Upstream>, Option<HeaderValue>)> = match scoped_route {
        Some(route) => route
            .upstreams
            .iter()
            .map(|u| (u.clone(), route.bearer.clone()))
            .collect(),
        None => config.servers(),
    };
    let scraped = join_all(servers.iter().map(|(upstream, bearer)| async {
        let (ct, body) = probe_get(client, upstream, bearer.as_ref(), "/metrics").await?;
        let text = String::from_utf8(body.to_vec()).ok()?;
        Some((upstream.clone(), ct, text))
    }))
    .await;

    let label = servers.len() > 1;
    let mut families: IndexMap<String, Family> = IndexMap::new();
    let mut content_type = None;

    for (upstream, kind, text) in scraped.into_iter().flatten() {
        content_type = content_type.or(kind);
        let mut renames: Vec<(String, String)> = Vec::new();
        if let Some(route) = scoped_route {
            renames.push((
                format!("model_name=\"{}\"", route.upstream_model),
                format!("model_name=\"{}\"", route.alias),
            ));
        } else {
            for route in config.models.values() {
                if route.upstreams.iter().any(|u| u.url == upstream.url) {
                    let from = format!("model_name=\"{}\"", route.upstream_model);
                    if !renames.iter().any(|(known, _)| *known == from) {
                        renames.push((from, format!("model_name=\"{}\"", route.alias)));
                    }
                }
            }
        }
        let mut current = String::new();
        let mut owned = false;
        for line in text.lines() {
            if let Some(rest) = line
                .strip_prefix("# HELP ")
                .or_else(|| line.strip_prefix("# TYPE "))
            {
                let name = rest.split(' ').next().unwrap_or_default();
                if name != current {
                    current = name.to_string();
                    owned = !families.contains_key(name);
                }
                if owned {
                    families
                        .entry(current.clone())
                        .or_default()
                        .header
                        .push(line.to_string());
                }
                continue;
            }
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let family = if current.is_empty() || !line.starts_with(current.as_str()) {
                line.split(['{', ' ']).next().unwrap_or_default().to_string()
            } else {
                current.clone()
            };
            let mut sample = line.to_string();
            if let Some((from, to)) = renames.iter().find(|(from, _)| sample.contains(from.as_str()))
            {
                sample = sample.replacen(from.as_str(), to, 1);
            }
            if label {
                add_label(&mut sample, &upstream.url);
            }
            families.entry(family).or_default().samples.push(sample);
        }
    }

    if families.is_empty() {
        return error(StatusCode::BAD_GATEWAY, "No upstream returned metrics", None);
    }

    let mut body = String::new();
    for family in families.values() {
        for line in family.header.iter().chain(&family.samples) {
            body.push_str(line);
            body.push('\n');
        }
    }
    let ct = content_type
        .as_ref()
        .and_then(|v| v.to_str().ok())
        .unwrap_or("text/plain; version=0.0.4; charset=utf-8");
    text_response(StatusCode::OK, ct, Bytes::from(body))
}

fn add_label(sample: &mut String, url: &str) {
    let Some(index) = sample.find(['{', ' ']) else {
        return;
    };
    if sample[index..].starts_with('{') {
        let separator = if sample[index + 1..].starts_with('}') {
            ""
        } else {
            ","
        };
        sample.insert_str(index + 1, &format!("upstream=\"{url}\"{separator}"));
    } else {
        sample.insert_str(index, &format!("{{upstream=\"{url}\"}}"));
    }
}

pub fn json_response(status: StatusCode, value: &Value) -> ProxyResponse {
    let bytes = Bytes::from(serde_json::to_vec(value).expect("json value serializes"));
    text_response(status, "application/json", bytes)
}

pub fn error(status: StatusCode, message: &str, param: Option<&str>) -> ProxyResponse {
    let kind = match status {
        StatusCode::BAD_REQUEST | StatusCode::PAYLOAD_TOO_LARGE => "BadRequestError",
        StatusCode::NOT_FOUND => "NotFoundError",
        other => other.canonical_reason().unwrap_or("InternalServerError"),
    };
    json_response(
        status,
        &json!({
            "error": {
                "message": message,
                "type": kind,
                "param": param,
                "code": status.as_u16(),
            }
        }),
    )
}

pub fn model_not_found(config: &Config, model: &str) -> ProxyResponse {
    let aliases: Vec<&str> = config.models.keys().map(String::as_str).collect();
    let message = format!(
        "The model `{model}` does not exist. Valid aliases: {}.",
        aliases.join(", ")
    );
    error(StatusCode::NOT_FOUND, &message, Some("model"))
}

pub fn unauthorized() -> ProxyResponse {
    json_response(StatusCode::UNAUTHORIZED, &json!({"error": "Unauthorized"}))
}
