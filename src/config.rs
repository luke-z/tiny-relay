use std::{
    collections::HashMap,
    net::SocketAddr,
    path::Path,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use bytes::Bytes;
use http::{
    HeaderValue, Uri,
    uri::{Authority, Scheme},
};
use indexmap::IndexMap;
use serde::Deserialize;

use crate::log_warn;

/// How long an upstream that refused a connection is tried last.
const DOWN_FOR_MS: u64 = 10_000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default = "default_listen")]
    listen: SocketAddr,
    api_key: Option<OneOrMany>,
    api_key_env: Option<String>,
    #[serde(default = "default_max_body_mib")]
    max_body_mib: usize,
    #[serde(default = "default_connect_timeout_secs")]
    connect_timeout_secs: u64,
    #[serde(default = "default_shutdown_grace_secs")]
    shutdown_grace_secs: u64,
    #[serde(default)]
    models: Vec<FileModel>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileModel {
    alias: String,
    #[serde(default)]
    aliases: Vec<String>,
    url: OneOrMany,
    model: Option<String>,
    api_key: Option<String>,
    api_key_env: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

impl OneOrMany {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(v) => vec![v],
            Self::Many(v) => v,
        }
    }
}

fn default_listen() -> SocketAddr {
    ([0, 0, 0, 0], 8080).into()
}

fn default_max_body_mib() -> usize {
    256
}

fn default_connect_timeout_secs() -> u64 {
    5
}

fn default_shutdown_grace_secs() -> u64 {
    10
}

pub struct Config {
    pub listen: SocketAddr,
    /// Keys clients may present. Empty disables client authentication.
    pub api_keys: Vec<Vec<u8>>,
    pub max_body_bytes: usize,
    pub connect_timeout: Duration,
    pub shutdown_grace: Duration,
    /// Ordered by config appearance; first entry is the default route.
    pub models: IndexMap<String, Arc<Route>>,
    /// Distinct upstreams keyed by normalized URL, carried across hot reloads.
    upstreams: HashMap<String, Arc<Upstream>>,
}

pub struct Route {
    pub alias: Arc<str>,
    pub upstream_model: Arc<str>,
    pub alias_json: Bytes,
    pub upstream_model_json: Bytes,
    pub upstream_model_raw: Bytes,
    pub renames: bool,
    pub api_key: Option<HeaderValue>,
    pub bearer: Option<HeaderValue>,
    pub upstreams: Vec<Arc<Upstream>>,
}

pub struct Upstream {
    /// Normalized server root without trailing slash (e.g. `http://192.168.1.40:8001`).
    pub url: Arc<str>,
    pub scheme: Scheme,
    pub authority: Authority,
    pub base_path: Arc<str>,
    in_flight: AtomicUsize,
    /// Process clock milliseconds; 0 when healthy.
    down_until: AtomicU64,
}

fn clock_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

impl Upstream {
    #[inline]
    pub fn begin(&self) {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn end(&self) {
        self.in_flight.fetch_sub(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn mark_down(&self) {
        self.down_until
            .store(clock_ms() + DOWN_FOR_MS, Ordering::Relaxed);
    }

    #[inline]
    pub fn mark_up(&self) {
        self.down_until.store(0, Ordering::Relaxed);
    }

    /// Builds the full upstream URI without reparsing scheme or authority.
    pub fn build_uri(&self, path_and_query: &str) -> Result<Uri> {
        let pq = if self.base_path.is_empty() {
            path_and_query.to_string()
        } else {
            format!("{}{path_and_query}", self.base_path)
        };
        Uri::builder()
            .scheme(self.scheme.clone())
            .authority(self.authority.clone())
            .path_and_query(pq)
            .build()
            .context("invalid upstream request URI")
    }
}

impl Route {
    /// Returns upstreams in try order: least busy first, config order tie-break,
    /// recently unreachable upstreams last.
    pub fn ranked_upstreams(&self) -> Vec<Arc<Upstream>> {
        let now = clock_ms();
        let mut ranked: Vec<_> = self
            .upstreams
            .iter()
            .enumerate()
            .map(|(index, upstream)| {
                let down = upstream.down_until.load(Ordering::Relaxed) > now;
                let load = upstream.in_flight.load(Ordering::Relaxed);
                ((down, load, index), upstream.clone())
            })
            .collect();
        ranked.sort_by_key(|(rank, _)| *rank);
        ranked.into_iter().map(|(_, u)| u).collect()
    }
}

impl Config {
    pub fn load(path: &Path, previous: Option<&Config>) -> Result<Config> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        Self::parse_yaml(&text, previous)
            .with_context(|| format!("invalid config {}", path.display()))
    }

    pub fn parse_yaml(text: &str, previous: Option<&Config>) -> Result<Config> {
        let file: FileConfig = serde_yaml_ng::from_str(text)?;
        if file.models.is_empty() {
            bail!("configure at least one entry under `models`");
        }
        if file.max_body_mib == 0 {
            bail!("max_body_mib must be at least 1");
        }
        if file.connect_timeout_secs == 0 {
            bail!("connect_timeout_secs must be at least 1");
        }

        let mut api_keys: Vec<Vec<u8>> = file
            .api_key
            .map(OneOrMany::into_vec)
            .unwrap_or_default()
            .into_iter()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .map(String::into_bytes)
            .collect();

        if let Some(env_name) = file.api_key_env.as_deref() {
            let env_name = env_name.trim();
            if env_name.is_empty() {
                bail!("api_key_env must not be empty");
            }
            let raw = std::env::var(env_name)
                .with_context(|| format!("environment variable `{env_name}` (api_key_env) is not set"))?;
            let parsed: Vec<Vec<u8>> = raw
                .split([',', '\n'])
                .map(str::trim)
                .filter(|k| !k.is_empty())
                .map(|k| k.as_bytes().to_vec())
                .collect();
            if parsed.is_empty() {
                bail!("environment variable `{env_name}` (api_key_env) is empty");
            }
            api_keys.extend(parsed);
        }

        let mut upstreams: HashMap<String, Arc<Upstream>> = HashMap::new();
        let mut models: IndexMap<String, Arc<Route>> = IndexMap::new();

        for (idx, entry) in file.models.into_iter().enumerate() {
            let primary = entry.alias.trim().to_string();
            if primary.is_empty() {
                bail!("models[{idx}]: alias must not be empty");
            }
            let upstream_model_str = match entry.model {
                Some(m) => {
                    let m = m.trim().to_string();
                    if m.is_empty() {
                        bail!("models[{idx}] ({primary}): model must not be empty");
                    }
                    m
                }
                None => primary.clone(),
            };

            let raw_urls = entry.url.into_vec();
            if raw_urls.is_empty() {
                bail!("models[{idx}] ({primary}): url must not be empty");
            }

            let mut route_upstreams = Vec::with_capacity(raw_urls.len());
            for raw in raw_urls {
                let parsed = parse_upstream_url(&raw)
                    .with_context(|| format!("models[{idx}] ({primary}): url `{raw}`"))?;
                let upstream = upstreams.entry(parsed.url.clone()).or_insert_with(|| {
                    previous
                        .and_then(|p| p.upstreams.get(&parsed.url).cloned())
                        .unwrap_or_else(|| {
                            Arc::new(Upstream {
                                url: Arc::from(parsed.url.as_str()),
                                scheme: parsed.scheme,
                                authority: parsed.authority,
                                base_path: Arc::from(parsed.base_path.as_str()),
                                in_flight: AtomicUsize::new(0),
                                down_until: AtomicU64::new(0),
                            })
                        })
                });
                route_upstreams.push(upstream.clone());
            }

            let upstream_key = resolve_optional_secret(
                entry.api_key.as_deref(),
                entry.api_key_env.as_deref(),
                &format!("models[{idx}] ({primary})"),
            )?;
            let (api_key, bearer) = match upstream_key {
                Some(key) => (
                    Some(secret_header(&key).with_context(|| format!("models[{idx}] ({primary}): api_key"))?),
                    Some(
                        secret_header(&format!("Bearer {key}"))
                            .with_context(|| format!("models[{idx}] ({primary}): api_key"))?,
                    ),
                ),
                None => (None, None),
            };

            let upstream_model: Arc<str> = Arc::from(upstream_model_str.as_str());
            let upstream_model_json = Bytes::from(
                serde_json::to_vec(upstream_model.as_ref()).expect("strings serialize"),
            );
            let upstream_model_raw = Bytes::copy_from_slice(upstream_model.as_bytes());

            let mut all_aliases = Vec::with_capacity(1 + entry.aliases.len());
            all_aliases.push(primary);
            for extra in entry.aliases {
                let extra = extra.trim().to_string();
                if extra.is_empty() {
                    bail!("models[{idx}]: aliases must not contain empty strings");
                }
                if !all_aliases.contains(&extra) {
                    all_aliases.push(extra);
                }
            }

            for alias in all_aliases {
                if models.contains_key(&alias) {
                    bail!("duplicate model alias `{alias}`");
                }
                let alias_arc: Arc<str> = Arc::from(alias.as_str());
                let alias_json = Bytes::from(
                    serde_json::to_vec(alias_arc.as_ref()).expect("strings serialize"),
                );
                let renames = alias_arc.as_ref() != upstream_model.as_ref();
                let route = Arc::new(Route {
                    alias: alias_arc,
                    upstream_model: upstream_model.clone(),
                    alias_json,
                    upstream_model_json: upstream_model_json.clone(),
                    upstream_model_raw: upstream_model_raw.clone(),
                    renames,
                    api_key: api_key.clone(),
                    bearer: bearer.clone(),
                    upstreams: route_upstreams.clone(),
                });
                models.insert(alias, route);
            }
        }

        Ok(Config {
            listen: file.listen,
            api_keys,
            max_body_bytes: file.max_body_mib.saturating_mul(1024 * 1024),
            connect_timeout: Duration::from_secs(file.connect_timeout_secs),
            shutdown_grace: Duration::from_secs(file.shutdown_grace_secs),
            models,
            upstreams,
        })
    }

    #[inline]
    pub fn default_route(&self) -> &Arc<Route> {
        self.models.first().expect("config requires at least one model").1
    }

    /// Each distinct upstream once, in config order, with the credentials of the first route using it.
    pub fn servers(&self) -> Vec<(Arc<Upstream>, Option<HeaderValue>)> {
        let mut servers: Vec<(Arc<Upstream>, Option<HeaderValue>)> = Vec::new();
        for route in self.models.values() {
            for upstream in &route.upstreams {
                if !servers.iter().any(|(known, _)| known.url == upstream.url) {
                    servers.push((upstream.clone(), route.bearer.clone()));
                }
            }
        }
        servers
    }
}

struct ParsedUrl {
    url: String,
    scheme: Scheme,
    authority: Authority,
    base_path: String,
}

fn parse_upstream_url(raw: &str) -> Result<ParsedUrl> {
    let uri: Uri = raw.trim().parse().context("invalid URL")?;
    let scheme = uri
        .scheme()
        .cloned()
        .context("URL must include http:// or https://")?;
    if scheme != Scheme::HTTP && scheme != Scheme::HTTPS {
        bail!("use an http:// or https:// URL");
    }
    let authority = uri
        .authority()
        .cloned()
        .context("URL must include a host")?;
    if authority.as_str().contains('@') {
        bail!("URL must not contain userinfo credentials");
    }
    if uri.query().is_some() {
        bail!("remove the query string from upstream URL");
    }
    let raw_path = uri.path().trim_end_matches('/');
    let base_path = if raw_path.is_empty() || raw_path == "/" {
        String::new()
    } else {
        raw_path.to_string()
    };
    let normalized = format!("{scheme}://{authority}{base_path}");
    if normalized.ends_with("/v1") {
        log_warn!(
            "upstream {normalized} ends in /v1; client paths already start with /v1, so requests go to {normalized}/v1/..."
        );
    }
    Ok(ParsedUrl {
        url: normalized,
        scheme,
        authority,
        base_path,
    })
}

fn resolve_optional_secret(
    literal: Option<&str>,
    env_var: Option<&str>,
    label: &str,
) -> Result<Option<String>> {
    if literal.is_some() && env_var.is_some() {
        bail!("{label}: set either api_key or api_key_env, not both");
    }
    if let Some(env_name) = env_var {
        let env_name = env_name.trim();
        if env_name.is_empty() {
            bail!("{label}: api_key_env must not be empty");
        }
        let val = std::env::var(env_name)
            .with_context(|| format!("{label}: environment variable `{env_name}` is not set"))?;
        let val = val.trim().to_string();
        if val.is_empty() {
            bail!("{label}: environment variable `{env_name}` is empty");
        }
        return Ok(Some(val));
    }
    Ok(literal.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string))
}

fn secret_header(value: &str) -> Result<HeaderValue> {
    let mut header =
        HeaderValue::from_str(value).context("contains characters not allowed in a header")?;
    header.set_sensitive(true);
    Ok(header)
}
