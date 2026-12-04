use std::{
    collections::{BTreeMap, HashMap, HashSet},
    net::SocketAddr,
    path::{Path, PathBuf},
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
    #[serde(default)]
    api_keys: Vec<FileNamedKey>,
    api_keys_file: Option<PathBuf>,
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
struct FileNamedKey {
    name: String,
    key: Option<String>,
    key_env: Option<String>,
    #[serde(default)]
    optional: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum KeysFile {
    Wrapped { keys: KeysFileEntries },
    Direct(KeysFileEntries),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum KeysFileEntries {
    List(Vec<FileNamedKey>),
    Map(BTreeMap<String, String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FileModel {
    alias: Option<String>,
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

pub struct NamedKey {
    pub name: Arc<str>,
    pub secret: Vec<u8>,
}

pub struct Config {
    pub listen: SocketAddr,
    /// Named keys clients may present. Empty disables client authentication.
    pub api_keys: Vec<NamedKey>,
    /// Optional external keys file watched alongside config.yaml for live key rotation.
    pub api_keys_file: Option<PathBuf>,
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
        let base_dir = path.parent().filter(|p| !p.as_os_str().is_empty());
        Self::parse_yaml_with_base(&text, base_dir, previous)
            .with_context(|| format!("invalid config {}", path.display()))
    }

    pub fn parse_yaml(text: &str, previous: Option<&Config>) -> Result<Config> {
        Self::parse_yaml_with_base(text, None, previous)
    }

    fn parse_yaml_with_base(
        text: &str,
        base_dir: Option<&Path>,
        previous: Option<&Config>,
    ) -> Result<Config> {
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

        let auth_configured = file.api_key.is_some()
            || file.api_key_env.is_some()
            || !file.api_keys.is_empty()
            || file.api_keys_file.is_some();

        let mut api_keys: Vec<NamedKey> = Vec::new();
        let mut seen_key_names: HashSet<String> = HashSet::new();

        // 1. Legacy inline `api_key`
        if let Some(raw_keys) = file.api_key {
            let list: Vec<String> = raw_keys
                .into_vec()
                .into_iter()
                .map(|k| k.trim().to_string())
                .filter(|k| !k.is_empty())
                .collect();
            for (i, secret) in list.iter().enumerate() {
                let name = if list.len() == 1 {
                    "default".to_string()
                } else {
                    format!("default-{}", i + 1)
                };
                push_named_key(&mut api_keys, &mut seen_key_names, name, secret)?;
            }
        }

        // 2. Legacy / env-backed `api_key_env` (supports `value` or `name=value` entries)
        if let Some(env_name) = file.api_key_env.as_deref() {
            let env_name = env_name.trim();
            if env_name.is_empty() {
                bail!("api_key_env must not be empty");
            }
            let raw = std::env::var(env_name)
                .with_context(|| format!("environment variable `{env_name}` (api_key_env) is not set"))?;
            let entries: Vec<&str> = raw
                .split([',', '\n'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if entries.is_empty() {
                bail!("environment variable `{env_name}` (api_key_env) is empty");
            }
            for (i, item) in entries.iter().enumerate() {
                let (name, secret) = match item.split_once('=') {
                    Some((n, s)) if !n.trim().is_empty() && !s.trim().is_empty() => {
                        (n.trim().to_string(), s.trim())
                    }
                    _ => {
                        let name = if entries.len() == 1 && !seen_key_names.contains("default") {
                            "default".to_string()
                        } else {
                            format!("{env_name}-{}", i + 1)
                        };
                        (name, *item)
                    }
                };
                push_named_key(&mut api_keys, &mut seen_key_names, name, secret)?;
            }
        }

        // 3. Inline/env-backed named `api_keys` list
        for entry in file.api_keys {
            load_file_named_key(&mut api_keys, &mut seen_key_names, entry, "api_keys")?;
        }

        // 4. Hot-reloadable external `api_keys_file` (ideal for Kubernetes Secret volume mounts)
        let api_keys_file = file.api_keys_file.map(|p| {
            if p.is_absolute() {
                p
            } else if let Some(dir) = base_dir {
                dir.join(p)
            } else {
                p
            }
        });
        if let Some(ref keys_path) = api_keys_file {
            let count_before = api_keys.len();
            load_keys_file(keys_path, &mut api_keys, &mut seen_key_names)?;
            if api_keys.len() == count_before {
                bail!(
                    "api_keys_file {} defined no active keys",
                    keys_path.display()
                );
            }
        }

        if auth_configured && api_keys.is_empty() {
            bail!("authentication is configured but resolved to zero active API keys");
        }

        let mut upstreams: HashMap<String, Arc<Upstream>> = HashMap::new();
        let mut models: IndexMap<String, Arc<Route>> = IndexMap::new();

        for (idx, entry) in file.models.into_iter().enumerate() {
            let explicit_model = match entry.model {
                Some(m) => {
                    let m = m.trim().to_string();
                    if m.is_empty() {
                        bail!("models[{idx}]: model must not be empty");
                    }
                    Some(m)
                }
                None => None,
            };

            let mut all_aliases = Vec::with_capacity(1 + entry.aliases.len());
            if let Some(alias) = entry.alias {
                let alias = alias.trim().to_string();
                if alias.is_empty() {
                    bail!("models[{idx}]: alias must not be empty");
                }
                all_aliases.push(alias);
            } else if let Some(ref model_name) = explicit_model {
                // When using `model:` + optional `aliases:` (without legacy `alias:`),
                // the canonical upstream `model` name is always routable too.
                all_aliases.push(model_name.clone());
            }
            for extra in entry.aliases {
                let extra = extra.trim().to_string();
                if extra.is_empty() {
                    bail!("models[{idx}]: aliases must not contain empty strings");
                }
                if !all_aliases.contains(&extra) {
                    all_aliases.push(extra);
                }
            }
            let Some(primary) = all_aliases.first().cloned() else {
                bail!(
                    "models[{idx}]: set `model`, `aliases`, or `alias` with at least one model name"
                );
            };
            let upstream_model_str = explicit_model.unwrap_or_else(|| primary.clone());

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
                    Some(
                        secret_header(&key)
                            .with_context(|| format!("models[{idx}] ({primary}): api_key"))?,
                    ),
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
            api_keys_file,
            max_body_bytes: file.max_body_mib.saturating_mul(1024 * 1024),
            connect_timeout: Duration::from_secs(file.connect_timeout_secs),
            shutdown_grace: Duration::from_secs(file.shutdown_grace_secs),
            models,
            upstreams,
        })
    }

    #[inline]
    pub fn default_route(&self) -> &Arc<Route> {
        self.models
            .first()
            .expect("config requires at least one model")
            .1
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

fn push_named_key(
    out: &mut Vec<NamedKey>,
    seen: &mut HashSet<String>,
    name: String,
    secret: &str,
) -> Result<()> {
    let name = name.trim().to_string();
    if name.is_empty() {
        bail!("API key name must not be empty");
    }
    let secret = secret.trim();
    if secret.is_empty() {
        bail!("API key `{name}` must not be empty");
    }
    if !seen.insert(name.clone()) {
        bail!("duplicate API key name `{name}`");
    }
    out.push(NamedKey {
        name: Arc::from(name.as_str()),
        secret: secret.as_bytes().to_vec(),
    });
    Ok(())
}

fn load_file_named_key(
    out: &mut Vec<NamedKey>,
    seen: &mut HashSet<String>,
    entry: FileNamedKey,
    source: &str,
) -> Result<()> {
    let name = entry.name.trim().to_string();
    if name.is_empty() {
        bail!("{source}: key name must not be empty");
    }
    if entry.key.is_some() && entry.key_env.is_some() {
        bail!("{source} (`{name}`): set either `key` or `key_env`, not both");
    }
    let secret = if let Some(env_name) = entry.key_env.as_deref() {
        let env_name = env_name.trim();
        if env_name.is_empty() {
            bail!("{source} (`{name}`): key_env must not be empty");
        }
        match std::env::var(env_name) {
            Ok(v) if !v.trim().is_empty() => v,
            _ if entry.optional => return Ok(()),
            Ok(_) => bail!("{source} (`{name}`): environment variable `{env_name}` is empty"),
            Err(_) => bail!("{source} (`{name}`): environment variable `{env_name}` is not set"),
        }
    } else if let Some(val) = entry.key {
        if val.trim().is_empty() {
            if entry.optional {
                return Ok(());
            }
            bail!("{source} (`{name}`): key must not be empty");
        }
        val
    } else if entry.optional {
        return Ok(());
    } else {
        bail!("{source} (`{name}`): set either `key` or `key_env`");
    };
    push_named_key(out, seen, name, &secret)
}

fn load_keys_file(
    path: &Path,
    out: &mut Vec<NamedKey>,
    seen: &mut HashSet<String>,
) -> Result<()> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read api_keys_file {}", path.display()))?;
    let parsed: KeysFile = serde_yaml_ng::from_str(&text)
        .with_context(|| format!("invalid YAML in api_keys_file {}", path.display()))?;
    let entries = match parsed {
        KeysFile::Wrapped { keys } => keys,
        KeysFile::Direct(keys) => keys,
    };
    match entries {
        KeysFileEntries::Map(map) => {
            for (name, secret) in map {
                push_named_key(out, seen, name, &secret)?;
            }
        }
        KeysFileEntries::List(list) => {
            for entry in list {
                load_file_named_key(out, seen, entry, "api_keys_file")?;
            }
        }
    }
    Ok(())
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
    Ok(literal
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string))
}

fn secret_header(value: &str) -> Result<HeaderValue> {
    let mut header =
        HeaderValue::from_str(value).context("contains characters not allowed in a header")?;
    header.set_sensitive(true);
    Ok(header)
}
