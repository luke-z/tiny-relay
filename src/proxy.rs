use std::{
    borrow::Cow,
    error::Error,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, ready},
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use bytes::Bytes;
use http::{
    HeaderMap, HeaderName, HeaderValue, Method, Request, Response, StatusCode,
    header::{
        AUTHORIZATION, CONNECTION, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, EXPECT, HOST,
    },
    request::Parts,
};
use http_body::{Body, Frame, SizeHint};
use http_body_util::{BodyExt, Limited};
use hyper::body::Incoming;
use hyper_rustls::{HttpsConnector, HttpsConnectorBuilder};
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::TokioExecutor,
};

use crate::{
    body::{self, ModelRewriter, RelayBody},
    config::{Config, Route, Upstream},
    log_info, log_warn, vllm,
};

pub type HttpClient = Client<HttpsConnector<HttpConnector>, RelayBody>;
pub type ProxyResponse = Response<ProxyBody>;

const X_API_KEY: HeaderName = HeaderName::from_static("x-api-key");
const HOP_BY_HOP: [&str; 8] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

pub struct AppState {
    config: ArcSwap<Config>,
    pub http: HttpClient,
    cards: vllm::CardCache,
}

impl AppState {
    pub fn new(config: Config) -> anyhow::Result<Self> {
        let mut http_conn = HttpConnector::new();
        http_conn.enforce_http(false);
        http_conn.set_nodelay(true);
        http_conn.set_keepalive(Some(Duration::from_secs(30)));
        http_conn.set_connect_timeout(Some(config.connect_timeout));

        let https = HttpsConnectorBuilder::new()
            .with_webpki_roots()
            .https_or_http()
            .enable_http1()
            .wrap_connector(http_conn);

        let http = Client::builder(TokioExecutor::new())
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(64)
            .build(https);

        Ok(Self {
            config: ArcSwap::from_pointee(config),
            http,
            cards: Default::default(),
        })
    }

    #[inline]
    pub fn config(&self) -> Arc<Config> {
        self.config.load_full()
    }

    pub fn replace_config(&self, config: Config) {
        self.config.store(Arc::new(config));
    }
}

pub enum ProxyBody {
    Fixed(Option<Bytes>),
    Stream(PassthroughBody),
}

impl Body for ProxyBody {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match &mut *self {
            Self::Fixed(opt) => Poll::Ready(opt.take().map(|b| Ok(Frame::data(b)))),
            Self::Stream(stream) => Pin::new(stream).poll_frame(cx),
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            Self::Fixed(None) => true,
            Self::Fixed(Some(b)) => b.is_empty(),
            Self::Stream(s) => s.finished,
        }
    }

    fn size_hint(&self) -> SizeHint {
        match self {
            Self::Fixed(None) => SizeHint::with_exact(0),
            Self::Fixed(Some(b)) => SizeHint::with_exact(b.len() as u64),
            Self::Stream(s) => {
                if s.rewriter.is_some() {
                    SizeHint::default()
                } else {
                    s.inner.size_hint()
                }
            }
        }
    }
}

pub fn empty_response(status: StatusCode) -> ProxyResponse {
    Response::builder()
        .status(status)
        .header(CONTENT_LENGTH, HeaderValue::from_static("0"))
        .body(ProxyBody::Fixed(None))
        .expect("empty response builds")
}

pub fn text_response(status: StatusCode, content_type: &str, body: Bytes) -> ProxyResponse {
    let len = body.len();
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, content_type)
        .header(CONTENT_LENGTH, len)
        .body(ProxyBody::Fixed(if len == 0 { None } else { Some(body) }))
        .expect("fixed response builds")
}

fn open_path(method: &Method, path: &str) -> bool {
    let get = *method == Method::GET;
    *method == Method::OPTIONS
        || (get
            && matches!(
                path,
                "/healthz" | "/livez" | "/readyz" | "/health" | "/version" | "/load" | "/metrics"
            ))
        || ((get || *method == Method::POST) && path == "/ping")
}

pub async fn handle(state: Arc<AppState>, request: Request<Incoming>) -> ProxyResponse {
    let started = Instant::now();
    let config = state.config();
    let (parts, incoming) = request.into_parts();
    let path = parts.uri.path();

    let get = parts.method == Method::GET;
    if get && (path == "/healthz" || path == "/livez") {
        return vllm::livez();
    }

    let key_name = if !config.api_keys.is_empty() && !open_path(&parts.method, path) {
        match authorized(&config, &parts.headers) {
            Some(name) => Some(name),
            None => {
                log_info!("{} {path} 401 unauthorized", parts.method);
                return vllm::unauthorized();
            }
        }
    } else {
        None
    };

    if get && path == "/v1/models" {
        return vllm::models(&state.http, &state.cards, &config).await;
    }
    if get && path == "/readyz" {
        return vllm::health(&state.http, &config, parts.uri.query(), false).await;
    }
    if (get && path == "/health") || ((get || parts.method == Method::POST) && path == "/ping") {
        return vllm::health(&state.http, &config, parts.uri.query(), true).await;
    }
    if get && path == "/metrics" {
        return vllm::metrics(&state.http, &config, parts.uri.query()).await;
    }

    let max_body = config.max_body_bytes;
    let declared = parts
        .headers
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok()?.parse::<usize>().ok());
    if declared.is_some_and(|len| len > max_body) {
        return vllm::error(
            StatusCode::PAYLOAD_TOO_LARGE,
            &format!("The request body exceeds {} MiB", max_body / (1024 * 1024)),
            None,
        );
    }

    let payload = match Limited::new(incoming, max_body).collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(_) => {
            return vllm::error(
                StatusCode::PAYLOAD_TOO_LARGE,
                &format!(
                    "Could not read the request body (limit {} MiB)",
                    max_body / (1024 * 1024)
                ),
                None,
            );
        }
    };

    let content_type = parts.headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok());
    let (route, model_field) = match body::find_model(content_type, &payload) {
        None => (config.default_route(), None),
        Some(field) => match config.models.get(&field.name) {
            Some(route) => (route, Some(field)),
            None => {
                log_info!("{} {path} 404 unknown model {}", parts.method, field.name);
                return vllm::model_not_found(&config, &field.name);
            }
        },
    };

    forward(
        &state,
        &config,
        route,
        parts,
        payload,
        model_field,
        key_name,
        started,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn forward(
    state: &AppState,
    config: &Config,
    route: &Arc<Route>,
    parts: Parts,
    payload: Bytes,
    model_field: Option<body::ModelField>,
    key_name: Option<Arc<str>>,
    started: Instant,
) -> ProxyResponse {
    let path_and_query = parts.uri.path_and_query().map_or("/", |p| p.as_str());
    let req_path = parts.uri.path().to_string();
    let method = parts.method;
    let base_headers = upstream_headers(&parts.headers, route, !config.api_keys.is_empty());

    let make_body = || match &model_field {
        Some(field) if route.renames => {
            let replacement = if field.json {
                route.upstream_model_json.clone()
            } else {
                route.upstream_model_raw.clone()
            };
            RelayBody::splice(&payload, field.span.clone(), replacement)
        }
        _ => RelayBody::full(payload.clone()),
    };

    if route.upstreams.len() == 1 {
        let upstream = &route.upstreams[0];
        return match send_once(
            state,
            route,
            upstream,
            &method,
            &req_path,
            path_and_query,
            base_headers,
            make_body(),
            key_name,
            started,
        )
        .await
        {
            Ok(response) => response,
            Err(SendFailure::Connect) => vllm::error(
                StatusCode::BAD_GATEWAY,
                "Could not connect to any upstream",
                None,
            ),
            Err(SendFailure::Fatal) => {
                vllm::error(StatusCode::BAD_GATEWAY, "The upstream request failed", None)
            }
        };
    }

    for upstream in route.ranked_upstreams() {
        match send_once(
            state,
            route,
            &upstream,
            &method,
            &req_path,
            path_and_query,
            base_headers.clone(),
            make_body(),
            key_name.clone(),
            started,
        )
        .await
        {
            Ok(response) => return response,
            Err(SendFailure::Connect) => continue,
            Err(SendFailure::Fatal) => {
                return vllm::error(StatusCode::BAD_GATEWAY, "The upstream request failed", None);
            }
        }
    }

    vllm::error(
        StatusCode::BAD_GATEWAY,
        "Could not connect to any upstream",
        None,
    )
}

#[allow(clippy::too_many_arguments)]
async fn send_once(
    state: &AppState,
    route: &Arc<Route>,
    upstream: &Arc<Upstream>,
    method: &Method,
    req_path: &str,
    path_and_query: &str,
    mut headers: HeaderMap,
    body: RelayBody,
    key_name: Option<Arc<str>>,
    started: Instant,
) -> Result<ProxyResponse, SendFailure> {
    let uri = upstream
        .build_uri(path_and_query)
        .map_err(|_| SendFailure::Fatal)?;
    let content_len = body.content_length();
    if content_len > 0 {
        headers.insert(CONTENT_LENGTH, HeaderValue::from(content_len));
    }

    let mut req = Request::builder()
        .method(method.clone())
        .uri(uri)
        .body(body)
        .map_err(|_| SendFailure::Fatal)?;
    *req.headers_mut() = headers;

    let mut exchange = Exchange {
        upstream: upstream.clone(),
        method: method.clone(),
        path: req_path.to_string(),
        alias: route.alias.clone(),
        key_name,
        started,
        status: None,
        first_byte: Duration::ZERO,
        outcome: Cow::Borrowed("client disconnected"),
    };

    upstream.begin();
    match state.http.request(req).await {
        Ok(response) => {
            upstream.mark_up();
            exchange.status = Some(response.status());
            exchange.first_byte = started.elapsed();
            Ok(pass_back(response, route, exchange))
        }
        Err(err) if err.is_connect() => {
            upstream.mark_down();
            exchange.outcome = Cow::Owned(describe(&err));
            Err(SendFailure::Connect)
        }
        Err(err) => {
            exchange.outcome = Cow::Owned(describe(&err));
            Err(SendFailure::Fatal)
        }
    }
}

enum SendFailure {
    Connect,
    Fatal,
}

struct Exchange {
    upstream: Arc<Upstream>,
    method: Method,
    path: String,
    alias: Arc<str>,
    key_name: Option<Arc<str>>,
    started: Instant,
    status: Option<StatusCode>,
    first_byte: Duration,
    outcome: Cow<'static, str>,
}

impl Drop for Exchange {
    fn drop(&mut self) {
        self.upstream.end();
        let total = self.started.elapsed();
        let key = self.key_name.as_deref().unwrap_or("-");
        match self.status {
            Some(status) if self.outcome == "done" => log_info!(
                "{} {} {} key={} -> {} {} ttfb={:.1}ms total={:.1}ms",
                self.method,
                self.path,
                self.alias,
                key,
                self.upstream.url,
                status.as_u16(),
                self.first_byte.as_secs_f64() * 1000.0,
                total.as_secs_f64() * 1000.0
            ),
            Some(status) => log_warn!(
                "{} {} {} key={} -> {} {} {} after {:.1}ms",
                self.method,
                self.path,
                self.alias,
                key,
                self.upstream.url,
                status.as_u16(),
                self.outcome,
                total.as_secs_f64() * 1000.0
            ),
            None => log_warn!(
                "{} {} {} key={} -> {} {} after {:.1}ms",
                self.method,
                self.path,
                self.alias,
                key,
                self.upstream.url,
                self.outcome,
                total.as_secs_f64() * 1000.0
            ),
        }
    }
}

pub struct PassthroughBody {
    inner: Incoming,
    exchange: Exchange,
    remaining: Option<u64>,
    rewriter: Option<ModelRewriter>,
    finished: bool,
}

impl Body for PassthroughBody {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = &mut *self;
        loop {
            if this.finished {
                return Poll::Ready(None);
            }
            match ready!(Pin::new(&mut this.inner).poll_frame(cx)) {
                Some(Ok(frame)) => {
                    if let Some(data) = frame.data_ref() {
                        if let Some(left) = this.remaining.as_mut() {
                            *left = left.saturating_sub(data.len() as u64);
                            if *left == 0 {
                                this.exchange.outcome = Cow::Borrowed("done");
                            }
                        }
                    }
                    if let Some(rewriter) = &mut this.rewriter {
                        match frame.into_data() {
                            Ok(chunk) => {
                                if let Some(out) = rewriter.push(chunk) {
                                    return Poll::Ready(Some(Ok(Frame::data(out))));
                                }
                            }
                            Err(other_frame) => return Poll::Ready(Some(Ok(other_frame))),
                        }
                    } else {
                        return Poll::Ready(Some(Ok(frame)));
                    }
                }
                Some(Err(err)) => {
                    this.finished = true;
                    this.exchange.outcome = Cow::Borrowed("upstream body interrupted");
                    return Poll::Ready(Some(Err(err)));
                }
                None => {
                    this.finished = true;
                    this.exchange.outcome = Cow::Borrowed("done");
                    let rest = this.rewriter.as_mut().and_then(ModelRewriter::finish);
                    return Poll::Ready(rest.map(|b| Ok(Frame::data(b))));
                }
            }
        }
    }
}

fn pass_back(response: Response<Incoming>, route: &Route, exchange: Exchange) -> ProxyResponse {
    let remaining = response.body().size_hint().exact();
    let (mut parts, body) = response.into_parts();
    strip_hop_by_hop(&mut parts.headers);

    let textual = parts
        .headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|t| t.contains("json") || t.contains("event-stream"));
    let encoded = parts
        .headers
        .get(CONTENT_ENCODING)
        .is_some_and(|v| v != "identity");
    let rewriter = (route.renames && textual && !encoded).then(|| {
        parts.headers.remove(CONTENT_LENGTH);
        ModelRewriter::new(route.upstream_model_json.clone(), route.alias_json.clone())
    });

    let mut exchange = exchange;
    if remaining == Some(0) {
        exchange.outcome = Cow::Borrowed("done");
    }

    let stream = PassthroughBody {
        inner: body,
        exchange,
        remaining: if rewriter.is_some() { None } else { remaining },
        rewriter,
        finished: false,
    };
    Response::from_parts(parts, ProxyBody::Stream(stream))
}

fn upstream_headers(incoming: &HeaderMap, route: &Route, relay_auth: bool) -> HeaderMap {
    let mut headers = incoming.clone();
    strip_hop_by_hop(&mut headers);
    for name in [HOST, CONTENT_LENGTH, EXPECT] {
        headers.remove(name);
    }
    let client_used_x_api_key = headers.contains_key(X_API_KEY);
    if relay_auth {
        headers.remove(AUTHORIZATION);
        headers.remove(X_API_KEY);
    }
    if let (Some(bearer), Some(key)) = (&route.bearer, &route.api_key) {
        headers.insert(AUTHORIZATION, bearer.clone());
        if client_used_x_api_key {
            headers.insert(X_API_KEY, key.clone());
        }
    }
    headers
}

pub fn describe(err: &(dyn Error + 'static)) -> String {
    let mut cause: &dyn Error = err;
    while let Some(source) = cause.source() {
        cause = source;
    }
    cause.to_string()
}

fn strip_hop_by_hop(headers: &mut HeaderMap) {
    let listed: Vec<String> = headers
        .get_all(CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .map(|name| name.trim().to_ascii_lowercase())
        .collect();
    for name in HOP_BY_HOP
        .iter()
        .copied()
        .chain(listed.iter().map(String::as_str))
    {
        headers.remove(name);
    }
}

fn authorized(config: &Config, headers: &HeaderMap) -> Option<Arc<str>> {
    let bearer = headers.get(AUTHORIZATION).and_then(|value| {
        let value = value.to_str().ok()?;
        let (scheme, token) = value.split_once(' ')?;
        scheme
            .eq_ignore_ascii_case("bearer")
            .then(|| token.trim().as_bytes())
    });
    let presented = bearer.or_else(|| headers.get(X_API_KEY).map(|v| v.as_bytes()))?;
    // Compare against every configured key without short-circuiting.
    let mut matched: Option<usize> = None;
    for (idx, key) in config.api_keys.iter().enumerate() {
        if constant_time_eq(&key.secret, presented) {
            matched = Some(idx);
        }
    }
    matched.map(|idx| config.api_keys[idx].name.clone())
}

#[inline]
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}
