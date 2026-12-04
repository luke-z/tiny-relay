mod body;
mod config;
mod log;
mod proxy;
mod vllm;

use std::{
    convert::Infallible,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime},
};

use anyhow::Context;
use hyper::{server::conn::http1, service::service_fn};
use hyper_util::rt::TokioIo;
use tokio::{
    net::TcpListener,
    signal::unix::{SignalKind, signal},
    sync::watch,
    task::JoinSet,
};

use crate::{config::Config, proxy::AppState};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    log::init();

    let arg = std::env::args_os().nth(1);
    if arg.as_ref().is_some_and(|a| a == "-h" || a == "--help") {
        println!("usage: tiny-relay [config.yaml]   (default: $CONFIG_PATH or config.yaml)");
        return Ok(());
    }
    let path = arg
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("CONFIG_PATH").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("config.yaml"));

    let config = Config::load(&path, None)?;
    let listen = config.listen;
    let shutdown_grace = config.shutdown_grace;
    describe(&config);

    let state = Arc::new(AppState::new(config)?);
    let listener = TcpListener::bind(listen)
        .await
        .with_context(|| format!("cannot listen on {listen}"))?;
    log_info!("listening on http://{listen}, config {}", path.display());

    tokio::spawn(watch_config(path, state.clone()));

    let (stop_tx, mut stop_rx) = watch::channel(false);
    tokio::spawn(async move {
        stop_signal().await;
        log_info!("shutting down; draining connections for up to {shutdown_grace:?}");
        let _ = stop_tx.send(true);
    });

    let mut connections = JoinSet::new();
    loop {
        tokio::select! {
            biased;
            _ = stop_rx.changed() => {
                if *stop_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _peer)) => {
                        let _ = stream.set_nodelay(true);
                        let state = state.clone();
                        let mut conn_stop = stop_rx.clone();
                        connections.spawn(async move {
                            let io = TokioIo::new(stream);
                            let svc = service_fn(move |req| {
                                let state = state.clone();
                                async move { Ok::<_, Infallible>(proxy::handle(state, req).await) }
                            });
                            let conn = http1_builder().serve_connection(io, svc);
                            tokio::pin!(conn);
                            tokio::select! {
                                res = conn.as_mut() => {
                                    if let Err(err) = res
                                        && !err.is_incomplete_message()
                                        && !err.is_closed()
                                    {
                                        log_warn!("connection error: {err}");
                                    }
                                }
                                _ = async { let _ = conn_stop.wait_for(|stop| *stop).await; } => {
                                    conn.as_mut().graceful_shutdown();
                                    let _ = conn.await;
                                }
                            }
                        });
                    }
                    Err(err) => {
                        log_warn!("accept error: {err}");
                        tokio::time::sleep(Duration::from_millis(25)).await;
                    }
                }
            }
            Some(_) = connections.join_next(), if !connections.is_empty() => {}
        }
    }

    let drain = async {
        while connections.join_next().await.is_some() {}
    };
    if tokio::time::timeout(shutdown_grace, drain).await.is_err() {
        log_warn!("closing remaining connections after grace period");
        connections.abort_all();
    }
    Ok(())
}

fn http1_builder() -> http1::Builder {
    let mut builder = http1::Builder::new();
    builder.keep_alive(true);
    builder
}

fn describe(config: &Config) {
    let aliases: Vec<&str> = config.models.keys().map(String::as_str).collect();
    log_info!(
        "models ({}): {} (default: {})",
        aliases.len(),
        aliases.join(", "),
        config.default_route().alias
    );
    if config.api_keys.is_empty() {
        if config.listen.ip().is_loopback() {
            log_info!("no api_key set: clients need no key");
        } else {
            log_warn!(
                "no api_key set and listening on {}: anyone on the network can use the upstreams",
                config.listen
            );
        }
    } else {
        let names: Vec<&str> = config.api_keys.iter().map(|k| k.name.as_ref()).collect();
        match &config.api_keys_file {
            Some(file) => log_info!(
                "api keys ({}): {} (file: {})",
                names.len(),
                names.join(", "),
                file.display()
            ),
            None => log_info!("api keys ({}): {}", names.len(), names.join(", ")),
        }
    }
}

async fn stop_signal() {
    let mut term = signal(SignalKind::terminate()).expect("SIGTERM handler");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
}

/// Reloads the YAML config when config.yaml or api_keys_file changes (including
/// Kubernetes ConfigMap/Secret atomic symlink swaps) or on SIGHUP.
/// Invalid edits are logged and ignored so the running config stays active.
async fn watch_config(path: PathBuf, state: Arc<AppState>) {
    let mut hangup = signal(SignalKind::hangup()).expect("SIGHUP handler");
    let mut tick = tokio::time::interval(Duration::from_secs(2));
    let mut seen_cfg = fingerprint(&path);
    let mut seen_keys = state
        .config()
        .api_keys_file
        .as_deref()
        .and_then(fingerprint);
    loop {
        let forced = tokio::select! {
            _ = tick.tick() => false,
            _ = hangup.recv() => true,
        };
        let running = state.config();
        let current_cfg = fingerprint(&path);
        let current_keys = running.api_keys_file.as_deref().and_then(fingerprint);
        if !forced && current_cfg == seen_cfg && current_keys == seen_keys {
            continue;
        }
        seen_cfg = current_cfg;
        seen_keys = current_keys;
        match Config::load(&path, Some(&running)) {
            Ok(config) => {
                if config.listen != running.listen {
                    log_warn!("listen changed to {}; restart to apply it", config.listen);
                }
                seen_keys = config.api_keys_file.as_deref().and_then(fingerprint);
                log_info!("reloaded {}", path.display());
                describe(&config);
                state.replace_config(config);
            }
            Err(err) => log_error!("kept the running config: {err:#}"),
        }
    }
}

#[cfg(unix)]
fn fingerprint(path: &Path) -> Option<(SystemTime, u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len(), meta.ino()))
}

#[cfg(not(unix))]
fn fingerprint(path: &Path) -> Option<(SystemTime, u64, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len(), 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use http::{Request, Response, StatusCode, header::CONTENT_TYPE};
    use http_body_util::{BodyExt, Full};
    use hyper::body::Incoming;

    async fn spawn_mock_vllm() -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let io = TokioIo::new(stream);
                    let svc = service_fn(|req: Request<Incoming>| async move {
                        let path = req.uri().path().to_string();
                        let auth = req
                            .headers()
                            .get("authorization")
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("")
                            .to_string();
                        let body = req.into_body().collect().await.unwrap().to_bytes();
                        let resp = match path.as_str() {
                            "/health" => Response::builder()
                                .status(StatusCode::OK)
                                .body(Full::new(Bytes::new()))
                                .unwrap(),
                            "/v1/models" => Response::builder()
                                .status(StatusCode::OK)
                                .header(CONTENT_TYPE, "application/json")
                                .body(Full::new(Bytes::from(
                                    r#"{"object":"list","data":[{"id":"upstream/qwen4","object":"model","max_model_len":131072}]}"#,
                                )))
                                .unwrap(),
                            "/v1/chat/completions" => {
                                let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                                let model = v["model"].as_str().unwrap().to_string();
                                let stream_req = v["stream"].as_bool().unwrap_or(false);
                                if stream_req {
                                    let sse = format!(
                                        "data: {{\"id\":\"1\",\"model\":\"{model}\",\"auth\":\"{auth}\",\"choices\":[]}}\n\ndata: [DONE]\n\n"
                                    );
                                    Response::builder()
                                        .status(StatusCode::OK)
                                        .header(CONTENT_TYPE, "text/event-stream")
                                        .body(Full::new(Bytes::from(sse)))
                                        .unwrap()
                                } else {
                                    let out = serde_json::json!({
                                        "id": "cmpl-1",
                                        "model": model,
                                        "upstream_auth": auth,
                                    });
                                    Response::builder()
                                        .status(StatusCode::OK)
                                        .header(CONTENT_TYPE, "application/json")
                                        .body(Full::new(Bytes::from(out.to_string())))
                                        .unwrap()
                                }
                            }
                            _ => Response::builder()
                                .status(StatusCode::NOT_FOUND)
                                .body(Full::new(Bytes::from_static(b"not found")))
                                .unwrap(),
                        };
                        Ok::<_, Infallible>(resp)
                    });
                    let _ = http1_builder().serve_connection(io, svc).await;
                });
            }
        });
        (addr, handle)
    }

    async fn spawn_relay(yaml: &str) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        let cfg = Config::parse_yaml(yaml, None).unwrap();
        let state = Arc::new(AppState::new(cfg).unwrap());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let state = state.clone();
                tokio::spawn(async move {
                    let io = TokioIo::new(stream);
                    let svc = service_fn(move |req| {
                        let state = state.clone();
                        async move { Ok::<_, Infallible>(proxy::handle(state, req).await) }
                    });
                    let _ = http1_builder().serve_connection(io, svc).await;
                });
            }
        });
        (addr, handle)
    }

    #[tokio::test]
    async fn end_to_end_auth_alias_and_sse_streaming() {
        let (mock_addr, mock_task) = spawn_mock_vllm().await;
        let yaml = format!(
            r#"
listen: 127.0.0.1:0
api_key: client-secret
models:
  - alias: upstream/qwen4
    aliases:
      - qwen4
    url: http://{mock_addr}
    model: upstream/qwen4
    api_key: upstream-secret
"#
        );
        let (relay_addr, relay_task) = spawn_relay(&yaml).await;
        let client = hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
            .build_http::<Full<Bytes>>();

        // 1. /healthz works unauthenticated
        let resp = client
            .request(
                Request::get(format!("http://{relay_addr}/healthz"))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // 2. Unauthorized without key
        let resp = client
            .request(
                Request::get(format!("http://{relay_addr}/v1/models"))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // 3. /v1/models lists both aliases with upstream metadata
        let resp = client
            .request(
                Request::get(format!("http://{relay_addr}/v1/models"))
                    .header("authorization", "Bearer client-secret")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let models_json: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(models_json["data"][0]["id"], "upstream/qwen4");
        assert_eq!(models_json["data"][1]["id"], "qwen4");
        assert_eq!(models_json["data"][1]["max_model_len"], 131072);

        // 4. Alias rewritten upstream and rewritten back in JSON response + upstream key swapped
        let resp = client
            .request(
                Request::post(format!("http://{relay_addr}/v1/chat/completions"))
                    .header("authorization", "Bearer client-secret")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Full::new(Bytes::from_static(
                        br#"{"model":"qwen4","messages":[]}"#,
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(json["model"], "qwen4");
        assert_eq!(json["upstream_auth"], "Bearer upstream-secret");

        // 5. SSE streaming rewrites model back to alias
        let resp = client
            .request(
                Request::post(format!("http://{relay_addr}/v1/chat/completions"))
                    .header("x-api-key", "client-secret")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Full::new(Bytes::from_static(
                        br#"{"model":"qwen4","stream":true}"#,
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let sse = String::from_utf8(
            resp.into_body().collect().await.unwrap().to_bytes().to_vec(),
        )
        .unwrap();
        assert!(sse.contains(r#""model":"qwen4""#));
        assert!(sse.contains("Bearer upstream-secret"));

        // 6. Unknown model returns vLLM-shaped 404
        let resp = client
            .request(
                Request::post(format!("http://{relay_addr}/v1/chat/completions"))
                    .header("authorization", "Bearer client-secret")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Full::new(Bytes::from_static(
                        br#"{"model":"does-not-exist"}"#,
                    )))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        relay_task.abort();
        mock_task.abort();
    }

    #[tokio::test]
    async fn named_api_keys_file_and_live_rotation() {
        let (mock_addr, mock_task) = spawn_mock_vllm().await;
        let dir = std::env::temp_dir().join(format!("tiny-relay-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let keys_path = dir.join("keys.yaml");
        let cfg_path = dir.join("config.yaml");

        std::fs::write(
            &keys_path,
            "codex: key-codex-v1\nmate-app: key-mate-v1\n",
        )
        .unwrap();
        std::fs::write(
            &cfg_path,
            format!(
                "listen: 127.0.0.1:0\napi_keys_file: {}\nmodels:\n  - alias: qwen4\n    url: http://{mock_addr}\n    model: upstream/qwen4\n",
                keys_path.display()
            ),
        )
        .unwrap();

        let cfg = Config::load(&cfg_path, None).unwrap();
        assert_eq!(cfg.api_keys.len(), 2);
        let state = Arc::new(AppState::new(cfg).unwrap());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let relay_addr = listener.local_addr().unwrap();
        let srv_state = state.clone();
        let relay_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let state = srv_state.clone();
                tokio::spawn(async move {
                    let io = TokioIo::new(stream);
                    let svc = service_fn(move |req| {
                        let state = state.clone();
                        async move { Ok::<_, Infallible>(proxy::handle(state, req).await) }
                    });
                    let _ = http1_builder().serve_connection(io, svc).await;
                });
            }
        });

        let client =
            hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
                .build_http::<Full<Bytes>>();

        // Both initial named keys work
        for k in ["key-codex-v1", "key-mate-v1"] {
            let resp = client
                .request(
                    Request::get(format!("http://{relay_addr}/v1/models"))
                        .header("authorization", format!("Bearer {k}"))
                        .body(Full::new(Bytes::new()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
        }

        // Rotate: revoke codex-v1, add codex-v2, keep mate-v1
        std::fs::write(
            &keys_path,
            "codex-v2: key-codex-v2\nmate-app: key-mate-v1\n",
        )
        .unwrap();
        let reloaded = Config::load(&cfg_path, Some(&state.config())).unwrap();
        state.replace_config(reloaded);

        let revoked = client
            .request(
                Request::get(format!("http://{relay_addr}/v1/models"))
                    .header("authorization", "Bearer key-codex-v1")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(revoked.status(), StatusCode::UNAUTHORIZED);

        let rotated = client
            .request(
                Request::get(format!("http://{relay_addr}/v1/models"))
                    .header("authorization", "Bearer key-codex-v2")
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(rotated.status(), StatusCode::OK);

        // Empty keys file fails closed
        std::fs::write(&keys_path, "{}\n").unwrap();
        assert!(Config::load(&cfg_path, Some(&state.config())).is_err());

        let _ = std::fs::remove_dir_all(&dir);
        relay_task.abort();
        mock_task.abort();
    }

    #[tokio::test]
    async fn per_model_health_isolates_down_upstreams() {
        let (ok_addr, ok_task) = spawn_mock_vllm().await;
        // Bind and drop a listener to guarantee an unreachable port
        let dead_port = TcpListener::bind("127.0.0.1:0").await.unwrap().local_addr().unwrap().port();
        let yaml = format!(
            r#"
listen: 127.0.0.1:0
models:
  - alias: healthy/model
    url: http://{ok_addr}
    model: upstream/qwen4
  - alias: down/model
    url: http://127.0.0.1:{dead_port}
"#
        );
        let (relay_addr, relay_task) = spawn_relay(&yaml).await;
        let client =
            hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
                .build_http::<Full<Bytes>>();

        let get = |path: &str| {
            let client = client.clone();
            let uri = format!("http://{relay_addr}{path}");
            async move {
                client
                    .request(Request::get(uri).body(Full::new(Bytes::new())).unwrap())
                    .await
                    .unwrap()
                    .status()
            }
        };

        assert_eq!(get("/health").await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(get("/readyz").await, StatusCode::OK);
        assert_eq!(get("/health?model=healthy%2Fmodel").await, StatusCode::OK);
        assert_eq!(get("/health?model=healthy/model").await, StatusCode::OK);
        assert_eq!(get("/health?model=down/model").await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(get("/health?model=unknown").await, StatusCode::NOT_FOUND);

        relay_task.abort();
        ok_task.abort();
    }

    #[test]
    fn model_and_aliases_without_alias_field() {
        let yaml = r#"
models:
  - model: primitive-ai/Qwen4-35B-A3B-NVFP4
    url: http://127.0.0.1:8001
    aliases:
      - qwen4
      - Qwen/Qwen4-35B-A3B
  - url: http://127.0.0.1:8003
    aliases:
      - BAAI/bge-m3
      - bge-m3
  - model: Qwen/Qwen3-Reranker-0.6B
    url: http://127.0.0.1:8004
"#;
        let cfg = Config::parse_yaml(yaml, None).unwrap();
        assert_eq!(cfg.models.len(), 6);
        assert_eq!(
            cfg.models["primitive-ai/Qwen4-35B-A3B-NVFP4"].upstream_model.as_ref(),
            "primitive-ai/Qwen4-35B-A3B-NVFP4"
        );
        assert!(!cfg.models["primitive-ai/Qwen4-35B-A3B-NVFP4"].renames);
        assert_eq!(
            cfg.models["qwen4"].upstream_model.as_ref(),
            "primitive-ai/Qwen4-35B-A3B-NVFP4"
        );
        assert!(cfg.models["qwen4"].renames);
        assert_eq!(cfg.models["BAAI/bge-m3"].upstream_model.as_ref(), "BAAI/bge-m3");
        assert!(!cfg.models["BAAI/bge-m3"].renames);
        assert_eq!(cfg.models["bge-m3"].upstream_model.as_ref(), "BAAI/bge-m3");
        assert!(cfg.models["bge-m3"].renames);
        assert_eq!(
            cfg.models["Qwen/Qwen3-Reranker-0.6B"].upstream_model.as_ref(),
            "Qwen/Qwen3-Reranker-0.6B"
        );
        assert!(!cfg.models["Qwen/Qwen3-Reranker-0.6B"].renames);

        let empty = r#"
models:
  - url: http://127.0.0.1:8001
    aliases: []
"#;
        assert!(Config::parse_yaml(empty, None).is_err());
    }
}
