# tiny-relay

A tiny, ultra-fast Rust reverse proxy for vLLM and OpenAI-compatible inference backends. Exposes one endpoint with model aliases backed by one or more upstream servers.

## Design goals

- **Minimal binary & container:** Pure `hyper` 1.x + `tokio` + `rustls` (no `axum`, no `reqwest`, no regex engine) compiled statically into a `FROM scratch` non-root container (`~4–5 MB`).
- **Zero-copy hot path:**
  - Top-level JSON `"model"` extraction uses a SIMD `memchr` streaming scanner that stops as soon as `"model"` is read — never parsing or validating multi-megabyte base64 vision payloads.
  - Model alias rewrites splice the body in 3 zero-copy `Bytes` frames instead of copying large request bodies.
  - Canonical requests (`alias == model`) stream both request and response zero-copy.
  - Aliased SSE/JSON responses rewrite `"model"` line-by-line with a zero-copy fast path for chunks without matches.
- **Kubernetes-native YAML config:**
  - Clean YAML (`ConfigMap`-friendly, no TOML quoting traps for `/` or `.` in model names like `primitive-ai/Qwen4-35B-A3B-NVFP4`).
  - Supports grouped `aliases:` per upstream and `api_key_env:` so secrets stay in Kubernetes `Secret`s.
  - Automatic hot reload on file / `ConfigMap` symlink swap (within 2 s) or `SIGHUP`.
  - Dedicated `/healthz` & `/livez` process liveness endpoints (never fail when a GPU node restarts), `/readyz` (at least one upstream up), and vLLM-compatible `/health`, `/ping`, `/v1/models`, and `/metrics`.

## Configuration

```yaml
listen: 0.0.0.0:8080
api_keys_file: /secrets/keys.yaml

models:
  - model: primitive-ai/Qwen4-35B-A3B-NVFP4
    url: http://192.168.1.40:8001
    api_key_env: VLLM_API_KEY
    aliases:
      - qwen4
      - Qwen/Qwen4-35B-A3B

  - model: BAAI/bge-m3
    url: http://192.168.1.30:8003
    api_key_env: VLLM_API_KEY
    aliases:
      - bge-m3
```

### Named API keys & zero-downtime rotation

Put named client keys in a separate YAML file referenced by `api_keys_file` (in Kubernetes, mount a `Secret` volume at `/secrets/keys.yaml`):

```yaml
# /secrets/keys.yaml
default: "sk-..."
mate-app: "sk-..."
rotation-2026-12: "sk-..."
```

- `tiny-relay` watches both `config.yaml` and `api_keys_file` (including Kubernetes atomic symlink swaps) and reloads within ~2 seconds with **zero pod restart**.
- Every request log line prints `key=<name>` (never the secret), making it easy to verify no clients are still using an old key before revoking it.
- Empty or invalid edits fail closed and keep the last valid key set active.
- Inline/env-backed `api_keys:` (`- name: ... / key_env: ...`) and simple `api_key` / `api_key_env` are also supported.

- `models` is ordered; when using `model:` + optional `aliases:`, the canonical `model` name is automatically routable alongside every entry in `aliases`. Omitting `model` defaults it to the first entry in `aliases`. Legacy single `alias:` is also accepted. The first route is the default for requests without a `model` field (such as `/version` or `/tokenizer_info`).
- `url` accepts either a single URL or a list of URLs (least-busy routing with 10 s failover on connection errors).
- Unknown YAML fields are rejected at startup/reload.
- Set `LOG_LEVEL=warn` (or `error`, `info`, `debug`) to control logging.

## Build & run

```bash
cargo test
cargo build --release
./target/release/tiny-relay config.example.yaml
```

Docker image is published automatically via GitHub Actions to:

```text
ghcr.io/luke-z/tiny-relay:latest
```
