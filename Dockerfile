# syntax=docker/dockerfile:1.7

FROM rust:1-alpine AS builder
RUN apk add --no-cache musl-dev
WORKDIR /src

ARG TARGETARCH
RUN set -eux; \
    case "${TARGETARCH:-amd64}" in \
      amd64) echo "x86_64-unknown-linux-musl" > /tmp/rust-target ;; \
      arm64) echo "aarch64-unknown-linux-musl" > /tmp/rust-target ;; \
      *) echo "unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac

COPY Cargo.toml Cargo.lock ./
RUN TARGET="$(cat /tmp/rust-target)" \
    && mkdir -p src && printf 'fn main() {}\n' > src/main.rs \
    && cargo build --release --locked --target "$TARGET" \
    && rm -rf src "target/$TARGET/release/tiny-relay"* "target/$TARGET/release/deps/tiny_relay"*

COPY src ./src
RUN TARGET="$(cat /tmp/rust-target)" \
    && rm -rf "target/$TARGET/release/.fingerprint/tiny-relay"* "target/$TARGET/release/tiny-relay"* \
    && touch src/main.rs \
    && cargo build --release --locked --target "$TARGET" \
    && cp "target/$TARGET/release/tiny-relay" /tiny-relay \
    && ! ldd /tiny-relay 2>&1 | grep -q '=>'

FROM scratch
LABEL org.opencontainers.image.source="https://github.com/luke-z/tiny-relay"
LABEL org.opencontainers.image.description="Tiny, ultra-fast vLLM / OpenAI-compatible reverse proxy with model aliases"
LABEL org.opencontainers.image.licenses="MIT"

COPY --from=builder /tiny-relay /tiny-relay
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/tiny-relay"]
CMD ["/config/config.yaml"]
