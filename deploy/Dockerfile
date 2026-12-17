# Multi-stage production Dockerfile for PORF
FROM rust:1.86-slim-bookworm AS builder
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY web ./web
COPY presets ./presets
COPY prompts ./prompts
RUN cargo build --locked --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/* \
    && useradd -r -u 10001 -m -d /data porf
COPY --from=builder /build/target/release/porf /usr/local/bin/porf
COPY --from=builder /build/prompts /opt/porf/prompts
USER porf
WORKDIR /data
VOLUME ["/data"]
EXPOSE 47853
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:47853/robots.txt >/dev/null || exit 1
ENTRYPOINT ["porf", "--dir", "/data", "run"]
