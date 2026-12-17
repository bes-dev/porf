# PORF Production Deployment Guide

## 1. Quick Start with Docker + Caddy (Auto-HTTPS)

1. Initialize an outlet directory (or mount an existing one into `porf_data`):
   ```sh
   porf --dir ./outlet init ai
   ```
   > **Docker note:** The slim container image does not bundle local ACP CLIs (`agy`). Configure `[roles.default]` with `driver = "openai"`, `base_url`, `model`, and `api_key_env` in `magazine.toml` for containerized deployments.
2. Configure `magazine.toml` for public publishing:
   ```toml
   [server]
   bind = "0.0.0.0:47853"
   public = true
   public_url = "https://news.example.com"
   token = "generate-a-32-byte-random-secret"

   [email]
   provider = "resend" # resend | postmark | webhook
   api_key_env = "PORF_EMAIL_API_KEY"
   from = "PORF <digest@example.com>"

   [backup_s3]
   endpoint = "https://<account-id>.r2.cloudflarestorage.com"
   bucket = "porf-backups"
   region = "auto"
   prefix = "prod"
   access_key_env = "PORF_S3_ACCESS_KEY"
   secret_key_env = "PORF_S3_SECRET_KEY"
   ```
3. Launch with automatic TLS + zstd/gzip + SSE streaming:
   ```sh
   PORF_DOMAIN=news.example.com docker compose -f deploy/docker-compose.yml up -d --build
   ```

## 2. Bare-Metal Linux (systemd + Caddy)

```sh
cargo build --locked --release
sudo install -m 755 target/release/porf /usr/local/bin/porf
sudo useradd -r -m -d /var/lib/porf porf
sudo -u porf porf --dir /var/lib/porf init general
sudo install -m 644 deploy/porf.service /etc/systemd/system/porf.service
sudo systemctl daemon-reload && sudo systemctl enable --now porf
```

## 3. Useful Operations Commands

- Verify editorial integrity across all issues: `porf --dir /var/lib/porf audit`
- Run quality & graph eval suite: `porf --dir /var/lib/porf eval`
- Trigger verified local + S3/R2 backup: `porf --dir /var/lib/porf backup`
- Time-travel replay a factory run from a stage: `porf --dir /var/lib/porf replay <run_id> draft`
