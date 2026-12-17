//! AWS SigV4 выгрузка резервных копий SQLite в S3 / Cloudflare R2 / MinIO + крипто-хелперы HMAC-SHA256.

use super::event;
use crate::prelude::*;
use std::path::Path;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct S3BackupConfig {
    /// S3-совместимый endpoint, например `"https://<account>.r2.cloudflarestorage.com"` или `"https://s3.eu-central-1.amazonaws.com"`.
    #[serde(default)]
    pub endpoint: String,
    #[serde(default)]
    pub bucket: String,
    /// Регион (для Cloudflare R2 — `"auto"`, для AWS — например `"eu-central-1"`).
    #[serde(default)]
    pub region: String,
    #[serde(default)]
    pub prefix: String,
    #[serde(default)]
    pub access_key_env: String,
    #[serde(default)]
    pub secret_key_env: String,
}

impl S3BackupConfig {
    pub fn credentials(&self) -> Option<(String, String)> {
        if self.endpoint.trim().is_empty()
            || self.bucket.trim().is_empty()
            || self.access_key_env.is_empty()
            || self.secret_key_env.is_empty()
        {
            return None;
        }
        let ak = std::env::var(&self.access_key_env).ok()?.trim().to_owned();
        let sk = std::env::var(&self.secret_key_env).ok()?.trim().to_owned();
        if ak.is_empty() || sk.is_empty() {
            return None;
        }
        Some((ak, sk))
    }
}

pub(crate) fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    outer.finalize().into()
}

pub(crate) fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = std::fmt::Write::write_fmt(&mut s, format_args!("{b:02x}"));
    }
    s
}

/// Загружает последний проверенный снимок `porf.sqlite` в S3 / Cloudflare R2 по AWS SigV4.
pub async fn upload_latest_backup_s3(c: &Config) -> Result<()> {
    let Some(ref s3) = c.backup_s3 else {
        return Ok(());
    };
    let Some((access_key, secret_key)) = s3.credentials() else {
        return Ok(());
    };
    let day = Local::now().date_naive().to_string();
    let local_path = Path::new("var/backups").join(&day).join("porf.sqlite");
    if !local_path.is_file() {
        return Ok(());
    }
    let payload = fs::read(&local_path)?;
    let payload_hash = hex_lower(&Sha256::digest(&payload));

    let endpoint = s3.endpoint.trim().trim_end_matches('/');
    let host = endpoint
        .strip_prefix("https://")
        .or_else(|| endpoint.strip_prefix("http://"))
        .unwrap_or(endpoint)
        .split('/')
        .next()
        .unwrap_or(endpoint);
    let region = if s3.region.trim().is_empty() {
        "auto"
    } else {
        s3.region.trim()
    };
    let prefix = s3.prefix.trim().trim_matches('/');
    let key = if prefix.is_empty() {
        format!("{}-{day}.sqlite", profile::slug())
    } else {
        format!("{prefix}/{}-{day}.sqlite", profile::slug())
    };
    let canonical_uri = format!("/{}/{key}", s3.bucket.trim().trim_matches('/'));
    let url = format!("{endpoint}{canonical_uri}");

    let now = chrono::Utc::now();
    let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
    let date_stamp = now.format("%Y%m%d").to_string();
    let canonical_headers =
        format!("host:{host}\nx-amz-content-sha256:{payload_hash}\nx-amz-date:{amz_date}\n");
    let signed_headers = "host;x-amz-content-sha256;x-amz-date";
    let canonical_req =
        format!("PUT\n{canonical_uri}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}");
    let scope = format!("{date_stamp}/{region}/s3/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        hex_lower(&Sha256::digest(canonical_req.as_bytes()))
    );
    let k_date = hmac_sha256(
        format!("AWS4{secret_key}").as_bytes(),
        date_stamp.as_bytes(),
    );
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, b"s3");
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = hex_lower(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));
    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
    );

    let cl = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?;
    let resp = cl
        .put(&url)
        .header("host", host)
        .header("x-amz-date", &amz_date)
        .header("x-amz-content-sha256", &payload_hash)
        .header("authorization", auth)
        .header("content-type", "application/vnd.sqlite3")
        .body(payload)
        .send()
        .await?;
    ensure!(
        resp.status().is_success(),
        "S3/R2 бэкап отклонён ({}): {}",
        resp.status(),
        resp.text().await.unwrap_or_default()
    );
    event(
        "backup",
        &format!("Внешняя копия загружена в s3://{}/{key}", s3.bucket),
    )
}
