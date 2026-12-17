//! Атомарная запись файлов на диск (temp-файл + permissions + sync + rename).

use anyhow::{Context, Result};
use serde::Serialize;
use std::fs;
use std::io::Write;
use std::path::Path;

#[derive(Default, Clone, Copy)]
pub struct Options {
    pub sync: bool,
    pub mode: Option<u32>,
}

pub fn write(path: &Path, bytes: &[u8], opts: Options) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
    let tmp = path.with_file_name(format!(".{name}.tmp-{}-{stamp}", std::process::id()));
    let mut f = fs::File::create(&tmp)
        .with_context(|| format!("Не удалось создать временный файл {}", tmp.display()))?;
    #[cfg(unix)]
    if let Some(m) = opts.mode {
        use std::os::unix::fs::PermissionsExt;
        let _ = f.set_permissions(fs::Permissions::from_mode(m));
    }
    f.write_all(bytes)?;
    if opts.sync {
        f.sync_all()?;
    }
    drop(f);
    fs::rename(&tmp, path)
        .with_context(|| format!("Не удалось заменить файл {}", path.display()))?;
    Ok(())
}

pub fn write_json<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(val)?;
    write(
        path,
        &bytes,
        Options {
            sync: true,
            mode: None,
        },
    )
}
