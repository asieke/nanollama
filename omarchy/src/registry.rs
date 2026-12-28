//! Local GGUF model discovery (local directory, ~/.nanollama/models, direct paths,
//! and automatic Ollama local manifest/blob discovery) plus zero-TLS-bloat curl pull.

use crate::gguf::GgufFile;
use crate::json::JsonValue;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub modified_secs: u64,
    pub arch: String,
    pub quant: String,
    pub params: u64,
    pub source: &'static str,
}

pub fn default_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("NANOLLAMA_MODELS") {
        return PathBuf::from(dir);
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".nanollama").join("models");
    }
    PathBuf::from("models")
}

/// Discover all available `.gguf` models across:
/// 1. Explicit `models_dir` (and `./models` if different)
/// 2. Default `~/.nanollama/models`
/// 3. Local Ollama store (`~/.ollama/models/manifests`) if present
pub fn discover_models(models_dir: Option<&Path>) -> Vec<ModelEntry> {
    let mut entries = scan_with_aliases(models_dir);
    dedup_files(&mut entries);
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    entries
}

// Local bundles can be hard links to Ollama blobs. Keep the first entry in
// discovery order (explicit directories first) and preserve independent quants.
fn dedup_files(entries: &mut Vec<ModelEntry>) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mut seen = std::collections::HashSet::new();
        entries.retain(|m| {
            fs::metadata(&m.path)
                .map(|meta| seen.insert((meta.dev(), meta.ino())))
                .unwrap_or(true)
        });
    }
}

fn scan_with_aliases(models_dir: Option<&Path>) -> Vec<ModelEntry> {
    let mut entries = Vec::new();
    let mut seen_paths = Vec::<PathBuf>::new();

    let mut dirs = Vec::new();
    if let Some(d) = models_dir {
        dirs.push(d.to_path_buf());
    }
    let cwd_models = PathBuf::from("models");
    if !dirs.contains(&cwd_models) {
        dirs.push(cwd_models);
    }
    let cwd_dot = PathBuf::from(".");
    if !dirs.contains(&cwd_dot) {
        dirs.push(cwd_dot);
    }
    let def_dir = default_models_dir();
    if !dirs.contains(&def_dir) {
        dirs.push(def_dir);
    }

    for dir in dirs {
        scan_gguf_dir(&dir, &mut entries, &mut seen_paths);
    }

    // Also auto-discover existing Ollama downloaded models!
    discover_ollama_models(&mut entries, &mut seen_paths);

    entries
}

/// Resolve a model name or path to an existing GGUF file or NemoChonk checkpoint directory.
pub fn resolve_model_path(spec: &str, models_dir: Option<&Path>) -> Result<PathBuf, String> {
    let direct = PathBuf::from(spec);
    if direct.is_file() || crate::nemochonk::resolve_nemochonk_dir(&direct).is_some() {
        return Ok(direct);
    }

    // A hidden hard-link alias is still a valid model name.
    let models = scan_with_aliases(models_dir);
    // Exact name match
    if let Some(m) = models.iter().find(|m| m.name == spec) {
        return Ok(m.path.clone());
    }
    // Match ignoring `:latest` tag or `.gguf` extension
    let spec_clean = spec
        .strip_suffix(":latest")
        .unwrap_or(spec)
        .strip_suffix(".gguf")
        .unwrap_or(spec);
    if let Some(m) = models.iter().find(|m| {
        let n = m
            .name
            .strip_suffix(":latest")
            .unwrap_or(&m.name)
            .strip_suffix(".gguf")
            .unwrap_or(&m.name);
        n.eq_ignore_ascii_case(spec_clean)
    }) {
        return Ok(m.path.clone());
    }
    // Substring match if unambiguous
    let mut matches: Vec<ModelEntry> = models
        .into_iter()
        .filter(|m| m.name.to_lowercase().contains(&spec_clean.to_lowercase()))
        .collect();
    dedup_files(&mut matches);
    if matches.len() == 1 {
        return Ok(matches[0].path.clone());
    }

    Err(format!(
        "model '{spec}' not found. Pass a path to a .gguf file, run `nanollama list`, or fetch one with `nanollama pull hf:<owner>/<repo>:<file.gguf>`."
    ))
}

fn is_aux_gguf(path: &Path) -> bool {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    fname.contains("mmproj") || fname.contains("dspark") || fname.starts_with("dflash-muse-glimmer-")
}

fn scan_gguf_dir(dir: &Path, out: &mut Vec<ModelEntry>, seen: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_dir() {
            // Support `<models_dir>/<model_id>/*.gguf` bundles (largest non-aux GGUF wins).
            let Some(dir_name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if dir_name.starts_with('.') {
                continue;
            }
            if crate::nemochonk::resolve_nemochonk_dir(&path).is_some() {
                let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
                if !seen.contains(&canon) {
                    seen.push(canon);
                    if let Some(item) = inspect_nemochonk_entry(dir_name.to_string(), path, "local")
                    {
                        out.push(item);
                    }
                }
                continue;
            }
            let Ok(sub_rd) = fs::read_dir(&path) else {
                continue;
            };
            let mut best: Option<(bool, u64, PathBuf)> = None;
            for sub in sub_rd.flatten() {
                let sp = sub.path();
                if !sp.is_file() || is_aux_gguf(&sp) {
                    continue;
                }
                let is_gguf = sp
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
                if !is_gguf {
                    continue;
                }
                let fname = sp.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let is_shard1 = fname.contains("-00001-of-");
                let sz = fs::metadata(&sp).map(|m| m.len()).unwrap_or(0);
                if best.as_ref().is_none_or(|(b_s1, bsz, _)| {
                    (is_shard1 && !*b_s1) || (is_shard1 == *b_s1 && sz > *bsz)
                }) {
                    best = Some((is_shard1, sz, sp));
                }
            }
            if let Some((_, _, best_path)) = best {
                let canon = fs::canonicalize(&best_path).unwrap_or_else(|_| best_path.clone());
                if seen.contains(&canon) {
                    continue;
                }
                seen.push(canon);
                if let Some(item) = inspect_entry(dir_name.to_string(), best_path, "local") {
                    out.push(item);
                }
            }
            continue;
        }
        if !path.is_file() || is_aux_gguf(&path) {
            continue;
        }
        let is_gguf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            continue;
        }
        let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if seen.contains(&canon) {
            continue;
        }
        seen.push(canon);

        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        if let Some(item) = inspect_entry(name, path, "local") {
            out.push(item);
        }
    }
}

fn discover_ollama_models(out: &mut Vec<ModelEntry>, seen: &mut Vec<PathBuf>) {
    let Ok(home) = std::env::var("HOME") else {
        return;
    };
    let root = PathBuf::from(home).join(".ollama").join("models");
    let lib_dir = root
        .join("manifests")
        .join("registry.ollama.ai")
        .join("library");
    let blobs_dir = root.join("blobs");
    let Ok(models_rd) = fs::read_dir(&lib_dir) else {
        return;
    };

    for model_dir in models_rd.flatten() {
        let model_name = model_dir.file_name().to_string_lossy().into_owned();
        let Ok(tags_rd) = fs::read_dir(model_dir.path()) else {
            continue;
        };
        for tag_entry in tags_rd.flatten() {
            if !tag_entry.path().is_file() {
                continue;
            }
            let tag = tag_entry.file_name().to_string_lossy().into_owned();
            let Ok(manifest_text) = fs::read_to_string(tag_entry.path()) else {
                continue;
            };
            let Ok(json) = JsonValue::parse(&manifest_text) else {
                continue;
            };
            let Some(layers) = json.get_array("layers") else {
                continue;
            };
            for layer in layers {
                let media = layer.get_str("mediaType").unwrap_or("");
                if media.contains("ollama.image.model") {
                    if let Some(digest) = layer.get_str("digest") {
                        let blob_name = digest.replace(':', "-");
                        let blob_path = blobs_dir.join(blob_name);
                        if blob_path.is_file() {
                            let canon = fs::canonicalize(&blob_path)
                                .unwrap_or_else(|_| blob_path.clone());
                            if seen.contains(&canon) {
                                continue;
                            }
                            seen.push(canon);
                            let full_name = format!("{model_name}:{tag}");
                            if let Some(item) = inspect_entry(full_name, blob_path, "ollama") {
                                out.push(item);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn inspect_nemochonk_entry(
    name: String,
    dir: PathBuf,
    source: &'static str,
) -> Option<ModelEntry> {
    let params_path = dir.join("params.json");
    let cfg = crate::nemochonk::NemoChonkConfig::from_params_json(
        &params_path,
        None,
        crate::model::KvQuant::F16,
    )
    .ok()?;
    let meta = fs::metadata(&params_path).ok()?;
    let modified_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut size_bytes = 0u64;
    if let Ok(rd) = fs::read_dir(&dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            {
                size_bytes += fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    let dim = cfg.dim as u64;
    let emb_lm = 2 * (cfg.vocab_size as u64) * dim;
    let gdp_per = dim
        * ((cfg.gdp_q_dim()
            + cfg.gdp_k_dim()
            + cfg.gdp_v_dim()
            + cfg.gdp_out_dim()
            + 2 * cfg.gdp_n_v_heads
            + cfg.gdp_n_v_heads * cfg.gdp_num_householder) as u64)
        + (cfg.gdp_out_dim() as u64) * dim;
    let dsa_per = dim * ((cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim) as u64
        + (cfg.n_heads * cfg.head_dim) as u64 * dim
        + dim * ((cfg.dsa_n_heads * cfg.dsa_head_dim + cfg.dsa_head_dim + cfg.dsa_n_heads) as u64);
    let dense_per = 2 * dim * (cfg.hidden_dim as u64);
    let moe_per = (cfg.num_experts as u64)
        * 2
        * (cfg.expert_latent_dim as u64)
        * (cfg.expert_hidden_dim as u64)
        + 2 * dim * (cfg.expert_latent_dim as u64)
        + 2 * dim * (cfg.hidden_dim as u64)
        + dim * (cfg.num_experts as u64);
    let params = emb_lm
        + (cfg.n_gdp_layers as u64) * gdp_per
        + (cfg.n_dsa_layers as u64) * dsa_per
        + (cfg.n_dense_layers as u64) * dense_per
        + (cfg.n_moe_layers as u64) * moe_per;
    let quant = if fs::read_to_string(&params_path)
        .ok()
        .is_some_and(|t| t.contains("mxfp4") || t.contains("MXFP4") || t.contains("FP4"))
    {
        "MXFP4"
    } else {
        "BF16"
    };
    Some(ModelEntry {
        name,
        path: dir,
        size_bytes,
        modified_secs,
        arch: "nemochonk".to_string(),
        quant: quant.to_string(),
        params,
        source,
    })
}

fn inspect_entry(name: String, path: PathBuf, source: &'static str) -> Option<ModelEntry> {
    let meta = fs::metadata(&path).ok()?;
    let size_bytes = meta.len();
    let modified_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    // Zero-copy mmap inspect takes < 0.5 ms
    let (arch, quant, params, total_size) = match GgufFile::open(&path, false) {
        Ok(g) => (
            g.architecture().to_string(),
            g.dominant_quant().to_string(),
            g.total_params(),
            g.total_bytes(),
        ),
        Err(_) => return None,
    };

    Some(ModelEntry {
        name,
        path,
        size_bytes: total_size.max(size_bytes),
        modified_secs,
        arch,
        quant,
        params,
        source,
    })
}

/// Download a GGUF file via system `curl` (keeps binary free of TLS/HTTP client bloat).
/// Supports:
/// - `https://.../model.gguf`
/// - `hf:<owner>/<repo>:<filename.gguf>`
pub fn pull_model(spec: &str, dest_dir: &Path) -> Result<PathBuf, String> {
    let (url, filename) = if let Some(rest) = spec.strip_prefix("hf:") {
        let (repo, file) = rest
            .split_once(':')
            .ok_or("expected format `hf:<owner>/<repo>:<file.gguf>`")?;
        let fname = Path::new(file)
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid filename in hf spec")?
            .to_string();
        (
            format!("https://huggingface.co/{repo}/resolve/main/{file}"),
            fname,
        )
    } else if spec.starts_with("http://") || spec.starts_with("https://") {
        let fname = spec
            .rsplit('/')
            .next()
            .and_then(|s| s.split('?').next())
            .filter(|s| !s.is_empty())
            .unwrap_or("model.gguf")
            .to_string();
        (spec.to_string(), fname)
    } else {
        return Err(
            "pull expects an `https://...` URL or `hf:<owner>/<repo>:<file.gguf>`".into(),
        );
    };

    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("failed to create {}: {e}", dest_dir.display()))?;
    let target = dest_dir.join(&filename);
    let tmp = dest_dir.join(format!("{filename}.part"));

    eprintln!("Pulling {url}");
    eprintln!("  -> {}", target.display());

    let status = Command::new("curl")
        .args(["-fL", "--progress-bar", "-o"])
        .arg(&tmp)
        .arg(&url)
        .status()
        .map_err(|e| format!("failed to invoke curl: {e}"))?;

    if !status.success() {
        let _ = fs::remove_file(&tmp);
        return Err(format!("curl failed with exit status {status}"));
    }

    // Validate GGUF header before committing
    GgufFile::open(&tmp, false).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("downloaded file is not a valid GGUF model: {e}")
    })?;

    fs::rename(&tmp, &target).map_err(|e| format!("rename failed: {e}"))?;
    Ok(target)
}

pub fn format_param_size(params: u64) -> String {
    if params >= 1_000_000_000 {
        format!("{:.1}B", params as f64 / 1e9)
    } else if params >= 1_000_000 {
        format!("{:.0}M", params as f64 / 1e6)
    } else if params >= 1_000 {
        format!("{:.0}K", params as f64 / 1e3)
    } else {
        format!("{params}")
    }
}

#[cfg(all(test, unix))]
mod registry_tests {
    use super::*;

    #[test]
    fn hard_links_share_a_listing_but_distinct_files_survive() {
        let dir = std::env::temp_dir().join(format!("gguf-links-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("local"), b"abcd").unwrap();
        fs::hard_link(dir.join("local"), dir.join("ollama")).unwrap();
        fs::write(dir.join("other"), b"efgh").unwrap();
        let mut entries: Vec<_> = ["local", "ollama", "other"]
            .into_iter()
            .map(|name| ModelEntry {
                name: name.into(),
                path: dir.join(name),
                size_bytes: 4,
                modified_secs: 0,
                arch: String::new(),
                quant: String::new(),
                params: 0,
                source: "local",
            })
            .collect();
        dedup_files(&mut entries);
        fs::remove_dir_all(dir).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "local");
        assert_eq!(entries[1].name, "other");
    }
}
