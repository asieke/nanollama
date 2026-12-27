//! Optional Neutrino-2 Metal backend. Replace this process so shutdown and
//! benchmark timeouts reach the owner of the GPU and the HTTP listener.
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;

pub fn selected(args: &[String]) -> bool {
    args.windows(2).any(|p| {
        matches!(p[0].as_str(), "-m" | "--model")
            && Path::new(&p[1])
                .file_name()
                .is_some_and(|n| n == "neutrino-2-mac.weights")
    })
}

pub fn serve(args: &[String]) -> Result<(), String> {
    let mut it = args.iter().map(String::as_str);
    let mut model = "";
    let mut host = "127.0.0.1";
    let mut port = "11434";
    let mut alias = "neutrino-2";
    let mut ctx = "131072";
    let mut kv = "fp16";
    let mut draft_name = "neutrino-2-draft-mac.weights";
    let mut spec = true;
    while let Some(key) = it.next() {
        if key == "--no-spec" {
            spec = false;
            continue;
        }
        let value = it
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key {
            "--model" | "-m" => model = value,
            "--host" if matches!(value, "127.0.0.1" | "localhost") => host = value,
            "--port" | "-p" if value.parse::<u16>().is_ok_and(|v| v > 0) => port = value,
            "--ctx"
                if value
                    .parse::<usize>()
                    .is_ok_and(|v| (512..=131072).contains(&v)) =>
            {
                ctx = value
            }
            "--alias" => alias = value,
            "--draft" if value == "v3" => draft_name = "neutrino-2-draft-mac.weights",
            "--draft" if value == "v4" => draft_name = "neutrino-2-draft-mac-v4.weights",
            "--kv" if matches!(value, "balanced" | "fp16" | "compact" | "auto") => kv = value,
            "--parallel" if value == "1" => (),
            _ => {
                return Err(format!(
                    "unsupported Neutrino-2 option or value: {key} {value}"
                ))
            }
        }
    }
    let weights = Path::new(model)
        .canonicalize()
        .map_err(|e| format!("{model}: {e}"))?;
    let draft = weights.with_file_name(draft_name);
    for (path, bytes) in [(&weights, 4_841_920_896u64), (&draft, 137_539_456)] {
        if (spec || path == &weights) && path.metadata().map(|m| m.len()).ok() != Some(bytes) {
            return Err(format!("missing or incomplete weights: {}", path.display()));
        }
    }
    let cli = Path::new(env!("CARGO_MANIFEST_DIR")).join(".fermion/bin/fermion");
    let mut cmd = Command::new(&cli);
    cmd.env("FERMION_NEUTRINO2_MODEL", weights)
        .env("HF_HUB_OFFLINE", "1")
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .args([
            "serve",
            "neutrino-2",
            "--host",
            host,
            "--port",
            port,
            "--served-model-name",
            alias,
            "--ctx",
            ctx,
            "--kv",
            kv,
            "--max-new",
            "24576",
            "--max-new-ceiling",
            "24576",
        ]);
    if spec {
        cmd.arg("--spec").arg(draft);
    } else {
        cmd.arg("--no-spec");
    }
    Err(format!("cannot start {}: {}", cli.display(), cmd.exec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }
    #[test]
    fn routes_only_mac_weights() {
        assert!(selected(&args(&["--model", "/a/neutrino-2-mac.weights"])));
        assert!(!selected(&args(&[
            "--alias",
            "neutrino-2-mac.weights",
            "-m",
            "test.gguf"
        ])));
    }
    #[test]
    fn rejects_invalid_settings() {
        for pair in [
            ["--ctx", "131073"],
            ["--host", "0.0.0.0"],
            ["--parallel", "2"],
            ["--kv", "invalid"],
        ] {
            assert!(serve(&args(&pair)).unwrap_err().contains("unsupported"));
        }
    }
}
