// Keep Python and the audio models out of the text server's address space.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn run(args: &[String]) -> Result<(), String> {
    use std::os::unix::process::CommandExt;
    use std::process::Command;
    let exe = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .map_err(|e| format!("cannot resolve nanollama executable: {e}"))?;
    let engines = exe
        .ancestors()
        .find(|p| p.file_name().is_some_and(|name| name == "engines"))
        .ok_or("music requires a LOCAL/engines installation")?;
    let ace = engines.join("ace-music");
    let py = ace.join(".venv/bin/python");
    let entry = ace.join("render.py");
    if !py.is_file() || !entry.is_file() {
        return Err(format!("missing ACE Music runtime at {}", ace.display()));
    }
    let error = Command::new(py).arg("-I").arg(entry).args(args).exec();
    Err(format!("cannot start the local music engine: {error}"))
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub fn run(_: &[String]) -> Result<(), String> {
    Err("the ACE Music MLX integration requires Apple silicon".into())
}
