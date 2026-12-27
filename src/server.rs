//! Bare-metal HTTP/1.1 model server implementing both Ollama (`/api/*`) and
//! OpenAI (`/v1/*`) APIs with zero external crates.
//!
//! Features:
//! - Immediate token-by-token chunked NDJSON (Ollama) and SSE (OpenAI) streaming
//! - HTTP Keep-Alive, Content-Length & chunked request bodies, CORS
//! - Lazy model loading & hot-swap with immediate munmap of previous model
//! - Client disconnect detection (stops generation immediately if socket closes)
//! - Prefix KV cache reuse across multi-turn requests

use crate::decision::{
    decode_answer, prepare_reads, write_decision_answer, DecisionAttentionLayout, DecisionRequest,
};
use crate::gguf::GgufFile;
use crate::json::{JsonValue, JsonWriter};
use crate::model::{AdapterMode, KvQuant, Model, RunState};
use crate::pool::ThreadPool;
use crate::registry::{discover_models, format_param_size, resolve_model_path};
use crate::sampler::{PromptLookup, Sampler, SamplingParams, StopDetector};
use crate::sys::{
    current_rss_bytes, format_bytes, format_unix_iso8601, iso8601_now, shutdown_requested,
    simd_backend_name, unix_timestamp_secs,
};
use crate::tokenizer::{
    ChatFormat, ChatFormatOptions, ChatMessage, ChatToolCall, ChatToolSpec, StreamDecoder,
    Tokenizer, TokenizerKind,
};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

// ============================================================================
// Orchestrator control plane: session-tagged generations, cross-request cancel & preempt.
// Every HTTP connection owns a cancellation flag. Reusing a slot never transfers a flag.
static ACTIVE: Mutex<Vec<(String, Arc<AtomicBool>)>> = Mutex::new(Vec::new());
static GEN_QUEUED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static REQ_SESSION: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    static CANCEL: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
}

struct GenGuard<'a> {
    pool: &'a EnginePool,
    index: usize,
}

impl Drop for GenGuard<'_> {
    fn drop(&mut self) {
        ACTIVE
            .lock()
            .unwrap()
            .retain(|(_, flag)| !CANCEL.with(|own| Arc::ptr_eq(flag, own)));
        self.pool.idle.lock().unwrap()[self.index] = true;
        self.pool.ready.notify_one();
    }
}

// One immutable weight mapping, independent KV, recurrent, sampler and worker state.
// Management and embedding handlers lock the primary slot.
struct EnginePool {
    slots: Vec<Mutex<Engine>>,
    idle: Mutex<Vec<bool>>,
    ready: Condvar,
}

impl std::ops::Deref for EnginePool {
    type Target = Mutex<Engine>;
    fn deref(&self) -> &Self::Target {
        &self.slots[0]
    }
}

// Bound the incremental allocation before creating peers. The primary is
// already resident. Allow a shared snapshot, one LRU per slot, another GiB
// each for working space and a quarter of physical memory for other processes.
fn slot_limit(
    requested: usize,
    ram: u64,
    weights: u64,
    state: u64,
    cache: u64,
    pressure: usize,
) -> usize {
    if pressure > 1 {
        return 1;
    }
    let budget = (ram / 4 * 3).saturating_sub(weights).saturating_sub(cache);
    let cost = state.saturating_add(cache).saturating_add(1 << 30);
    (budget / cost).max(1).min(requested as u64) as usize
}

impl EnginePool {
    fn new(cfg: &ServerConfig) -> Result<Self, String> {
        let mut first = Engine::new(cfg);
        if let Some(spec) = &cfg.preload_model {
            first.ensure_model(spec)?;
            if cfg.decision_mode
                && !first
                    .loaded
                    .as_ref()
                    .is_some_and(|lm| lm.model.is_decision())
            {
                return Err(
                    "--decision requires a bidirectional decision model (missing *.decision.type / *.attention.causal=false)"
                        .into(),
                );
            }
        }
        let mut peers = Vec::new();
        if cfg.parallel > 1 {
            let lm = first
                .loaded
                .as_mut()
                .ok_or("parallel serving needs a model")?;
            // Reserve headroom for prefill scratch, snapshots, Metal and the OS.
            let ram: u64 = std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .ok()
                .and_then(|r| String::from_utf8(r.stdout).ok())
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            let cache = Model::session_cache_budget_bytes() as u64;
            let slot = (lm.state.kv_cache_bytes() + lm.state.scratch_bytes()) as u64;
            let pressure = std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", "kern.memorystatus_vm_pressure_level"])
                .output()
                .ok()
                .and_then(|r| String::from_utf8(r.stdout).ok())
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(1);
            let allowed = slot_limit(
                cfg.parallel,
                ram,
                lm.model.gguf.total_bytes(),
                slot,
                cache,
                pressure,
            );
            #[cfg(target_os = "macos")]
            if allowed > 1 {
                Arc::get_mut(&mut lm.model)
                    .ok_or("model already shared")?
                    .prefix_exchange = Some(Default::default());
            }
            for _ in 1..allowed {
                let state = match lm.model.try_new_state() {
                    Ok(st) => st,
                    Err(e) => {
                        eprintln!("[parallel] limiting slots: {e}");
                        break;
                    }
                };
                let mut peer = Engine::new(cfg);
                peer.snap = first.snap.clone();
                peer.loaded = Some(LoadedModel {
                    name: lm.name.clone(),
                    canon_path: lm.canon_path.clone(),
                    model: lm.model.clone(),
                    state,
                    loaded_at: lm.loaded_at,
                });
                peers.push(peer);
            }
            eprintln!(
                "[parallel] allocated {}/{} slots",
                peers.len() + 1,
                cfg.parallel
            );
        }
        let n = peers.len() + 1;
        #[cfg(target_os = "macos")]
        if n == 1 {
            if let Some(lm) = &mut first.loaded {
                if let Some(model) = Arc::get_mut(&mut lm.model) {
                    model.prefix_exchange = None;
                }
            }
        }
        let slots = std::iter::once(first)
            .chain(peers)
            .map(|mut eng| {
                eng.slot_count = n;
                Mutex::new(eng)
            })
            .collect::<Vec<_>>();
        slots[0].lock().unwrap().sync_snap();
        Ok(Self {
            slots,
            idle: Mutex::new(vec![true; n]),
            ready: Condvar::new(),
        })
    }
}

fn lock_engine_for_gen(
    pool: &Arc<EnginePool>,
) -> (GenGuard<'_>, std::sync::MutexGuard<'_, Engine>) {
    GEN_QUEUED.fetch_add(1, Ordering::SeqCst);
    let mut idle = pool.idle.lock().unwrap();
    let index = loop {
        if let Some(i) = idle.iter().position(|&v| v) {
            break i;
        }
        idle = pool.ready.wait(idle).unwrap();
    };
    idle[index] = false;
    drop(idle);
    let eng = pool.slots[index].lock().unwrap_or_else(|e| e.into_inner());
    GEN_QUEUED.fetch_sub(1, Ordering::SeqCst);
    let flag = CANCEL.with(Arc::clone);
    flag.store(false, Ordering::SeqCst);
    ACTIVE
        .lock()
        .unwrap()
        .push((REQ_SESSION.with(|s| s.borrow().clone()), flag));
    (GenGuard { pool, index }, eng)
}

fn request_cancel(session: Option<&str>) -> Option<String> {
    let mut victim = None;
    for (name, flag) in ACTIVE.lock().unwrap().iter() {
        if matches!(session, None | Some("") | Some("*")) || session == Some(name.as_str()) {
            flag.store(true, Ordering::SeqCst);
            victim.get_or_insert_with(|| name.clone());
        }
    }
    victim
}

#[inline]
fn gen_cancel_requested() -> bool {
    CANCEL.with(|f| f.load(Ordering::Relaxed))
}

fn active_generation() -> Option<String> {
    ACTIVE.lock().unwrap().first().map(|v| v.0.clone())
}

/// Pre-dispatch hook for generation endpoints: records `session_id` for this thread and honors
/// `"preempt": true` (cancel whatever is generating before queueing for the engine).
fn note_gen_request(req: &HttpRequest) {
    let mut session = String::new();
    if let Ok(body) = JsonValue::parse(std::str::from_utf8(&req.body).unwrap_or("")) {
        if let Some(sid) = body.get_str("session_id").or_else(|| body.get_str("session")) {
            session = sid.to_string();
        }
        if matches!(body.get("preempt"), Some(JsonValue::Bool(true))) {
            if let Some(victim) = request_cancel(None) {
                eprintln!("[preempt] '{session}' preempted active generation '{victim}'");
            }
        }
    }
    REQ_SESSION.with(|s| *s.borrow_mut() = session);
}

fn handle_cancel(req: &HttpRequest, w: &mut TcpStream) -> io::Result<()> {
    let body = JsonValue::parse(std::str::from_utf8(&req.body).unwrap_or("")).ok();
    let sid = body
        .as_ref()
        .and_then(|b| b.get_str("session_id").or_else(|| b.get_str("session")))
        .map(str::to_string);
    let cancelled = request_cancel(sid.as_deref());
    if let Some(ref v) = cancelled {
        eprintln!("[cancel] generation '{v}' cancelled");
    }
    let mut jw = JsonWriter::with_capacity(96);
    jw.begin_obj();
    jw.kv_bool("cancelled", cancelled.is_some());
    match cancelled {
        Some(ref v) => jw.kv_str("session_id", v),
        None => jw.kv_null("session_id"),
    }
    jw.end_obj();
    send_json(w, 200, &jw.finish())
}
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

pub struct ServerConfig {
    pub parallel: usize,
    pub host: String,
    pub port: u16,
    pub models_dir: Option<PathBuf>,
    pub preload_model: Option<String>,
    pub alias: Option<String>,
    pub ctx_override: Option<usize>,
    pub kv_quant: KvQuant,
    pub threads: usize,
    pub lock_memory: bool,
    pub use_gpu: bool,
    pub lora: AdapterMode,
    pub decision_mode: bool,
    pub decision_layout: Option<DecisionAttentionLayout>,
}

pub struct LoadedModel {
    pub name: String,
    pub canon_path: PathBuf,
    pub model: Arc<Model>,
    pub state: RunState,
    pub loaded_at: u64,
}

#[derive(Clone, Default)]
pub struct ServerSnap {
    pub threads: usize,
    pub models_dir: Option<PathBuf>,
    pub alias: Option<String>,
    pub loaded_name: Option<String>,
    pub loaded_canon: Option<PathBuf>,
    pub loaded_at: u64,
    pub kv_cache_bytes: usize,
    pub requests_served: u64,
    pub prompt_tokens_total: u64,
    pub gen_tokens_total: u64,
    pub last_decode_tps: f64,
}

pub struct Engine {
    slot_count: usize,
    pub pool: ThreadPool,
    pub loaded: Option<LoadedModel>,
    pub models_dir: Option<PathBuf>,
    pub pinned_model: bool,
    lora_base: Option<String>,
    pub alias: Option<String>,
    pub ctx_override: Option<usize>,
    pub kv_quant: KvQuant,
    pub lock_memory: bool,
    pub use_gpu: bool,
    pub lora: AdapterMode,
    pub decision_layout: Option<DecisionAttentionLayout>,
    pub requests_served: u64,
    pub prompt_tokens_total: u64,
    pub gen_tokens_total: u64,
    pub last_decode_tps: f64,
    pub snap: Arc<RwLock<ServerSnap>>,
}

impl Engine {
    pub fn new(cfg: &ServerConfig) -> Self {
        let pool = ThreadPool::new(cfg.threads);
        let snap = Arc::new(RwLock::new(ServerSnap {
            threads: pool.num_threads(),
            models_dir: cfg.models_dir.clone(),
            alias: cfg.alias.clone(),
            ..ServerSnap::default()
        }));
        Self {
            slot_count: 1,
            pool,
            loaded: None,
            models_dir: cfg.models_dir.clone(),
            lora_base: if cfg.lora.pinned() { cfg.preload_model.clone() } else { None },
            pinned_model: cfg.preload_model.is_some() && cfg.models_dir.is_none(),
            alias: cfg.alias.clone(),
            ctx_override: cfg.ctx_override,
            kv_quant: cfg.kv_quant,
            lock_memory: cfg.lock_memory,
            use_gpu: cfg.use_gpu,
            lora: cfg.lora.clone(),
            decision_layout: cfg.decision_layout,
            requests_served: 0,
            prompt_tokens_total: 0,
            gen_tokens_total: 0,
            last_decode_tps: 0.0,
            snap,
        }
    }

    pub fn sync_snap(&mut self) {
        if let Ok(mut s) = self.snap.write() {
            s.alias = self.alias.clone();
            s.models_dir = self.models_dir.clone();
            if let Some(ref lm) = self.loaded {
                s.loaded_name = Some(lm.name.clone());
                s.loaded_canon = Some(lm.canon_path.clone());
                s.loaded_at = lm.loaded_at;
                s.kv_cache_bytes = lm.state.kv_cache_bytes() * self.slot_count;
            } else {
                s.loaded_name = None;
                s.loaded_canon = None;
                s.loaded_at = 0;
                s.kv_cache_bytes = 0;
            }
            s.requests_served += std::mem::take(&mut self.requests_served);
            s.prompt_tokens_total += std::mem::take(&mut self.prompt_tokens_total);
            s.gen_tokens_total += std::mem::take(&mut self.gen_tokens_total);
            s.last_decode_tps = self.last_decode_tps;
        }
    }

    /// Ensure the requested model is loaded; hot-swaps (unmapping previous model first) if needed.
    /// Returns `(load_duration_ns)`.
    pub fn ensure_model(&mut self, spec: &str) -> Result<u64, String> {
        // An adapter server only accepts its configured model. Never reuse
        // the adapted state for the stock alias, even after an unload.
        let spec = if let Some(base) = &self.lora_base {
            if !spec.is_empty() && spec != base && self.alias.as_deref() != Some(spec)
                && !std::path::Path::new(base).file_stem().is_some_and(|s| self.alias.is_none() && s == spec) {
                return Err("this server is pinned to a LoRA variant".into());
            }
            base.as_str()
        } else { spec };
        if let Some(ref cur) = self.loaded {
            if spec.is_empty()
                || spec == cur.name
                || self.alias.as_deref() == Some(spec)
                || cur.name.eq_ignore_ascii_case(spec)
                || cur
                    .canon_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|stem| {
                        stem.eq_ignore_ascii_case(spec)
                            || stem
                                .to_ascii_lowercase()
                                .starts_with(&spec.to_ascii_lowercase())
                    })
            {
                return Ok(0);
            }
        }

        let resolved = if spec.is_empty() {
            let list = discover_models(self.models_dir.as_deref());
            list.first()
                .map(|m| m.path.clone())
                .ok_or_else(|| "no model specified and no local GGUF models found".to_string())?
        } else {
            match resolve_model_path(spec, self.models_dir.as_deref()) {
                Ok(p) => p,
                Err(_) if self.pinned_model && self.loaded.is_some() => {
                    // Single-model server mode (`nanollama serve --model <file>`): serve the
                    // preloaded model regardless of client alias (matching llama-server).
                    return Ok(0);
                }
                Err(e) => return Err(e),
            }
        };

        let canon = std::fs::canonicalize(&resolved).unwrap_or_else(|_| resolved.clone());
        if let Some(ref cur) = self.loaded {
            if cur.canon_path == canon {
                return Ok(0);
            }
        }

        if self.slot_count > 1 {
            return Err("restart the parallel server to switch models".into());
        }
        // Drop previous model FIRST so its mmap + KV cache are freed before allocating the next.
        self.loaded = None;

        let t0 = Instant::now();
        let mut model = Model::load_with_gpu(
            &resolved,
            self.ctx_override,
            self.kv_quant,
            self.lock_memory,
            self.use_gpu,
        )?;
        model.apply_adapter(&self.lora)?;
        let state = model.try_new_state()?;
        let display_name = if spec.is_empty() {
            resolved
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string()
        } else {
            spec.to_string()
        };
        let load_ns = t0.elapsed().as_nanos() as u64;
        eprintln!(
            "[load] '{}' ({}, {} params, {}, ctx={}, kv={} {}) in {:.1} ms | RSS {}",
            display_name,
            model.cfg.arch,
            format_param_size(model.gguf.total_params()),
            model.gguf.dominant_quant(),
            model.cfg.max_seq_len,
            model.kv_label(),
            format_bytes(state.kv_cache_bytes() as u64),
            load_ns as f64 / 1e6,
            format_bytes(current_rss_bytes()),
        );
        self.loaded = Some(LoadedModel {
            name: display_name,
            canon_path: canon,
            model: Arc::new(model),
            state,
            loaded_at: unix_timestamp_secs(),
        });
        self.sync_snap();
        Ok(load_ns)
    }

    pub fn unload_model(&mut self) {
        if let Some(m) = self.loaded.take() {
            eprintln!("[unload] '{}' freed", m.name);
        }
        self.sync_snap();
    }
}

pub fn run_server(cfg: ServerConfig) -> Result<(), String> {
    let engine = Arc::new(EnginePool::new(&cfg)?);
    let snap = engine.lock().unwrap().snap.clone();

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking failed: {e}"))?;

    eprintln!(
        "nanollama v{SERVER_VERSION} listening on http://{addr} | {} | {} threads | RSS {}",
        simd_backend_name(),
        cfg.threads,
        format_bytes(current_rss_bytes()),
    );
    eprintln!("  Ollama API:  /api/generate  /api/chat  /api/embed  /api/tags  /api/ps  /api/show");
    eprintln!("  OpenAI API:  /v1/chat/completions  /v1/completions  /v1/embeddings  /v1/models");
    if cfg.decision_mode {
        let lay = cfg
            .decision_layout
            .unwrap_or(DecisionAttentionLayout::StateSeesOwnQuestion);
        eprintln!(
            "  Decision API: /v1/systemone  /v1/decision  (mode=decision, default_layout={})",
            lay.as_str()
        );
    } else {
        eprintln!("  Decision API: /v1/systemone  /v1/decision");
    }

    while !shutdown_requested() {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            #[repr(C)]
            struct PollFd {
                fd: i32,
                events: i16,
                revents: i16,
            }
            const POLLIN: i16 = 0x0001;
            extern "C" {
                fn poll(fds: *mut PollFd, nfds: u32, timeout: i32) -> i32;
            }
            let mut pfd = PollFd {
                fd: listener.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            };
            let rc = unsafe { poll(&mut pfd, 1, 50) };
            if rc <= 0 {
                continue;
            }
        }
        match listener.accept() {
            Ok((stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
                let eng = Arc::clone(&engine);
                let sn = Arc::clone(&snap);
                let _ = thread::Builder::new()
                    .name("nano-http".into())
                    .spawn(move || handle_connection(stream, eng, sn));
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                #[cfg(not(unix))]
                thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                if !shutdown_requested() {
                    eprintln!("[http] accept error: {e}");
                }
            }
        }
    }

    eprintln!("\n[shutdown] nanollama stopped cleanly.");
    Ok(())
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
    keep_alive: bool,
}

fn handle_connection(
    stream: TcpStream,
    engine: Arc<EnginePool>,
    snap: Arc<RwLock<ServerSnap>>,
) {
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::with_capacity(8192, stream);

    loop {
        let req = match read_http_request(&mut reader) {
            Ok(Some(r)) => r,
            Ok(None) => break, // clean EOF
            Err(msg) => {
                let _ = send_json_error(&mut writer, 400, &msg);
                break;
            }
        };

        let keep_alive = req.keep_alive;
        if dispatch_request(&req, &mut writer, &engine, &snap).is_err() {
            break;
        }
        if !keep_alive || shutdown_requested() {
            break;
        }
    }
}

fn read_http_request(reader: &mut BufReader<TcpStream>) -> Result<Option<HttpRequest>, String> {
    let mut request_line = String::new();
    match reader.read_line(&mut request_line) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(ref e)
            if matches!(
                e.kind(),
                io::ErrorKind::TimedOut
                    | io::ErrorKind::WouldBlock
                    | io::ErrorKind::ConnectionReset
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(format!("read error: {e}")),
    }

    let line = request_line.trim_end_matches(&['\r', '\n'][..]);
    if line.is_empty() {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().ok_or("missing HTTP method")?.to_string();
    let raw_target = parts.next().ok_or("missing HTTP target")?;
    let version = parts.next().unwrap_or("HTTP/1.1");
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut content_length: usize = 0;
    let mut chunked = false;
    let mut keep_alive = version != "HTTP/1.0";

    let mut header_line = String::new();
    loop {
        header_line.clear();
        let n = reader
            .read_line(&mut header_line)
            .map_err(|e| format!("header read error: {e}"))?;
        if n == 0 {
            break;
        }
        let h = header_line.trim_end_matches(&['\r', '\n'][..]);
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "content-length" {
                content_length = vl
                    .parse::<usize>()
                    .map_err(|_| "invalid Content-Length".to_string())?;
            } else if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if kl == "connection" {
                let vlow = vl.to_ascii_lowercase();
                if vlow.contains("close") {
                    keep_alive = false;
                } else if vlow.contains("keep-alive") {
                    keep_alive = true;
                }
            }
        }
    }

    let body = if chunked {
        read_chunked_body(reader)?
    } else if content_length > 0 {
        if content_length > MAX_BODY_BYTES {
            return Err("request body exceeds 16 MB limit".into());
        }
        let mut buf = vec![0u8; content_length];
        reader
            .read_exact(&mut buf)
            .map_err(|e| format!("failed reading request body: {e}"))?;
        buf
    } else {
        Vec::new()
    };

    Ok(Some(HttpRequest {
        method,
        path,
        body,
        keep_alive,
    }))
}

fn read_chunked_body(reader: &mut BufReader<TcpStream>) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        reader
            .read_line(&mut line)
            .map_err(|e| format!("chunk size read error: {e}"))?;
        let size_str = line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| format!("invalid chunk size '{size_str}'"))?;
        if size == 0 {
            // consume trailing CRLF
            line.clear();
            let _ = reader.read_line(&mut line);
            break;
        }
        if out.len() + size > MAX_BODY_BYTES {
            return Err("chunked body exceeds 16 MB limit".into());
        }
        let start = out.len();
        out.resize(start + size, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|e| format!("chunk data read error: {e}"))?;
        // trailing CRLF
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(out)
}

fn dispatch_request(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
    snap: &Arc<RwLock<ServerSnap>>,
) -> io::Result<()> {
    if req.method == "OPTIONS" {
        return send_response(w, 204, "text/plain", b"");
    }

    if req.method == "POST"
        && matches!(
            req.path.as_str(),
            "/v1/chat/completions" | "/v1/completions" | "/api/chat" | "/api/generate"
        )
    {
        note_gen_request(req);
    }

    if engine.slots.len() > 1 && req.method == "POST"
        && matches!(req.path.as_str(), "/models/load" | "/v1/models/load" | "/models/unload" | "/v1/models/unload") {
        return send_json_error(w, 409, "restart the parallel server to change models");
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("POST", "/v1/cancel") | ("POST", "/api/cancel") => handle_cancel(req, w),
        ("GET", "/") | ("HEAD", "/") => {
            send_response(w, 200, "text/plain; charset=utf-8", b"nanollama is running")
        }
        ("GET", "/health") => handle_health(w, engine, snap),
        ("GET", "/metrics") => handle_metrics(w, engine, snap),
        ("GET", "/api/version") => {
            let mut jw = JsonWriter::with_capacity(64);
            jw.begin_obj();
            jw.kv_str("version", SERVER_VERSION);
            jw.end_obj();
            send_json(w, 200, &jw.finish())
        }
        ("GET", "/api/tags") => handle_ollama_tags(w, engine),
        ("GET", "/api/ps") => handle_ollama_ps(w, engine),
        ("POST", "/api/show") => handle_ollama_show(req, w, engine),
        ("POST", "/api/generate") => handle_ollama_generate(req, w, engine),
        ("POST", "/api/chat") => handle_ollama_chat(req, w, engine),
        ("POST", "/api/embed") | ("POST", "/api/embeddings") => handle_ollama_embed(req, w, engine),
        ("GET", "/v1/models") => handle_openai_models(w, snap),
        ("POST", "/models/load") | ("POST", "/v1/models/load") => {
            handle_load_model(req, w, engine)
        }
        ("POST", "/models/unload") | ("POST", "/v1/models/unload") => {
            engine.lock().unwrap().unload_model();
            send_json(w, 200, "{\"status\":\"unloaded\"}")
        }
        ("POST", "/v1/chat/completions") => handle_openai_chat(req, w, engine),
        ("POST", "/v1/completions") => handle_openai_completions(req, w, engine),
        ("POST", "/v1/embeddings") => handle_openai_embed(req, w, engine),
        ("POST", "/v1/systemone") | ("POST", "/v1/decision") => handle_systemone(req, w, engine),
        _ => send_json_error(w, 404, &format!("unknown endpoint: {} {}", req.method, req.path)),
    }
}

// ============================================================================
// Health / Metrics / Model Listing Endpoints
// ============================================================================

fn handle_health(
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
    snap: &Arc<RwLock<ServerSnap>>,
) -> io::Result<()> {
    let s = snap.read().unwrap().clone();
    let busy = engine.slots.iter().any(|s| s.try_lock().is_err());
    let mut jw = JsonWriter::with_capacity(256);
    jw.begin_obj();
    jw.kv_str("status", "ok");
    jw.kv_bool("busy", busy);
    jw.kv_bool("glimmer_vision", cfg!(target_os = "macos"));
    jw.kv_bool("gemma4_vision", cfg!(target_os = "macos"));
    match active_generation() {
        Some(ref sess) => {
            jw.kv_bool("generating", true);
            jw.kv_str("active_session", sess);
        }
        None => {
            jw.kv_bool("generating", false);
            jw.kv_null("active_session");
        }
    }
    jw.kv_u64("slots", engine.slots.len() as u64);
    jw.kv_u64("active", ACTIVE.lock().unwrap().len() as u64);
    jw.kv_u64("queued", GEN_QUEUED.load(std::sync::atomic::Ordering::SeqCst) as u64);
    jw.kv_str("version", SERVER_VERSION);
    jw.kv_str("simd", simd_backend_name());
    jw.kv_u64("threads", s.threads as u64);
    jw.kv_u64("rss_bytes", current_rss_bytes());
    if let Some(ref m) = s.loaded_name {
        let id = s.alias.as_deref().unwrap_or(m.as_str());
        jw.kv_str("loaded_model", id);
        jw.kv_u64("kv_cache_bytes", s.kv_cache_bytes as u64);
    } else {
        jw.kv_null("loaded_model");
    }
    jw.end_obj();
    send_json(w, 200, &jw.finish())
}

fn handle_metrics(
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
    snap: &Arc<RwLock<ServerSnap>>,
) -> io::Result<()> {
    let s = snap.read().unwrap().clone();
    let busy = u64::from(engine.slots.iter().any(|s| s.try_lock().is_err()));
    let body = format!(
        "# TYPE nanollama_rss_bytes gauge\nnanollama_rss_bytes {}\n\
         # TYPE nanollama_kv_cache_bytes gauge\nnanollama_kv_cache_bytes {}\n\
         # TYPE nanollama_busy gauge\nnanollama_busy {}\n\
         # TYPE nanollama_requests_total counter\nnanollama_requests_total {}\n\
         # TYPE nanollama_prompt_tokens_total counter\nnanollama_prompt_tokens_total {}\n\
         # TYPE nanollama_generated_tokens_total counter\nnanollama_generated_tokens_total {}\n\
         # TYPE nanollama_last_decode_tps gauge\nnanollama_last_decode_tps {:.2}\n",
        current_rss_bytes(),
        s.kv_cache_bytes,
        busy,
        s.requests_served,
        s.prompt_tokens_total,
        s.gen_tokens_total,
        s.last_decode_tps,
    );
    send_response(w, 200, "text/plain; version=0.0.4", body.as_bytes())
}

fn handle_ollama_tags(w: &mut TcpStream, engine: &Arc<EnginePool>) -> io::Result<()> {
    let models_dir = { engine.lock().unwrap().models_dir.clone() };
    let models = discover_models(models_dir.as_deref());
    let mut jw = JsonWriter::with_capacity(512);
    jw.begin_obj();
    jw.key("models");
    jw.begin_arr();
    for m in &models {
        jw.begin_obj();
        jw.kv_str("name", &m.name);
        jw.kv_str("model", &m.name);
        jw.kv_str("modified_at", &format_unix_iso8601(m.modified_secs));
        jw.kv_u64("size", m.size_bytes);
        jw.kv_str("digest", "gguf-mmap");
        jw.key("details");
        jw.begin_obj();
        jw.kv_str("format", "gguf");
        jw.kv_str("family", &m.arch);
        jw.kv_str("parameter_size", &format_param_size(m.params));
        jw.kv_str("quantization_level", &m.quant);
        jw.end_obj();
        jw.end_obj();
    }
    jw.end_arr();
    jw.end_obj();
    send_json(w, 200, &jw.finish())
}

fn handle_ollama_ps(w: &mut TcpStream, engine: &Arc<EnginePool>) -> io::Result<()> {
    let eng = engine.lock().unwrap();
    let mut jw = JsonWriter::with_capacity(512);
    jw.begin_obj();
    jw.key("models");
    jw.begin_arr();
    if let Some(ref m) = eng.loaded {
        jw.begin_obj();
        jw.kv_str("name", &m.name);
        jw.kv_str("model", &m.name);
        jw.kv_u64("size", m.model.gguf.total_bytes());
        jw.kv_u64("size_vram", 0);
        jw.kv_u64("rss_bytes", current_rss_bytes());
        jw.kv_u64("kv_cache_bytes", (m.state.kv_cache_bytes() * engine.slots.len()) as u64);
        jw.kv_u64("context_length", m.model.cfg.max_seq_len as u64);
        jw.kv_str("loaded_at", &format_unix_iso8601(m.loaded_at));
        jw.key("details");
        jw.begin_obj();
        jw.kv_str("format", "gguf");
        jw.kv_str("family", &m.model.cfg.arch);
        jw.kv_str(
            "parameter_size",
            &format_param_size(m.model.gguf.total_params()),
        );
        jw.kv_str("quantization_level", m.model.gguf.dominant_quant());
        jw.end_obj();
        jw.end_obj();
    }
    jw.end_arr();
    jw.end_obj();
    send_json(w, 200, &jw.finish())
}

fn handle_ollama_show(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
) -> io::Result<()> {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_json_error(w, 400, &e),
    };
    let spec = body
        .get_str("model")
        .or_else(|| body.get_str("name"))
        .unwrap_or("");
    let models_dir = { engine.lock().unwrap().models_dir.clone() };
    let path = match resolve_model_path(spec, models_dir.as_deref()) {
        Ok(p) => p,
        Err(e) => return send_json_error(w, 404, &e),
    };
    if let Some(dir) = crate::nemochonk::resolve_nemochonk_dir(&path) {
        let cfg = match crate::nemochonk::NemoChonkConfig::from_params_json(
            &dir.join("params.json"),
            None,
            KvQuant::F16,
        ) {
            Ok(c) => c,
            Err(e) => return send_json_error(w, 500, &e),
        };
        let store = match crate::nemochonk::SafetensorsStore::open_dir(&dir, false) {
            Ok(s) => s,
            Err(e) => return send_json_error(w, 500, &e),
        };
        let mut jw = JsonWriter::with_capacity(512);
        jw.begin_obj();
        jw.kv_str("template", "mistral5-tekken-v15");
        jw.key("details");
        jw.begin_obj();
        jw.kv_str("format", "safetensors");
        jw.kv_str("family", "nemochonk");
        jw.kv_str("parameter_size", &format_param_size(store.total_params));
        jw.kv_str("quantization_level", "MXFP4");
        jw.end_obj();
        jw.key("model_info");
        jw.begin_obj();
        jw.kv_str("general.architecture", "nemochonk");
        jw.kv_u64("general.parameter_count", store.total_params);
        jw.kv_u64("general.file_size", store.total_bytes);
        jw.kv_u64("general.tensor_count", store.tensors.len() as u64);
        jw.kv_u64("nemochonk.context_length", cfg.max_position_embeddings as u64);
        jw.kv_u64("nemochonk.embedding_length", cfg.dim as u64);
        jw.kv_u64("nemochonk.block_count", cfg.blocks.len() as u64);
        jw.end_obj();
        jw.end_obj();
        return send_json(w, 200, &jw.finish());
    }
    let gguf = match GgufFile::open(&path, false) {
        Ok(g) => g,
        Err(e) => return send_json_error(w, 500, &e),
    };
    let arch = gguf.architecture();
    let mut jw = JsonWriter::with_capacity(512);
    jw.begin_obj();
    jw.kv_str("template", gguf.meta_str("tokenizer.chat_template").unwrap_or(""));
    jw.key("details");
    jw.begin_obj();
    jw.kv_str("format", "gguf");
    jw.kv_str("family", arch);
    jw.kv_str("parameter_size", &format_param_size(gguf.total_params()));
    jw.kv_str("quantization_level", gguf.dominant_quant());
    jw.end_obj();
    jw.key("model_info");
    jw.begin_obj();
    jw.kv_str("general.architecture", arch);
    jw.kv_u64("general.parameter_count", gguf.total_params());
    jw.kv_u64("general.file_size", gguf.total_bytes());
    jw.kv_u64("general.tensor_count", gguf.tensors.len() as u64);
    if let Some(ctx) = gguf.meta_u64(&format!("{arch}.context_length")) {
        jw.kv_u64(&format!("{arch}.context_length"), ctx);
    }
    if let Some(emb) = gguf.meta_u64(&format!("{arch}.embedding_length")) {
        jw.kv_u64(&format!("{arch}.embedding_length"), emb);
    }
    if let Some(layers) = gguf.meta_u64(&format!("{arch}.block_count")) {
        jw.kv_u64(&format!("{arch}.block_count"), layers);
    }
    jw.end_obj();
    jw.end_obj();
    send_json(w, 200, &jw.finish())
}

// ============================================================================
// Ollama /api/generate & /api/chat
// ============================================================================

fn handle_ollama_generate(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
) -> io::Result<()> {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_json_error(w, 400, &e),
    };
    if unsupported_image(&body) {
        return send_json_error(w, 400, "Images require /v1/chat/completions");
    }

    let model_spec = body.get_str("model").unwrap_or("").to_string();
    let prompt = body.get_str("prompt").unwrap_or("").to_string();
    let system = body.get_str("system").map(str::to_string);
    let raw = body.get_bool("raw").unwrap_or(false);
    let stream = body.get_bool("stream").unwrap_or(true);
    let keep_alive_zero = body.get_i64("keep_alive") == Some(0);
    if keep_alive_zero && engine.slots.len() > 1 {
        return send_json_error(w, 409, "cannot unload a parallel model");
    }
    let mut params = parse_ollama_options(&body);

    let (_gen_guard, mut eng) = lock_engine_for_gen(engine);
    let t_total = Instant::now();
    let load_ns = match eng.ensure_model(&model_spec) {
        Ok(ns) => ns,
        Err(e) => return send_json_error(w, 404, &e),
    };

    if prompt.is_empty() && keep_alive_zero {
        eng.unload_model();
        let mut jw = JsonWriter::with_capacity(128);
        jw.begin_obj();
        jw.kv_str("model", &model_spec);
        jw.kv_str("created_at", &iso8601_now());
        jw.kv_str("response", "");
        jw.kv_bool("done", true);
        jw.kv_str("done_reason", "unload");
        jw.end_obj();
        return send_json(w, 200, &jw.finish());
    }

    let (model_name, full_prompt) = {
        let lm = eng.loaded.as_ref().unwrap();
        if lm.model.cfg.arch == "muse-glimmer" {
            apply_model_openai_defaults("muse-glimmer", body.get("options").unwrap_or(&body), &mut params);
        }
        let formatted = if raw {
            prompt
        } else if let Some(sys) = system {
            let msgs = vec![
                ChatMessage::simple("system", sys),
                ChatMessage::simple("user", prompt),
            ];
            lm.model.tokenizer.format_chat(&msgs)
        } else {
            prompt
        };
        (lm.name.clone(), formatted)
    };

    let result = run_generation_stream(&mut eng, &full_prompt, &params, stream, w, |chunk| {
        let mut jw = JsonWriter::with_capacity(128 + chunk.len());
        jw.begin_obj();
        jw.kv_str("model", &model_name);
        jw.kv_str("created_at", &iso8601_now());
        jw.kv_str("response", chunk);
        jw.kv_bool("done", false);
        jw.end_obj();
        let mut s = jw.finish();
        s.push('\n');
        s
    });

    if keep_alive_zero {
        eng.unload_model();
    }

    let stats = match result {
        Ok(st) => st,
        Err(GenError::Io(e)) => return Err(e),
        Err(GenError::ContextExceeded(msg)) => return send_json_error(w, 400, &msg),
        Err(GenError::Engine(msg)) => {
            if stream {
                return Ok(());
            }
            return send_json_error(w, 500, &msg);
        }
    };

    let total_ns = t_total.elapsed().as_nanos() as u64;
    let mut jw = JsonWriter::with_capacity(512);
    jw.begin_obj();
    jw.kv_str("model", &model_name);
    jw.kv_str("created_at", &iso8601_now());
    jw.kv_str("response", if stream { "" } else { &stats.full_text });
    jw.kv_bool("done", true);
    jw.kv_str("done_reason", stats.done_reason);
    jw.kv_u64("total_duration", total_ns);
    jw.kv_u64("load_duration", load_ns);
    jw.kv_u64("prompt_eval_count", stats.prompt_tokens as u64);
    jw.kv_u64("prompt_eval_duration", stats.prompt_eval_ns);
    jw.kv_u64("eval_count", stats.eval_tokens as u64);
    jw.kv_u64("eval_duration", stats.eval_ns);
    jw.end_obj();
    let payload = jw.finish();

    if stream {
        let mut line = payload;
        line.push('\n');
        write_chunk(w, line.as_bytes())?;
        write_chunk_end(w)
    } else {
        send_json(w, 200, &payload)
    }
}

fn handle_ollama_chat(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
) -> io::Result<()> {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_json_error(w, 400, &e),
    };
    if unsupported_image(&body) {
        return send_json_error(w, 400, "Images require /v1/chat/completions");
    }

    let model_spec = body.get_str("model").unwrap_or("").to_string();
    let stream = body.get_bool("stream").unwrap_or(true);
    let keep_alive_zero = body.get_i64("keep_alive") == Some(0);
    if keep_alive_zero && engine.slots.len() > 1 {
        return send_json_error(w, 409, "cannot unload a parallel model");
    }
    let mut params = parse_ollama_options(&body);
    let messages = parse_chat_messages(&body);

    let (_gen_guard, mut eng) = lock_engine_for_gen(engine);
    let t_total = Instant::now();
    let load_ns = match eng.ensure_model(&model_spec) {
        Ok(ns) => ns,
        Err(e) => return send_json_error(w, 404, &e),
    };

    let (model_name, fc) = {
        let lm = eng.loaded.as_ref().unwrap();
        if lm.model.cfg.arch == "muse-glimmer" {
            apply_model_openai_defaults("muse-glimmer", body.get("options").unwrap_or(&body), &mut params);
        }
        let opts = ChatFormatOptions {
            tools: &[],
            reasoning_effort: None,
            open_assistant_turn: true,
        };
        (
            lm.name.clone(),
            lm.model.tokenizer.format_chat_with_boundaries(&messages, &opts),
        )
    };

    let result = run_generation_stream_ckpt(
        &mut eng,
        &fc.prompt,
        fc.sys_prefix_bytes,
        fc.turn_prefix_bytes,
        &params,
        stream,
        w,
        |chunk| {
        let mut jw = JsonWriter::with_capacity(160 + chunk.len());
        jw.begin_obj();
        jw.kv_str("model", &model_name);
        jw.kv_str("created_at", &iso8601_now());
        jw.key("message");
        jw.begin_obj();
        jw.kv_str("role", "assistant");
        jw.kv_str("content", chunk);
        jw.end_obj();
        jw.kv_bool("done", false);
        jw.end_obj();
        let mut s = jw.finish();
        s.push('\n');
        s
    });

    if keep_alive_zero {
        eng.unload_model();
    }

    let stats = match result {
        Ok(st) => st,
        Err(GenError::Io(e)) => return Err(e),
        Err(GenError::ContextExceeded(msg)) => return send_json_error(w, 400, &msg),
        Err(GenError::Engine(msg)) => {
            if stream {
                return Ok(());
            }
            return send_json_error(w, 500, &msg);
        }
    };

    let total_ns = t_total.elapsed().as_nanos() as u64;
    let mut jw = JsonWriter::with_capacity(512);
    jw.begin_obj();
    jw.kv_str("model", &model_name);
    jw.kv_str("created_at", &iso8601_now());
    jw.key("message");
    jw.begin_obj();
    jw.kv_str("role", "assistant");
    jw.kv_str("content", if stream { "" } else { &stats.full_text });
    jw.end_obj();
    jw.kv_bool("done", true);
    jw.kv_str("done_reason", stats.done_reason);
    jw.kv_u64("total_duration", total_ns);
    jw.kv_u64("load_duration", load_ns);
    jw.kv_u64("prompt_eval_count", stats.prompt_tokens as u64);
    jw.kv_u64("prompt_eval_duration", stats.prompt_eval_ns);
    jw.kv_u64("eval_count", stats.eval_tokens as u64);
    jw.kv_u64("eval_duration", stats.eval_ns);
    jw.end_obj();
    let payload = jw.finish();

    if stream {
        let mut line = payload;
        line.push('\n');
        write_chunk(w, line.as_bytes())?;
        write_chunk_end(w)
    } else {
        send_json(w, 200, &payload)
    }
}

fn handle_ollama_embed(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
) -> io::Result<()> {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_json_error(w, 400, &e),
    };
    let model_spec = body.get_str("model").unwrap_or("").to_string();
    let inputs = extract_embed_inputs(&body);
    if inputs.is_empty() {
        return send_json_error(w, 400, "missing 'input' or 'prompt' field");
    }

    let mut eng = engine.lock().unwrap();
    if let Err(e) = eng.ensure_model(&model_spec) {
        return send_json_error(w, 404, &e);
    }

    let eng_ref = &mut *eng;
    let pool = &eng_ref.pool;
    let lm = eng_ref.loaded.as_mut().unwrap();
    let mut vecs = Vec::with_capacity(inputs.len());
    for text in &inputs {
        let toks = lm.model.tokenizer.encode(text, true);
        match lm.model.embed(&mut lm.state, pool, &toks) {
            Ok(v) => vecs.push(v),
            Err(e) => return send_json_error(w, 500, &e),
        }
    }
    let model_name = lm.name.clone();
    eng.requests_served += 1;
    eng.sync_snap();

    let mut jw = JsonWriter::with_capacity(4096);
    jw.begin_obj();
    jw.kv_str("model", &model_name);
    if req.path == "/api/embeddings" {
        jw.key("embedding");
        jw.begin_arr();
        for &v in &vecs[0] {
            jw.f32(v);
        }
        jw.end_arr();
    } else {
        jw.key("embeddings");
        jw.begin_arr();
        for emb in &vecs {
            jw.begin_arr();
            for &v in emb {
                jw.f32(v);
            }
            jw.end_arr();
        }
        jw.end_arr();
    }
    jw.end_obj();
    send_json(w, 200, &jw.finish())
}

// ============================================================================
// OpenAI-Compatible /v1/* Endpoints
// ============================================================================

fn handle_load_model(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
) -> io::Result<()> {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_json_error(w, 400, &e),
    };
    let spec = body
        .get_str("model")
        .or_else(|| body.get_str("path"))
        .unwrap_or("")
        .to_string();
    if spec.is_empty() {
        return send_json_error(w, 400, "missing 'model' field");
    }
    let new_alias = body.get_str("alias").map(str::to_string);
    let new_ctx = body.get_usize("ctx").filter(|&c| c > 0);
    let new_kv_quant = body.get_str("kv_quant").and_then(|s| match s {
        "q8_0" | "Q8_0" => Some(KvQuant::Q8_0),
        "f16" | "F16" => Some(KvQuant::F16),
        _ => None,
    });

    let mut eng = engine.lock().unwrap();
    if eng.lora.pinned() {
        return send_json_error(w, 409, "restart the pinned LoRA server to switch models");
    }
    // If ctx or kv_quant override changes, force a clean reload of the target model.
    let need_reload = new_ctx.is_some_and(|c| eng.ctx_override != Some(c))
        || new_kv_quant.is_some_and(|q| eng.kv_quant != q);
    if let Some(c) = new_ctx {
        eng.ctx_override = Some(c);
    }
    if let Some(q) = new_kv_quant {
        eng.kv_quant = q;
    }
    if need_reload {
        eng.unload_model();
    }
    let prev_pinned = eng.pinned_model;
    eng.pinned_model = false;
    let res = eng.ensure_model(&spec);
    eng.pinned_model = prev_pinned;
    let load_ns = match res {
        Ok(ns) => ns,
        Err(e) => return send_json_error(w, 404, &e),
    };
    if let Some(al) = new_alias {
        eng.alias = Some(al);
    } else if !Path::new(&spec).is_file() {
        eng.alias = Some(spec.clone());
    } else if let Some(ref lm) = eng.loaded {
        let stem = lm
            .canon_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map(str::to_string);
        eng.alias = stem;
    }
    eng.sync_snap();

    let lm = eng.loaded.as_ref().unwrap();
    let id = eng.alias.as_deref().unwrap_or(lm.name.as_str());
    let mut jw = JsonWriter::with_capacity(256);
    jw.begin_obj();
    jw.kv_str("status", "loaded");
    jw.kv_str("id", id);
    jw.kv_str("arch", &lm.model.cfg.arch);
    jw.kv_u64("ctx", lm.model.cfg.max_seq_len as u64);
    jw.kv_u64("load_ms", load_ns / 1_000_000);
    jw.end_obj();
    send_json(w, 200, &jw.finish())
}

fn handle_openai_models(w: &mut TcpStream, snap: &Arc<RwLock<ServerSnap>>) -> io::Result<()> {
    let s = snap.read().unwrap().clone();
    let models = discover_models(s.models_dir.as_deref());
    let mut jw = JsonWriter::with_capacity(512);
    jw.begin_obj();
    jw.kv_str("object", "list");
    jw.key("data");
    jw.begin_arr();
    let mut seen_names = Vec::new();
    let mut loaded_canon: Option<PathBuf> = None;
    if let Some(ref name) = s.loaded_name {
        let id = s.alias.as_deref().unwrap_or(name.as_str());
        seen_names.push(id.to_ascii_lowercase());
        loaded_canon = s.loaded_canon.clone();
        jw.begin_obj();
        jw.kv_str("id", id);
        jw.kv_str("object", "model");
        jw.kv_u64("created", s.loaded_at);
        jw.kv_str("owned_by", "local");
        jw.kv_bool("loaded", true);
        jw.kv_str("status", "loaded");
        jw.end_obj();
    }
    for m in &models {
        let m_canon = std::fs::canonicalize(&m.path).unwrap_or_else(|_| m.path.clone());
        if loaded_canon.as_ref().is_some_and(|c| c == &m_canon)
            || seen_names.iter().any(|s| s == &m.name.to_ascii_lowercase())
        {
            continue;
        }
        seen_names.push(m.name.to_ascii_lowercase());
        jw.begin_obj();
        jw.kv_str("id", &m.name);
        jw.kv_str("object", "model");
        jw.kv_u64("created", m.modified_secs);
        jw.kv_str("owned_by", "local");
        jw.kv_bool("loaded", false);
        jw.kv_str("status", "unloaded");
        jw.end_obj();
    }
    jw.end_arr();
    jw.end_obj();
    send_json(w, 200, &jw.finish())
}

fn handle_openai_chat(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
) -> io::Result<()> {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_json_error(w, 400, &e),
    };
    let model_spec = body.get_str("model").unwrap_or("").to_string();
    let stream = body.get_bool("stream").unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get_bool("include_usage"))
        .unwrap_or(false);
    let mut params = parse_openai_options(&body);
    let mut messages = parse_chat_messages(&body);
    let image = match inline_image(&body, &mut messages) {
        Ok(image) => image,
        Err(e) => return send_json_error(w, 400, &e),
    };
    let tools = parse_chat_tools(&body);
    let reasoning_effort = parse_reasoning_effort(&body);

    let (_gen_guard, mut eng) = lock_engine_for_gen(engine);
    if let Err(e) = eng.ensure_model(&model_spec) {
        return send_json_error(w, 404, &e);
    }

    #[allow(unused_mut)]
    let mut vision: Option<Vec<f32>> = None;
    if let Some(url) = image {
        #[cfg(not(target_os = "macos"))]
        return send_json_error(w, 400, "Image input requires macOS");
        #[cfg(target_os = "macos")]
        {
            let lm = eng.loaded.as_ref().unwrap();
            let glimmer = lm.model.cfg.arch == "muse-glimmer"
                && lm.model.cfg.n_embd == crate::vision::glimmer::OUTPUT
                && lm.model.tokenizer.chat_format == ChatFormat::Glimmer
                && lm.model.has_glimmer_metal();
            let gemma = lm.model.cfg.arch == "gemma4"
                && lm.model.cfg.n_embd == crate::vision::OUTPUT
                && lm.model.tokenizer.chat_format == ChatFormat::Gemma4
                && lm.model.has_metal_sample();
            if !glimmer && !gemma {
                return send_json_error(w, 400, "Image input requires Glimmer 1.5 or Gemma 4 26B on Metal");
            }
            let filename = if glimmer { "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" } else { "mmproj-F16.gguf" };
            let path = std::env::var_os("NANOLLAMA_MMPROJ")
                .map(PathBuf::from)
                .unwrap_or_else(|| lm.canon_path.with_file_name(filename));
            match crate::vision::decode(url).and_then(|bytes| {
                if glimmer {
                    crate::vision::glimmer::encode(&path, &bytes, gen_cancel_requested)
                } else {
                    crate::vision::encode(&path, &bytes, gen_cancel_requested)
                }
            })
            {
                Ok(rows) => vision = Some(rows),
                Err(e) => return send_json_error(w, 400, &e),
            }
        }
    }
    let (model_name, chat_format, fc, image_tokens) = {
        let lm = eng.loaded.as_ref().unwrap();
        apply_model_openai_defaults(&lm.model.cfg.arch, &body, &mut params);
        let name = if !model_spec.is_empty() {
            model_spec.clone()
        } else {
            lm.name.clone()
        };
        let cf = lm.model.tokenizer.chat_format;
        let opts = ChatFormatOptions {
            tools: if matches!(
                cf,
                ChatFormat::Glimmer | ChatFormat::Inkling2 | ChatFormat::ChatML | ChatFormat::Gemma4 | ChatFormat::Mistral5
            ) {
                &tools
            } else {
                &[]
            },
            reasoning_effort: reasoning_effort.as_deref(),
            open_assistant_turn: cf != ChatFormat::Inkling2,
        };
        let fc = if cf == ChatFormat::Glimmer {
            lm.model.tokenizer.format_glimmer(&messages, &opts, Some(&body))
        } else {
            lm.model.tokenizer.format_chat_with_boundaries(&messages, &opts)
        };
        (name, cf, fc, vision.as_ref().map(|rows| rows.len() / lm.model.cfg.n_embd))
    };
    let formatted_prompt = fc.prompt;
    let sys_bytes = fc.sys_prefix_bytes;
    let turn_bytes = fc.turn_prefix_bytes;

    let created = unix_timestamp_secs();
    let id = format!("chatcmpl-{created}");

    if matches!(
        chat_format,
        ChatFormat::Glimmer | ChatFormat::Inkling2 | ChatFormat::ChatML | ChatFormat::Gemma4 | ChatFormat::Mistral5
    ) {
        let result = match chat_format {
            ChatFormat::Glimmer | ChatFormat::Inkling2 => run_inkling_chat_sse(
                &mut eng,
                vision.as_deref(),
                (chat_format == ChatFormat::Glimmer).then_some(tools.as_slice()),
                &formatted_prompt,
                sys_bytes,
                turn_bytes,
                &params,
                stream,
                &id,
                created,
                &model_name,
                w,
            ),
            ChatFormat::Gemma4 => run_gemma4_chat_sse(
                &mut eng,
                vision.as_deref(),
                &formatted_prompt,
                sys_bytes,
                turn_bytes,
                &params,
                stream,
                &id,
                created,
                &model_name,
                w,
            ),
            ChatFormat::Mistral5 => run_mistral5_chat_sse(
                &mut eng,
                &formatted_prompt,
                sys_bytes,
                turn_bytes,
                &params,
                stream,
                &id,
                created,
                &model_name,
                w,
            ),
            _ => run_chatml_chat_sse(
                &mut eng,
                &formatted_prompt,
                sys_bytes,
                turn_bytes,
                &tools,
                &params,
                stream,
                &id,
                created,
                &model_name,
                w,
            ),
        };
        // A placeholder cannot identify the pixels, even after a failed stream.
        if vision.is_some() {
            eng.loaded.as_mut().unwrap().state.clear_cache();
        }
        let stats = match result {
            Ok(st) => st,
            Err(GenError::Io(e)) => return Err(e),
            Err(GenError::ContextExceeded(msg)) => return send_json_error(w, 400, &msg),
            Err(GenError::Engine(msg)) => {
                if stream {
                    return Ok(());
                }
                return send_json_error(w, 500, &msg);
            }
        };

        let finish_reason = if !stats.tool_calls.is_empty() && stats.done_reason == "stop" {
            "tool_calls"
        } else {
            stats.done_reason
        };

        if stream {
            let mut jw = JsonWriter::with_capacity(256);
            jw.begin_obj();
            jw.kv_str("id", &id);
            jw.kv_str("object", "chat.completion.chunk");
            jw.kv_u64("created", created);
            jw.kv_str("model", &model_name);
            jw.key("choices");
            jw.begin_arr();
            jw.begin_obj();
            jw.kv_u64("index", 0);
            jw.key("delta");
            jw.begin_obj();
            jw.end_obj();
            jw.kv_str("finish_reason", finish_reason);
            jw.end_obj();
            jw.end_arr();
            jw.end_obj();
            let mut final_ev = format!("data: {}\n\n", jw.finish());
            if include_usage {
                let mut uw = JsonWriter::with_capacity(256);
                uw.begin_obj();
                uw.kv_str("id", &id);
                uw.kv_str("object", "chat.completion.chunk");
                uw.kv_u64("created", created);
                uw.kv_str("model", &model_name);
                uw.key("choices");
                uw.begin_arr();
                uw.end_arr();
                uw.key("usage");
                uw.begin_obj();
                if let Some(count) = image_tokens {
                    uw.kv_u64("image_tokens", count as u64);
                }
                uw.kv_u64("prompt_tokens", stats.prompt_tokens as u64);
                uw.kv_u64("completion_tokens", stats.eval_tokens as u64);
                uw.kv_u64("total_tokens", (stats.prompt_tokens + stats.eval_tokens) as u64);
                uw.end_obj();
                uw.end_obj();
                final_ev.push_str("data: ");
                final_ev.push_str(&uw.finish());
                final_ev.push_str("\n\n");
            }
            final_ev.push_str("data: [DONE]\n\n");
            write_chunk(w, final_ev.as_bytes())?;
            return write_chunk_end(w);
        } else {
            let mut jw = JsonWriter::with_capacity(512 + stats.full_text.len() + stats.full_reasoning.len());
            jw.begin_obj();
            jw.kv_str("id", &id);
            jw.kv_str("object", "chat.completion");
            jw.kv_u64("created", created);
            jw.kv_str("model", &model_name);
            jw.key("choices");
            jw.begin_arr();
            jw.begin_obj();
            jw.kv_u64("index", 0);
            jw.key("message");
            jw.begin_obj();
            jw.kv_str("role", "assistant");
            if stats.full_text.is_empty() && !stats.tool_calls.is_empty() {
                jw.kv_null("content");
            } else {
                jw.kv_str("content", &stats.full_text);
            }
            if !stats.full_reasoning.is_empty() {
                jw.kv_str("reasoning_content", &stats.full_reasoning);
            }
            if !stats.tool_calls.is_empty() {
                jw.key("tool_calls");
                jw.begin_arr();
                for tc in &stats.tool_calls {
                    jw.begin_obj();
                    jw.kv_str("id", &tc.id);
                    jw.kv_str("type", "function");
                    jw.key("function");
                    jw.begin_obj();
                    jw.kv_str("name", &tc.name);
                    jw.kv_str("arguments", &tc.arguments_json);
                    jw.end_obj();
                    jw.end_obj();
                }
                jw.end_arr();
            }
            jw.end_obj();
            jw.kv_str("finish_reason", finish_reason);
            jw.end_obj();
            jw.end_arr();
            jw.key("usage");
            jw.begin_obj();
            if let Some(count) = image_tokens {
                jw.kv_u64("image_tokens", count as u64);
            }
            jw.kv_u64("prompt_tokens", stats.prompt_tokens as u64);
            jw.kv_u64("completion_tokens", stats.eval_tokens as u64);
            jw.kv_u64("total_tokens", (stats.prompt_tokens + stats.eval_tokens) as u64);
            jw.end_obj();
            jw.end_obj();
            return send_json(w, 200, &jw.finish());
        }
    }

    let result = run_generation_stream_sse_ckpt(
        &mut eng,
        &formatted_prompt,
        sys_bytes,
        turn_bytes,
        &params,
        stream,
        w,
        |chunk| {
        let mut jw = JsonWriter::with_capacity(200 + chunk.len());
        jw.begin_obj();
        jw.kv_str("id", &id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", created);
        jw.kv_str("model", &model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        jw.kv_str("content", chunk);
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        format!("data: {}\n\n", jw.finish())
    });

    let stats = match result {
        Ok(st) => st,
        Err(GenError::Io(e)) => return Err(e),
        Err(GenError::ContextExceeded(msg)) => return send_json_error(w, 400, &msg),
        Err(GenError::Engine(msg)) => {
            if stream {
                return Ok(());
            }
            return send_json_error(w, 500, &msg);
        }
    };

    if stream {
        let mut jw = JsonWriter::with_capacity(200);
        jw.begin_obj();
        jw.kv_str("id", &id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", created);
        jw.kv_str("model", &model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        jw.end_obj();
        jw.kv_str("finish_reason", stats.done_reason);
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let mut final_ev = format!("data: {}\n\n", jw.finish());
        if include_usage {
            let mut uw = JsonWriter::with_capacity(256);
            uw.begin_obj();
            uw.kv_str("id", &id);
            uw.kv_str("object", "chat.completion.chunk");
            uw.kv_u64("created", created);
            uw.kv_str("model", &model_name);
            uw.key("choices");
            uw.begin_arr();
            uw.end_arr();
            uw.key("usage");
            uw.begin_obj();
            uw.kv_u64("prompt_tokens", stats.prompt_tokens as u64);
            uw.kv_u64("completion_tokens", stats.eval_tokens as u64);
            uw.kv_u64("total_tokens", (stats.prompt_tokens + stats.eval_tokens) as u64);
            uw.end_obj();
            uw.end_obj();
            final_ev.push_str("data: ");
            final_ev.push_str(&uw.finish());
            final_ev.push_str("\n\n");
        }
        final_ev.push_str("data: [DONE]\n\n");
        write_chunk(w, final_ev.as_bytes())?;
        write_chunk_end(w)
    } else {
        let mut jw = JsonWriter::with_capacity(512 + stats.full_text.len());
        jw.begin_obj();
        jw.kv_str("id", &id);
        jw.kv_str("object", "chat.completion");
        jw.kv_u64("created", created);
        jw.kv_str("model", &model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("message");
        jw.begin_obj();
        jw.kv_str("role", "assistant");
        jw.kv_str("content", &stats.full_text);
        jw.end_obj();
        jw.kv_str("finish_reason", stats.done_reason);
        jw.end_obj();
        jw.end_arr();
        jw.key("usage");
        jw.begin_obj();
        jw.kv_u64("prompt_tokens", stats.prompt_tokens as u64);
        jw.kv_u64("completion_tokens", stats.eval_tokens as u64);
        jw.kv_u64("total_tokens", (stats.prompt_tokens + stats.eval_tokens) as u64);
        jw.end_obj();
        jw.end_obj();
        send_json(w, 200, &jw.finish())
    }
}

fn handle_openai_completions(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
) -> io::Result<()> {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_json_error(w, 400, &e),
    };
    if unsupported_image(&body) {
        return send_json_error(w, 400, "Images require /v1/chat/completions");
    }
    let model_spec = body.get_str("model").unwrap_or("").to_string();
    let prompt = body.get_str("prompt").unwrap_or("").to_string();
    let stream = body.get_bool("stream").unwrap_or(false);
    let mut params = parse_openai_options(&body);

    let (_gen_guard, mut eng) = lock_engine_for_gen(engine);
    if let Err(e) = eng.ensure_model(&model_spec) {
        return send_json_error(w, 404, &e);
    }
    let model_name = {
        let lm = eng.loaded.as_ref().unwrap();
        apply_model_openai_defaults(&lm.model.cfg.arch, &body, &mut params);
        lm.name.clone()
    };
    let created = unix_timestamp_secs();
    let id = format!("cmpl-{created}");

    let result = run_generation_stream_sse(&mut eng, &prompt, &params, stream, w, |chunk| {
        let mut jw = JsonWriter::with_capacity(200 + chunk.len());
        jw.begin_obj();
        jw.kv_str("id", &id);
        jw.kv_str("object", "text_completion");
        jw.kv_u64("created", created);
        jw.kv_str("model", &model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_str("text", chunk);
        jw.kv_u64("index", 0);
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        format!("data: {}\n\n", jw.finish())
    });

    let stats = match result {
        Ok(st) => st,
        Err(GenError::Io(e)) => return Err(e),
        Err(GenError::ContextExceeded(msg)) => return send_json_error(w, 400, &msg),
        Err(GenError::Engine(msg)) => {
            if stream {
                return Ok(());
            }
            return send_json_error(w, 500, &msg);
        }
    };

    if stream {
        let include_usage = body
            .get("stream_options")
            .and_then(|o| o.get_bool("include_usage"))
            .unwrap_or(false);
        let mut jw = JsonWriter::with_capacity(256);
        jw.begin_obj();
        jw.kv_str("id", &id);
        jw.kv_str("object", "text_completion");
        jw.kv_u64("created", created);
        jw.kv_str("model", &model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_str("text", "");
        jw.kv_u64("index", 0);
        jw.kv_str("finish_reason", stats.done_reason);
        jw.end_obj();
        jw.end_arr();
        if include_usage {
            jw.key("usage");
            jw.begin_obj();
            jw.kv_u64("prompt_tokens", stats.prompt_tokens as u64);
            jw.kv_u64("completion_tokens", stats.eval_tokens as u64);
            jw.kv_u64(
                "total_tokens",
                (stats.prompt_tokens + stats.eval_tokens) as u64,
            );
            jw.end_obj();
        }
        jw.end_obj();
        let final_ev = format!("data: {}\n\ndata: [DONE]\n\n", jw.finish());
        write_chunk(w, final_ev.as_bytes())?;
        write_chunk_end(w)
    } else {
        let mut jw = JsonWriter::with_capacity(512 + stats.full_text.len());
        jw.begin_obj();
        jw.kv_str("id", &id);
        jw.kv_str("object", "text_completion");
        jw.kv_u64("created", created);
        jw.kv_str("model", &model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_str("text", &stats.full_text);
        jw.kv_u64("index", 0);
        jw.kv_str("finish_reason", stats.done_reason);
        jw.end_obj();
        jw.end_arr();
        jw.key("usage");
        jw.begin_obj();
        jw.kv_u64("prompt_tokens", stats.prompt_tokens as u64);
        jw.kv_u64("completion_tokens", stats.eval_tokens as u64);
        jw.kv_u64("total_tokens", (stats.prompt_tokens + stats.eval_tokens) as u64);
        jw.end_obj();
        jw.end_obj();
        send_json(w, 200, &jw.finish())
    }
}

fn handle_openai_embed(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
) -> io::Result<()> {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_json_error(w, 400, &e),
    };
    let model_spec = body.get_str("model").unwrap_or("").to_string();
    let inputs = extract_embed_inputs(&body);
    if inputs.is_empty() {
        return send_json_error(w, 400, "missing 'input' field");
    }

    let mut eng = engine.lock().unwrap();
    if let Err(e) = eng.ensure_model(&model_spec) {
        return send_json_error(w, 404, &e);
    }

    let eng_ref = &mut *eng;
    let pool = &eng_ref.pool;
    let lm = eng_ref.loaded.as_mut().unwrap();
    let mut vecs = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0usize;
    for text in &inputs {
        let toks = lm.model.tokenizer.encode(text, true);
        total_tokens += toks.len();
        match lm.model.embed(&mut lm.state, pool, &toks) {
            Ok(v) => vecs.push(v),
            Err(e) => return send_json_error(w, 500, &e),
        }
    }
    let model_name = lm.name.clone();
    eng.requests_served += 1;
    eng.sync_snap();

    let mut jw = JsonWriter::with_capacity(4096);
    jw.begin_obj();
    jw.kv_str("object", "list");
    jw.kv_str("model", &model_name);
    jw.key("data");
    jw.begin_arr();
    for (idx, emb) in vecs.iter().enumerate() {
        jw.begin_obj();
        jw.kv_str("object", "embedding");
        jw.kv_u64("index", idx as u64);
        jw.key("embedding");
        jw.begin_arr();
        for &v in emb {
            jw.f32(v);
        }
        jw.end_arr();
        jw.end_obj();
    }
    jw.end_arr();
    jw.key("usage");
    jw.begin_obj();
    jw.kv_u64("prompt_tokens", total_tokens as u64);
    jw.kv_u64("total_tokens", total_tokens as u64);
    jw.end_obj();
    jw.end_obj();
    send_json(w, 200, &jw.finish())
}

fn handle_systemone(
    req: &HttpRequest,
    w: &mut TcpStream,
    engine: &Arc<EnginePool>,
) -> io::Result<()> {
    let body = match parse_json_body(req) {
        Ok(v) => v,
        Err(e) => return send_json_error(w, 400, &e),
    };
    let model_spec = body.get_str("model").unwrap_or("").to_string();

    let (_guard, mut eng) = lock_engine_for_gen(engine);
    if let Err(e) = eng.ensure_model(&model_spec) {
        return send_json_error(w, 404, &e);
    }
    let default_layout = eng.decision_layout;
    let eng_ref = &mut *eng;
    let pool = &eng_ref.pool;
    let lm = eng_ref.loaded.as_mut().unwrap();
    let Some(ref dcfg) = lm.model.decision else {
        return send_json_error(
            w,
            501,
            "loaded model does not support System One decision inference (missing decision metadata)",
        );
    };
    let dreq = match DecisionRequest::from_json(&body, dcfg) {
        Ok(r) => r,
        Err(e) => return send_json_error(w, 400, &e),
    };
    let eff_layout = dreq
        .layout
        .or(default_layout)
        .unwrap_or(dcfg.default_layout);
    let reads = match prepare_reads(
        &dreq,
        &lm.model.tokenizer,
        dcfg,
        lm.model.cfg.max_seq_len,
        default_layout,
    ) {
        Ok(r) => r,
        Err(e) => return send_json_error(w, 400, &e),
    };

    let t0 = Instant::now();
    let mut answers = Vec::with_capacity(dreq.questions.len());
    let mut total_input_tokens = 0usize;
    for read in &reads {
        total_input_tokens += read.input_ids.len();
        let raw_logits = match lm.model.forward_decision(&mut lm.state, pool, read) {
            Ok(v) => v,
            Err(e) => return send_json_error(w, 500, &e),
        };
        for (q, logits) in read.questions.iter().zip(raw_logits.iter()) {
            match decode_answer(q, logits, dcfg.temperature_for(q.kind)) {
                Ok(ans) => answers.push((q.name.clone(), ans)),
                Err(e) => return send_json_error(w, 500, &e),
            }
        }
    }
    let eval_ms = t0.elapsed().as_secs_f64() * 1e3;
    let model_name = eng_ref
        .alias
        .clone()
        .unwrap_or_else(|| lm.name.clone());
    eng.requests_served += 1;
    eng.prompt_tokens_total += total_input_tokens as u64;
    eng.sync_snap();

    let mut jw = JsonWriter::with_capacity(1024);
    jw.begin_obj();
    jw.kv_str("model", &model_name);
    jw.kv_str("layout", eff_layout.as_str());
    jw.key("answers");
    jw.begin_obj();
    for (name, ans) in &answers {
        jw.key(name);
        write_decision_answer(&mut jw, ans);
    }
    jw.end_obj();
    jw.key("usage");
    jw.begin_obj();
    jw.kv_u64("input_tokens", total_input_tokens as u64);
    jw.kv_u64("output_tokens", 0);
    jw.end_obj();
    jw.key("timings");
    jw.begin_obj();
    jw.kv_f64("eval_ms", eval_ms);
    jw.kv_u64("reads", reads.len() as u64);
    jw.end_obj();
    jw.end_obj();
    send_json(w, 200, &jw.finish())
}

// ============================================================================
// Core Streaming Generation Driver
// ============================================================================

struct GenStats {
    full_text: String,
    prompt_tokens: usize,
    eval_tokens: usize,
    prompt_eval_ns: u64,
    eval_ns: u64,
    done_reason: &'static str,
}

enum GenError {
    Io(io::Error),
    ContextExceeded(String),
    Engine(String),
}

/// Zero-overhead degenerate token repetition-loop breaker (catches stuck thinking/generation
/// cycles of period `1..=64` repeating consecutively for `>= 160` tokens and `>= 6` cycles).
struct LoopDetector {
    ring: [u32; 512],
    len: usize,
}

impl LoopDetector {
    #[inline]
    fn new() -> Self {
        Self {
            ring: [0u32; 512],
            len: 0,
        }
    }

    #[inline]
    fn push_and_check(&mut self, tok: u32) -> bool {
        self.ring[self.len & 511] = tok;
        self.len += 1;
        if self.len < 160 || (self.len & 31) != 0 {
            return false;
        }
        self.detect_cycle()
    }

    fn detect_cycle(&self) -> bool {
        let avail = self.len.min(512);
        let end = self.len;
        for p in 1..=64usize {
            let reps = ((160 + p - 1) / p).max(6);
            let span = reps * p;
            if span > avail {
                continue;
            }
            let mut all_match = true;
            for i in 0..(span - p) {
                let a = self.ring[(end - 1 - i) & 511];
                let b = self.ring[(end - 1 - i - p) & 511];
                if a != b {
                    all_match = false;
                    break;
                }
            }
            if all_match {
                return true;
            }
        }
        false
    }
}

fn prepare_chat_prompt(
    lm: &LoadedModel, prompt: &str, sys_bytes: usize, turn_bytes: usize, vision: Option<&[f32]>,
) -> Result<(Vec<u32>, usize, usize, usize), GenError> {
    let glimmer = lm.model.tokenizer.chat_format == ChatFormat::Glimmer;
    let mut image_start = 0;
    let (prompt_tokens, sys_tok_len, turn_tok_len) = if let Some(rows) = vision {
        if prompt.matches(IMAGE_MARKER).count() != 1 {
            return Err(GenError::ContextExceeded("Invalid image marker".into()));
        }
        let (prefix, suffix) = prompt
            .split_once(IMAGE_MARKER)
            .ok_or_else(|| GenError::ContextExceeded("Image missing from prompt".into()))?;
        let tok = &lm.model.tokenizer;
        let mut tokens = tok.encode(prefix, true);
        let special = |name| {
            tok.token_id(name)
                .ok_or_else(|| GenError::ContextExceeded("Missing image token".into()))
        };
        tokens.push(special(if glimmer { "<|image_start|>" } else { "<|image>" })?);
        image_start = tokens.len();
        tokens.resize(
            image_start + rows.len() / lm.model.cfg.n_embd,
            special("<|image|>")?,
        );
        tokens.push(special(if glimmer { "<|image_end|>" } else { "<image|>" })?);
        tokens.extend(tok.encode(suffix, false));
        if tokens.len() >= lm.model.cfg.max_seq_len {
            return Err(GenError::ContextExceeded(
                "Image prompt exceeds context".into(),
            ));
        }
        (tokens, 0, 0)
    } else {
        prepare_prompt_tokens(lm, prompt, sys_bytes, turn_bytes)?
    };

    Ok((prompt_tokens, sys_tok_len, turn_tok_len, image_start))
}

fn prepare_prompt_tokens(
    lm: &LoadedModel,
    prompt: &str,
    sys_bytes: usize,
    turn_bytes: usize,
) -> Result<(Vec<u32>, usize, usize), GenError> {
    let (toks, sys_tok_len, turn_tok_len) =
        encode_prompt_with_boundaries(&lm.model.tokenizer, &lm.state, prompt, sys_bytes, turn_bytes);
    if toks.len() >= lm.model.cfg.max_seq_len {
        return Err(GenError::ContextExceeded(format!(
            "prompt length {} tokens exceeds model context window {} tokens (restart nanollama with --ctx >= {})",
            toks.len(),
            lm.model.cfg.max_seq_len,
            toks.len() + 256
        )));
    }
    Ok((toks, sys_tok_len, turn_tok_len))
}

fn run_generation_stream<F>(
    eng: &mut Engine,
    prompt: &str,
    params: &SamplingParams,
    stream: bool,
    w: &mut TcpStream,
    format_chunk: F,
) -> Result<GenStats, GenError>
where
    F: Fn(&str) -> String,
{
    run_generation_inner(
        eng,
        prompt,
        0,
        0,
        params,
        stream,
        "application/x-ndjson",
        w,
        format_chunk,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_generation_stream_ckpt<F>(
    eng: &mut Engine,
    prompt: &str,
    sys_bytes: usize,
    turn_bytes: usize,
    params: &SamplingParams,
    stream: bool,
    w: &mut TcpStream,
    format_chunk: F,
) -> Result<GenStats, GenError>
where
    F: Fn(&str) -> String,
{
    run_generation_inner(
        eng,
        prompt,
        sys_bytes,
        turn_bytes,
        params,
        stream,
        "application/x-ndjson",
        w,
        format_chunk,
    )
}

fn run_generation_stream_sse<F>(
    eng: &mut Engine,
    prompt: &str,
    params: &SamplingParams,
    stream: bool,
    w: &mut TcpStream,
    format_chunk: F,
) -> Result<GenStats, GenError>
where
    F: Fn(&str) -> String,
{
    run_generation_inner(
        eng,
        prompt,
        0,
        0,
        params,
        stream,
        "text/event-stream",
        w,
        format_chunk,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_generation_stream_sse_ckpt<F>(
    eng: &mut Engine,
    prompt: &str,
    sys_bytes: usize,
    turn_bytes: usize,
    params: &SamplingParams,
    stream: bool,
    w: &mut TcpStream,
    format_chunk: F,
) -> Result<GenStats, GenError>
where
    F: Fn(&str) -> String,
{
    run_generation_inner(
        eng,
        prompt,
        sys_bytes,
        turn_bytes,
        params,
        stream,
        "text/event-stream",
        w,
        format_chunk,
    )
}

#[inline]
fn is_safe_token_boundary(prefix: &[u8], suffix: &str) -> bool {
    suffix.starts_with("<|")
        || suffix.starts_with("<start_of_turn>")
        || prefix.ends_with(b"|>")
        || prefix.ends_with(b"|>\n")
        || prefix.ends_with(b"<end_of_turn>\n")
}

/// Encode `prompt` reusing live `cached_tokens` or saved prefix checkpoints (`ckpt_tokens[1]`,
/// `ckpt_tokens[0]`) whenever possible, returning `(tokens, sys_tok_len, turn_tok_len)`.
/// Splitting at `sys_bytes` / `turn_bytes` (which always land on special-token boundaries)
/// produces exact token IDs while giving exact checkpoint boundaries for system and turn checkpoints.
fn encode_prompt_with_boundaries(
    tok: &Tokenizer,
    state: &RunState,
    prompt: &str,
    sys_bytes: usize,
    turn_bytes: usize,
) -> (Vec<u32>, usize, usize) {
    let pb = prompt.as_bytes();
    let sys_b = if sys_bytes > 0 && sys_bytes < prompt.len() && prompt.is_char_boundary(sys_bytes) {
        sys_bytes
    } else {
        0
    };
    let turn_b = if turn_bytes > sys_b
        && turn_bytes <= prompt.len()
        && prompt.is_char_boundary(turn_bytes)
    {
        turn_bytes
    } else {
        0
    };

    // Helper: encode a prefix `prompt[..end_b]` reusing the longest matching cached/checkpoint prefix
    // that lies within `[..=end_b]`.
    let encode_up_to = |end_b: usize, base_toks: &[u32], base_b: usize| -> Vec<u32> {
        // Check exact matches on checkpoints first (works for ALL tokenizers including Gemma4Bpe!)
        if end_b > 0 {
            if state.ckpt_bytes[1].len() == end_b
                && !state.ckpt_tokens[1].is_empty()
                && pb[..end_b] == state.ckpt_bytes[1][..]
            {
                return state.ckpt_tokens[1].clone();
            }
            if state.ckpt_bytes[0].len() == end_b
                && !state.ckpt_tokens[0].is_empty()
                && pb[..end_b] == state.ckpt_bytes[0][..]
            {
                return state.ckpt_tokens[0].clone();
            }
        }
        // Check longest strict prefix reuse among live cache, turn_ckpt, sys_ckpt, and `base_toks`
        let mut best_b = base_b;
        let mut best_toks: &[u32] = base_toks;
        let candidates: [(&[u8], &[u32]); 3] = [
            (&state.cached_bytes, &state.cached_tokens),
            (&state.ckpt_bytes[1], &state.ckpt_tokens[1]),
            (&state.ckpt_bytes[0], &state.ckpt_tokens[0]),
        ];
        for &(cb, ct) in &candidates {
            if cb.len() > best_b && cb.len() <= end_b && !ct.is_empty() && pb[..end_b].starts_with(cb)
            {
                if cb.len() == end_b {
                    return ct.to_vec();
                }
                if let Some(suffix) = prompt.get(cb.len()..end_b) {
                    if is_safe_token_boundary(cb, suffix) {
                        best_b = cb.len();
                        best_toks = ct;
                    }
                }
            }
        }
        #[cfg(target_os = "macos")]
        for entry in &state.session_cache {
            let cb = &entry.bytes;
            let ct = &entry.tokens;
            if cb.len() > best_b && cb.len() <= end_b && !ct.is_empty() && pb[..end_b].starts_with(cb)
            {
                if cb.len() == end_b {
                    return ct.to_vec();
                }
                if let Some(suffix) = prompt.get(cb.len()..end_b) {
                    if is_safe_token_boundary(cb, suffix) {
                        best_b = cb.len();
                        best_toks = ct;
                    }
                }
            }
        }
        if best_b == 0 {
            return tok.encode(&prompt[..end_b], true);
        }
        let suffix = &prompt[best_b..end_b];
        let mut out = Vec::with_capacity(best_toks.len() + suffix.len() / 3 + 8);
        out.extend_from_slice(best_toks);
        let tail = tok.encode_segment(suffix, false, false);
        out.extend_from_slice(&tail);
        out
    };

    if sys_b == 0 && turn_b == 0 {
        let toks = encode_up_to(prompt.len(), &[], 0);
        return (toks, 0, 0);
    }

    let mut toks = Vec::new();
    let mut cur_b = 0usize;
    let mut sys_tok_len = 0usize;
    let mut turn_tok_len = 0usize;

    if sys_b > 0 {
        toks = encode_up_to(sys_b, &[], 0);
        sys_tok_len = toks.len();
        cur_b = sys_b;
    }
    if turn_b > cur_b {
        toks = encode_up_to(turn_b, &toks, cur_b);
        turn_tok_len = toks.len();
        cur_b = turn_b;
    }
    if cur_b < prompt.len() {
        toks = encode_up_to(prompt.len(), &toks, cur_b);
    }
    (toks, sys_tok_len, turn_tok_len)
}

fn sync_cached_bytes_after_prefill(
    tok: &Tokenizer,
    state: &mut RunState,
    prompt: &str,
    total_prompt: usize,
    raw_prompt_tokens_len: usize,
) {
    if matches!(tok.kind, TokenizerKind::ByteBpe | TokenizerKind::Gemma4Bpe)
        && total_prompt == raw_prompt_tokens_len
    {
        state.cached_bytes.clear();
        state.cached_bytes.extend_from_slice(prompt.as_bytes());
    } else {
        state.cached_bytes.clear();
    }
}

#[inline]
fn record_cached_token(tok: &Tokenizer, state: &mut RunState, tok_id: u32) {
    state.cached_tokens.push(tok_id);
    state.note_kv_written(state.cached_tokens.len());
    if !state.cached_bytes.is_empty() {
        tok.decode_token_raw_bytes(tok_id, &mut state.cached_bytes);
    }
}

/// Unified zero-bubble 2-deep GPU-chained stochastic/greedy sampling + prefix checkpointing +
/// zero-cost Prompt-Lookup Speculative Decoding (`K = 4`, `T = 5`) driver for all Metal models!
/// Returns `(total_prompt, eval_tokens, prompt_eval_ns, eval_ns, done_reason)`.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn run_metal_sample_loop<F>(
    lm: &mut LoadedModel,
    prompt: &str,
    prompt_tokens: &[u32],
    sys_tok_len: usize,
    sys_bytes: usize,
    turn_tok_len: usize,
    turn_bytes: usize,
    params: &SamplingParams,
    peer_fd: i32,
    mut on_token: F,
) -> Result<(usize, usize, u64, u64, &'static str), GenError>
where
    F: FnMut(&Tokenizer, u32) -> Result<bool, io::Error>,
{
    let raw_prompt_len = prompt_tokens.len();
    let t_prefill = Instant::now();

    let mut sampler = Sampler::new(params.seed);
    let sp0 = lm
        .model
        .make_gpu_sample_params(params, 0, sampler.next_gpu_seed());
    let (total_prompt, _eval_prompt, mut next_pos, pending_prefill) = lm
        .model
        .submit_prefill_metal_sample_ckpt(
            &mut lm.state,
            prompt_tokens,
            prompt.as_bytes(),
            sys_tok_len,
            sys_bytes,
            turn_tok_len,
            turn_bytes,
            sp0,
        )
        .map_err(GenError::Engine)?;
    sync_cached_bytes_after_prefill(
        &lm.model.tokenizer,
        &mut lm.state,
        prompt,
        total_prompt,
        raw_prompt_len,
    );

    let max_steps = params
        .max_tokens
        .min(lm.model.cfg.max_seq_len.saturating_sub(next_pos));
    let use_mtp = lm.model.has_mtp();
    let lookup_limit = lm.model.lookup_limit();
    let use_pld = !use_mtp
        && lookup_limit > 0
        && (params.temperature <= 1e-5 || lm.model.supports_zero_cost_spec_verify())
        && std::env::var("NANOLLAMA_NO_PLD").is_err();
    let mut pl = if use_pld {
        Some(PromptLookup::new(&prompt_tokens[..total_prompt])
            .with_long_matches(lm.model.prefer_long_matches())
            .with_cycles(params.temperature <= 1e-5 && lookup_limit > 5
                && (lm.model.cfg.arch != "gemma4" || lm.model.cfg.n_embd > 2560)))
    } else {
        None
    };
    let mut recent_pld: Vec<u32> = if use_pld || use_mtp {
        let start = total_prompt.saturating_sub(64);
        prompt_tokens[start..total_prompt].to_vec()
    } else {
        Vec::new()
    };
    let mut draft = Vec::with_capacity(16);
    let mut batch_toks = Vec::with_capacity(16);
    let mut loop_det = LoopDetector::new();

    // Zero-bubble 2-deep GPU chaining: enqueue token 1 while prefill is still finishing on GPU!
    // Exception: if a large (>= 64 MB, cap > 8) prefill workspace was allocated, wait for
    // `pending_prefill` FIRST, release the multi-hundred-MB prefill scratch down to tiny SLC-hot
    // `cap = 8` decode buffers (zero in-flight GPU buffers -> 100% safe!), then launch token 1!
    let shrink_prefill = lm.state.has_large_prefill_scratch();
    let (mut next_tok, prompt_eval_ns, mut pending_next) = if shrink_prefill {
        let tok0 = lm
            .model
            .finish_metal_greedy(&lm.state, pending_prefill)
            .map_err(GenError::Engine)?;
        let pe_ns = t_prefill.elapsed().as_nanos() as u64;
        lm.model.release_prefill_scratch(&mut lm.state);
        let pn = if !use_mtp
            && max_steps > 1
            && next_pos < lm.model.cfg.max_seq_len
            && !lm.model.tokenizer.is_stop_token(tok0)
        {
            let sp1 = lm
                .model
                .make_gpu_sample_params(params, 1, sampler.next_gpu_seed());
            let p1 = lm
                .model
                .submit_chained_metal_sample(&mut lm.state, 0, next_pos, sp1)
                .map_err(GenError::Engine)?;
            next_pos += 1;
            Some(p1)
        } else {
            None
        };
        (tok0, pe_ns, pn)
    } else {
        let pn = if !use_mtp && max_steps > 1 && next_pos < lm.model.cfg.max_seq_len {
            let sp1 = lm
                .model
                .make_gpu_sample_params(params, 1, sampler.next_gpu_seed());
            let p1 = lm
                .model
                .submit_chained_metal_sample(&mut lm.state, 0, next_pos, sp1)
                .map_err(GenError::Engine)?;
            next_pos += 1;
            Some(p1)
        } else {
            None
        };
        let tok0 = lm
            .model
            .finish_metal_greedy(&lm.state, pending_prefill)
            .map_err(GenError::Engine)?;
        let pe_ns = t_prefill.elapsed().as_nanos() as u64;
        (tok0, pe_ns, pn)
    };
    let mut next_out_slot = 2usize;

    let t_eval = Instant::now();
    let mut eval_tokens = 0usize;
    let mut done_reason = "length";

    while eval_tokens < max_steps {
        eval_tokens += 1;

        if lm.model.tokenizer.is_stop_token(next_tok) {
            if let Some(pn) = pending_next.take() {
                if lm.model.finish_metal_greedy(&lm.state, pn).is_ok() {
                    record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);
                } else {
                    lm.state.invalidate_live_cache();
                }
            }
            done_reason = "stop";
            break;
        }
        if loop_det.push_and_check(next_tok) {
            if let Some(pn) = pending_next.take() {
                let _ = lm.model.finish_metal_greedy(&lm.state, pn);
            }
            lm.state.invalidate_live_cache();
            done_reason = "length";
            break;
        }
        if gen_cancel_requested() {
            if let Some(pn) = pending_next.take() {
                let _ = lm.model.finish_metal_greedy(&lm.state, pn);
            }
            lm.state.invalidate_live_cache();
            done_reason = "cancelled";
            break;
        }
        if (eval_tokens & 15) == 0 && crate::sys::fd_peer_closed(peer_fd) {
            if let Some(pn) = pending_next.take() {
                let _ = lm.model.finish_metal_greedy(&lm.state, pn);
            }
            lm.state.invalidate_live_cache();
            return Err(GenError::Io(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "client disconnected",
            )));
        }

        if let Some(ref mut p_lu) = pl {
            p_lu.push(next_tok);
        }
        if use_pld || use_mtp {
            recent_pld.push(next_tok);
            if recent_pld.len() > 256 {
                recent_pld.drain(..192);
            }
        }

        if pending_next.is_some() {
            record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);

            // If Prompt-Lookup sees a matching n-gram span (min 2 draft tokens => T>=3 register-resident GEMM!),
            // pause queueing `pending_after` so we enter a zero-waste verify burst cleanly!
            // Under stochastic temp > 0.3, skip noisy 2-gram fallbacks to avoid pipeline-drain thrashing.
            let allow_pld_2gram = params.temperature <= 0.3;
            let want_pld_next = pl
                .as_ref()
                .is_some_and(|p_lu| {
                    p_lu.propose_with_2gram(p_lu.max_k().min(lookup_limit), 2, allow_pld_2gram, &mut draft)
                })
                && eval_tokens + 2 < max_steps
                && next_pos + 3 <= lm.model.cfg.max_seq_len;

            let pending_after = if !want_pld_next
                && eval_tokens + 1 < max_steps
                && next_pos < lm.model.cfg.max_seq_len
            {
                let out_slot = next_out_slot;
                next_out_slot += 1;
                let sp = lm
                    .model
                    .make_gpu_sample_params(params, out_slot, sampler.next_gpu_seed());
                let pa = lm
                    .model
                    .submit_chained_metal_sample(
                        &mut lm.state,
                        pending_next.as_ref().unwrap().out_slot(),
                        next_pos,
                        sp,
                    )
                    .map_err(GenError::Engine)?;
                next_pos += 1;
                Some(pa)
            } else {
                None
            };

            let stopped = match on_token(&lm.model.tokenizer, next_tok) {
                Ok(s) => s,
                Err(io_err) => {
                    if let Some(pn) = pending_next.take() {
                        let _ = lm.model.finish_metal_greedy(&lm.state, pn);
                    }
                    if let Some(pa) = pending_after {
                        let _ = lm.model.finish_metal_greedy(&lm.state, pa);
                    }
                    lm.state.invalidate_live_cache();
                    return Err(GenError::Io(io_err));
                }
            };
            if stopped {
                if let Some(pn) = pending_next.take() {
                    let _ = lm.model.finish_metal_greedy(&lm.state, pn);
                }
                if let Some(pa) = pending_after {
                    let _ = lm.model.finish_metal_greedy(&lm.state, pa);
                }
                lm.state.note_kv_written(next_pos);
                // Pure-KV transformers (e.g. Gemma-4 stopping on `<|tool_response>`) preserve valid live KV prefix!
                if lm.model.has_recurrent_state() {
                    lm.state.invalidate_live_cache();
                }
                done_reason = "stop";
                break;
            }

            let pn = pending_next.take().unwrap();
            next_tok = lm
                .model
                .finish_metal_greedy(&lm.state, pn)
                .map_err(GenError::Engine)?;
            pending_next = pending_after;
        } else {
            // No in-flight GPU work: emit `next_tok`, then either run PLD verify burst or resume 2-deep chaining!
            match on_token(&lm.model.tokenizer, next_tok) {
                Ok(true) => {
                    done_reason = "stop";
                    break;
                }
                Ok(false) => {}
                Err(io_err) => return Err(GenError::Io(io_err)),
            }

            if eval_tokens >= max_steps || next_pos >= lm.model.cfg.max_seq_len {
                break;
            }

            if use_mtp {
                let rem_steps = max_steps - eval_tokens;
                let rem_ctx = lm.model.cfg.max_seq_len.saturating_sub(next_pos + 1);
                let k_draft = lm
                    .model
                    .mtp_k_for_temperature(params.temperature)
                    .min(rem_steps.saturating_sub(1))
                    .min(rem_ctx);
                if k_draft >= 1 {
                    let (accepted, bonus_tok) = lm
                        .model
                        .mtp_draft_and_verify(
                            &mut lm.state,
                            next_tok,
                            next_pos,
                            k_draft,
                            &mut sampler,
                            &mut recent_pld,
                            params,
                        )
                        .map_err(GenError::Engine)?;
                    record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);
                    next_pos += 1;

                    let mut stopped_in_draft = false;
                    for (di, &dtok) in accepted.iter().enumerate() {
                        record_cached_token(&lm.model.tokenizer, &mut lm.state, dtok);
                        next_pos += 1;
                        eval_tokens += 1;
                        if lm.model.tokenizer.is_stop_token(dtok) {
                            lm.model
                                .adjust_mtp_reconcile_for_stop(&mut lm.state, di + 1, k_draft);
                            done_reason = "stop";
                            stopped_in_draft = true;
                            break;
                        }
                        if loop_det.push_and_check(dtok) {
                            lm.model
                                .adjust_mtp_reconcile_for_stop(&mut lm.state, di + 1, k_draft);
                            done_reason = "length";
                            stopped_in_draft = true;
                            break;
                        }
                        match on_token(&lm.model.tokenizer, dtok) {
                            Ok(true) => {
                                lm.model
                                    .adjust_mtp_reconcile_for_stop(&mut lm.state, di + 1, k_draft);
                                done_reason = "stop";
                                stopped_in_draft = true;
                                break;
                            }
                            Ok(false) => {}
                            Err(io_err) => {
                                lm.state.invalidate_live_cache();
                                return Err(GenError::Io(io_err));
                            }
                        }
                    }
                    if stopped_in_draft {
                        break;
                    }
                    next_tok = bonus_tok;
                    continue;
                }

                // Final single token (rem_steps == 1 or at context tail)
                lm.model.seed_metal_recent_ring(&mut lm.state, &recent_pld);
                let s_cur = next_out_slot;
                next_out_slot += 1;
                let sp_cur = lm
                    .model
                    .make_gpu_sample_params(params, s_cur, sampler.next_gpu_seed());
                let p_cur = lm
                    .model
                    .submit_token_metal_sample(&mut lm.state, next_tok, next_pos, sp_cur)
                    .map_err(GenError::Engine)?;
                record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);
                next_pos += 1;
                next_tok = lm
                    .model
                    .finish_metal_greedy(&lm.state, p_cur)
                    .map_err(GenError::Engine)?;
                continue;
            }

            if let Some(ref mut p_lu) = pl {
                let rem_steps = max_steps - eval_tokens;
                let rem_ctx = lm.model.cfg.max_seq_len.saturating_sub(next_pos + 1);
                let max_k = p_lu.max_k().min(lookup_limit)
                    .min(rem_steps.saturating_sub(1)).min(rem_ctx);
                let allow_pld_2gram = params.temperature <= 0.3;
                if max_k >= 2 && p_lu.propose_with_2gram(max_k, 2, allow_pld_2gram, &mut draft) {
                    batch_toks.clear();
                    batch_toks.push(next_tok);
                    batch_toks.extend_from_slice(&draft);
                    let (n_acc, bonus_tok) = lm
                        .model
                        .verify_speculative_batch(
                            &mut lm.state,
                            &batch_toks,
                            next_pos,
                            &mut sampler,
                            &draft,
                            &mut recent_pld,
                            params,
                        )
                        .map_err(GenError::Engine)?;
                    lm.state.note_kv_written(next_pos + batch_toks.len());
                    p_lu.record_outcome(n_acc);
                    record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);
                    next_pos += 1;

                    let mut stopped_in_draft = false;
                    for &dtok in &draft[..n_acc] {
                        record_cached_token(&lm.model.tokenizer, &mut lm.state, dtok);
                        next_pos += 1;
                        eval_tokens += 1;
                        if lm.model.tokenizer.is_stop_token(dtok) {
                            done_reason = "stop";
                            stopped_in_draft = true;
                            break;
                        }
                        if loop_det.push_and_check(dtok) {
                            if lm.model.has_recurrent_state() {
                                lm.state.invalidate_live_cache();
                            }
                            done_reason = "length";
                            stopped_in_draft = true;
                            break;
                        }
                        p_lu.push(dtok);
                        match on_token(&lm.model.tokenizer, dtok) {
                            Ok(true) => {
                                if lm.model.has_recurrent_state() {
                                    lm.state.invalidate_live_cache();
                                }
                                done_reason = "stop";
                                stopped_in_draft = true;
                                break;
                            }
                            Ok(false) => {}
                            Err(io_err) => {
                                lm.state.invalidate_live_cache();
                                return Err(GenError::Io(io_err));
                            }
                        }
                    }
                    if stopped_in_draft {
                        if lm.model.has_recurrent_state() {
                            lm.state.invalidate_live_cache();
                        }
                        break;
                    }
                    next_tok = bonus_tok;
                    continue;
                }

                // Exit PLD burst -> re-sync GPU recent_ring and resume zero-bubble 2-deep chaining!
                lm.model.seed_metal_recent_ring(&mut lm.state, &recent_pld);
                let s_cur = next_out_slot;
                next_out_slot += 1;
                let sp_cur = lm
                    .model
                    .make_gpu_sample_params(params, s_cur, sampler.next_gpu_seed());
                let p_cur = lm
                    .model
                    .submit_token_metal_sample(&mut lm.state, next_tok, next_pos, sp_cur)
                    .map_err(GenError::Engine)?;
                record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);
                next_pos += 1;

                if eval_tokens + 1 < max_steps && next_pos < lm.model.cfg.max_seq_len {
                    let s_nxt = next_out_slot;
                    next_out_slot += 1;
                    let sp_nxt = lm
                        .model
                        .make_gpu_sample_params(params, s_nxt, sampler.next_gpu_seed());
                    let p_nxt = lm
                        .model
                        .submit_chained_metal_sample(&mut lm.state, s_cur, next_pos, sp_nxt)
                        .map_err(GenError::Engine)?;
                    next_pos += 1;
                    pending_next = Some(p_nxt);
                }
                next_tok = lm
                    .model
                    .finish_metal_greedy(&lm.state, p_cur)
                    .map_err(GenError::Engine)?;
            } else {
                break;
            }
        }
    }

    let eval_ns = t_eval.elapsed().as_nanos() as u64;
    Ok((total_prompt, eval_tokens, prompt_eval_ns, eval_ns, done_reason))
}

#[allow(clippy::too_many_arguments)]
fn run_generation_inner<F>(
    eng: &mut Engine,
    prompt: &str,
    sys_bytes: usize,
    turn_bytes: usize,
    params: &SamplingParams,
    stream: bool,
    content_type: &str,
    w: &mut TcpStream,
    format_chunk: F,
) -> Result<GenStats, GenError>
where
    F: Fn(&str) -> String,
{
    let pool = &eng.pool;
    let lm = eng
        .loaded
        .as_mut()
        .ok_or_else(|| GenError::Engine("no model loaded".into()))?;
    if lm.model.decision.as_ref().is_some_and(|d| !d.is_causal) {
        return Err(GenError::Engine(
            "non-causal bidirectional decision model does not support autoregressive generation; use POST /v1/systemone".into(),
        ));
    }
    let (prompt_tokens, sys_tok_len, turn_tok_len) =
        prepare_prompt_tokens(lm, prompt, sys_bytes, turn_bytes)?;

    if stream {
        send_chunked_headers(w, content_type).map_err(GenError::Io)?;
    }

    #[cfg(target_os = "macos")]
    let use_metal_sample = lm.model.has_metal_sample()
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0;
    #[cfg(not(target_os = "macos"))]
    let use_metal_sample = false;

    let mut decoder = StreamDecoder::new(lm.model.tokenizer.kind);
    let mut stop_det = StopDetector::new(&params.stop);
    let mut full_text = String::new();

    let (total_prompt, eval_tokens, prompt_eval_ns, eval_ns, done_reason) = if use_metal_sample {
        #[cfg(target_os = "macos")]
        {
            let peer_fd = crate::sys::stream_peer_fd(w);
            let (total_prompt, eval_tokens, prompt_eval_ns, eval_ns, done_reason) =
                run_metal_sample_loop(
                    lm,
                    prompt,
                    &prompt_tokens,
                    sys_tok_len,
                    sys_bytes,
                    turn_tok_len,
                    turn_bytes,
                    params,
                    peer_fd,
                    |tok, next_tok| {
                        let piece = decoder.push_token(tok, next_tok);
                        if !piece.is_empty() {
                            let (safe, stopped) = stop_det.push(&piece);
                            if !safe.is_empty() {
                                if stream {
                                    let frame = format_chunk(&safe);
                                    write_chunk(w, frame.as_bytes())?;
                                } else {
                                    full_text.push_str(&safe);
                                }
                            }
                            if stopped {
                                return Ok(true);
                            }
                        }
                        Ok(false)
                    },
                )?;

            let tail = format!("{}{}", decoder.flush(), stop_det.flush());
            if !tail.is_empty() {
                if stream {
                    let frame = format_chunk(&tail);
                    write_chunk(w, frame.as_bytes()).map_err(GenError::Io)?;
                } else {
                    full_text.push_str(&tail);
                }
            }
            (total_prompt, eval_tokens, prompt_eval_ns, eval_ns, done_reason)
        }
        #[cfg(not(target_os = "macos"))]
        unreachable!()
    } else {
        let raw_prompt_len = prompt_tokens.len();
        let t_prefill = Instant::now();
        let (total_prompt, _eval_prompt, mut pos) = lm
            .model
            .prefill(&mut lm.state, pool, &prompt_tokens)
            .map_err(GenError::Engine)?;
        sync_cached_bytes_after_prefill(
            &lm.model.tokenizer,
            &mut lm.state,
            prompt,
            total_prompt,
            raw_prompt_len,
        );
        let prompt_eval_ns = t_prefill.elapsed().as_nanos() as u64;

        let mut sampler = Sampler::new(params.seed);
        let mut recent = prompt_tokens;
        let mut loop_det = LoopDetector::new();
        let mut eval_tokens = 0usize;
        let mut done_reason = "length";

        let t_eval = Instant::now();
        let max_steps = params
            .max_tokens
            .min(lm.model.cfg.max_seq_len.saturating_sub(pos));

        let mut ready = None;
        for step in 0..max_steps {
            let next_tok = ready.take().unwrap_or_else(|| sampler.sample(&mut lm.state.logits, &recent, params));
            eval_tokens += 1;

            if lm.model.tokenizer.is_stop_token(next_tok) {
                done_reason = "stop";
                break;
            }
            if loop_det.push_and_check(next_tok) {
                done_reason = "length";
                break;
            }
            if gen_cancel_requested() {
                lm.state.invalidate_live_cache();
                done_reason = "cancelled";
                break;
            }
            if (eval_tokens & 15) == 0 && crate::sys::tcp_peer_closed(w) {
                return Err(GenError::Io(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "client disconnected",
                )));
            }

            let piece = decoder.push_token(&lm.model.tokenizer, next_tok);
            if !piece.is_empty() {
                let (safe, stopped) = stop_det.push(&piece);
                if !safe.is_empty() {
                    if stream {
                        let frame = format_chunk(&safe);
                        write_chunk(w, frame.as_bytes()).map_err(GenError::Io)?;
                    } else {
                        full_text.push_str(&safe);
                    }
                }
                if stopped {
                    done_reason = "stop";
                    break;
                }
            }

            recent.push(next_tok);
            if step + 1 < max_steps && pos < lm.model.cfg.max_seq_len {
                ready = lm.model.advance_generation(
                    &mut lm.state, pool, next_tok, pos, max_steps - step - 1,
                    &mut sampler, &recent, params,
                )
                    .map_err(GenError::Engine)?;
                record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);
                pos += 1;
            }
        }

        lm.model.report_glimmer(&lm.state);
        let tail = format!("{}{}", decoder.flush(), stop_det.flush());
        if !tail.is_empty() {
            if stream {
                let frame = format_chunk(&tail);
                write_chunk(w, frame.as_bytes()).map_err(GenError::Io)?;
            } else {
                full_text.push_str(&tail);
            }
        }

        let eval_ns = t_eval.elapsed().as_nanos() as u64;
        (total_prompt, eval_tokens, prompt_eval_ns, eval_ns, done_reason)
    };
    let tps = if eval_ns > 0 {
        (eval_tokens as f64) / (eval_ns as f64 / 1e9)
    } else {
        0.0
    };
    eng.requests_served += 1;
    eng.prompt_tokens_total += total_prompt as u64;
    eng.gen_tokens_total += eval_tokens as u64;
    eng.last_decode_tps = tps;
    eng.sync_snap();

    Ok(GenStats {
        full_text,
        prompt_tokens: total_prompt,
        eval_tokens,
        prompt_eval_ns,
        eval_ns,
        done_reason,
    })
}

struct InklingChatStats {
    full_text: String,
    full_reasoning: String,
    tool_calls: Vec<ChatToolCall>,
    prompt_tokens: usize,
    eval_tokens: usize,
    done_reason: &'static str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InklingPhase {
    Between,
    Header,
    Thinking,
    Text,
    ToolJson,
}

enum ToolStreamState {
    SeekingArgs,
    StreamingArgs {
        idx: usize,
        call_id: String,
        fn_name: String,
        depth: usize,
        in_str: bool,
        escaped: bool,
        args_buf: String,
    },
    Done,
}

/// Scan an incomplete Inkling-2 tool wrapper JSON object (`{"name":"...","args":{...}}`)
/// for the opening `{` byte offset of the `"args"` (or `"arguments"`) object.
/// Returns `Some((parsed_name, open_brace_offset))` as soon as `{` is received.
fn find_wrapper_args_start(buf: &str) -> Option<(Option<String>, usize)> {
    let b = buf.as_bytes();
    let n = b.len();
    let skip_ws = |mut i: usize| -> usize {
        while i < n && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
        }
        i
    };
    let scan_str = |start: usize| -> Option<(usize, String)> {
        if start >= n || b[start] != b'"' {
            return None;
        }
        let mut i = start + 1;
        while i < n {
            match b[i] {
                b'\\' => i += 2,
                b'"' => {
                    let end = i + 1;
                    let val = JsonValue::parse(&buf[start..end])
                        .ok()
                        .and_then(|v| v.as_str().map(str::to_string))?;
                    return Some((end, val));
                }
                _ => i += 1,
            }
        }
        None
    };

    let mut i = skip_ws(0);
    if i >= n || b[i] != b'{' {
        return None;
    }
    i += 1;
    let mut found_name: Option<String> = None;

    loop {
        i = skip_ws(i);
        if i >= n || b[i] == b'}' {
            return None;
        }
        let (after_key, key) = scan_str(i)?;
        i = skip_ws(after_key);
        if i >= n || b[i] != b':' {
            return None;
        }
        i = skip_ws(i + 1);
        if i >= n {
            return None;
        }
        if key == "args" || key == "arguments" {
            if b[i] == b'{' {
                return Some((found_name, i));
            }
            return None;
        }
        if key == "name" {
            let (after_val, name_val) = scan_str(i)?;
            found_name = Some(name_val);
            i = skip_ws(after_val);
        } else {
            match b[i] {
                b'"' => {
                    let (after_val, _) = scan_str(i)?;
                    i = skip_ws(after_val);
                }
                b'{' | b'[' => {
                    let mut depth = 0usize;
                    let mut in_s = false;
                    let mut esc = false;
                    while i < n {
                        let c = b[i];
                        if esc {
                            esc = false;
                        } else if in_s {
                            if c == b'\\' {
                                esc = true;
                            } else if c == b'"' {
                                in_s = false;
                            }
                        } else {
                            match c {
                                b'"' => in_s = true,
                                b'{' | b'[' => depth += 1,
                                b'}' | b']' => {
                                    depth -= 1;
                                    if depth == 0 {
                                        i += 1;
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                        i += 1;
                    }
                    if depth != 0 {
                        return None;
                    }
                    i = skip_ws(i);
                }
                _ => {
                    while i < n && !matches!(b[i], b',' | b'}' | b' ' | b'\t' | b'\n' | b'\r') {
                        i += 1;
                    }
                    if i >= n {
                        return None;
                    }
                    i = skip_ws(i);
                }
            }
        }
        if i >= n || b[i] != b',' {
            return None;
        }
        i += 1;
    }
}

/// Scan `slice` inside a JSON object tracking brace depth and string/escape state.
/// Returns `(bytes_consumed, closed)` where `closed == true` when depth drops back to 0.
fn scan_args_chunk(
    slice: &str,
    depth: &mut usize,
    in_str: &mut bool,
    escaped: &mut bool,
) -> (usize, bool) {
    for (idx, &c) in slice.as_bytes().iter().enumerate() {
        if *escaped {
            *escaped = false;
        } else if *in_str {
            if c == b'\\' {
                *escaped = true;
            } else if c == b'"' {
                *in_str = false;
            }
        } else {
            match c {
                b'"' => *in_str = true,
                b'{' => *depth += 1,
                b'}' => {
                    *depth = depth.saturating_sub(1);
                    if *depth == 0 {
                        return (idx + 1, true);
                    }
                }
                _ => {}
            }
        }
    }
    (slice.len(), false)
}

struct InklingChatStream<'a> {
    tok_msg_model: Option<u32>,
    tok_thinking: Option<u32>,
    tok_text: Option<u32>,
    tok_tool_json: Option<u32>,
    tok_tool_text: Option<u32>,
    tok_end_msg: Option<u32>,
    phase: InklingPhase,
    decoder: StreamDecoder,
    stop_det: StopDetector,
    header_buf: String,
    tool_buf: String,
    tool_state: ToolStreamState,
    full_text: String,
    full_reasoning: String,
    tool_calls: Vec<ChatToolCall>,
    stream: bool,
    sent_role: bool,
    tool_ticks: usize,
    id: &'a str,
    created: u64,
    model_name: &'a str,
}

impl<'a> InklingChatStream<'a> {
    fn new(
        tok: &Tokenizer,
        stop: &[String],
        stream: bool,
        id: &'a str,
        created: u64,
        model_name: &'a str,
    ) -> Self {
        Self {
            tok_msg_model: tok.token_id("<|message_model|>"),
            tok_thinking: tok.token_id("<|content_thinking|>"),
            tok_text: tok.token_id("<|content_text|>"),
            tok_tool_json: tok.token_id("<|content_invoke_tool_json|>"),
            tok_tool_text: tok.token_id("<|content_invoke_tool_text|>"),
            tok_end_msg: tok.token_id("<|end_message|>"),
            phase: InklingPhase::Between,
            decoder: StreamDecoder::new(tok.kind),
            stop_det: StopDetector::new(stop),
            header_buf: String::new(),
            tool_buf: String::new(),
            tool_state: ToolStreamState::SeekingArgs,
            full_text: String::new(),
            full_reasoning: String::new(),
            tool_calls: Vec::new(),
            stream,
            sent_role: false,
            tool_ticks: 0,
            id,
            created,
            model_name,
        }
    }

    #[inline]
    fn maybe_emit_keepalive<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        self.tool_ticks += 1;
        if self.stream && (self.tool_ticks & 15) == 0 {
            write_chunk(w, b": keepalive\n\n")?;
        }
        Ok(())
    }

    fn emit_delta_str<W: Write + ?Sized>(&mut self, w: &mut W, field: &str, text: &str) -> io::Result<()> {
        if text.is_empty() || !self.stream {
            return Ok(());
        }
        let mut jw = JsonWriter::with_capacity(200 + text.len());
        jw.begin_obj();
        jw.kv_str("id", self.id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", self.created);
        jw.kv_str("model", self.model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        if !self.sent_role {
            jw.kv_str("role", "assistant");
            self.sent_role = true;
        }
        jw.kv_str(field, text);
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let frame = format!("data: {}\n\n", jw.finish());
        write_chunk(w, frame.as_bytes())
    }

    fn emit_tool_call_start<W: Write + ?Sized>(
        &mut self,
        w: &mut W,
        idx: usize,
        call_id: &str,
        fn_name: &str,
        args_chunk: &str,
    ) -> io::Result<()> {
        if !self.stream {
            return Ok(());
        }
        let mut jw = JsonWriter::with_capacity(256 + fn_name.len() + args_chunk.len());
        jw.begin_obj();
        jw.kv_str("id", self.id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", self.created);
        jw.kv_str("model", self.model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        if !self.sent_role {
            jw.kv_str("role", "assistant");
            self.sent_role = true;
        }
        jw.key("tool_calls");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", idx as u64);
        jw.kv_str("id", call_id);
        jw.kv_str("type", "function");
        jw.key("function");
        jw.begin_obj();
        jw.kv_str("name", fn_name);
        jw.kv_str("arguments", args_chunk);
        jw.end_obj();
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let frame = format!("data: {}\n\n", jw.finish());
        write_chunk(w, frame.as_bytes())
    }

    fn emit_tool_call_args_delta<W: Write + ?Sized>(
        &mut self,
        w: &mut W,
        idx: usize,
        args_chunk: &str,
    ) -> io::Result<()> {
        if args_chunk.is_empty() || !self.stream {
            return Ok(());
        }
        let mut jw = JsonWriter::with_capacity(200 + args_chunk.len());
        jw.begin_obj();
        jw.kv_str("id", self.id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", self.created);
        jw.kv_str("model", self.model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        jw.key("tool_calls");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", idx as u64);
        jw.key("function");
        jw.begin_obj();
        jw.kv_str("arguments", args_chunk);
        jw.end_obj();
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let frame = format!("data: {}\n\n", jw.finish());
        write_chunk(w, frame.as_bytes())
    }

    fn push_tool_piece<W: Write + ?Sized>(&mut self, w: &mut W, piece: &str) -> io::Result<()> {
        if piece.is_empty() {
            return Ok(());
        }
        match &mut self.tool_state {
            ToolStreamState::Done => Ok(()),
            ToolStreamState::SeekingArgs => {
                self.tool_buf.push_str(piece);
                if let Some((parsed_name, brace_off)) = find_wrapper_args_start(&self.tool_buf) {
                    let fn_name = parsed_name
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            let h = self.header_buf.trim();
                            if h.is_empty() {
                                None
                            } else {
                                Some(h.to_string())
                            }
                        });
                    if let Some(fn_name) = fn_name {
                        let idx = self.tool_calls.len();
                        let call_id = format!("call_{}_{}", self.created, idx);
                        let initial = self.tool_buf[brace_off..].to_string();
                        let mut depth = 0usize;
                        let mut in_str = false;
                        let mut escaped = false;
                        let (consumed, closed) =
                            scan_args_chunk(&initial, &mut depth, &mut in_str, &mut escaped);
                        let arg_slice = &initial[..consumed];
                        self.emit_tool_call_start(w, idx, &call_id, &fn_name, arg_slice)?;
                        if closed {
                            self.tool_calls.push(ChatToolCall {
                                id: call_id,
                                name: fn_name,
                                arguments_json: arg_slice.to_string(),
                            });
                            self.tool_state = ToolStreamState::Done;
                        } else {
                            self.tool_state = ToolStreamState::StreamingArgs {
                                idx,
                                call_id,
                                fn_name,
                                depth,
                                in_str,
                                escaped,
                                args_buf: arg_slice.to_string(),
                            };
                        }
                    } else {
                        self.maybe_emit_keepalive(w)?;
                    }
                } else {
                    self.maybe_emit_keepalive(w)?;
                }
                Ok(())
            }
            ToolStreamState::StreamingArgs {
                idx,
                depth,
                in_str,
                escaped,
                args_buf,
                ..
            } => {
                let idx_val = *idx;
                let (consumed, closed) = scan_args_chunk(piece, depth, in_str, escaped);
                let arg_slice = &piece[..consumed];
                args_buf.push_str(arg_slice);
                self.emit_tool_call_args_delta(w, idx_val, arg_slice)?;
                if closed {
                    let prev = std::mem::replace(&mut self.tool_state, ToolStreamState::Done);
                    if let ToolStreamState::StreamingArgs {
                        call_id,
                        fn_name,
                        args_buf,
                        ..
                    } = prev
                    {
                        self.tool_calls.push(ChatToolCall {
                            id: call_id,
                            name: fn_name,
                            arguments_json: args_buf,
                        });
                    } else {
                        self.maybe_emit_keepalive(w)?;
                    }
                } else {
                    self.maybe_emit_keepalive(w)?;
                }
                Ok(())
            }
        }
    }

    fn finalize_tool_call<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        let rem = self.decoder.flush();
        if !rem.is_empty() {
            self.push_tool_piece(w, &rem)?;
        }
        let state = std::mem::replace(&mut self.tool_state, ToolStreamState::SeekingArgs);
        match state {
            ToolStreamState::Done => {}
            ToolStreamState::StreamingArgs {
                call_id,
                fn_name,
                args_buf,
                ..
            } => {
                // Truncated mid-args (e.g. max_tokens): record already-streamed partial tool call.
                self.tool_calls.push(ChatToolCall {
                    id: call_id,
                    name: fn_name,
                    arguments_json: args_buf,
                });
            }
            ToolStreamState::SeekingArgs => {
                let raw = self.tool_buf.trim();
                let fallback_name = self.header_buf.trim().to_string();
                if !raw.is_empty() || !fallback_name.is_empty() {
                    let (fn_name, args_json) = match JsonValue::parse(raw) {
                        Ok(parsed) => {
                            let name = parsed
                                .get_str("name")
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| fallback_name.clone());
                            let args = if let Some(a) =
                                parsed.get("args").or_else(|| parsed.get("arguments"))
                            {
                                match a {
                                    JsonValue::Str(s) => s.clone(),
                                    other => other.to_canonical_json(false),
                                }
                            } else if !fallback_name.is_empty()
                                && matches!(parsed, JsonValue::Object(_))
                            {
                                parsed.to_canonical_json(false)
                            } else {
                                "{}".to_string()
                            };
                            (name, args)
                        }
                        Err(_) => (
                            fallback_name,
                            if raw.is_empty() {
                                "{}".to_string()
                            } else {
                                raw.to_string()
                            },
                        ),
                    };
                    if !fn_name.is_empty() {
                        let idx = self.tool_calls.len();
                        let tc = ChatToolCall {
                            id: format!("call_{}_{}", self.created, idx),
                            name: fn_name,
                            arguments_json: args_json,
                        };
                        self.emit_tool_call_start(w, idx, &tc.id, &tc.name, &tc.arguments_json)?;
                        self.tool_calls.push(tc);
                    }
                }
            }
        }
        self.tool_buf.clear();
        self.header_buf.clear();
        Ok(())
    }

    fn flush_current_phase<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        match self.phase {
            InklingPhase::Thinking => {
                let rem = self.decoder.flush();
                if !rem.is_empty() {
                    self.full_reasoning.push_str(&rem);
                    self.emit_delta_str(w, "reasoning_content", &rem)?;
                }
            }
            InklingPhase::Text => {
                let tail = format!("{}{}", self.decoder.flush(), self.stop_det.flush());
                if !tail.is_empty() {
                    self.full_text.push_str(&tail);
                    self.emit_delta_str(w, "content", &tail)?;
                }
            }
            InklingPhase::ToolJson => {
                self.finalize_tool_call(w)?;
            }
            InklingPhase::Header => {
                let rem = self.decoder.flush();
                self.header_buf.push_str(&rem);
            }
            InklingPhase::Between => {
                let _ = self.decoder.flush();
            }
        }
        Ok(())
    }

    /// Process one generated token ID. Returns `Ok(true)` if a user stop sequence was triggered.
    fn push_token<W: Write + ?Sized>(
        &mut self,
        tok: &Tokenizer,
        tok_id: u32,
        w: &mut W,
    ) -> io::Result<bool> {
        if Some(tok_id) == self.tok_msg_model {
            self.flush_current_phase(w)?;
            self.header_buf.clear();
            self.tool_buf.clear();
            self.tool_state = ToolStreamState::SeekingArgs;
            self.phase = InklingPhase::Header;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_thinking {
            if self.phase != InklingPhase::Header {
                self.flush_current_phase(w)?;
            } else {
                let _ = self.decoder.flush();
                self.header_buf.clear();
            }
            self.phase = InklingPhase::Thinking;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_text {
            if self.phase != InklingPhase::Header {
                self.flush_current_phase(w)?;
            } else {
                let _ = self.decoder.flush();
                self.header_buf.clear();
            }
            self.phase = InklingPhase::Text;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_tool_json || Some(tok_id) == self.tok_tool_text {
            if self.phase == InklingPhase::Header {
                let rem = self.decoder.flush();
                self.header_buf.push_str(&rem);
            } else {
                self.flush_current_phase(w)?;
            }
            self.tool_buf.clear();
            self.tool_state = ToolStreamState::SeekingArgs;
            self.phase = InklingPhase::ToolJson;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_end_msg {
            self.flush_current_phase(w)?;
            self.header_buf.clear();
            self.tool_buf.clear();
            self.tool_state = ToolStreamState::SeekingArgs;
            self.phase = InklingPhase::Between;
            return Ok(false);
        }
        if tok.is_control_token(tok_id) {
            return Ok(false);
        }

        let piece = self.decoder.push_token(tok, tok_id);
        if piece.is_empty() {
            return Ok(false);
        }
        match self.phase {
            InklingPhase::Header => {
                self.header_buf.push_str(&piece);
                self.maybe_emit_keepalive(w)?;
            }
            InklingPhase::Thinking => {
                self.full_reasoning.push_str(&piece);
                self.emit_delta_str(w, "reasoning_content", &piece)?;
            }
            InklingPhase::Text | InklingPhase::Between => {
                self.phase = InklingPhase::Text;
                let (safe, stopped) = self.stop_det.push(&piece);
                if !safe.is_empty() {
                    self.full_text.push_str(&safe);
                    self.emit_delta_str(w, "content", &safe)?;
                }
                if stopped {
                    return Ok(true);
                }
            }
            InklingPhase::ToolJson => {
                self.push_tool_piece(w, &piece)?;
            }
        }
        Ok(false)
    }

    fn finish<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        self.flush_current_phase(w)
    }
}

// The tokenizer emits complete control tokens. Keep a partial header or ATEM
// block across calls, and stream text immediately through the common SSE writer.
#[derive(PartialEq)]
enum GlimmerChannel {
    Header,
    Reasoning,
    Visible,
    Tool,
}
struct GlimmerStream<'a> {
    channel: GlimmerChannel,
    recipient: String,
    buf: String,
    tools: &'a [ChatToolSpec],
    tool_ticks: usize,
}
impl<'a> GlimmerStream<'a> {
    fn new(direct: bool, tools: &'a [ChatToolSpec]) -> Self {
        Self {
            recipient: String::new(),
            channel: if direct {
                GlimmerChannel::Visible
            } else {
                GlimmerChannel::Header
            },
            buf: String::new(),
            tools,
            tool_ticks: 0,
        }
    }
    #[inline]
    fn maybe_emit_keepalive<W: Write + ?Sized>(
        &mut self,
        out: &InklingChatStream,
        w: &mut W,
    ) -> io::Result<()> {
        // SSE keepalive prevents undici's 300s UND_ERR_BODY_TIMEOUT on huge write() tool calls.
        self.tool_ticks += 1;
        if out.stream && (self.tool_ticks & 15) == 0 {
            write_chunk(w, b": keepalive\n\n")?;
        }
        Ok(())
    }
    fn push<W: Write + ?Sized>(
        &mut self,
        out: &mut InklingChatStream,
        w: &mut W,
        piece: &str,
    ) -> io::Result<bool> {
        use GlimmerChannel::*;
        match piece {
            "<|start|>" | "<|eom|>" | "<|eot|>" => {
                if self.channel == Visible {
                    let tail = out.stop_det.flush();
                    out.full_text.push_str(&tail);
                    out.emit_delta_str(w, "content", &tail)?;
                }
                if self.channel == Tool && !self.buf.is_empty() {
                    self.emit_tool(out, w)?;
                }
                self.channel = Header;
                self.buf.clear();
                return Ok(piece == "<|eot|>");
            }
            "<|message|>" => {
                let recipient = self
                    .buf
                    .split_whitespace()
                    .find_map(|s| s.strip_prefix("to="));
                self.recipient = recipient.unwrap_or_default().to_owned();
                self.channel = match recipient {
                    Some("self") => Reasoning,
                    Some("user" | "commentary") => Visible,
                    _ => Tool,
                };
                self.buf.clear();
                return Ok(false);
            }
            _ => {}
        }
        match self.channel {
            Header => {
                self.buf.push_str(piece);
                self.maybe_emit_keepalive(out, w)?;
            }
            Reasoning => {
                out.full_reasoning.push_str(piece);
                out.emit_delta_str(w, "reasoning_content", piece)?;
            }
            Visible => {
                let (safe, stop) = out.stop_det.push(piece);
                out.full_text.push_str(&safe);
                out.emit_delta_str(w, "content", &safe)?;
                return Ok(stop);
            }
            Tool => {
                self.buf.push_str(piece);
                if self.buf.trim_end().ends_with("</atem:function_calls>") {
                    self.emit_tool(out, w)?;
                    self.buf.clear();
                } else {
                    self.maybe_emit_keepalive(out, w)?;
                }
            }
        }
        Ok(false)
    }
    fn emit_tool<W: Write + ?Sized>(&self, out: &mut InklingChatStream, w: &mut W) -> io::Result<()> {
        if let Some((name, arguments_json)) =
            crate::glimmer::parse_atem(&self.buf, &self.recipient, self.tools)
        {
            let idx = out.tool_calls.len();
            let id = format!("call_{}_{}", out.created, idx);
            out.emit_tool_call_start(w, idx, &id, &name, &arguments_json)?;
            out.tool_calls.push(ChatToolCall {
                id,
                name,
                arguments_json,
            });
        }
        Ok(())
    }
    fn token<W: Write + ?Sized>(
        &mut self,
        out: &mut InklingChatStream,
        w: &mut W,
        tok: &Tokenizer,
        id: u32,
    ) -> io::Result<bool> {
        let lit = tok.vocab[id as usize].as_str();
        if matches!(lit, "<|message|>" | "<|start|>" | "<|eom|>" | "<|eot|>") {
            let tail = out.decoder.flush();
            if !tail.is_empty() && self.push(out, w, &tail)? {
                return Ok(true);
            }
            self.push(out, w, lit)
        } else {
            let text = out.decoder.push_token(tok, id);
            self.push(out, w, &text)
        }
    }
    fn finish<W: Write + ?Sized>(
        &mut self,
        out: &mut InklingChatStream,
        w: &mut W,
    ) -> io::Result<()> {
        let tail = out.decoder.flush();
        self.push(out, w, &tail)?;
        self.push(out, w, "<|eot|>")?;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_inkling_chat_sse(
    eng: &mut Engine,
    vision: Option<&[f32]>,
    glimmer_tools: Option<&[ChatToolSpec]>,
    prompt: &str,
    sys_bytes: usize,
    turn_bytes: usize,
    params: &SamplingParams,
    stream: bool,
    id: &str,
    created: u64,
    model_name: &str,
    w: &mut TcpStream,
) -> Result<InklingChatStats, GenError> {
    let pool = &eng.pool;
    let lm = eng
        .loaded
        .as_mut()
        .ok_or_else(|| GenError::Engine("no model loaded".into()))?;
    if lm.model.decision.as_ref().is_some_and(|d| !d.is_causal) {
        return Err(GenError::Engine(
            "non-causal bidirectional decision model does not support autoregressive generation; use POST /v1/systemone".into(),
        ));
    }
    let (prompt_tokens, sys_tok_len, turn_tok_len, image_start) =
        prepare_chat_prompt(lm, prompt, sys_bytes, turn_bytes, vision)?;

    if stream {
        send_chunked_headers(w, "text/event-stream").map_err(GenError::Io)?;
    }

    #[cfg(target_os = "macos")]
    let use_metal_sample = lm.model.has_metal_sample()
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0;
    #[cfg(not(target_os = "macos"))]
    let use_metal_sample = false;

    let mut parser = InklingChatStream::new(
        &lm.model.tokenizer,
        &params.stop,
        stream,
        id,
        created,
        model_name,
    );

    let mut glimmer = glimmer_tools.map(|tools|
        GlimmerStream::new(prompt.ends_with("assistant to=user<|message|>"), tools));
    let (total_prompt, eval_tokens, eval_ns, done_reason) = if use_metal_sample {
        #[cfg(target_os = "macos")]
        {
            let peer_fd = crate::sys::stream_peer_fd(w);
            let (total_prompt, eval_tokens, _prompt_ns, eval_ns, done_reason) =
                run_metal_sample_loop(
                    lm,
                    prompt,
                    &prompt_tokens,
                    sys_tok_len,
                    sys_bytes,
                    turn_tok_len,
                    turn_bytes,
                    params,
                    peer_fd,
                    |tok, next_tok| parser.push_token(tok, next_tok, w),
                )?;
            parser.finish(w).map_err(GenError::Io)?;
            (total_prompt, eval_tokens, eval_ns, done_reason)
        }
        #[cfg(not(target_os = "macos"))]
        unreachable!()
    } else {
        let raw_prompt_len = prompt_tokens.len();
        let t_pre = Instant::now();
        let (total_prompt, evaluated, mut pos) = if let Some(rows) = vision {
            #[cfg(target_os = "macos")]
            { lm.model.prefill_image(&mut lm.state, &prompt_tokens, image_start, rows) }
            #[cfg(not(target_os = "macos"))]
            unreachable!()
        } else {
            lm.model.prefill(&mut lm.state, pool, &prompt_tokens)
        }.map_err(GenError::Engine)?;
        if glimmer.is_some() {
            eprintln!("[muse-glimmer] prefill {evaluated}/{total_prompt} tokens, {:.1} tok/s",
                evaluated as f64 / t_pre.elapsed().as_secs_f64());
        }
        sync_cached_bytes_after_prefill(
            &lm.model.tokenizer,
            &mut lm.state,
            prompt,
            total_prompt,
            raw_prompt_len,
        );

        let mut sampler = Sampler::new(params.seed);
        let mut recent = prompt_tokens;
        let mut loop_det = LoopDetector::new();
        let mut eval_tokens = 0usize;
        let mut done_reason = "length";
        let t_eval = Instant::now();
        let max_steps = params
            .max_tokens
            .min(lm.model.cfg.max_seq_len.saturating_sub(pos));

        let trace_glimmer = glimmer.is_some() && std::env::var_os("NANOLLAMA_GLIMMER_TRACE").is_some();
        let mut ready = None;
        for step in 0..max_steps {
            let next_tok = ready.take().unwrap_or_else(|| sampler.sample(&mut lm.state.logits, &recent, params));
            if trace_glimmer { eprintln!("[muse-glimmer] token {next_tok}"); }
            eval_tokens += 1;

            if lm.model.tokenizer.is_stop_token(next_tok) {
                done_reason = "stop";
                break;
            }
            if loop_det.push_and_check(next_tok) {
                done_reason = "length";
                break;
            }
            if gen_cancel_requested() {
                lm.state.invalidate_live_cache();
                done_reason = "cancelled";
                break;
            }
            if (eval_tokens & 15) == 0 && crate::sys::tcp_peer_closed(w) {
                return Err(GenError::Io(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "client disconnected",
                )));
            }

            let stopped = if let Some(g) = &mut glimmer {
                g.token(&mut parser, w, &lm.model.tokenizer, next_tok)
            } else {
                parser.push_token(&lm.model.tokenizer, next_tok, w)
            }.map_err(GenError::Io)?;
            if stopped {
                done_reason = "stop";
                break;
            }

            recent.push(next_tok);
            if step + 1 < max_steps && pos < lm.model.cfg.max_seq_len {
                ready = lm.model.advance_generation(
                    &mut lm.state, pool, next_tok, pos, max_steps - step - 1,
                    &mut sampler, &recent, params,
                )
                    .map_err(GenError::Engine)?;
                record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);
                pos += 1;
            }
        }

        if let Some(g) = &mut glimmer {
            lm.model.report_glimmer(&lm.state);
            g.finish(&mut parser, w).map_err(GenError::Io)?;
            eprintln!("[muse-glimmer] decode {eval_tokens} tokens, {:.1} tok/s",
                eval_tokens as f64 / t_eval.elapsed().as_secs_f64());
        } else {
            parser.finish(w).map_err(GenError::Io)?;
        }
        (total_prompt, eval_tokens, t_eval.elapsed().as_nanos() as u64, done_reason)
    };

    let tps = if eval_ns > 0 {
        (eval_tokens as f64) / (eval_ns as f64 / 1e9)
    } else {
        0.0
    };
    eng.requests_served += 1;
    eng.prompt_tokens_total += total_prompt as u64;
    eng.gen_tokens_total += eval_tokens as u64;
    eng.last_decode_tps = tps;
    eng.sync_snap();

    Ok(InklingChatStats {
        full_text: parser.full_text,
        full_reasoning: parser.full_reasoning,
        tool_calls: parser.tool_calls,
        prompt_tokens: total_prompt,
        eval_tokens,
        done_reason,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChatMlPhase {
    Content,
    Think,
    ToolCall,
    LfmToolCall,
    MiniCpmFuncCall,
}

/// Returns the length of the longest suffix of `s` that is a strict prefix of any tag in `tags`.
fn pending_tag_suffix_len(s: &str, tags: &[&str]) -> usize {
    let mut best = 0usize;
    let b = s.as_bytes();
    for &tag in tags {
        let tb = tag.as_bytes();
        let max_len = (tb.len().saturating_sub(1)).min(b.len());
        for len in (best + 1..=max_len).rev() {
            if b.ends_with(&tb[..len]) {
                best = len;
                break;
            }
        }
    }
    best
}

struct ChatMlStream<'a> {
    phase: ChatMlPhase,
    pending: String,
    tool_buf: String,
    lfm_tool_buf: String,
    tool_buf_ticks: usize,
    tool_state: ToolStreamState,
    enable_minicpm5_fn: bool,
    tool_param_types: Vec<(String, String, String)>,
    full_text: String,
    full_reasoning: String,
    tool_calls: Vec<ChatToolCall>,
    stream: bool,
    sent_role: bool,
    trim_next_content_nl: bool,
    id: &'a str,
    created: u64,
    model_name: &'a str,
}

impl<'a> ChatMlStream<'a> {
    fn new(stream: bool, id: &'a str, created: u64, model_name: &'a str) -> Self {
        Self {
            phase: ChatMlPhase::Content,
            pending: String::new(),
            tool_buf: String::new(),
            lfm_tool_buf: String::new(),
            tool_buf_ticks: 0,
            tool_state: ToolStreamState::SeekingArgs,
            enable_minicpm5_fn: false,
            tool_param_types: Vec::new(),
            full_text: String::new(),
            full_reasoning: String::new(),
            tool_calls: Vec::new(),
            stream,
            sent_role: false,
            trim_next_content_nl: false,
            id,
            created,
            model_name,
        }
    }

    fn with_tool_specs(mut self, tools: &[ChatToolSpec], enable_minicpm5_fn: bool) -> Self {
        self.enable_minicpm5_fn = enable_minicpm5_fn;
        self.tool_param_types = extract_tool_param_types(tools);
        self
    }

    #[inline]
    fn maybe_emit_keepalive<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        self.tool_buf_ticks += 1;
        if self.stream && (self.tool_buf_ticks & 15) == 0 {
            write_chunk(w, b": keepalive\n\n")?;
        }
        Ok(())
    }

    fn enter_lfm_tool_call<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        let rem = std::mem::take(&mut self.pending);
        if !rem.is_empty() {
            match self.phase {
                ChatMlPhase::Content => {
                    self.full_text.push_str(&rem);
                    self.emit_delta(w, "content", &rem)?;
                }
                ChatMlPhase::Think => {
                    self.full_reasoning.push_str(&rem);
                    self.emit_delta(w, "reasoning_content", &rem)?;
                }
                ChatMlPhase::ToolCall => {
                    self.push_tool_chunk(w, &rem)?;
                    self.finalize_tool(w)?;
                }
                ChatMlPhase::LfmToolCall => {
                    self.lfm_tool_buf.push_str(&rem);
                }
                ChatMlPhase::MiniCpmFuncCall => {
                    self.tool_buf.push_str(&rem);
                    self.finalize_minicpm5_tool(w)?;
                }
            }
        }
        self.lfm_tool_buf.clear();
        self.phase = ChatMlPhase::LfmToolCall;
        Ok(())
    }

    fn finalize_minicpm5_tool<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        let raw = std::mem::take(&mut self.tool_buf);
        if let Some((fn_name, args_json)) =
            parse_minicpm5_xml_tool_call(&raw, &self.tool_param_types)
        {
            let idx = self.tool_calls.len();
            let tc = ChatToolCall {
                id: format!("call_{}_{}", self.created, idx),
                name: fn_name,
                arguments_json: args_json,
            };
            self.emit_tc_start(w, idx, &tc.id, &tc.name, &tc.arguments_json)?;
            self.tool_calls.push(tc);
        } else if !raw.is_empty() {
            self.full_text.push_str(&raw);
            self.emit_delta(w, "content", &raw)?;
        }
        Ok(())
    }

    fn exit_lfm_tool_call<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        let rem = std::mem::take(&mut self.pending);
        if !rem.is_empty() {
            self.lfm_tool_buf.push_str(&rem);
        }
        let raw = std::mem::take(&mut self.lfm_tool_buf);
        for (fn_name, args_json) in parse_lfm_tool_calls(&raw) {
            let idx = self.tool_calls.len();
            let tc = ChatToolCall {
                id: format!("call_{}_{}", self.created, idx),
                name: fn_name,
                arguments_json: args_json,
            };
            self.emit_tc_start(w, idx, &tc.id, &tc.name, &tc.arguments_json)?;
            self.tool_calls.push(tc);
        }
        self.phase = ChatMlPhase::Content;
        self.trim_next_content_nl = true;
        Ok(())
    }

    fn emit_delta<W: Write + ?Sized>(&mut self, w: &mut W, field: &str, text: &str) -> io::Result<()> {
        if text.is_empty() || !self.stream {
            return Ok(());
        }
        let mut jw = JsonWriter::with_capacity(200 + text.len());
        jw.begin_obj();
        jw.kv_str("id", self.id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", self.created);
        jw.kv_str("model", self.model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        if !self.sent_role {
            jw.kv_str("role", "assistant");
            self.sent_role = true;
        }
        jw.kv_str(field, text);
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let frame = format!("data: {}\n\n", jw.finish());
        write_chunk(w, frame.as_bytes())
    }

    fn emit_tc_start<W: Write + ?Sized>(
        &mut self,
        w: &mut W,
        idx: usize,
        call_id: &str,
        fn_name: &str,
        args_chunk: &str,
    ) -> io::Result<()> {
        if !self.stream {
            return Ok(());
        }
        let mut jw = JsonWriter::with_capacity(256 + fn_name.len() + args_chunk.len());
        jw.begin_obj();
        jw.kv_str("id", self.id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", self.created);
        jw.kv_str("model", self.model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        if !self.sent_role {
            jw.kv_str("role", "assistant");
            self.sent_role = true;
        }
        jw.key("tool_calls");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", idx as u64);
        jw.kv_str("id", call_id);
        jw.kv_str("type", "function");
        jw.key("function");
        jw.begin_obj();
        jw.kv_str("name", fn_name);
        jw.kv_str("arguments", args_chunk);
        jw.end_obj();
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let frame = format!("data: {}\n\n", jw.finish());
        write_chunk(w, frame.as_bytes())
    }

    fn emit_tc_delta<W: Write + ?Sized>(
        &mut self,
        w: &mut W,
        idx: usize,
        args_chunk: &str,
    ) -> io::Result<()> {
        if args_chunk.is_empty() || !self.stream {
            return Ok(());
        }
        let mut jw = JsonWriter::with_capacity(200 + args_chunk.len());
        jw.begin_obj();
        jw.kv_str("id", self.id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", self.created);
        jw.kv_str("model", self.model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        jw.key("tool_calls");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", idx as u64);
        jw.key("function");
        jw.begin_obj();
        jw.kv_str("arguments", args_chunk);
        jw.end_obj();
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let frame = format!("data: {}\n\n", jw.finish());
        write_chunk(w, frame.as_bytes())
    }

    fn push_tool_chunk<W: Write + ?Sized>(&mut self, w: &mut W, piece: &str) -> io::Result<()> {
        if piece.is_empty() {
            return Ok(());
        }
        match &mut self.tool_state {
            ToolStreamState::Done => Ok(()),
            ToolStreamState::SeekingArgs => {
                self.tool_buf.push_str(piece);
                if let Some((Some(fn_name), brace_off)) = find_wrapper_args_start(&self.tool_buf) {
                    if !fn_name.is_empty() {
                        let idx = self.tool_calls.len();
                        let call_id = format!("call_{}_{}", self.created, idx);
                        let initial = self.tool_buf[brace_off..].to_string();
                        let mut depth = 0usize;
                        let mut in_str = false;
                        let mut escaped = false;
                        let (consumed, closed) =
                            scan_args_chunk(&initial, &mut depth, &mut in_str, &mut escaped);
                        let arg_slice = &initial[..consumed];
                        self.emit_tc_start(w, idx, &call_id, &fn_name, arg_slice)?;
                        if closed {
                            self.tool_calls.push(ChatToolCall {
                                id: call_id,
                                name: fn_name,
                                arguments_json: arg_slice.to_string(),
                            });
                            self.tool_state = ToolStreamState::Done;
                        } else {
                            self.tool_state = ToolStreamState::StreamingArgs {
                                idx,
                                call_id,
                                fn_name,
                                depth,
                                in_str,
                                escaped,
                                args_buf: arg_slice.to_string(),
                            };
                        }
                    }
                } else {
                    self.maybe_emit_keepalive(w)?;
                }
                Ok(())
            }
            ToolStreamState::StreamingArgs {
                idx,
                depth,
                in_str,
                escaped,
                args_buf,
                ..
            } => {
                let idx_val = *idx;
                let (consumed, closed) = scan_args_chunk(piece, depth, in_str, escaped);
                let arg_slice = &piece[..consumed];
                args_buf.push_str(arg_slice);
                self.emit_tc_delta(w, idx_val, arg_slice)?;
                if closed {
                    let prev = std::mem::replace(&mut self.tool_state, ToolStreamState::Done);
                    if let ToolStreamState::StreamingArgs {
                        call_id,
                        fn_name,
                        args_buf,
                        ..
                    } = prev
                    {
                        self.tool_calls.push(ChatToolCall {
                            id: call_id,
                            name: fn_name,
                            arguments_json: args_buf,
                        });
                    } else {
                        self.maybe_emit_keepalive(w)?;
                    }
                } else {
                    self.maybe_emit_keepalive(w)?;
                }
                Ok(())
            }
        }
    }

    fn finalize_tool<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        let state = std::mem::replace(&mut self.tool_state, ToolStreamState::SeekingArgs);
        match state {
            ToolStreamState::Done => {}
            ToolStreamState::StreamingArgs {
                call_id,
                fn_name,
                args_buf,
                ..
            } => {
                self.tool_calls.push(ChatToolCall {
                    id: call_id,
                    name: fn_name,
                    arguments_json: args_buf,
                });
            }
            ToolStreamState::SeekingArgs => {
                let raw = self.tool_buf.trim();
                let parsed_pair: Option<(String, String)> = if let Ok(parsed) = JsonValue::parse(raw) {
                    parsed.get_str("name").map(|fn_name| {
                        let args_json = match parsed
                            .get("arguments")
                            .or_else(|| parsed.get("args"))
                        {
                            Some(JsonValue::Str(s)) => s.clone(),
                            Some(other) => other.to_canonical_json(false),
                            None => "{}".to_string(),
                        };
                        (fn_name.to_string(), args_json)
                    })
                } else {
                    parse_qwen_xml_tool_call(raw)
                };
                if let Some((fn_name, args_json)) = parsed_pair {
                    let idx = self.tool_calls.len();
                    let tc = ChatToolCall {
                        id: format!("call_{}_{}", self.created, idx),
                        name: fn_name,
                        arguments_json: args_json,
                    };
                    self.emit_tc_start(w, idx, &tc.id, &tc.name, &tc.arguments_json)?;
                    self.tool_calls.push(tc);
                }
            }
        }
        self.tool_buf.clear();
        Ok(())
    }

    fn push_text<W: Write + ?Sized>(&mut self, w: &mut W, piece: &str) -> io::Result<()> {
        self.pending.push_str(piece);
        loop {
            match self.phase {
                ChatMlPhase::Content => {
                    if self.trim_next_content_nl {
                        let trimmed = self.pending.trim_start_matches('\n');
                        if trimmed.len() != self.pending.len() {
                            self.pending = trimmed.to_string();
                        }
                        if !self.pending.is_empty() {
                            self.trim_next_content_nl = false;
                        }
                    }
                    let pos_think = self.pending.find("<think>");
                    let pos_tc = self.pending.find("<tool_call>");
                    let pos_mcpm_fn = if self.enable_minicpm5_fn {
                        self.pending.find("<function ")
                    } else {
                        None
                    };
                    let mut next_tag: Option<(usize, &str, ChatMlPhase)> = None;
                    for cand in [
                        pos_think.map(|p| (p, "<think>", ChatMlPhase::Think)),
                        pos_tc.map(|p| (p, "<tool_call>", ChatMlPhase::ToolCall)),
                        pos_mcpm_fn.map(|p| (p, "<function ", ChatMlPhase::MiniCpmFuncCall)),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if next_tag.is_none_or(|cur| cand.0 < cur.0) {
                            next_tag = Some(cand);
                        }
                    }
                    if let Some((pos, tag, new_phase)) = next_tag {
                        if pos > 0 {
                            let before = self.pending[..pos].to_string();
                            self.full_text.push_str(&before);
                            self.emit_delta(w, "content", &before)?;
                        }
                        self.pending.drain(..pos + tag.len());
                        if new_phase == ChatMlPhase::ToolCall {
                            self.tool_buf.clear();
                            self.tool_state = ToolStreamState::SeekingArgs;
                        } else if new_phase == ChatMlPhase::MiniCpmFuncCall {
                            self.tool_buf.clear();
                            self.tool_buf.push_str(tag);
                        }
                        self.phase = new_phase;
                    } else {
                        let hold = if self.enable_minicpm5_fn {
                            pending_tag_suffix_len(&self.pending, &["<think>", "<tool_call>", "<function "])
                        } else {
                            pending_tag_suffix_len(&self.pending, &["<think>", "<tool_call>"])
                        };
                        let emit_len = self.pending.len() - hold;
                        if emit_len > 0 {
                            let out = self.pending[..emit_len].to_string();
                            self.pending.drain(..emit_len);
                            self.full_text.push_str(&out);
                            self.emit_delta(w, "content", &out)?;
                        }
                        break;
                    }
                }
                ChatMlPhase::Think => {
                    if let Some(pos) = self.pending.find("</think>") {
                        if pos > 0 {
                            let before = self.pending[..pos].to_string();
                            self.full_reasoning.push_str(&before);
                            self.emit_delta(w, "reasoning_content", &before)?;
                        }
                        self.pending.drain(..pos + "</think>".len());
                        self.phase = ChatMlPhase::Content;
                        self.trim_next_content_nl = true;
                    } else {
                        let hold = pending_tag_suffix_len(&self.pending, &["</think>"]);
                        let emit_len = self.pending.len() - hold;
                        if emit_len > 0 {
                            let out = self.pending[..emit_len].to_string();
                            self.pending.drain(..emit_len);
                            self.full_reasoning.push_str(&out);
                            self.emit_delta(w, "reasoning_content", &out)?;
                        }
                        break;
                    }
                }
                ChatMlPhase::ToolCall => {
                    if let Some(pos) = self.pending.find("</tool_call>") {
                        if pos > 0 {
                            let before = self.pending[..pos].to_string();
                            self.push_tool_chunk(w, &before)?;
                        }
                        self.pending.drain(..pos + "</tool_call>".len());
                        self.finalize_tool(w)?;
                        self.phase = ChatMlPhase::Content;
                        self.trim_next_content_nl = true;
                    } else {
                        let hold = pending_tag_suffix_len(&self.pending, &["</tool_call>"]);
                        let emit_len = self.pending.len() - hold;
                        if emit_len > 0 {
                            let out = self.pending[..emit_len].to_string();
                            self.pending.drain(..emit_len);
                            self.push_tool_chunk(w, &out)?;
                        }
                        break;
                    }
                }
                ChatMlPhase::LfmToolCall => {
                    if !self.pending.is_empty() {
                        self.lfm_tool_buf.push_str(&self.pending);
                        self.pending.clear();
                    }
                    break;
                }
                ChatMlPhase::MiniCpmFuncCall => {
                    if !self.pending.is_empty() {
                        self.tool_buf.push_str(&self.pending);
                        self.pending.clear();
                    }
                    if let Some(end_pos) = find_outside_cdata(&self.tool_buf, "</function>") {
                        let split_at = end_pos + "</function>".len();
                        let rest = self.tool_buf.split_off(split_at);
                        self.finalize_minicpm5_tool(w)?;
                        self.pending = rest;
                        self.phase = ChatMlPhase::Content;
                        self.trim_next_content_nl = true;
                    } else {
                        self.maybe_emit_keepalive(w)?;
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn finish<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        let rem = std::mem::take(&mut self.pending);
        match self.phase {
            ChatMlPhase::Content => {
                if !rem.is_empty() {
                    self.full_text.push_str(&rem);
                    self.emit_delta(w, "content", &rem)?;
                }
            }
            ChatMlPhase::Think => {
                if !rem.is_empty() {
                    self.full_reasoning.push_str(&rem);
                    self.emit_delta(w, "reasoning_content", &rem)?;
                }
            }
            ChatMlPhase::ToolCall => {
                if !rem.is_empty() {
                    self.push_tool_chunk(w, &rem)?;
                }
                self.finalize_tool(w)?;
            }
            ChatMlPhase::LfmToolCall => {
                if !rem.is_empty() {
                    self.lfm_tool_buf.push_str(&rem);
                }
                self.exit_lfm_tool_call(w)?;
            }
            ChatMlPhase::MiniCpmFuncCall => {
                if !rem.is_empty() {
                    self.tool_buf.push_str(&rem);
                }
                self.finalize_minicpm5_tool(w)?;
            }
        }
        Ok(())
    }
}

/// Parse Qwen3-Coder / Qwen3.5 XML tool call body:
/// `<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>`
fn parse_qwen_xml_tool_call(raw: &str) -> Option<(String, String)> {
    let fn_pos = raw.find("<function=")?;
    let after_eq = &raw[fn_pos + "<function=".len()..];
    let gt = after_eq.find('>')?;
    let fn_name = after_eq[..gt].trim();
    if fn_name.is_empty() {
        return None;
    }
    let body_full = &after_eq[gt + 1..];
    let body = body_full
        .find("</function>")
        .map(|e| &body_full[..e])
        .unwrap_or(body_full);

    let mut pairs: Vec<(String, JsonValue)> = Vec::new();
    let mut rest = body;
    while let Some(p_start) = rest.find("<parameter=") {
        let after_p = &rest[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_p.find('>') else {
            break;
        };
        let p_name = after_p[..p_gt].trim().to_string();
        let after_tag = &after_p[p_gt + 1..];
        let Some(p_end) = after_tag.find("</parameter>") else {
            break;
        };
        let mut val_raw = &after_tag[..p_end];
        if let Some(s) = val_raw.strip_prefix('\n') {
            val_raw = s;
        }
        if let Some(s) = val_raw.strip_suffix('\n') {
            val_raw = s;
        }
        let jv = if val_raw == "true" {
            JsonValue::Bool(true)
        } else if val_raw == "false" {
            JsonValue::Bool(false)
        } else if val_raw == "null" {
            JsonValue::Null
        } else if (val_raw.starts_with('{') && val_raw.ends_with('}'))
            || (val_raw.starts_with('[') && val_raw.ends_with(']'))
        {
            JsonValue::parse(val_raw).unwrap_or_else(|_| JsonValue::Str(val_raw.to_string()))
        } else if !val_raw.is_empty()
            && !val_raw.starts_with('0')
            && val_raw.parse::<f64>().is_ok_and(|x| x.is_finite())
        {
            JsonValue::Number(val_raw.parse::<f64>().unwrap())
        } else if val_raw == "0" {
            JsonValue::Number(0.0)
        } else {
            JsonValue::Str(val_raw.to_string())
        };
        if !p_name.is_empty() {
            pairs.push((p_name, jv));
        }
        rest = &after_tag[p_end + "</parameter>".len()..];
    }

    let args_json = JsonValue::Object(pairs).to_canonical_json(false);
    Some((fn_name.to_string(), args_json))
}

/// Extract `(tool_name, param_name, json_schema_type)` triples from declared tools so XML
/// tool-call parsers preserve string types (e.g. writing JSON or numbers to files).
fn extract_tool_param_types(tools: &[ChatToolSpec]) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for t in tools {
        if let Some(JsonValue::Object(props)) = t.parameters.get("properties") {
            for (pname, pval) in props {
                if let Some(ty) = pval.get_str("type") {
                    out.push((t.name.clone(), pname.clone(), ty.to_string()));
                }
            }
        }
    }
    out
}

/// Find the byte offset of `needle` in `haystack`, skipping any `<![CDATA[...]]>` blocks.
/// If a CDATA block is still unclosed, stops before it and returns `None`.
fn find_outside_cdata(haystack: &str, needle: &str) -> Option<usize> {
    let mut i = 0usize;
    let bytes = haystack.as_bytes();
    while i < bytes.len() {
        let rest = &haystack[i..];
        if rest.starts_with("<![CDATA[") {
            let after_open = &rest["<![CDATA[".len()..];
            if let Some(end_rel) = after_open.find("]]>") {
                i += "<![CDATA[".len() + end_rel + "]]>".len();
                continue;
            } else {
                return None;
            }
        }
        if rest.starts_with(needle) {
            return Some(i);
        }
        let step = rest.chars().next().map(char::len_utf8).unwrap_or(1);
        i += step;
    }
    None
}

/// Parse an XML attribute `name="..."` or `name='...'` inside an opening tag header.
fn parse_xml_name_attr(tag_attrs: &str) -> Option<&str> {
    let idx = tag_attrs.find("name=")?;
    let rest = tag_attrs[idx + "name=".len()..].trim_start();
    let quote = rest.as_bytes().first().copied()?;
    if quote == b'"' || quote == b'\'' {
        let after = &rest[1..];
        let end = after.find(quote as char)?;
        Some(&after[..end])
    } else {
        let end = rest
            .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
            .unwrap_or(rest.len());
        Some(&rest[..end])
    }
}

/// Decode a `<param>` body that may contain one or more `<![CDATA[...]]>` sections.
fn decode_xml_cdata_value(raw: &str) -> (String, bool) {
    let trimmed = raw.trim();
    if !trimmed.contains("<![CDATA[") {
        return (raw.to_string(), false);
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut rest = trimmed;
    let mut saw_cdata = false;
    while !rest.is_empty() {
        if let Some(start) = rest.find("<![CDATA[") {
            out.push_str(&rest[..start]);
            let after_open = &rest[start + "<![CDATA[".len()..];
            if let Some(end) = after_open.find("]]>") {
                out.push_str(&after_open[..end]);
                rest = &after_open[end + "]]>".len()..];
                saw_cdata = true;
            } else {
                out.push_str(after_open);
                saw_cdata = true;
                break;
            }
        } else {
            out.push_str(rest);
            break;
        }
    }
    (out, saw_cdata)
}

/// Parse MiniCPM5 native XML tool call:
/// `<function name="fn"><param name="k">v</param><param name="code"><![CDATA[...]]></param></function>`
fn parse_minicpm5_xml_tool_call(
    raw: &str,
    param_types: &[(String, String, String)],
) -> Option<(String, String)> {
    let fn_pos = raw.find("<function")?;
    let after_fn = &raw[fn_pos + "<function".len()..];
    if !after_fn.starts_with(|c: char| c.is_whitespace()) {
        return None;
    }
    let gt = after_fn.find('>')?;
    let fn_name = parse_xml_name_attr(&after_fn[..gt])?.trim();
    if fn_name.is_empty() {
        return None;
    }
    let body_full = &after_fn[gt + 1..];
    let body = find_outside_cdata(body_full, "</function>")
        .map(|e| &body_full[..e])
        .unwrap_or(body_full);

    let mut pairs: Vec<(String, JsonValue)> = Vec::new();
    let mut rest = body;
    while let Some(p_start) = find_outside_cdata(rest, "<param") {
        let after_p = &rest[p_start + "<param".len()..];
        if !after_p.starts_with(|c: char| c.is_whitespace()) {
            rest = after_p;
            continue;
        }
        let Some(p_gt) = after_p.find('>') else {
            break;
        };
        let Some(p_name) = parse_xml_name_attr(&after_p[..p_gt]).map(str::trim) else {
            rest = &after_p[p_gt + 1..];
            continue;
        };
        let after_tag = &after_p[p_gt + 1..];
        let Some(p_end) = find_outside_cdata(after_tag, "</param>") else {
            break;
        };
        let val_raw = &after_tag[..p_end];
        let (val, was_cdata) = decode_xml_cdata_value(val_raw);
        let schema_ty = param_types
            .iter()
            .find(|(f, p, _)| f == fn_name && p == p_name)
            .map(|(_, _, ty)| ty.as_str());

        let jv = match schema_ty {
            Some("string") => JsonValue::Str(val),
            Some("boolean") => match val.trim() {
                "true" => JsonValue::Bool(true),
                "false" => JsonValue::Bool(false),
                _ => JsonValue::Str(val),
            },
            Some("integer" | "number") => {
                if let Ok(n) = val.trim().parse::<f64>() {
                    if n.is_finite() {
                        JsonValue::Number(n)
                    } else {
                        JsonValue::Str(val)
                    }
                } else {
                    JsonValue::Str(val)
                }
            }
            Some("array" | "object") => {
                JsonValue::parse(val.trim()).unwrap_or_else(|_| JsonValue::Str(val))
            }
            _ => {
                let vt = val.trim();
                if was_cdata {
                    JsonValue::Str(val)
                } else if vt == "true" {
                    JsonValue::Bool(true)
                } else if vt == "false" {
                    JsonValue::Bool(false)
                } else if vt == "null" {
                    JsonValue::Null
                } else if (vt.starts_with('{') && vt.ends_with('}'))
                    || (vt.starts_with('[') && vt.ends_with(']'))
                {
                    JsonValue::parse(vt).unwrap_or_else(|_| JsonValue::Str(val))
                } else if !vt.is_empty()
                    && !vt.starts_with('0')
                    && vt.parse::<f64>().is_ok_and(|x| x.is_finite())
                {
                    JsonValue::Number(vt.parse::<f64>().unwrap())
                } else if vt == "0" {
                    JsonValue::Number(0.0)
                } else {
                    JsonValue::Str(val)
                }
            }
        };

        if !p_name.is_empty() {
            pairs.push((p_name.to_string(), jv));
        }
        rest = &after_tag[p_end + "</param>".len()..];
    }

    let args_json = JsonValue::Object(pairs).to_canonical_json(false);
    Some((fn_name.to_string(), args_json))
}

/// Parse LiquidAI LFM2.5 native Pythonic tool calls inside `<|tool_call_start|>...<|tool_call_end|>`:
/// `[fn1(k='v', n=12, flag=True, obj={'a': [1, 2]}), fn2(...)]` (with JSON object/array fallback).
fn parse_lfm_tool_calls(raw: &str) -> Vec<(String, String)> {
    let s = raw.trim();
    if s.is_empty() {
        return Vec::new();
    }
    // JSON fallback: `{"name":..., "arguments":...}` or `[{"name":..., "arguments":...}]`
    if let Ok(jv) = JsonValue::parse(s) {
        let mut out = Vec::new();
        let items: Vec<&JsonValue> = match &jv {
            JsonValue::Array(arr) => arr.iter().collect(),
            JsonValue::Object(_) => vec![&jv],
            _ => Vec::new(),
        };
        for item in items {
            let fn_obj = item.get("function").unwrap_or(item);
            if let Some(name) = fn_obj.get_str("name") {
                let args = match fn_obj.get("arguments").or_else(|| fn_obj.get("args")) {
                    Some(JsonValue::Str(st)) => st.clone(),
                    Some(other) => other.to_canonical_json(false),
                    None => "{}".to_string(),
                };
                if !name.is_empty() {
                    out.push((name.to_string(), args));
                }
            }
        }
        if !out.is_empty() {
            return out;
        }
    }

    let inner = s
        .strip_prefix('[')
        .map(|r| r.strip_suffix(']').unwrap_or(r))
        .unwrap_or(s);
    let b = inner.as_bytes();
    let n = b.len();
    let skip_ws = |mut i: usize| -> usize {
        while i < n && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
        }
        i
    };
    let mut out = Vec::new();
    let mut i = skip_ws(0);
    while i < n {
        let name_start = i;
        while i < n && (b[i].is_ascii_alphanumeric() || matches!(b[i], b'_' | b'-' | b'.')) {
            i += 1;
        }
        let fn_name = inner[name_start..i].trim();
        i = skip_ws(i);
        if fn_name.is_empty() || i >= n || b[i] != b'(' {
            break;
        }
        i += 1; // skip '('
        let mut pairs: Vec<(String, JsonValue)> = Vec::new();
        loop {
            i = skip_ws(i);
            if i >= n {
                break;
            }
            if b[i] == b')' {
                i += 1;
                break;
            }
            let k_start = i;
            while i < n && (b[i].is_ascii_alphanumeric() || matches!(b[i], b'_' | b'-')) {
                i += 1;
            }
            let key = inner[k_start..i].trim().to_string();
            i = skip_ws(i);
            if key.is_empty() || i >= n || b[i] != b'=' {
                // Skip to closing ')'
                while i < n && b[i] != b')' {
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
                break;
            }
            i = skip_ws(i + 1);
            let Some((val, next_i)) = parse_py_value(inner, i) else {
                break;
            };
            pairs.push((key, val));
            i = skip_ws(next_i);
            if i < n && b[i] == b',' {
                i += 1;
            } else if i < n && b[i] == b')' {
                i += 1;
                break;
            } else {
                break;
            }
        }
        let args_json = JsonValue::Object(pairs).to_canonical_json(false);
        out.push((fn_name.to_string(), args_json));
        i = skip_ws(i);
        if i < n && b[i] == b',' {
            i = skip_ws(i + 1);
        }
    }
    out
}

fn parse_py_string(s: &str, start: usize) -> Option<(String, usize)> {
    let b = s.as_bytes();
    let n = b.len();
    if start >= n || !matches!(b[start], b'\'' | b'"') {
        return None;
    }
    let q = b[start];
    let triple = start + 2 < n && b[start + 1] == q && b[start + 2] == q;
    let mut i = if triple { start + 3 } else { start + 1 };
    let mut out = String::new();
    while i < n {
        if triple {
            if i + 2 < n && b[i] == q && b[i + 1] == q && b[i + 2] == q {
                return Some((out, i + 3));
            }
        } else if b[i] == q {
            return Some((out, i + 1));
        }
        if b[i] == b'\\' && i + 1 < n {
            i += 1;
            match b[i] {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'\\' => out.push('\\'),
                b'\'' => out.push('\''),
                b'"' => out.push('"'),
                b'u' if i + 4 < n => {
                    if let Ok(code) = u32::from_str_radix(&s[i + 1..i + 5], 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                            i += 4;
                        }
                    }
                }
                other => {
                    out.push('\\');
                    out.push(other as char);
                }
            }
            i += 1;
        } else {
            let ch = s[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Some((out, n))
}

fn parse_py_value(s: &str, start: usize) -> Option<(JsonValue, usize)> {
    let b = s.as_bytes();
    let n = b.len();
    let skip_ws = |mut i: usize| -> usize {
        while i < n && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
        }
        i
    };
    let i = skip_ws(start);
    if i >= n {
        return None;
    }
    match b[i] {
        b'\'' | b'"' => {
            let (st, next_i) = parse_py_string(s, i)?;
            Some((JsonValue::Str(st), next_i))
        }
        b'[' | b'(' => {
            let close = if b[i] == b'[' { b']' } else { b')' };
            let mut cur = skip_ws(i + 1);
            let mut items = Vec::new();
            while cur < n {
                if b[cur] == close {
                    return Some((JsonValue::Array(items), cur + 1));
                }
                let (v, next_i) = parse_py_value(s, cur)?;
                items.push(v);
                cur = skip_ws(next_i);
                if cur < n && b[cur] == b',' {
                    cur = skip_ws(cur + 1);
                } else if cur < n && b[cur] == close {
                    return Some((JsonValue::Array(items), cur + 1));
                } else {
                    break;
                }
            }
            Some((JsonValue::Array(items), cur))
        }
        b'{' => {
            let mut cur = skip_ws(i + 1);
            let mut pairs = Vec::new();
            while cur < n {
                if b[cur] == b'}' {
                    return Some((JsonValue::Object(pairs), cur + 1));
                }
                let (k, after_k) = if matches!(b[cur], b'\'' | b'"') {
                    parse_py_string(s, cur)?
                } else {
                    let ks = cur;
                    while cur < n && b[cur] != b':' && b[cur] != b'}' {
                        cur += 1;
                    }
                    (s[ks..cur].trim().to_string(), cur)
                };
                cur = skip_ws(after_k);
                if cur >= n || b[cur] != b':' {
                    break;
                }
                let (v, next_i) = parse_py_value(s, cur + 1)?;
                pairs.push((k, v));
                cur = skip_ws(next_i);
                if cur < n && b[cur] == b',' {
                    cur = skip_ws(cur + 1);
                } else if cur < n && b[cur] == b'}' {
                    return Some((JsonValue::Object(pairs), cur + 1));
                } else {
                    break;
                }
            }
            Some((JsonValue::Object(pairs), cur))
        }
        _ => {
            let mut cur = i;
            while cur < n && !matches!(b[cur], b',' | b')' | b']' | b'}' | b' ' | b'\t' | b'\n' | b'\r')
            {
                cur += 1;
            }
            let raw_tok = &s[i..cur];
            let jv = match raw_tok {
                "True" | "true" => JsonValue::Bool(true),
                "False" | "false" => JsonValue::Bool(false),
                "None" | "null" => JsonValue::Null,
                other => {
                    if let Ok(num) = other.parse::<f64>() {
                        if num.is_finite() {
                            JsonValue::Number(num)
                        } else {
                            JsonValue::Str(other.to_string())
                        }
                    } else {
                        JsonValue::Str(other.to_string())
                    }
                }
            };
            Some((jv, cur))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_chatml_chat_sse(
    eng: &mut Engine,
    prompt: &str,
    sys_bytes: usize,
    turn_bytes: usize,
    tools: &[ChatToolSpec],
    params: &SamplingParams,
    stream: bool,
    id: &str,
    created: u64,
    model_name: &str,
    w: &mut TcpStream,
) -> Result<InklingChatStats, GenError> {
    let pool = &eng.pool;
    let lm = eng
        .loaded
        .as_mut()
        .ok_or_else(|| GenError::Engine("no model loaded".into()))?;
    if lm.model.decision.as_ref().is_some_and(|d| !d.is_causal) {
        return Err(GenError::Engine(
            "non-causal bidirectional decision model does not support autoregressive generation; use POST /v1/systemone".into(),
        ));
    }
    let (prompt_tokens, sys_tok_len, turn_tok_len) =
        prepare_prompt_tokens(lm, prompt, sys_bytes, turn_bytes)?;
    if stream {
        send_chunked_headers(w, "text/event-stream").map_err(GenError::Io)?;
    }

    let tok_lfm_tc_start = lm.model.tokenizer.token_id("<|tool_call_start|>");
    let tok_lfm_tc_end = lm.model.tokenizer.token_id("<|tool_call_end|>");
    let ctrl_xml_tokens: Vec<(u32, &'static str)> = [
        "<think>",
        "</think>",
        "<function",
        "</function>",
        "<param",
        "</param>",
        "<tool_call>",
        "</tool_call>",
    ]
    .into_iter()
    .filter_map(|lit| {
        let tid = lm.model.tokenizer.token_id(lit)?;
        if lm.model.tokenizer.is_control_token(tid) {
            Some((tid, lit))
        } else {
            None
        }
    })
    .collect();
    let enable_minicpm5_fn = lm.model.cfg.arch == "minicpm5_moe"
        || lm
            .model
            .tokenizer
            .chat_template_raw
            .as_deref()
            .is_some_and(|t| t.contains("<function name="));

    #[cfg(target_os = "macos")]
    let use_metal_sample = lm.model.has_metal_sample()
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0;
    #[cfg(not(target_os = "macos"))]
    let use_metal_sample = false;

    let mut decoder = StreamDecoder::new(lm.model.tokenizer.kind);
    let mut stop_det = StopDetector::new(&params.stop);
    let mut parser =
        ChatMlStream::new(stream, id, created, model_name).with_tool_specs(tools, enable_minicpm5_fn);
    if prompt.ends_with("<think>\n") || prompt.ends_with("<think>") {
        parser.phase = ChatMlPhase::Think;
    }

    let peer_fd = crate::sys::stream_peer_fd(w);
    let mut handle_token = |tok: &Tokenizer, next_tok: u32| -> Result<bool, io::Error> {
        if Some(next_tok) == tok_lfm_tc_start {
            let rem = format!("{}{}", decoder.flush(), stop_det.flush());
            if !rem.is_empty() {
                parser.push_text(w, &rem)?;
            }
            parser.enter_lfm_tool_call(w)?;
            return Ok(false);
        }
        if Some(next_tok) == tok_lfm_tc_end {
            let rem = decoder.flush();
            if !rem.is_empty() {
                parser.push_text(w, &rem)?;
            }
            parser.exit_lfm_tool_call(w)?;
            return Ok(false);
        }
        if let Some(&(_, lit)) = ctrl_xml_tokens.iter().find(|&&(tid, _)| tid == next_tok) {
            let mut piece = decoder.flush();
            piece.push_str(lit);
            let (safe, stopped) = stop_det.push(&piece);
            if !safe.is_empty() {
                parser.push_text(w, &safe)?;
            }
            return Ok(stopped);
        }
        let piece = decoder.push_token(tok, next_tok);
        if piece.is_empty() {
            return Ok(false);
        }
        if parser.phase == ChatMlPhase::LfmToolCall {
            parser.lfm_tool_buf.push_str(&piece);
            parser.maybe_emit_keepalive(w)?;
            return Ok(false);
        }
        let (safe, stopped) = stop_det.push(&piece);
        if !safe.is_empty() {
            parser.push_text(w, &safe)?;
        }
        Ok(stopped)
    };

    let (total_prompt, eval_tokens, eval_ns, done_reason) = if use_metal_sample {
        #[cfg(target_os = "macos")]
        {
            let (total_prompt, eval_tokens, _prompt_ns, eval_ns, done_reason) =
                run_metal_sample_loop(
                    lm,
                    prompt,
                    &prompt_tokens,
                    sys_tok_len,
                    sys_bytes,
                    turn_tok_len,
                    turn_bytes,
                    params,
                    peer_fd,
                    |tok, next_tok| handle_token(tok, next_tok),
                )?;
            let tail = format!("{}{}", decoder.flush(), stop_det.flush());
            if !tail.is_empty() {
                parser.push_text(w, &tail).map_err(GenError::Io)?;
            }
            parser.finish(w).map_err(GenError::Io)?;
            (total_prompt, eval_tokens, eval_ns, done_reason)
        }
        #[cfg(not(target_os = "macos"))]
        unreachable!()
    } else {
        let raw_prompt_len = prompt_tokens.len();
        let (total_prompt, _eval_prompt, mut pos) = lm
            .model
            .prefill(&mut lm.state, pool, &prompt_tokens)
            .map_err(GenError::Engine)?;
        sync_cached_bytes_after_prefill(
            &lm.model.tokenizer,
            &mut lm.state,
            prompt,
            total_prompt,
            raw_prompt_len,
        );
        let mut sampler = Sampler::new(params.seed);
        let mut recent = prompt_tokens;
        let mut loop_det = LoopDetector::new();
        let mut eval_tokens = 0usize;
        let mut done_reason = "length";
        let t_eval = Instant::now();
        let max_steps = params
            .max_tokens
            .min(lm.model.cfg.max_seq_len.saturating_sub(pos));
        let mut ready = None;
        for step in 0..max_steps {
            let next_tok = ready.take().unwrap_or_else(|| sampler.sample(&mut lm.state.logits, &recent, params));
            eval_tokens += 1;
            if lm.model.tokenizer.is_stop_token(next_tok) {
                done_reason = "stop";
                break;
            }
            if loop_det.push_and_check(next_tok) {
                done_reason = "length";
                break;
            }
            if gen_cancel_requested() {
                lm.state.invalidate_live_cache();
                done_reason = "cancelled";
                break;
            }
            if (eval_tokens & 15) == 0 && crate::sys::fd_peer_closed(peer_fd) {
                return Err(GenError::Io(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "client disconnected",
                )));
            }
            if handle_token(&lm.model.tokenizer, next_tok).map_err(GenError::Io)? {
                done_reason = "stop";
                break;
            }
            recent.push(next_tok);
            if step + 1 < max_steps && pos < lm.model.cfg.max_seq_len {
                ready = lm.model.advance_generation(
                    &mut lm.state, pool, next_tok, pos, max_steps - step - 1,
                    &mut sampler, &recent, params,
                )
                    .map_err(GenError::Engine)?;
                record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);
                pos += 1;
            }
        }
        let tail = format!("{}{}", decoder.flush(), stop_det.flush());
        if !tail.is_empty() {
            parser.push_text(w, &tail).map_err(GenError::Io)?;
        }
        parser.finish(w).map_err(GenError::Io)?;
        (total_prompt, eval_tokens, t_eval.elapsed().as_nanos() as u64, done_reason)
    };

    let tps = if eval_ns > 0 {
        (eval_tokens as f64) / (eval_ns as f64 / 1e9)
    } else {
        0.0
    };
    eng.requests_served += 1;
    eng.prompt_tokens_total += total_prompt as u64;
    eng.gen_tokens_total += eval_tokens as u64;
    eng.last_decode_tps = tps;
    eng.sync_snap();

    Ok(InklingChatStats {
        full_text: parser.full_text,
        full_reasoning: parser.full_reasoning,
        tool_calls: parser.tool_calls,
        prompt_tokens: total_prompt,
        eval_tokens,
        done_reason,
    })
}

/// Convert Gemma 4's native tool call body `call:fn_name{key:<|"|>val<|"|>,num:3}`
/// into `(fn_name, valid_json_args_object)`.
fn parse_gemma4_tool_call(raw: &str) -> Option<(String, String)> {
    let s = raw.trim();
    let rest = s.strip_prefix("call:").unwrap_or(s);
    // Optional namespace prefix like `default:fn_name{...}`
    let brace = rest.find('{')?;
    let name_part = rest[..brace].trim();
    let fn_name = name_part.rsplit(':').next().unwrap_or(name_part).trim();
    if fn_name.is_empty() {
        return None;
    }
    let body = rest[brace..].trim();
    let args_json = gemma4_obj_to_json(body);
    Some((fn_name.to_string(), args_json))
}

fn gemma4_obj_to_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let b = input.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut in_gemma_str = false;
    let mut in_json_str = false;
    let mut esc = false;
    while i < n {
        if in_gemma_str {
            if input[i..].starts_with("<|\"|>") {
                out.push('"');
                in_gemma_str = false;
                i += 5;
            } else {
                let ch = input[i..].chars().next().unwrap();
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => {
                        let _ = std::fmt::Write::write_fmt(&mut out, format_args!("\\u{:04x}", c as u32));
                    }
                    c => out.push(c),
                }
                i += ch.len_utf8();
            }
            continue;
        }
        if in_json_str {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_json_str = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if input[i..].starts_with("<|\"|>") {
            out.push('"');
            in_gemma_str = true;
            i += 5;
            continue;
        }
        let ch = input[i..].chars().next().unwrap();
        if ch == '"' {
            out.push('"');
            in_json_str = true;
            i += 1;
            continue;
        }
        // Quote bare object keys (e.g. `{path:<|"|>a.py<|"|>}` -> `{"path":"a.py"}`)
        let prev_non_ws = out.trim_end().as_bytes().last().copied();
        if matches!(prev_non_ws, Some(b'{') | Some(b','))
            && (ch.is_ascii_alphabetic() || ch == '_')
        {
            let start = i;
            let mut j = i;
            while j < n
                && (b[j].is_ascii_alphanumeric() || b[j] == b'_' || b[j] == b'-')
            {
                j += 1;
            }
            let mut k = j;
            while k < n && b[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < n && b[k] == b':' {
                out.push('"');
                out.push_str(&input[start..j]);
                out.push('"');
                i = j;
                continue;
            }
        }
        // Strip trailing commas before closing '}' or ']'
        if matches!(ch, '}' | ']') {
            let trimmed_len = out.trim_end().len();
            if trimmed_len > 0 && out.as_bytes()[trimmed_len - 1] == b',' {
                out.truncate(trimmed_len - 1);
            }
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    if in_gemma_str || in_json_str {
        out.push('"');
    }
    if JsonValue::parse(&out).is_ok() {
        return out;
    }
    // Recover from missing trailing '}' (up to 2 levels) instead of dropping arguments to "{}"
    let mut fixed = out.trim_end().to_string();
    if fixed.ends_with(',') {
        fixed.pop();
    }
    for _ in 0..2 {
        fixed.push('}');
        if JsonValue::parse(&fixed).is_ok() {
            return fixed;
        }
    }
    "{}".to_string()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gemma4Phase {
    Content,
    ChannelHeader,
    Thinking,
    ToolCall,
}

struct Gemma4Stream<'a> {
    tok_ch_open: Option<u32>,
    tok_ch_close: Option<u32>,
    tok_tc_open: Option<u32>,
    tok_tc_close: Option<u32>,
    tok_tr_open: Option<u32>,
    tok_quote: Option<u32>,
    phase: Gemma4Phase,
    decoder: StreamDecoder,
    stop_det: StopDetector,
    header_buf: String,
    tool_buf: String,
    tool_buf_ticks: usize,
    full_text: String,
    full_reasoning: String,
    tool_calls: Vec<ChatToolCall>,
    stream: bool,
    sent_role: bool,
    trim_next_content_nl: bool,
    id: &'a str,
    created: u64,
    model_name: &'a str,
}

impl<'a> Gemma4Stream<'a> {
    fn new(
        tok: &Tokenizer,
        stop: &[String],
        stream: bool,
        id: &'a str,
        created: u64,
        model_name: &'a str,
    ) -> Self {
        Self {
            tok_ch_open: tok.token_id("<|channel>"),
            tok_ch_close: tok.token_id("<channel|>"),
            tok_tc_open: tok.token_id("<|tool_call>"),
            tok_tc_close: tok.token_id("<tool_call|>"),
            tok_tr_open: tok.token_id("<|tool_response>"),
            tok_quote: tok.token_id("<|\"|>"),
            phase: Gemma4Phase::Content,
            decoder: StreamDecoder::new(tok.kind),
            stop_det: StopDetector::new(stop),
            header_buf: String::new(),
            tool_buf: String::new(),
            tool_buf_ticks: 0,
            full_text: String::new(),
            full_reasoning: String::new(),
            tool_calls: Vec::new(),
            stream,
            sent_role: false,
            trim_next_content_nl: false,
            id,
            created,
            model_name,
        }
    }

    fn emit_delta<W: Write + ?Sized>(&mut self, w: &mut W, field: &str, text: &str) -> io::Result<()> {
        if text.is_empty() || !self.stream {
            return Ok(());
        }
        let mut jw = JsonWriter::with_capacity(200 + text.len());
        jw.begin_obj();
        jw.kv_str("id", self.id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", self.created);
        jw.kv_str("model", self.model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        if !self.sent_role {
            jw.kv_str("role", "assistant");
            self.sent_role = true;
        }
        jw.kv_str(field, text);
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let frame = format!("data: {}\n\n", jw.finish());
        write_chunk(w, frame.as_bytes())
    }

    fn emit_tool_call<W: Write + ?Sized>(
        &mut self,
        w: &mut W,
        idx: usize,
        tc: &ChatToolCall,
    ) -> io::Result<()> {
        if !self.stream {
            return Ok(());
        }
        let mut jw = JsonWriter::with_capacity(256 + tc.name.len() + tc.arguments_json.len());
        jw.begin_obj();
        jw.kv_str("id", self.id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", self.created);
        jw.kv_str("model", self.model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        if !self.sent_role {
            jw.kv_str("role", "assistant");
            self.sent_role = true;
        }
        jw.key("tool_calls");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", idx as u64);
        jw.kv_str("id", &tc.id);
        jw.kv_str("type", "function");
        jw.key("function");
        jw.begin_obj();
        jw.kv_str("name", &tc.name);
        jw.kv_str("arguments", &tc.arguments_json);
        jw.end_obj();
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let frame = format!("data: {}\n\n", jw.finish());
        write_chunk(w, frame.as_bytes())
    }

    fn flush_phase<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        match self.phase {
            Gemma4Phase::Content => {
                let tail = format!("{}{}", self.decoder.flush(), self.stop_det.flush());
                if !tail.is_empty() {
                    self.full_text.push_str(&tail);
                    self.emit_delta(w, "content", &tail)?;
                }
            }
            Gemma4Phase::Thinking => {
                let rem = self.decoder.flush();
                if !rem.is_empty() {
                    self.full_reasoning.push_str(&rem);
                    self.emit_delta(w, "reasoning_content", &rem)?;
                }
            }
            Gemma4Phase::ChannelHeader => {
                let _ = self.decoder.flush();
                self.header_buf.clear();
            }
            Gemma4Phase::ToolCall => {
                let rem = self.decoder.flush();
                self.tool_buf.push_str(&rem);
                if let Some((fn_name, args_json)) = parse_gemma4_tool_call(&self.tool_buf) {
                    let idx = self.tool_calls.len();
                    let tc = ChatToolCall {
                        id: format!("call_{}_{}", self.created, idx),
                        name: fn_name,
                        arguments_json: args_json,
                    };
                    self.emit_tool_call(w, idx, &tc)?;
                    self.tool_calls.push(tc);
                }
                self.tool_buf.clear();
            }
        }
        Ok(())
    }

    fn push_token<W: Write + ?Sized>(
        &mut self,
        tok: &Tokenizer,
        tok_id: u32,
        w: &mut W,
    ) -> io::Result<bool> {
        if Some(tok_id) == self.tok_ch_open {
            self.flush_phase(w)?;
            self.header_buf.clear();
            self.phase = Gemma4Phase::ChannelHeader;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_ch_close {
            self.flush_phase(w)?;
            self.phase = Gemma4Phase::Content;
            self.trim_next_content_nl = true;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_tc_open {
            self.flush_phase(w)?;
            self.tool_buf.clear();
            self.tool_buf_ticks = 0;
            self.phase = Gemma4Phase::ToolCall;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_tc_close {
            self.flush_phase(w)?;
            self.phase = Gemma4Phase::Content;
            self.trim_next_content_nl = true;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_tr_open {
            // Gemma 4 emits `<|tool_response>` immediately after tool calls to wait for tool results.
            self.flush_phase(w)?;
            return Ok(true);
        }
        if Some(tok_id) == self.tok_quote {
            if self.phase == Gemma4Phase::ToolCall {
                let rem = self.decoder.flush();
                self.tool_buf.push_str(&rem);
                self.tool_buf.push_str("<|\"|>");
            }
            return Ok(false);
        }
        if tok.is_control_token(tok_id) {
            return Ok(false);
        }

        let piece = self.decoder.push_token(tok, tok_id);
        if piece.is_empty() {
            return Ok(false);
        }
        match self.phase {
            Gemma4Phase::ChannelHeader => {
                self.header_buf.push_str(&piece);
                if let Some(nl) = self.header_buf.find('\n') {
                    let after = self.header_buf[nl + 1..].to_string();
                    self.header_buf.clear();
                    self.phase = Gemma4Phase::Thinking;
                    if !after.is_empty() {
                        self.full_reasoning.push_str(&after);
                        self.emit_delta(w, "reasoning_content", &after)?;
                    }
                }
            }
            Gemma4Phase::Thinking => {
                self.full_reasoning.push_str(&piece);
                self.emit_delta(w, "reasoning_content", &piece)?;
            }
            Gemma4Phase::ToolCall => {
                self.tool_buf.push_str(&piece);
                self.tool_buf_ticks += 1;
                if self.stream && (self.tool_buf_ticks & 15) == 0 {
                    // SSE keepalive prevents undici's 300s UND_ERR_BODY_TIMEOUT on huge write() calls
                    // and enables immediate client-disconnect detection mid-tool-call!
                    write_chunk(w, b": keepalive\n\n")?;
                }
            }
            Gemma4Phase::Content => {
                let mut text = piece.as_str();
                if self.trim_next_content_nl {
                    text = text.trim_start_matches('\n');
                    if !text.is_empty() {
                        self.trim_next_content_nl = false;
                    }
                }
                if !text.is_empty() {
                    let (safe, stopped) = self.stop_det.push(text);
                    if !safe.is_empty() {
                        self.full_text.push_str(&safe);
                        self.emit_delta(w, "content", &safe)?;
                    }
                    if stopped {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    fn finish<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        self.flush_phase(w)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gemma4_chat_sse(
    eng: &mut Engine,
    vision: Option<&[f32]>,
    prompt: &str,
    sys_bytes: usize,
    turn_bytes: usize,
    params: &SamplingParams,
    stream: bool,
    id: &str,
    created: u64,
    model_name: &str,
    w: &mut TcpStream,
) -> Result<InklingChatStats, GenError> {
    let pool = &eng.pool;
    let lm = eng
        .loaded
        .as_mut()
        .ok_or_else(|| GenError::Engine("no model loaded".into()))?;
    if lm.model.decision.as_ref().is_some_and(|d| !d.is_causal) {
        return Err(GenError::Engine(
            "non-causal bidirectional decision model does not support autoregressive generation; use POST /v1/systemone".into(),
        ));
    }
    let (prompt_tokens, sys_tok_len, turn_tok_len, image_start) =
        prepare_chat_prompt(lm, prompt, sys_bytes, turn_bytes, vision)?;

    if stream {
        send_chunked_headers(w, "text/event-stream").map_err(GenError::Io)?;
    }

    #[cfg(target_os = "macos")]
    let use_metal_sample = vision.is_none() && lm.model.has_metal_sample()
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0;
    #[cfg(not(target_os = "macos"))]
    let use_metal_sample = false;

    let mut parser = Gemma4Stream::new(
        &lm.model.tokenizer,
        &params.stop,
        stream,
        id,
        created,
        model_name,
    );
    if prompt.ends_with("<|channel>thought\n") {
        parser.phase = Gemma4Phase::Thinking;
    }

    let (total_prompt, eval_tokens, eval_ns, done_reason) = if use_metal_sample {
        #[cfg(target_os = "macos")]
        {
            let peer_fd = crate::sys::stream_peer_fd(w);
            let (total_prompt, eval_tokens, _prompt_ns, eval_ns, done_reason) =
                run_metal_sample_loop(
                    lm,
                    prompt,
                    &prompt_tokens,
                    sys_tok_len,
                    sys_bytes,
                    turn_tok_len,
                    turn_bytes,
                    params,
                    peer_fd,
                    |tok, next_tok| parser.push_token(tok, next_tok, w),
                )?;
            parser.finish(w).map_err(GenError::Io)?;
            (total_prompt, eval_tokens, eval_ns, done_reason)
        }
        #[cfg(not(target_os = "macos"))]
        unreachable!()
    } else {
        let raw_prompt_len = prompt_tokens.len();
        let (total_prompt, _eval_prompt, mut pos) = if let Some(rows) = vision {
            #[cfg(target_os = "macos")]
            {
                lm.model
                    .prefill_image(&mut lm.state, &prompt_tokens, image_start, rows)
            }
            #[cfg(not(target_os = "macos"))]
            {
                Err("Image input requires macOS".into())
            }
        } else {
            lm.model.prefill(&mut lm.state, pool, &prompt_tokens)
        }
        .map_err(GenError::Engine)?;
        sync_cached_bytes_after_prefill(
            &lm.model.tokenizer,
            &mut lm.state,
            prompt,
            total_prompt,
            raw_prompt_len,
        );
        let mut sampler = Sampler::new(params.seed);
        let mut recent = prompt_tokens;
        let mut loop_det = LoopDetector::new();
        let mut eval_tokens = 0usize;
        let mut done_reason = "length";
        let t_eval = Instant::now();
        let max_steps = params
            .max_tokens
            .min(lm.model.cfg.max_seq_len.saturating_sub(pos));
        let mut ready = None;
        for step in 0..max_steps {
            let next_tok = ready.take().unwrap_or_else(|| sampler.sample(&mut lm.state.logits, &recent, params));
            eval_tokens += 1;
            if lm.model.tokenizer.is_stop_token(next_tok) {
                done_reason = "stop";
                break;
            }
            if loop_det.push_and_check(next_tok) {
                done_reason = "length";
                break;
            }
            if gen_cancel_requested() {
                lm.state.invalidate_live_cache();
                done_reason = "cancelled";
                break;
            }
            if (eval_tokens & 15) == 0 && crate::sys::tcp_peer_closed(w) {
                return Err(GenError::Io(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "client disconnected",
                )));
            }
            let stopped = parser
                .push_token(&lm.model.tokenizer, next_tok, w)
                .map_err(GenError::Io)?;
            if stopped {
                done_reason = "stop";
                break;
            }
            recent.push(next_tok);
            if step + 1 < max_steps && pos < lm.model.cfg.max_seq_len {
                ready = lm.model.advance_generation(
                    &mut lm.state, pool, next_tok, pos, max_steps - step - 1,
                    &mut sampler, &recent, params,
                )
                    .map_err(GenError::Engine)?;
                record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);
                pos += 1;
            }
        }
        parser.finish(w).map_err(GenError::Io)?;
        (total_prompt, eval_tokens, t_eval.elapsed().as_nanos() as u64, done_reason)
    };

    let tps = if eval_ns > 0 {
        (eval_tokens as f64) / (eval_ns as f64 / 1e9)
    } else {
        0.0
    };
    eng.requests_served += 1;
    eng.prompt_tokens_total += total_prompt as u64;
    eng.gen_tokens_total += eval_tokens as u64;
    eng.last_decode_tps = tps;
    eng.sync_snap();

    Ok(InklingChatStats {
        full_text: parser.full_text,
        full_reasoning: parser.full_reasoning,
        tool_calls: parser.tool_calls,
        prompt_tokens: total_prompt,
        eval_tokens,
        done_reason,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mistral5Phase {
    Content,
    Thinking,
    ToolName,
    ToolCallId,
    ToolArgs,
}

struct Mistral5Stream<'a> {
    tok_think_open: Option<u32>,
    tok_think_close: Option<u32>,
    tok_tool_calls: Option<u32>,
    tok_call_id: Option<u32>,
    tok_args: Option<u32>,
    phase: Mistral5Phase,
    decoder: StreamDecoder,
    stop_det: StopDetector,
    tool_name: String,
    tool_call_id: String,
    tool_args: String,
    tool_ticks: usize,
    full_text: String,
    full_reasoning: String,
    tool_calls: Vec<ChatToolCall>,
    stream: bool,
    sent_role: bool,
    id: &'a str,
    created: u64,
    model_name: &'a str,
}

impl<'a> Mistral5Stream<'a> {
    fn new(
        tok: &Tokenizer,
        stop: &[String],
        stream: bool,
        id: &'a str,
        created: u64,
        model_name: &'a str,
    ) -> Self {
        Self {
            tok_think_open: tok.token_id("[THINK]"),
            tok_think_close: tok.token_id("[/THINK]"),
            tok_tool_calls: tok.token_id("[TOOL_CALLS]"),
            tok_call_id: tok.token_id("[CALL_ID]"),
            tok_args: tok.token_id("[ARGS]"),
            phase: Mistral5Phase::Content,
            decoder: StreamDecoder::new(tok.kind),
            stop_det: StopDetector::new(stop),
            tool_name: String::new(),
            tool_call_id: String::new(),
            tool_args: String::new(),
            tool_ticks: 0,
            full_text: String::new(),
            full_reasoning: String::new(),
            tool_calls: Vec::new(),
            stream,
            sent_role: false,
            id,
            created,
            model_name,
        }
    }

    fn emit_delta<W: Write + ?Sized>(&mut self, w: &mut W, field: &str, text: &str) -> io::Result<()> {
        if text.is_empty() || !self.stream {
            return Ok(());
        }
        let mut jw = JsonWriter::with_capacity(200 + text.len());
        jw.begin_obj();
        jw.kv_str("id", self.id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", self.created);
        jw.kv_str("model", self.model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        if !self.sent_role {
            jw.kv_str("role", "assistant");
            self.sent_role = true;
        }
        jw.kv_str(field, text);
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let frame = format!("data: {}\n\n", jw.finish());
        write_chunk(w, frame.as_bytes())
    }

    fn emit_tool_call<W: Write + ?Sized>(
        &mut self,
        w: &mut W,
        idx: usize,
        tc: &ChatToolCall,
    ) -> io::Result<()> {
        if !self.stream {
            return Ok(());
        }
        let mut jw = JsonWriter::with_capacity(256 + tc.name.len() + tc.arguments_json.len());
        jw.begin_obj();
        jw.kv_str("id", self.id);
        jw.kv_str("object", "chat.completion.chunk");
        jw.kv_u64("created", self.created);
        jw.kv_str("model", self.model_name);
        jw.key("choices");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", 0);
        jw.key("delta");
        jw.begin_obj();
        if !self.sent_role {
            jw.kv_str("role", "assistant");
            self.sent_role = true;
        }
        jw.key("tool_calls");
        jw.begin_arr();
        jw.begin_obj();
        jw.kv_u64("index", idx as u64);
        jw.kv_str("id", &tc.id);
        jw.kv_str("type", "function");
        jw.key("function");
        jw.begin_obj();
        jw.kv_str("name", &tc.name);
        jw.kv_str("arguments", &tc.arguments_json);
        jw.end_obj();
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        jw.kv_null("finish_reason");
        jw.end_obj();
        jw.end_arr();
        jw.end_obj();
        let frame = format!("data: {}\n\n", jw.finish());
        write_chunk(w, frame.as_bytes())
    }

    fn flush_phase<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        match self.phase {
            Mistral5Phase::Content => {
                let tail = format!("{}{}", self.decoder.flush(), self.stop_det.flush());
                if !tail.is_empty() {
                    self.full_text.push_str(&tail);
                    self.emit_delta(w, "content", &tail)?;
                }
            }
            Mistral5Phase::Thinking => {
                let rem = self.decoder.flush();
                if !rem.is_empty() {
                    self.full_reasoning.push_str(&rem);
                    self.emit_delta(w, "reasoning_content", &rem)?;
                }
            }
            Mistral5Phase::ToolName => {
                let rem = self.decoder.flush();
                self.tool_name.push_str(&rem);
            }
            Mistral5Phase::ToolCallId => {
                let rem = self.decoder.flush();
                self.tool_call_id.push_str(&rem);
            }
            Mistral5Phase::ToolArgs => {
                let rem = self.decoder.flush();
                self.tool_args.push_str(&rem);
                let name = self.tool_name.trim().to_string();
                if !name.is_empty() {
                    let raw_args = self.tool_args.trim();
                    let args_json = if raw_args.is_empty() {
                        "{}".to_string()
                    } else if JsonValue::parse(raw_args).is_ok() {
                        raw_args.to_string()
                    } else {
                        let mut s = String::from("{\"raw\":");
                        JsonValue::Str(raw_args.to_string()).write_json(&mut s, false);
                        s.push('}');
                        s
                    };
                    let idx = self.tool_calls.len();
                    let call_id = self.tool_call_id.trim();
                    let tc = ChatToolCall {
                        id: if call_id.is_empty() {
                            format!("call_{}_{}", self.created, idx)
                        } else {
                            call_id.to_string()
                        },
                        name,
                        arguments_json: args_json,
                    };
                    self.emit_tool_call(w, idx, &tc)?;
                    self.tool_calls.push(tc);
                }
                self.tool_name.clear();
                self.tool_call_id.clear();
                self.tool_args.clear();
            }
        }
        Ok(())
    }

    fn push_token<W: Write + ?Sized>(
        &mut self,
        tok: &Tokenizer,
        tok_id: u32,
        w: &mut W,
    ) -> io::Result<bool> {
        if Some(tok_id) == self.tok_think_open {
            self.flush_phase(w)?;
            self.phase = Mistral5Phase::Thinking;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_think_close {
            self.flush_phase(w)?;
            self.phase = Mistral5Phase::Content;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_tool_calls {
            self.flush_phase(w)?;
            self.tool_name.clear();
            self.tool_call_id.clear();
            self.tool_args.clear();
            self.tool_ticks = 0;
            self.phase = Mistral5Phase::ToolName;
            return Ok(false);
        }
        if Some(tok_id) == self.tok_call_id {
            if self.phase == Mistral5Phase::ToolName {
                let rem = self.decoder.flush();
                self.tool_name.push_str(&rem);
                self.phase = Mistral5Phase::ToolCallId;
            }
            return Ok(false);
        }
        if Some(tok_id) == self.tok_args {
            if matches!(self.phase, Mistral5Phase::ToolName | Mistral5Phase::ToolCallId) {
                let rem = self.decoder.flush();
                if self.phase == Mistral5Phase::ToolName {
                    self.tool_name.push_str(&rem);
                } else {
                    self.tool_call_id.push_str(&rem);
                }
                self.phase = Mistral5Phase::ToolArgs;
            }
            return Ok(false);
        }
        if tok.is_control_token(tok_id) {
            return Ok(false);
        }

        let piece = self.decoder.push_token(tok, tok_id);
        if piece.is_empty() {
            return Ok(false);
        }
        match self.phase {
            Mistral5Phase::Thinking => {
                self.full_reasoning.push_str(&piece);
                self.emit_delta(w, "reasoning_content", &piece)?;
            }
            Mistral5Phase::ToolName => {
                self.tool_name.push_str(&piece);
            }
            Mistral5Phase::ToolCallId => {
                self.tool_call_id.push_str(&piece);
            }
            Mistral5Phase::ToolArgs => {
                self.tool_args.push_str(&piece);
                self.tool_ticks += 1;
                if self.stream && (self.tool_ticks & 15) == 0 {
                    write_chunk(w, b": keepalive\n\n")?;
                }
            }
            Mistral5Phase::Content => {
                let (safe, stopped) = self.stop_det.push(&piece);
                if !safe.is_empty() {
                    self.full_text.push_str(&safe);
                    self.emit_delta(w, "content", &safe)?;
                }
                if stopped {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn finish<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        if self.phase == Mistral5Phase::ToolName && !self.tool_name.trim().is_empty() {
            let rem = self.decoder.flush();
            self.tool_name.push_str(&rem);
            self.phase = Mistral5Phase::ToolArgs;
        }
        self.flush_phase(w)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_mistral5_chat_sse(
    eng: &mut Engine,
    prompt: &str,
    sys_bytes: usize,
    turn_bytes: usize,
    params: &SamplingParams,
    stream: bool,
    id: &str,
    created: u64,
    model_name: &str,
    w: &mut TcpStream,
) -> Result<InklingChatStats, GenError> {
    let pool = &eng.pool;
    let lm = eng
        .loaded
        .as_mut()
        .ok_or_else(|| GenError::Engine("no model loaded".into()))?;
    let (prompt_tokens, sys_tok_len, turn_tok_len) =
        prepare_prompt_tokens(lm, prompt, sys_bytes, turn_bytes)?;
    if stream {
        send_chunked_headers(w, "text/event-stream").map_err(GenError::Io)?;
    }

    #[cfg(target_os = "macos")]
    let use_metal_sample = lm.model.has_metal_sample()
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0;
    #[cfg(not(target_os = "macos"))]
    let use_metal_sample = false;

    let mut parser = Mistral5Stream::new(
        &lm.model.tokenizer,
        &params.stop,
        stream,
        id,
        created,
        model_name,
    );

    let (total_prompt, eval_tokens, eval_ns, done_reason) = if use_metal_sample {
        #[cfg(target_os = "macos")]
        {
            let peer_fd = crate::sys::stream_peer_fd(w);
            let (total_prompt, eval_tokens, _prompt_ns, eval_ns, done_reason) =
                run_metal_sample_loop(
                    lm,
                    prompt,
                    &prompt_tokens,
                    sys_tok_len,
                    sys_bytes,
                    turn_tok_len,
                    turn_bytes,
                    params,
                    peer_fd,
                    |tok, next_tok| parser.push_token(tok, next_tok, w),
                )?;
            parser.finish(w).map_err(GenError::Io)?;
            (total_prompt, eval_tokens, eval_ns, done_reason)
        }
        #[cfg(not(target_os = "macos"))]
        unreachable!()
    } else {
        let raw_prompt_len = prompt_tokens.len();
        let (total_prompt, _eval_prompt, mut pos) = lm
            .model
            .prefill(&mut lm.state, pool, &prompt_tokens)
            .map_err(GenError::Engine)?;
        sync_cached_bytes_after_prefill(
            &lm.model.tokenizer,
            &mut lm.state,
            prompt,
            total_prompt,
            raw_prompt_len,
        );
        let mut sampler = Sampler::new(params.seed);
        let mut recent = prompt_tokens;
        let mut loop_det = LoopDetector::new();
        let mut eval_tokens = 0usize;
        let mut done_reason = "length";
        let t_eval = Instant::now();
        let max_steps = params
            .max_tokens
            .min(lm.model.cfg.max_seq_len.saturating_sub(pos));
        let mut ready = None;
        for step in 0..max_steps {
            let next_tok = ready.take().unwrap_or_else(|| sampler.sample(&mut lm.state.logits, &recent, params));
            eval_tokens += 1;
            if lm.model.tokenizer.is_stop_token(next_tok) {
                done_reason = "stop";
                break;
            }
            if loop_det.push_and_check(next_tok) {
                done_reason = "length";
                break;
            }
            if gen_cancel_requested() {
                lm.state.invalidate_live_cache();
                done_reason = "cancelled";
                break;
            }
            if (eval_tokens & 15) == 0 && crate::sys::tcp_peer_closed(w) {
                return Err(GenError::Io(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "client disconnected",
                )));
            }
            let stopped = parser
                .push_token(&lm.model.tokenizer, next_tok, w)
                .map_err(GenError::Io)?;
            if stopped {
                done_reason = "stop";
                break;
            }
            recent.push(next_tok);
            if step + 1 < max_steps && pos < lm.model.cfg.max_seq_len {
                ready = lm.model.advance_generation(
                    &mut lm.state, pool, next_tok, pos, max_steps - step - 1,
                    &mut sampler, &recent, params,
                )
                    .map_err(GenError::Engine)?;
                record_cached_token(&lm.model.tokenizer, &mut lm.state, next_tok);
                pos += 1;
            }
        }
        parser.finish(w).map_err(GenError::Io)?;
        (total_prompt, eval_tokens, t_eval.elapsed().as_nanos() as u64, done_reason)
    };

    let tps = if eval_ns > 0 {
        (eval_tokens as f64) / (eval_ns as f64 / 1e9)
    } else {
        0.0
    };
    eng.requests_served += 1;
    eng.prompt_tokens_total += total_prompt as u64;
    eng.gen_tokens_total += eval_tokens as u64;
    eng.last_decode_tps = tps;
    eng.sync_snap();

    Ok(InklingChatStats {
        full_text: parser.full_text,
        full_reasoning: parser.full_reasoning,
        tool_calls: parser.tool_calls,
        prompt_tokens: total_prompt,
        eval_tokens,
        done_reason,
    })
}

// ============================================================================
// Request Parsing & HTTP Response Helpers
// ============================================================================

fn parse_json_body(req: &HttpRequest) -> Result<JsonValue, String> {
    if req.body.is_empty() {
        return Ok(JsonValue::Object(Vec::new()));
    }
    let s = std::str::from_utf8(&req.body).map_err(|_| "invalid UTF-8 in body".to_string())?;
    JsonValue::parse(s)
}

const IMAGE_MARKER: &str = "\u{0}nanollama-image\u{0}";

fn image_fields(value: &JsonValue) -> bool {
    value.get("image").is_some() || value.get("image_url").is_some()
        || matches!(value.get("images"), Some(v) if !matches!(v, JsonValue::Array(items) if items.is_empty()))
}

fn unsupported_image(body: &JsonValue) -> bool {
    let part = |v: &JsonValue| image_fields(v) || v.get_str("type").is_some_and(|s| s.contains("image"));
    let content = |v: &JsonValue| part(v) || matches!(v, JsonValue::Array(parts) if parts.iter().any(part));
    image_fields(body) || body.get("prompt").is_some_and(content)
        || body.get_array("messages").unwrap_or_default().iter().any(|m| {
            image_fields(m) || m.get("content").is_some_and(content)
        })
}

fn inline_image<'a>(
    body: &'a JsonValue,
    messages: &mut [ChatMessage],
) -> Result<Option<&'a str>, String> {
    if image_fields(body) {
        return Err("Use image_url parts inside message content".into());
    }
    let mut image = None;
    for (item, msg) in body
        .get_array("messages")
        .unwrap_or_default()
        .iter()
        .zip(messages)
    {
        if image_fields(item) {
            return Err("Use image_url parts inside message content".into());
        }
        if matches!(item.get("content"), Some(JsonValue::Object(_))) {
            return Err("Expected an array of content parts".into());
        }
        let Some(parts) = item.get_array("content") else {
            continue;
        };
        let mut offset = 0;
        for part in parts {
            let kind = part.get_str("type").unwrap_or("text");
            if matches!(kind, "image_url" | "input_image") || part.get("image_url").is_some() {
                if image.is_some() || msg.role != "user" {
                    return Err("Expected one user image per request".into());
                }
                let field = part.get("image_url").ok_or("Missing image_url")?;
                image = Some(
                    field
                        .get_str("url")
                        .or_else(|| field.as_str())
                        .ok_or("Invalid image_url")?,
                );
                if msg.content.contains(IMAGE_MARKER) {
                    return Err("Reserved image marker".into());
                }
                msg.content.insert_str(offset, IMAGE_MARKER);
            } else if part.get("image").is_some() || part.get("images").is_some() {
                return Err("Expected image_url".into());
            } else if matches!(kind, "text" | "input_text") {
                offset += part
                    .as_str()
                    .or_else(|| part.get_str("text"))
                    .unwrap_or("")
                    .len();
            } else if kind.contains("image") {
                return Err("Unsupported image part".into());
            }
        }
    }
    Ok(image)
}

fn extract_message_content(val: Option<&JsonValue>) -> String {
    match val {
        Some(JsonValue::Str(s)) => s.clone(),
        Some(JsonValue::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    JsonValue::Str(s) => out.push_str(s),
                    JsonValue::Object(_) => {
                        let ty = part.get_str("type").unwrap_or("text");
                        if matches!(ty, "text" | "input_text") {
                            if let Some(t) = part.get_str("text") {
                                out.push_str(t);
                            }
                        }
                    }
                    _ => {}
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn parse_chat_messages(body: &JsonValue) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(arr) = body.get_array("messages") {
        for item in arr {
            let role = item.get_str("role").unwrap_or("user").to_string();
            let name = item.get_str("name").map(str::to_string);
            let content = extract_message_content(item.get("content"));
            let reasoning_content = item
                .get_str("reasoning_content")
                .or_else(|| item.get_str("reasoning"))
                .map(str::to_string);
            let tool_call_id = item.get_str("tool_call_id").map(str::to_string);
            let mut tool_calls = Vec::new();
            if let Some(tcs) = item.get_array("tool_calls") {
                for tc in tcs {
                    let id = tc.get_str("id").unwrap_or("").to_string();
                    let fn_obj = tc.get("function").unwrap_or(tc);
                    let fn_name = fn_obj.get_str("name").unwrap_or("").to_string();
                    let arguments_json = match fn_obj.get("arguments") {
                        Some(JsonValue::Str(s)) => s.clone(),
                        Some(other) => other.to_canonical_json(true),
                        None => "{}".to_string(),
                    };
                    if !fn_name.is_empty() {
                        tool_calls.push(ChatToolCall {
                            id,
                            name: fn_name,
                            arguments_json,
                        });
                    }
                }
            }
            out.push(ChatMessage {
                role,
                name,
                content,
                reasoning_content,
                tool_calls,
                tool_call_id,
            });
        }
    }
    out
}

fn parse_chat_tools(body: &JsonValue) -> Vec<ChatToolSpec> {
    let mut out = Vec::new();
    if let Some(arr) = body.get_array("tools") {
        for tool in arr {
            let tool_type = tool.get_str("type").unwrap_or("function").to_string();
            let fn_obj = tool.get("function").unwrap_or(tool);
            let Some(name) = fn_obj.get_str("name") else {
                continue;
            };
            let description = fn_obj.get_str("description").unwrap_or("").to_string();
            let parameters = fn_obj
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| JsonValue::Object(Vec::new()));
            out.push(ChatToolSpec {
                tool_type,
                name: name.to_string(),
                description,
                parameters,
            });
        }
    }
    out
}

fn parse_reasoning_effort(body: &JsonValue) -> Option<String> {
    if let Some(v) = body.get("reasoning_effort") {
        match v {
            JsonValue::Str(s) => return Some(s.clone()),
            JsonValue::Number(n) if n.is_finite() => return Some(format!("{n}")),
            _ => {}
        }
    }
    if let Some(r) = body.get("reasoning") {
        if let Some(s) = r.get_str("effort") {
            return Some(s.to_string());
        }
    }
    None
}

fn extract_embed_inputs(body: &JsonValue) -> Vec<String> {
    if let Some(s) = body.get_str("input").or_else(|| body.get_str("prompt")) {
        return vec![s.to_string()];
    }
    if let Some(arr) = body.get_array("input") {
        return arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
    }
    Vec::new()
}

fn parse_ollama_options(body: &JsonValue) -> SamplingParams {
    let mut p = SamplingParams::default();
    let opts = body.get("options").unwrap_or(body);
    if let Some(v) = opts.get_f64("temperature") {
        p.temperature = v as f32;
    }
    if let Some(v) = opts.get_usize("top_k") {
        p.top_k = v;
    }
    if let Some(v) = opts.get_f64("top_p") {
        p.top_p = v as f32;
    }
    if let Some(v) = opts.get_f64("min_p") {
        p.min_p = v as f32;
    }
    if let Some(v) = opts.get_f64("repeat_penalty") {
        p.repeat_penalty = v as f32;
    }
    if let Some(v) = opts.get_usize("repeat_last_n") {
        p.repeat_last_n = v;
    }
    if let Some(v) = opts.get_i64("seed") {
        if v >= 0 {
            p.seed = Some(v as u64);
        }
    }
    if let Some(v) = opts.get_i64("num_predict") {
        if v > 0 {
            p.max_tokens = v as usize;
        }
    }
    if let Some(arr) = opts.get_array("stop").or_else(|| body.get_array("stop")) {
        p.stop = arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
    } else if let Some(s) = opts.get_str("stop").or_else(|| body.get_str("stop")) {
        p.stop.push(s.to_string());
    }
    p
}

fn parse_openai_options(body: &JsonValue) -> SamplingParams {
    let mut p = SamplingParams {
        repeat_penalty: 1.0,
        max_tokens: 4096,
        ..SamplingParams::default()
    };
    if let Some(v) = body.get_f64("temperature") {
        p.temperature = v as f32;
    }
    if let Some(v) = body
        .get_f64("repeat_penalty")
        .or_else(|| body.get_f64("repetition_penalty"))
    {
        p.repeat_penalty = v as f32;
    }
    if let Some(v) = body.get_usize("top_k") {
        p.top_k = v;
    }
    if let Some(v) = body.get_f64("top_p") {
        p.top_p = v as f32;
    }
    if let Some(v) = body.get_f64("min_p") {
        p.min_p = v as f32;
    }
    if let Some(v) = body.get_f64("presence_penalty") {
        p.presence_penalty = v as f32;
    }
    if let Some(v) = body.get_f64("frequency_penalty") {
        p.frequency_penalty = v as f32;
    }
    if let Some(v) = body.get_usize("max_tokens").or_else(|| body.get_usize("max_completion_tokens")) {
        p.max_tokens = v;
    }
    if let Some(v) = body.get_i64("seed") {
        if v >= 0 {
            p.seed = Some(v as u64);
        }
    }
    if let Some(arr) = body.get_array("stop") {
        p.stop = arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
    } else if let Some(s) = body.get_str("stop") {
        p.stop.push(s.to_string());
    }
    p
}

/// Apply model-family recommended defaults for OpenAI requests when the caller omitted a parameter.
/// LiquidAI recommends `temperature=0.3`, `min_p=0.15`, `repetition_penalty=1.05` for LFM2/LFM2.5
/// to prevent degenerate repetition loops on small hybrid models.
fn apply_model_openai_defaults(arch: &str, body: &JsonValue, params: &mut SamplingParams) {
    if matches!(arch, "lfm2" | "lfm2moe") {
        if body.get_f64("temperature").is_none() {
            params.temperature = 0.3;
        }
        if body.get_f64("min_p").is_none() {
            params.min_p = 0.15;
        }
        if body.get_f64("repeat_penalty").is_none() && body.get_f64("repetition_penalty").is_none() {
            params.repeat_penalty = 1.05;
        }
    } else if arch == "minicpm5_moe" {
        // OpenBMB recommends temperature=1.0, top_p=0.95, min_p=0.0, top_k=0 for thinking mode
        // (explicitly warning that non-zero min_p can trigger repetition loops).
        if body.get_f64("temperature").is_none() {
            params.temperature = 1.0;
        }
        if body.get_f64("top_p").is_none() {
            params.top_p = 0.95;
        }
        if body.get_f64("min_p").is_none() {
            params.min_p = 0.0;
        }
        if body.get_usize("top_k").is_none() {
            params.top_k = 0;
        }
    } else if matches!(arch, "gemma4" | "muse-glimmer") {
        // Gemma 4 and Muse Glimmer defaults: temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, repeat_penalty=1.0.
        if body.get_f64("temperature").is_none() {
            params.temperature = 1.0;
        }
        if body.get_f64("top_p").is_none() {
            params.top_p = 0.95;
        }
        if body.get_f64("min_p").is_none() {
            params.min_p = 0.0;
        }
        if body.get_usize("top_k").is_none() {
            params.top_k = 64;
        }
        if body.get_f64("repeat_penalty").is_none() && body.get_f64("repetition_penalty").is_none() {
            params.repeat_penalty = 1.0;
        }
    } else if matches!(arch, "qwen3next" | "qwen35moe" | "qwen35") {
        // Qwen3-Coder / Qwen3.5 recommended defaults: temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, repeat_penalty=1.0.
        if body.get_f64("temperature").is_none() {
            params.temperature = 0.7;
        }
        if body.get_f64("top_p").is_none() {
            params.top_p = 0.8;
        }
        if body.get_f64("min_p").is_none() {
            params.min_p = 0.0;
        }
        if body.get_usize("top_k").is_none() {
            params.top_k = 20;
        }
        if body.get_f64("repeat_penalty").is_none() && body.get_f64("repetition_penalty").is_none() {
            params.repeat_penalty = 1.0;
        }
    } else if arch == "qwen4exp" {
        // Qwen4 default sampling params: temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, repeat_penalty=1.0.
        if body.get_f64("temperature").is_none() {
            params.temperature = 1.0;
        }
        if body.get_f64("top_p").is_none() {
            params.top_p = 0.95;
        }
        if body.get_f64("min_p").is_none() {
            params.min_p = 0.0;
        }
        if body.get_usize("top_k").is_none() {
            params.top_k = 20;
        }
        if body.get_f64("repeat_penalty").is_none() && body.get_f64("repetition_penalty").is_none() {
            params.repeat_penalty = 1.0;
        }
    } else if arch == "nemochonk" {
        // Mistral 5 NemoChonk recommended sampling: temperature=1.0, top_p=1.0, min_p=0.005, top_k=0, repeat_penalty=1.0.
        if body.get_f64("temperature").is_none() {
            params.temperature = 1.0;
        }
        if body.get_f64("top_p").is_none() {
            params.top_p = 1.0;
        }
        if body.get_f64("min_p").is_none() {
            params.min_p = 0.005;
        }
        if body.get_usize("top_k").is_none() {
            params.top_k = 0;
        }
        if body.get_f64("repeat_penalty").is_none() && body.get_f64("repetition_penalty").is_none() {
            params.repeat_penalty = 1.0;
        }
    }
}

fn status_text(code: u16) -> &'static str {
    match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

fn send_response(w: &mut TcpStream, code: u16, content_type: &str, body: &[u8]) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {code} {}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Connection: keep-alive\r\n\r\n",
        status_text(code),
        body.len()
    );
    w.write_all(header.as_bytes())?;
    if !body.is_empty() {
        w.write_all(body)?;
    }
    w.flush()
}

fn send_json(w: &mut TcpStream, code: u16, json: &str) -> io::Result<()> {
    send_response(w, code, "application/json", json.as_bytes())
}

fn send_json_error(w: &mut TcpStream, code: u16, msg: &str) -> io::Result<()> {
    let mut jw = JsonWriter::with_capacity(64 + msg.len());
    jw.begin_obj();
    jw.kv_str("error", msg);
    jw.end_obj();
    send_json(w, code, &jw.finish())
}

fn send_chunked_headers(w: &mut TcpStream, content_type: &str) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: {content_type}\r\n\
         Transfer-Encoding: chunked\r\n\
         Cache-Control: no-cache\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Connection: keep-alive\r\n\r\n"
    );
    w.write_all(header.as_bytes())?;
    w.flush()
}

fn write_chunk<W: Write + ?Sized>(w: &mut W, data: &[u8]) -> io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let mut frame = Vec::with_capacity(data.len() + 24);
    let _ = std::io::Write::write_fmt(&mut frame, format_args!("{:x}\r\n", data.len()));
    frame.extend_from_slice(data);
    frame.extend_from_slice(b"\r\n");
    w.write_all(&frame)?;
    w.flush()
}

fn write_chunk_end(w: &mut TcpStream) -> io::Result<()> {
    w.write_all(b"0\r\n\r\n")?;
    w.flush()
}

#[allow(dead_code)]
fn _path_check(_p: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_misplaced_images() {
        for raw in [
            r#"{"image":"bad"}"#,
            r#"{"messages":[{"content":"hello","image":"bad"}]}"#,
            r#"{"messages":[{"content":"hello","images":["bad"]}]}"#,
            r#"{"messages":[{"content":[{"type":"image_url"}]}]}"#,
        ] {
            let body = JsonValue::parse(raw).unwrap();
            assert!(unsupported_image(&body));
            assert!(inline_image(&body, &mut parse_chat_messages(&body)).is_err());
        }
        assert!(!unsupported_image(&JsonValue::parse(r#"{"images":[],"prompt":"image"}"#).unwrap()));
    }

    #[test]
    fn openai_image_position_and_validation() {
        let parse = |parts: &str| {
            let json = format!(r#"{{"messages":[{{"role":"user","content":[{parts}]}}]}}"#);
            let body = JsonValue::parse(&json)?;
            let mut msgs = parse_chat_messages(&body);
            let url = inline_image(&body, &mut msgs)?.map(str::to_owned);
            Ok::<_, String>((url, msgs.remove(0).content))
        };
        let part = r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}"#;
        let (url, text) = parse(&format!(r#""before",{part},"after""#)).unwrap();
        assert_eq!(url.unwrap(), "data:image/png;base64,AAAA");
        assert_eq!(text, format!("before{IMAGE_MARKER}after"));
        assert!(parse(&format!("{part},{part}")).is_err());
        assert!(parse(r#"{"type":"image_url"}"#).is_err());
        assert_eq!(parse(r#""plain""#).unwrap(), (None, "plain".into()));
    }

    #[test]
    fn slots_respect_pressure_and_private_cache_budget() {
        let g = 1u64 << 30;
        assert_eq!(slot_limit(4, 128 * g, 34 * g, g, g, 1), 4);
        assert_eq!(slot_limit(8, 128 * g, 34 * g, 26 * g, g, 1), 2);
        assert_eq!(slot_limit(8, 128 * g, 34 * g, 26 * g, g, 2), 1);
        assert_eq!(slot_limit(32, 0, g, g, u64::MAX, 1), 1);
    }

    #[test]
    fn cancellation_is_scoped_and_wildcard_reaches_all() {
        let a = Arc::new(AtomicBool::new(false));
        let b = Arc::new(AtomicBool::new(false));
        ACTIVE
            .lock()
            .unwrap()
            .extend([("a".into(), a.clone()), ("b".into(), b.clone())]);
        assert_eq!(request_cancel(Some("missing")), None);
        assert_eq!(request_cancel(Some("b")).as_deref(), Some("b"));
        assert!(b.load(Ordering::SeqCst));
        assert!(!a.load(Ordering::SeqCst));
        request_cancel(Some("*"));
        assert!(a.load(Ordering::SeqCst));
        ACTIVE.lock().unwrap().clear();
    }

    #[test]
    fn find_wrapper_args_basic_and_edge_cases() {
        assert_eq!(find_wrapper_args_start("{\"name\":\"write\""), None);
        assert_eq!(find_wrapper_args_start("{\"name\":\"write\",\"args\":"), None);
        assert_eq!(
            find_wrapper_args_start("{\"name\":\"write\",\"args\":{"),
            Some((Some("write".to_string()), 23))
        );
        assert_eq!(
            find_wrapper_args_start(" { \"name\" : \"bash\" , \"arguments\" : { \"command\""),
            Some((Some("bash".to_string()), 35))
        );
        // args before name -> returns (None, offset) so caller can use header_buf
        assert_eq!(
            find_wrapper_args_start("{\"args\":{\"path\":\"a\"}"),
            Some((None, 8))
        );
        // string-encoded args -> None (fallback handles it)
        assert_eq!(
            find_wrapper_args_start("{\"name\":\"write\",\"args\":\"{\\\"a\\\":1}\"}"),
            None
        );
    }

    #[test]
    fn incremental_tool_streaming_preserves_nested_braces_and_escapes() {
        let mut s = InklingChatStream {
            tok_msg_model: None,
            tok_thinking: None,
            tok_text: None,
            tok_tool_json: None,
            tok_tool_text: None,
            tok_end_msg: None,
            phase: InklingPhase::ToolJson,
            decoder: StreamDecoder::new(TokenizerKind::ByteBpe),
            stop_det: StopDetector::new(&[]),
            header_buf: "write".to_string(),
            tool_buf: String::new(),
            tool_state: ToolStreamState::SeekingArgs,
            full_text: String::new(),
            full_reasoning: String::new(),
            tool_calls: Vec::new(),
            stream: true,
            sent_role: false,
            tool_ticks: 0,
            id: "chatcmpl-test",
            created: 42,
            model_name: "inkling",
        };
        let mut sink = Vec::new();
        let pieces = [
            "{\"name\":",
            "\"write\",",
            "\"args\":{",
            "\"path\":\"index.html\",",
            "\"content\":\"function f() { return \\\"a}\\\"; } — ⚙\"",
            "}}",
        ];
        for p in pieces {
            s.push_tool_piece(&mut sink, p).unwrap();
        }
        s.finalize_tool_call(&mut sink).unwrap();

        assert_eq!(s.tool_calls.len(), 1);
        assert_eq!(s.tool_calls[0].name, "write");
        let expected_args = "{\"path\":\"index.html\",\"content\":\"function f() { return \\\"a}\\\"; } — ⚙\"}";
        assert_eq!(s.tool_calls[0].arguments_json, expected_args);

        // Parse emitted SSE frames and confirm incremental streaming (>1 chunk!) and exact reassembly
        let raw = String::from_utf8(sink).unwrap();
        let mut reassembled = String::new();
        let mut n_chunks = 0usize;
        for line in raw.lines() {
            if let Some(json_str) = line.strip_prefix("data: ") {
                let v = JsonValue::parse(json_str).unwrap();
                let tc = &v.get_array("choices").unwrap()[0]
                    .get("delta")
                    .unwrap()
                    .get_array("tool_calls")
                    .unwrap()[0];
                let arg_part = tc.get("function").unwrap().get_str("arguments").unwrap();
                reassembled.push_str(arg_part);
                n_chunks += 1;
            }
        }
        assert_eq!(n_chunks, 4); // "{", "\"path\":...", "\"content\":...", "}"
        assert_eq!(reassembled, expected_args);
        let parsed = JsonValue::parse(&reassembled).unwrap();
        assert_eq!(parsed.get_str("path"), Some("index.html"));
        assert_eq!(
            parsed.get_str("content"),
            Some("function f() { return \"a}\"; } — ⚙")
        );
    }

    #[test]
    fn incremental_tool_streaming_empty_args_single_piece() {
        let mut s = InklingChatStream {
            tok_msg_model: None,
            tok_thinking: None,
            tok_text: None,
            tok_tool_json: None,
            tok_tool_text: None,
            tok_end_msg: None,
            phase: InklingPhase::ToolJson,
            decoder: StreamDecoder::new(TokenizerKind::ByteBpe),
            stop_det: StopDetector::new(&[]),
            header_buf: "noop".to_string(),
            tool_buf: String::new(),
            tool_state: ToolStreamState::SeekingArgs,
            full_text: String::new(),
            full_reasoning: String::new(),
            tool_calls: Vec::new(),
            stream: true,
            sent_role: false,
            tool_ticks: 0,
            id: "chatcmpl-test",
            created: 42,
            model_name: "inkling",
        };
        let mut sink = Vec::new();
        s.push_tool_piece(&mut sink, "{\"name\":\"noop\",\"args\":{}}")
            .unwrap();
        s.finalize_tool_call(&mut sink).unwrap();
        assert_eq!(s.tool_calls.len(), 1);
        assert_eq!(s.tool_calls[0].name, "noop");
        assert_eq!(s.tool_calls[0].arguments_json, "{}");
    }

    #[test]
    fn chatml_stream_splits_think_content_and_tool_calls() {
        let mut cm = ChatMlStream::new(true, "chatcmpl-cm", 99, "qwen3-8b");
        let mut sink = Vec::new();
        let full = "<think>\nStep 1: inspect.\n</think>\n\nChecking files.\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.py\"}}\n</tool_call>";
        // Feed 2 bytes at a time to stress tag holdback boundaries!
        let bytes = full.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let end = (i + 2).min(bytes.len());
            cm.push_text(&mut sink, std::str::from_utf8(&bytes[i..end]).unwrap())
                .unwrap();
            i = end;
        }
        cm.finish(&mut sink).unwrap();
        assert_eq!(cm.full_reasoning, "\nStep 1: inspect.\n");
        assert_eq!(cm.full_text, "Checking files.\n");
        assert_eq!(cm.tool_calls.len(), 1);
        assert_eq!(cm.tool_calls[0].name, "read");
        assert_eq!(cm.tool_calls[0].arguments_json, "{\"path\": \"a.py\"}");
    }

    #[test]
    fn gemma4_tool_call_and_json_conversion() {
        let (name, args) = parse_gemma4_tool_call(
            "call:default:read_file{line_start:10,path:<|\"|>src/main.rs<|\"|>,query:<|\"|>hello \"world\"\nline2<|\"|>}",
        )
        .unwrap();
        assert_eq!(name, "read_file");
        let v = JsonValue::parse(&args).unwrap();
        assert_eq!(v.get_str("path"), Some("src/main.rs"));
        assert_eq!(v.get_i64("line_start"), Some(10));
        assert_eq!(v.get_str("query"), Some("hello \"world\"\nline2"));

        let (name2, args2) = parse_gemma4_tool_call("call:get_time{}").unwrap();
        assert_eq!(name2, "get_time");
        assert_eq!(args2, "{}");
    }

    #[test]
    fn chatml_stream_parses_qwen3_xml_tool_calls_and_prefilled_think() {
        let mut cm = ChatMlStream::new(true, "chatcmpl-q3", 101, "qwen3-coder-next");
        cm.phase = ChatMlPhase::Think;
        let mut sink = Vec::new();
        let full = "Need to inspect main.rs.\n</think>\n\nI will read it.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>";
        cm.push_text(&mut sink, full).unwrap();
        cm.finish(&mut sink).unwrap();
        assert_eq!(cm.full_reasoning, "Need to inspect main.rs.\n");
        assert_eq!(cm.full_text, "I will read it.\n");
        assert_eq!(cm.tool_calls.len(), 1);
        assert_eq!(cm.tool_calls[0].name, "read_file");
        let parsed = JsonValue::parse(&cm.tool_calls[0].arguments_json).unwrap();
        assert_eq!(parsed.get_str("path"), Some("src/main.rs"));
        assert_eq!(parsed.get_i64("limit"), Some(50));
    }

    #[test]
    fn lfm25_pythonic_tool_calls_and_streaming() {
        let calls = parse_lfm_tool_calls(
            "[read(path='src/lib.rs', offset=10, limit=50), write(path=\"out.txt\", content='line1\\nline2', dry_run=False, opts={'tags': ['a', 'b'], 'n': None})]",
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "read");
        let a0 = JsonValue::parse(&calls[0].1).unwrap();
        assert_eq!(a0.get_str("path"), Some("src/lib.rs"));
        assert_eq!(a0.get_i64("offset"), Some(10));
        assert_eq!(a0.get_i64("limit"), Some(50));

        assert_eq!(calls[1].0, "write");
        let a1 = JsonValue::parse(&calls[1].1).unwrap();
        assert_eq!(a1.get_str("path"), Some("out.txt"));
        assert_eq!(a1.get_str("content"), Some("line1\nline2"));
        assert_eq!(a1.get_bool("dry_run"), Some(false));
        assert_eq!(
            a1.get("opts").unwrap().get_array("tags").unwrap()[1].as_str(),
            Some("b")
        );

        let mut cm = ChatMlStream::new(true, "chatcmpl-lfm", 102, "LFM2.5-8B-A1B");
        let mut sink = Vec::new();
        cm.push_text(&mut sink, "Let me check.").unwrap();
        cm.enter_lfm_tool_call(&mut sink).unwrap();
        cm.push_text(&mut sink, "[bash(command='ls -la')]").unwrap();
        cm.exit_lfm_tool_call(&mut sink).unwrap();
        cm.finish(&mut sink).unwrap();
        assert_eq!(cm.full_text, "Let me check.");
        assert_eq!(cm.tool_calls.len(), 1);
        assert_eq!(cm.tool_calls[0].name, "bash");
        let b = JsonValue::parse(&cm.tool_calls[0].arguments_json).unwrap();
        assert_eq!(b.get_str("command"), Some("ls -la"));
    }

    #[test]
    fn minicpm5_xml_cdata_tool_calls_and_streaming() {
        let tools = vec![
            ChatToolSpec {
                tool_type: "function".into(),
                name: "write".into(),
                description: "Write file".into(),
                parameters: JsonValue::parse(
                    r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}"#,
                )
                .unwrap(),
            },
            ChatToolSpec {
                tool_type: "function".into(),
                name: "read".into(),
                description: "Read file".into(),
                parameters: JsonValue::parse(
                    r#"{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}"#,
                )
                .unwrap(),
            },
        ];
        let mut cm = ChatMlStream::new(true, "chatcmpl-mcpm", 103, "MiniCPM5-15B-A2.5B")
            .with_tool_specs(&tools, true);
        cm.phase = ChatMlPhase::Think;
        let mut sink = Vec::new();
        let full = "Need to write JSON and XML.\n</think>\n\nWriting now.\n\
<function name=\"write\"><param name=\"path\">a.json</param><param name=\"content\"><![CDATA[{\"x\": 1, \"tag\": \"</function></param>\"}]]></param></function>\n\
<function name=\"read\"><param name=\"path\">a.json</param><param name=\"limit\">25</param></function>";
        // Stream 3 bytes at a time across every tag boundary
        let bytes = full.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let end = (i + 3).min(bytes.len());
            cm.push_text(&mut sink, std::str::from_utf8(&bytes[i..end]).unwrap())
                .unwrap();
            i = end;
        }
        cm.finish(&mut sink).unwrap();
        assert_eq!(cm.full_reasoning, "Need to write JSON and XML.\n");
        assert_eq!(cm.full_text, "Writing now.\n");
        assert_eq!(cm.tool_calls.len(), 2);
        assert_eq!(cm.tool_calls[0].name, "write");
        let a0 = JsonValue::parse(&cm.tool_calls[0].arguments_json).unwrap();
        assert_eq!(a0.get_str("path"), Some("a.json"));
        assert_eq!(
            a0.get_str("content"),
            Some("{\"x\": 1, \"tag\": \"</function></param>\"}")
        );
        assert_eq!(cm.tool_calls[1].name, "read");
        let a1 = JsonValue::parse(&cm.tool_calls[1].arguments_json).unwrap();
        assert_eq!(a1.get_str("path"), Some("a.json"));
        assert_eq!(a1.get_i64("limit"), Some(25));
    }

    #[test]
    fn loop_detector_catches_cycles_and_ignores_normal_output() {
        let mut ld = LoopDetector::new();
        // Normal varied token stream (1000 distinct/non-repeating tokens) must never trigger!
        for i in 0..1000u32 {
            assert!(!ld.push_and_check(i % 97 + (i / 97) * 100), "false positive at {i}");
        }
        // Degenerate 12-token cycle repeated 15 times (= 180 tokens) must trigger cleanly!
        let mut ld2 = LoopDetector::new();
        let mut triggered = false;
        for i in 0..220u32 {
            if ld2.push_and_check(1000 + (i % 12)) {
                triggered = true;
                assert!(i >= 159 && i < 200, "unexpected trigger point {i}");
                break;
            }
        }
        assert!(triggered, "failed to detect 12-token repetition loop");
    }

    #[test]
    fn gemma4_obj_to_json_recovers_trailing_comma_and_missing_brace() {
        let s1 = gemma4_obj_to_json(r#"{path:<|"|>foo.py<|"|>, line:42,}"#);
        let j1 = JsonValue::parse(&s1).expect("valid json after trailing comma");
        assert_eq!(j1.get_str("path"), Some("foo.py"));
        assert_eq!(j1.get_i64("line"), Some(42));

        let s2 = gemma4_obj_to_json(r#"{path:<|"|>bar.py<|"|>, content:<|"|>hello<|"|>"#);
        let j2 = JsonValue::parse(&s2).expect("valid json after missing brace");
        assert_eq!(j2.get_str("path"), Some("bar.py"));
        assert_eq!(j2.get_str("content"), Some("hello"));
    }

    #[test]
    fn mistral5_stream_splits_thinking_content_and_tool_calls() {
        let dir = std::env::temp_dir().join(format!("m5-stream-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let tk_path = dir.join("tekken.json");
        crate::nemochonk::test_helpers::build_synthetic_nemochonk_dir(&dir);
        let tok = Tokenizer::from_tekken_json(&tk_path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let mut st = Mistral5Stream::new(&tok, &[], true, "chatcmpl-m5", 777, "nemochonk");
        let mut sink = Vec::new();
        let seq = tok.encode(
            "[THINK]step 1[/THINK]Done.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}[TOOL_CALLS]ping[ARGS]{}",
            false,
        );
        for id in seq {
            assert!(!st.push_token(&tok, id, &mut sink).unwrap());
        }
        st.finish(&mut sink).unwrap();
        assert_eq!(st.full_reasoning, "step 1");
        assert_eq!(st.full_text, "Done.");
        assert_eq!(st.tool_calls.len(), 2);
        assert_eq!(st.tool_calls[0].name, "get_weather");
        let a0 = JsonValue::parse(&st.tool_calls[0].arguments_json).unwrap();
        assert_eq!(a0.get_str("city"), Some("Paris"));
        assert_eq!(st.tool_calls[1].name, "ping");
        assert_eq!(st.tool_calls[1].arguments_json, "{}");
        let sse = String::from_utf8(sink).unwrap();
        assert!(sse.contains("\"reasoning_content\":\"step 1\"") || sse.contains("\"reasoning_content\""));
        assert!(sse.contains("\"content\""));
        assert!(sse.contains("\"get_weather\""));
    }

    fn glimmer_parse(pieces: &[&str], direct: bool, stream: bool) -> (InklingChatStream<'static>, String) {
        let gguf = crate::glimmer::tests::tiny(crate::gguf::GgmlType::F32);
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        let mut out = InklingChatStream::new(&tok, &[], stream, "id", 42, "glimmer");
        let mut parser = GlimmerStream::new(direct, &[]);
        let mut bytes = vec![];
        for p in pieces {
            if let Some(id) = tok.token_id(p) {
                parser.token(&mut out, &mut bytes, &tok, id).unwrap();
            } else {
                // Exercise splits at every character in both headers and XML.
                for ch in p.chars() {
                    parser.push(&mut out, &mut bytes, &ch.to_string()).unwrap();
                }
            }
        }
        parser.finish(&mut out, &mut bytes).unwrap();
        (out, String::from_utf8(bytes).unwrap())
    }

    #[test]
    fn glimmer_channels_and_direct_reply() {
        let pieces = [" to=self", "<|message|>", "why", "<|eom|>", "<|start|>",
            "assistant to=user", "<|message|>", "Paris 🌍"];
        for stream in [true, false] {
            let (out, frames) = glimmer_parse(&pieces, false, stream);
            assert_eq!(out.full_reasoning, "why");
            assert_eq!(out.full_text, "Paris 🌍");
            assert_eq!(frames.contains("reasoning_content"), stream);
            assert_eq!(frames.contains("\"content\""), stream);
            assert!(!frames.contains("<|"));
        }
        let (out, _) = glimmer_parse(&["Paris"], true, true);
        assert_eq!(out.full_text, "Paris");
        assert!(out.full_reasoning.is_empty());
    }

    #[test]
    fn glimmer_commentary_and_parallel_atem() {
        let pieces = [" to=self", "<|message|>", "plan", "<|eom|>", "<|start|>",
            "assistant to=commentary", "<|message|>", "Checking", "<|eom|>", "<|start|>",
            "assistant to=bash", "<|message|>", r#"<atem:function_calls>
<atem:invoke name="bash">
<atem:parameter name="cmd"> ls && pwd </atem:parameter>
<atem:parameter name="n">3</atem:parameter>
<atem:parameter name="flag">false</atem:parameter>
<atem:parameter name="opts">{"args":[1,2]}</atem:parameter>
<atem:parameter name="empty">null</atem:parameter>
<atem:parameter name="list">[true,2]</atem:parameter>
</atem:invoke></atem:function_calls>"#,
            "<|eom|>", "<|start|>", "assistant to=read", "<|message|>",
            r#"<atem:function_calls><atem:invoke name="read"><atem:parameter name="path">a</atem:parameter></atem:invoke></atem:function_calls>"#];
        for stream in [true, false] {
            let (out, frames) = glimmer_parse(&pieces, false, stream);
            assert_eq!(out.full_reasoning, "plan");
            assert_eq!(out.full_text, "Checking");
            assert_eq!(out.tool_calls.len(), 2);
            assert_eq!(out.tool_calls[0].name, "bash");
            assert_eq!(out.tool_calls[0].arguments_json,
                r#"{"cmd":" ls && pwd ","n":3,"flag":false,"opts":{"args":[1,2]},"empty":null,"list":[true,2]}"#);
            assert_eq!(out.tool_calls[1].name, "read");
            assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id);
            assert_eq!(frames.matches("\"tool_calls\"").count(), if stream {2} else {0});
            assert!(!frames.contains("atem:"));
        }
        let (out, _) = glimmer_parse(&[" to=get_weather", "<|message|>",
            r#"<atem:parameter name="city">Paris</atem:parameter>"#], false, true);
        assert_eq!(out.tool_calls[0].name, "get_weather");
        assert_eq!(out.tool_calls[0].arguments_json, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn glimmer_tool_buffering_emits_sse_keepalives() {
        let pieces = [
            " to=write",
            "<|message|>",
            r#"<atem:function_calls><atem:invoke name="write"><atem:parameter name="path">index.html</atem:parameter><atem:parameter name="content"><!doctype html><html><body>hello world</body></html></atem:parameter></atem:invoke></atem:function_calls>"#,
            "<|eom|>",
        ];
        let (out_stream, frames_stream) = glimmer_parse(&pieces, false, true);
        assert_eq!(out_stream.tool_calls.len(), 1);
        assert_eq!(out_stream.tool_calls[0].name, "write");
        assert!(
            frames_stream.contains(": keepalive\n\n"),
            "expected SSE keepalive frames during buffered Glimmer tool call"
        );
        assert!(frames_stream.contains("\"tool_calls\""));

        let (out_nostream, frames_nostream) = glimmer_parse(&pieces, false, false);
        assert_eq!(out_nostream.tool_calls.len(), 1);
        assert!(frames_nostream.is_empty());
    }

    #[test]
    fn glimmer_sampling_defaults_and_overrides() {
        for (body, expected) in [("{}", (1.0, 0.95, 64)),
            (r#"{"temperature":0,"top_p":0.7,"top_k":0}"#, (0.0, 0.7, 0))] {
            let body = JsonValue::parse(body).unwrap();
            let mut p = parse_openai_options(&body);
            apply_model_openai_defaults("muse-glimmer", &body, &mut p);
            assert_eq!((p.temperature, p.top_p, p.top_k), expected);
        }
    }

}
