//! Bare-metal multi-architecture Transformer inference engine.
//!
//! Supports Llama 1/2/3/3.2, SmolLM/SmolLM2, Mistral, Qwen2/2.5, Qwen3, Phi-3,
//! Gemma/Gemma2, and Granite directly from zero-copy mmapped GGUF weights.
//!
//! Key memory & speed features:
//! - Zero-copy mmapped weights (no weight duplication in RAM)
//! - Quantized F16 or Q8_0 KV cache (2x to 3.5x smaller than F32)
//! - Zero heap allocations during the token forward pass
//! - Fused QKV and FFN Gate+Up parallel dispatches (fewer thread barriers)
//! - Prefix KV cache reuse across multi-turn conversations

use crate::decision::{
    compute_yarn_inv_freqs, ministral3_attn_scale, DecisionConfig, PreparedDecisionRead,
};
use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::inkling::{InklingState, InklingWeights};
#[cfg(target_os = "macos")]
use crate::inkling_metal::{InklingMetalEngine, InklingMetalState};
use crate::nemochonk::{resolve_nemochonk_dir, NemoChonkCpuState, NemoChonkWeights};
#[cfg(target_os = "macos")]
use crate::nemochonk_metal::{NemoChonkMetalEngine, NemoChonkMetalState};
#[cfg(target_os = "macos")]
use crate::universal_metal::{UniversalMetalEngine, UniversalMetalState};
use crate::pool::ThreadPool;
use crate::quant::{
    dequantize_row, f32_to_f16, prefers_q8_0, prefers_q8_k, quantize_row_q8_0, quantize_row_q8_k,
    BlockQ8K, BlockQ8_0, QK8_0, QK_K,
};
use crate::simd::{
    axpy_f16, axpy_q8_head, dot_f16_f32, dot_f32_slices, dot_q8_head_f32, geglu_inplace, rmsnorm,
    rmsnorm_inplace, softmax_inplace, swiglu_inplace, vec_dot_2rows, vec_dot_row, QuantInput,
};
use crate::tokenizer::Tokenizer;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    /// Interleaved pairs `(x[2i], x[2i+1])` — Llama, Mistral, Granite
    Norm,
    /// Split halves `(x[i], x[i + half])` — Qwen2, Qwen3, Phi-3, Gemma, StarCoder2
    Neox,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    SiLU,
    GeLU,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuant {
    F16,
    Q8_0,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ModelConfig {
    pub arch: String,
    pub name: String,
    pub vocab_size: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub train_ctx_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rope_style: RopeStyle,
    pub activation: Activation,
    pub embd_scale: f32,
    pub attn_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    pub kv_quant: KvQuant,
}

/// Zero-copy descriptor of a 2D weight matrix `[rows, cols]` inside the mmapped GGUF file.
#[derive(Clone, Copy)]
struct WeightRef {
    offset: usize,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl WeightRef {
    fn from_tensor(t: &TensorInfo) -> Result<Self, String> {
        if t.n_dims < 2 {
            return Err(format!("expected 2D tensor for '{}', got {}D", t.name, t.n_dims));
        }
        let cols = t.dims[0];
        let rows = t.dims[1];
        if cols % t.ggml_type.block_size() != 0 {
            return Err(format!(
                "tensor '{}' cols {} not divisible by block size {}",
                t.name,
                cols,
                t.ggml_type.block_size()
            ));
        }
        let row_bytes = t.ggml_type.row_bytes(cols);
        Ok(Self {
            offset: t.data_offset,
            ty: t.ggml_type,
            rows,
            cols,
            row_bytes,
        })
    }

    #[inline]
    fn row_slice<'a>(&self, mmap: &'a [u8], row: usize) -> &'a [u8] {
        let start = self.offset + row * self.row_bytes;
        &mmap[start..start + self.row_bytes]
    }
}

enum AttnProj {
    Split {
        wq: WeightRef,
        wk: WeightRef,
        wv: WeightRef,
    },
    FusedQkv {
        wqkv: WeightRef,
    },
}

enum FfnProj {
    Split {
        w_gate: WeightRef,
        w_up: WeightRef,
    },
    FusedGateUp {
        w_gate_up: WeightRef,
    },
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    post_attn_norm: Option<Vec<f32>>,
    attn_proj: AttnProj,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wo: WeightRef,
    bo: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Option<Vec<f32>>,
    ffn_proj: FfnProj,
    w_down: WeightRef,
}

// Lives on the model, so a reload or a different LoRA can never inherit a prefix.
// The snapshot is immutable. Each participating slot imports it once into its own KV.
#[cfg(target_os = "macos")]
#[derive(Default)]
pub struct PrefixExchange(std::sync::Mutex<Option<std::sync::Arc<SessionCacheEntry>>>);

pub struct Model {
    glimmer: Option<Box<crate::glimmer::Engine>>,
    pub qwen4_cpu: Option<Box<crate::qwen4_cpu::Qwen4CpuEngine>>,
    #[cfg(target_os = "macos")]
    pub prefix_exchange: Option<PrefixExchange>,
    /// Zero-copy Metal engines wrapping `gguf.mmap` — MUST be declared BEFORE `gguf` so
    /// Rust drops the `MTLBuffer`s before `Mmap::drop` calls `munmap`!
    #[cfg(target_os = "macos")]
    inkling_metal: Option<InklingMetalEngine>,
    #[cfg(target_os = "macos")]
    universal_metal: Option<UniversalMetalEngine>,
    /// Zero-copy Metal engine wrapping `nemochonk.store.shards` — declared BEFORE `nemochonk`
    /// so Rust drops the `MTLBuffer`s before `Mmap::drop` calls `munmap`!
    #[cfg(target_os = "macos")]
    nemochonk_metal: Option<NemoChonkMetalEngine>,
    pub gguf: GgufFile,
    pub cfg: ModelConfig,
    pub tokenizer: Tokenizer,
    token_embd: WeightRef,
    output_norm: Vec<f32>,
    output_weight: WeightRef,
    layers: Vec<LayerWeights>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    inkling: Option<InklingWeights>,
    nemochonk: Option<NemoChonkWeights>,
    pub decision: Option<DecisionConfig>,
    attn_temp_scale: f32,
    attn_temp_orig_ctx: usize,
    cpu_rope_inv_freqs: Vec<f32>,
}

/// Quantized KV cache backing store (zero per-token allocations).
enum KvStore {
    F16 {
        k: Vec<u16>,
        v: Vec<u16>,
    },
    Q8_0 {
        k_scales: Vec<f32>,
        k_qs: Vec<i8>,
        v_scales: Vec<f32>,
        v_qs: Vec<i8>,
    },
}

/// Pre-allocated inference scratch arena + KV cache. Zero allocations per token!
#[cfg(target_os = "macos")]
pub enum MetalSessionSnap {
    Universal(crate::universal_metal::UniversalSessionSnapshot),
    Inkling(crate::inkling_metal::InklingSessionSnapshot),
    NemoChonk(crate::nemochonk_metal::NemoChonkSessionSnapshot),
}

#[cfg(target_os = "macos")]
pub struct SessionCacheEntry {
    pub tokens: Vec<u32>,
    pub bytes: Vec<u8>,
    pub last_used: u64,
    pub total_bytes: usize,
    pub snap: MetalSessionSnap,
}

fn best_checkpoint(checkpoints: &[Vec<u32>], prompt: &[u32]) -> (usize, usize) {
    checkpoints
        .iter()
        .enumerate()
        .filter(|(_, t)| !t.is_empty() && t.len() < prompt.len() && prompt.starts_with(t))
        .map(|(i, t)| (i, t.len()))
        .max_by_key(|&(_, n)| n)
        .unwrap_or((0, 0))
}

#[test]
fn checkpoint_requires_exact_prefix_and_final_sampling_token() {
    let slots = [vec![1], vec![1, 2, 3, 4], vec![1, 2, 3]];
    assert_eq!(best_checkpoint(&slots, &[1, 2, 3, 4, 5]), (1, 4));
    assert_eq!(best_checkpoint(&slots, &[1, 2, 3, 4]), (2, 3));
    assert_eq!(best_checkpoint(&slots, &[1, 2, 3, 9]), (2, 3));
    assert_eq!(best_checkpoint(&slots, &[1, 8, 3, 4, 5]), (0, 1));
    assert_eq!(best_checkpoint(&slots, &[7, 2, 3, 4, 5]), (0, 0));
}

pub struct RunState {
    glimmer: Option<crate::glimmer::State>,
    pub qwen4_cpu: Option<Box<crate::qwen4_cpu::Qwen4CpuState>>,
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    att: Vec<f32>, // [n_head * max_seq_len]
    pub logits: Vec<f32>,
    xq_8_0: Vec<BlockQ8_0>,
    xq_8_k: Vec<BlockQ8K>,
    kv: KvStore,
    kv_dim: usize,
    max_seq_len: usize,
    pub cached_tokens: Vec<u32>,
    pub cached_bytes: Vec<u8>,
    /// Furthest KV position written into the live Metal KV cache since last clear/checkpoint restore.
    /// Used to verify exact SWA ring-buffer rewind safety (`kv_high_water - lcp <= swa_rewind_margin`).
    pub kv_high_water: usize,
    pub ckpt_high_water: [usize; 3],
    pub ckpt_tokens: [Vec<u32>; 3],
    pub ckpt_bytes: [Vec<u8>; 3],
    #[cfg(target_os = "macos")]
    pub session_cache: Vec<SessionCacheEntry>,
    #[cfg(target_os = "macos")]
    session_tick: u64,
    inkling: Option<InklingState>,
    #[cfg(target_os = "macos")]
    inkling_metal: Option<InklingMetalState>,
    #[cfg(target_os = "macos")]
    universal_metal: Option<UniversalMetalState>,
    nemochonk: Option<NemoChonkCpuState>,
    #[cfg(target_os = "macos")]
    nemochonk_metal: Option<NemoChonkMetalState>,
}

impl RunState {
    pub fn new(cfg: &ModelConfig) -> Self {
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let max_in = cfg.n_embd.max(cfg.ffn_dim).max(q_dim);
        let q8_0_blocks = (max_in + QK8_0 - 1) / QK8_0;
        let q8_k_blocks = (max_in + QK_K - 1) / QK_K;

        let total_kv_elems = cfg.n_layer * cfg.max_seq_len * kv_dim;
        let kv = match cfg.kv_quant {
            KvQuant::F16 => KvStore::F16 {
                k: vec![0u16; total_kv_elems],
                v: vec![0u16; total_kv_elems],
            },
            KvQuant::Q8_0 => {
                // Q8_0 requires head_dim divisible by 32; fall back to F16 otherwise.
                if cfg.head_dim % 32 == 0 {
                    let total_blocks = total_kv_elems / 32;
                    KvStore::Q8_0 {
                        k_scales: vec![0.0f32; total_blocks],
                        k_qs: vec![0i8; total_kv_elems],
                        v_scales: vec![0.0f32; total_blocks],
                        v_qs: vec![0i8; total_kv_elems],
                    }
                } else {
                    KvStore::F16 {
                        k: vec![0u16; total_kv_elems],
                        v: vec![0u16; total_kv_elems],
                    }
                }
            }
        };

        Self {
            x: vec![0.0; cfg.n_embd],
            xb: vec![0.0; cfg.n_embd],
            xb2: vec![0.0; q_dim.max(cfg.n_embd)],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            hb: vec![0.0; cfg.ffn_dim],
            hb2: vec![0.0; cfg.ffn_dim],
            att: vec![0.0; cfg.n_head * cfg.max_seq_len],
            logits: vec![0.0; cfg.vocab_size],
            xq_8_0: vec![BlockQ8_0::default(); q8_0_blocks],
            xq_8_k: vec![BlockQ8K::default(); q8_k_blocks],
            kv,
            kv_dim,
            max_seq_len: cfg.max_seq_len,
            cached_tokens: Vec::with_capacity(cfg.max_seq_len),
            cached_bytes: Vec::new(),
            kv_high_water: 0,
            ckpt_high_water: [0, 0, 0],
            ckpt_tokens: [Vec::new(), Vec::new(), Vec::new()],
            ckpt_bytes: [Vec::new(), Vec::new(), Vec::new()],
            #[cfg(target_os = "macos")]
            session_cache: Vec::new(),
            #[cfg(target_os = "macos")]
            session_tick: 0,
            glimmer: None,
            qwen4_cpu: None,
            inkling: None,
            #[cfg(target_os = "macos")]
            inkling_metal: None,
            #[cfg(target_os = "macos")]
            universal_metal: None,
            nemochonk: None,
            #[cfg(target_os = "macos")]
            nemochonk_metal: None,
        }
    }

    fn new_decision_cpu(cfg: &ModelConfig) -> Self {
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let max_in = cfg.n_embd.max(cfg.ffn_dim).max(q_dim);
        let q8_0_blocks = (max_in + QK8_0 - 1) / QK8_0;
        let q8_k_blocks = (max_in + QK_K - 1) / QK_K;
        Self {
            x: vec![0.0; cfg.n_embd],
            xb: vec![0.0; cfg.n_embd],
            xb2: vec![0.0; q_dim.max(cfg.n_embd)],
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            hb: vec![0.0; cfg.ffn_dim],
            hb2: vec![0.0; cfg.ffn_dim],
            att: Vec::new(),
            logits: Vec::new(),
            xq_8_0: vec![BlockQ8_0::default(); q8_0_blocks],
            xq_8_k: vec![BlockQ8K::default(); q8_k_blocks],
            kv: KvStore::F16 {
                k: Vec::new(),
                v: Vec::new(),
            },
            kv_dim,
            max_seq_len: cfg.max_seq_len,
            cached_tokens: Vec::new(),
            cached_bytes: Vec::new(),
            kv_high_water: 0,
            ckpt_high_water: [0, 0, 0],
            ckpt_tokens: [Vec::new(), Vec::new(), Vec::new()],
            ckpt_bytes: [Vec::new(), Vec::new(), Vec::new()],
            #[cfg(target_os = "macos")]
            session_cache: Vec::new(),
            #[cfg(target_os = "macos")]
            session_tick: 0,
            glimmer: None,
            qwen4_cpu: None,
            inkling: None,
            #[cfg(target_os = "macos")]
            inkling_metal: None,
            #[cfg(target_os = "macos")]
            universal_metal: None,
            nemochonk: None,
            #[cfg(target_os = "macos")]
            nemochonk_metal: None,
        }
    }

    fn new_inkling(w: &InklingWeights, cfg: &ModelConfig) -> Self {
        Self {
            x: vec![0.0; cfg.n_embd],
            xb: Vec::new(),
            xb2: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            hb: Vec::new(),
            hb2: Vec::new(),
            att: Vec::new(),
            logits: vec![0.0; cfg.vocab_size],
            xq_8_0: Vec::new(),
            xq_8_k: Vec::new(),
            kv: KvStore::F16 {
                k: Vec::new(),
                v: Vec::new(),
            },
            kv_dim: 0,
            max_seq_len: cfg.max_seq_len,
            cached_tokens: Vec::with_capacity(cfg.max_seq_len),
            cached_bytes: Vec::new(),
            kv_high_water: 0,
            ckpt_high_water: [0, 0, 0],
            ckpt_tokens: [Vec::new(), Vec::new(), Vec::new()],
            ckpt_bytes: [Vec::new(), Vec::new(), Vec::new()],
            #[cfg(target_os = "macos")]
            session_cache: Vec::new(),
            #[cfg(target_os = "macos")]
            session_tick: 0,
            glimmer: None,
            qwen4_cpu: None,
            inkling: Some(InklingState::new(w, cfg)),
            #[cfg(target_os = "macos")]
            inkling_metal: None,
            #[cfg(target_os = "macos")]
            universal_metal: None,
            nemochonk: None,
            #[cfg(target_os = "macos")]
            nemochonk_metal: None,
        }
    }

    #[cfg(target_os = "macos")]
    fn new_inkling_metal(eng: &InklingMetalEngine, cfg: &ModelConfig) -> Result<Self, String> {
        let mst = eng.new_state(cfg)?;
        Ok(Self {
            x: vec![0.0; cfg.n_embd],
            xb: Vec::new(),
            xb2: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            hb: Vec::new(),
            hb2: Vec::new(),
            att: Vec::new(),
            logits: vec![0.0; cfg.vocab_size],
            xq_8_0: Vec::new(),
            xq_8_k: Vec::new(),
            kv: KvStore::F16 {
                k: Vec::new(),
                v: Vec::new(),
            },
            kv_dim: 0,
            max_seq_len: cfg.max_seq_len,
            cached_tokens: Vec::with_capacity(cfg.max_seq_len),
            cached_bytes: Vec::new(),
            kv_high_water: 0,
            ckpt_high_water: [0, 0, 0],
            ckpt_tokens: [Vec::new(), Vec::new(), Vec::new()],
            ckpt_bytes: [Vec::new(), Vec::new(), Vec::new()],
            session_cache: Vec::new(),
            session_tick: 0,
            glimmer: None,
            qwen4_cpu: None,
            inkling: None,
            inkling_metal: Some(mst),
            universal_metal: None,
            nemochonk: None,
            nemochonk_metal: None,
        })
    }

    #[cfg(target_os = "macos")]
    fn new_universal_metal(eng: &UniversalMetalEngine, cfg: &ModelConfig) -> Result<Self, String> {
        let ust = eng.new_state(cfg)?;
        Ok(Self {
            x: vec![0.0; cfg.n_embd],
            xb: Vec::new(),
            xb2: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            hb: Vec::new(),
            hb2: Vec::new(),
            att: Vec::new(),
            logits: vec![0.0; cfg.vocab_size],
            xq_8_0: Vec::new(),
            xq_8_k: Vec::new(),
            kv: KvStore::F16 {
                k: Vec::new(),
                v: Vec::new(),
            },
            kv_dim: 0,
            max_seq_len: cfg.max_seq_len,
            cached_tokens: Vec::with_capacity(cfg.max_seq_len),
            cached_bytes: Vec::new(),
            kv_high_water: 0,
            ckpt_high_water: [0, 0, 0],
            ckpt_tokens: [Vec::new(), Vec::new(), Vec::new()],
            ckpt_bytes: [Vec::new(), Vec::new(), Vec::new()],
            session_cache: Vec::new(),
            session_tick: 0,
            glimmer: None,
            qwen4_cpu: None,
            inkling: None,
            inkling_metal: None,
            universal_metal: Some(ust),
            nemochonk: None,
            nemochonk_metal: None,
        })
    }

    fn new_nemochonk_cpu(w: &NemoChonkWeights, cfg: &ModelConfig) -> Self {
        Self {
            x: vec![0.0; cfg.n_embd],
            xb: Vec::new(),
            xb2: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            hb: Vec::new(),
            hb2: Vec::new(),
            att: Vec::new(),
            logits: vec![0.0; cfg.vocab_size],
            xq_8_0: Vec::new(),
            xq_8_k: Vec::new(),
            kv: KvStore::F16 {
                k: Vec::new(),
                v: Vec::new(),
            },
            kv_dim: 0,
            max_seq_len: cfg.max_seq_len,
            cached_tokens: Vec::with_capacity(cfg.max_seq_len),
            cached_bytes: Vec::new(),
            kv_high_water: 0,
            ckpt_high_water: [0, 0, 0],
            ckpt_tokens: [Vec::new(), Vec::new(), Vec::new()],
            ckpt_bytes: [Vec::new(), Vec::new(), Vec::new()],
            #[cfg(target_os = "macos")]
            session_cache: Vec::new(),
            #[cfg(target_os = "macos")]
            session_tick: 0,
            glimmer: None,
            qwen4_cpu: None,
            inkling: None,
            #[cfg(target_os = "macos")]
            inkling_metal: None,
            #[cfg(target_os = "macos")]
            universal_metal: None,
            nemochonk: Some(NemoChonkCpuState::new(&w.cfg)),
            #[cfg(target_os = "macos")]
            nemochonk_metal: None,
        }
    }

    #[cfg(target_os = "macos")]
    fn new_nemochonk_metal(eng: &NemoChonkMetalEngine, cfg: &ModelConfig) -> Result<Self, String> {
        let nst = eng.new_state()?;
        Ok(Self {
            x: vec![0.0; cfg.n_embd],
            xb: Vec::new(),
            xb2: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            hb: Vec::new(),
            hb2: Vec::new(),
            att: Vec::new(),
            logits: vec![0.0; cfg.vocab_size],
            xq_8_0: Vec::new(),
            xq_8_k: Vec::new(),
            kv: KvStore::F16 {
                k: Vec::new(),
                v: Vec::new(),
            },
            kv_dim: 0,
            max_seq_len: cfg.max_seq_len,
            cached_tokens: Vec::with_capacity(cfg.max_seq_len),
            cached_bytes: Vec::new(),
            kv_high_water: 0,
            ckpt_high_water: [0, 0, 0],
            ckpt_tokens: [Vec::new(), Vec::new(), Vec::new()],
            ckpt_bytes: [Vec::new(), Vec::new(), Vec::new()],
            session_cache: Vec::new(),
            session_tick: 0,
            glimmer: None,
            qwen4_cpu: None,
            inkling: None,
            inkling_metal: None,
            universal_metal: None,
            nemochonk: None,
            nemochonk_metal: Some(nst),
        })
    }

    pub fn clear_cache(&mut self) {
        self.cached_tokens.clear();
        self.cached_bytes.clear();
        self.kv_high_water = 0;
        self.ckpt_high_water = [0, 0, 0];
        for i in 0..self.ckpt_tokens.len() {
            self.ckpt_tokens[i].clear();
            self.ckpt_bytes[i].clear();
        }
        if let Some(ref mut ink) = self.inkling {
            ink.clear_state();
        }
        #[cfg(target_os = "macos")]
        if let Some(ref mut mst) = self.inkling_metal {
            mst.mark_clear();
        }
        #[cfg(target_os = "macos")]
        if let Some(ref mut ust) = self.universal_metal {
            ust.mark_clear();
        }
        if let Some(ref mut nc) = self.nemochonk {
            nc.clear();
        }
        if let Some(ref mut q4) = self.qwen4_cpu {
            q4.clear();
        }
        #[cfg(target_os = "macos")]
        if let Some(ref mut nst) = self.nemochonk_metal {
            nst.mark_clear();
        }
    }

    /// Record that live KV positions up to `end_pos` (exclusive) have been written on GPU.
    #[inline]
    pub fn note_kv_written(&mut self, end_pos: usize) {
        if end_pos > self.kv_high_water {
            self.kv_high_water = end_pos;
        }
    }

    /// Invalidate only the live streaming cache (e.g. when pipelined decode ran 1-2 tokens past a
    /// stop condition) while preserving saved prefix checkpoints (`0..sys_t`, `0..turn_t`), whose
    /// linear full-attention KV positions were NEVER overwritten!
    pub fn invalidate_live_cache(&mut self) {
        self.cached_tokens.clear();
        self.cached_bytes.clear();
        self.kv_high_water = 0;
    }

    pub fn kv_cache_bytes(&self) -> usize {
        if let Some(st) = &self.glimmer {
            return st.bytes().0;
        }
        #[cfg(target_os = "macos")]
        if let Some(ref mst) = self.inkling_metal {
            return mst.kv_cache_bytes();
        }
        #[cfg(target_os = "macos")]
        if let Some(ref ust) = self.universal_metal {
            return ust.kv_cache_bytes();
        }
        #[cfg(target_os = "macos")]
        if let Some(ref nst) = self.nemochonk_metal {
            return nst.kv_cache_bytes();
        }
        if let Some(ref ink) = self.inkling {
            return ink.kv_cache_bytes();
        }
        if let Some(ref q4) = self.qwen4_cpu {
            return q4.kv_cache_bytes();
        }
        match &self.kv {
            KvStore::F16 { k, v } => (k.len() + v.len()) * 2,
            KvStore::Q8_0 {
                k_scales,
                k_qs,
                v_scales,
                v_qs,
            } => (k_scales.len() + v_scales.len()) * 4 + k_qs.len() + v_qs.len(),
        }
    }

    pub fn scratch_bytes(&self) -> usize {
        if let Some(st) = &self.glimmer {
            return st.bytes().1 + self.logits.len() * 4;
        }
        #[cfg(target_os = "macos")]
        if let Some(ref mst) = self.inkling_metal {
            return mst.scratch_bytes() + self.logits.len() * 4;
        }
        #[cfg(target_os = "macos")]
        if let Some(ref ust) = self.universal_metal {
            return ust.scratch_bytes() + self.logits.len() * 4;
        }
        #[cfg(target_os = "macos")]
        if let Some(ref nst) = self.nemochonk_metal {
            return nst.scratch_bytes() + self.logits.len() * 4;
        }
        if let Some(ref ink) = self.inkling {
            return ink.scratch_bytes() + self.logits.len() * 4;
        }
        if let Some(ref q4) = self.qwen4_cpu {
            return q4.scratch_bytes() + self.logits.len() * 4;
        }
        (self.x.len()
            + self.xb.len()
            + self.xb2.len()
            + self.q.len()
            + self.k.len()
            + self.v.len()
            + self.hb.len()
            + self.hb2.len()
            + self.att.len()
            + self.logits.len())
            * 4
            + self.xq_8_0.len() * std::mem::size_of::<BlockQ8_0>()
            + self.xq_8_k.len() * std::mem::size_of::<BlockQ8K>()
    }

    #[cfg(target_os = "macos")]
    pub fn has_large_prefill_scratch(&self) -> bool {
        self.universal_metal
            .as_ref()
            .is_some_and(|ust| ust.has_large_prefill_scratch())
            || self
                .inkling_metal
                .as_ref()
                .is_some_and(|mst| mst.has_large_prefill_scratch())
            || self
                .nemochonk_metal
                .as_ref()
                .is_some_and(|nst| nst.has_large_prefill_scratch())
    }

    #[inline]
    fn store_kv(&mut self, layer: usize, pos: usize) {
        let base = (layer * self.max_seq_len + pos) * self.kv_dim;
        match &mut self.kv {
            KvStore::F16 { k, v } => {
                let kd = &mut k[base..base + self.kv_dim];
                let vd = &mut v[base..base + self.kv_dim];
                for i in 0..self.kv_dim {
                    kd[i] = f32_to_f16(self.k[i]);
                    vd[i] = f32_to_f16(self.v[i]);
                }
            }
            KvStore::Q8_0 {
                k_scales,
                k_qs,
                v_scales,
                v_qs,
            } => {
                quantize_kv_vec(
                    &self.k,
                    &mut k_scales[base / 32..(base + self.kv_dim) / 32],
                    &mut k_qs[base..base + self.kv_dim],
                );
                quantize_kv_vec(
                    &self.v,
                    &mut v_scales[base / 32..(base + self.kv_dim) / 32],
                    &mut v_qs[base..base + self.kv_dim],
                );
            }
        }
    }
}

#[inline]
fn quantize_kv_vec(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    for (b, chunk) in src.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        for &val in chunk {
            let a = val.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            scales[b] = 0.0;
            qs[b * 32..(b + 1) * 32].fill(0);
        } else {
            scales[b] = amax / 127.0;
            let inv = 127.0 / amax;
            for j in 0..32 {
                qs[b * 32 + j] = (chunk[j] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
}

// The Swift publisher sets general.name to "Src". Match the release filename
// and architecture to keep its opt-out independent of the base model.
#[cfg(any(target_os = "macos", test))]
fn is_swift_q4(path: &Path, arch: &str) -> bool {
    arch == "qwen4exp"
        && matches!(
            path.file_name().and_then(|s| s.to_str()),
            Some("Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf")
                | Some("Swift-Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf")
        )
}

#[test]
fn swift_profile_matches_only_the_published_q4_shards() {
    for shard in [1, 2] {
        let file = format!("dir/Swift-Qwen4-35B-A3B-Q4_K_M-{shard:05}-of-00002.gguf");
        assert!(is_swift_q4(Path::new(&file), "qwen4exp"));
        assert!(!is_swift_q4(Path::new(&file), "qwen35"));
    }
    assert!(!is_swift_q4(Path::new("Qwen4-35B-A3B-Q4_K_M.gguf"), "qwen4exp"));
    assert!(!is_swift_q4(Path::new("Swift-Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"), "qwen4exp"));
}

// Keep the short draft head and depth tied to measured releases. The
// verifier always uses the full vocabulary, even when a draft is rejected.
#[cfg(any(target_os = "macos", test))]
fn greedy_profile(path: &Path, arch: &str, swift_enabled: bool) -> Option<usize> {
    if arch != "qwen4exp" {
        return None;
    }
    if swift_enabled && is_swift_q4(path, arch) {
        return Some(2);
    }
    match path.file_name()?.to_str()? {
        "Qwen4-35B-A3B-Q4_K_M.gguf" => Some(2),
        "Qwen4-35B-A3B-CrazyQuant.gguf" => Some(1),
        "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf" => Some(2),
        _ => None,
    }
}

#[test]
fn greedy_profiles_require_measured_weights() {
    let base = Path::new("dir/Qwen4-35B-A3B-Q4_K_M.gguf");
    assert_eq!(greedy_profile(base, "qwen4exp", false), Some(2));
    assert_eq!(greedy_profile(base, "qwen35", true), None);
    let crazy = Path::new("Qwen4-35B-A3B-CrazyQuant.gguf");
    assert_eq!(greedy_profile(crazy, "qwen4exp", true), Some(1));
    let swift = Path::new("Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf");
    assert_eq!(greedy_profile(swift, "qwen4exp", false), None);
    assert_eq!(greedy_profile(swift, "qwen4exp", true), Some(2));
    assert_eq!(greedy_profile(Path::new("other.gguf"), "qwen4exp", true), None);
}

/// Re-evaluate model-local defaults on every server model change. Only an
/// explicit adapter pins a server to one model.
#[derive(Clone, Debug, PartialEq)]
pub enum AdapterMode {
    Auto,
    Disabled,
    Explicit(PathBuf, f32),
}

impl AdapterMode {
    pub fn pinned(&self) -> bool {
        matches!(self, Self::Explicit(..))
    }
}

impl Model {
    #[allow(dead_code)]
    pub fn load<P: AsRef<Path>>(
        path: P,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
        lock_memory: bool,
    ) -> Result<Self, String> {
        let use_gpu = std::env::var("NANOLLAMA_CPU").is_err();
        Self::load_with_gpu(path, ctx_override, kv_quant, lock_memory, use_gpu)
    }

    /// Resolve the adapter after identifying the checkpoint but before allocating state.
    pub fn apply_adapter(&mut self, mode: &AdapterMode) -> Result<(), String> {
        match mode {
            AdapterMode::Disabled => return Ok(()),
            AdapterMode::Explicit(path, scale) => return self.attach_lora(path, *scale),
            AdapterMode::Auto => {}
        }
        let Some(nc) = &self.nemochonk else { return Ok(()) };
        let path = nc.store.dir.join("adapters/default-edit.safetensors");
        match std::fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(format!("checking {}: {e}", path.display())),
            Ok(_) => {}
        }
        #[cfg(target_os = "macos")]
        if self.nemochonk_metal.is_some() {
            return self.attach_lora(&path, 1.0);
        }
        eprintln!("[nemochonk] default edit requires Metal, using stock CPU weights");
        Ok(())
    }

    /// Install a single adapter during load, before any KV or speculative state exists.
    pub fn attach_lora(&mut self, path: &Path, strength: f32) -> Result<(), String> {
        #[cfg(target_os = "macos")]
        {
            if let Some(nc) = &mut self.nemochonk_metal {
                return nc.attach_edit(path, strength);
            }
            let engine = self.universal_metal.as_mut().ok_or("adapters require Qwen4 or NemoChonk on Metal")?;
            engine.attach_lora(&self.gguf, path, strength)
        }
        #[cfg(not(target_os = "macos"))]
        {
            if let Some(ref mut q4) = self.qwen4_cpu {
                return q4.attach_lora(&self.gguf, path, strength);
            }
            let _ = (path, strength);
            Err("LoRA requires Qwen4 on Linux CPU or Apple Metal".into())
        }
    }

    pub fn load_with_gpu<P: AsRef<Path>>(
        path: P,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
        lock_memory: bool,
        use_gpu: bool,
    ) -> Result<Self, String> {
        if let Some(nc_dir) = resolve_nemochonk_dir(path.as_ref()) {
            return Self::load_nemochonk(&nc_dir, ctx_override, kv_quant, lock_memory, use_gpu);
        }
        let gguf = GgufFile::open(path.as_ref(), lock_memory)?;
        let mut model = Self::from_gguf_opts(gguf, ctx_override, kv_quant, use_gpu)?;
        #[cfg(target_os = "macos")]
        if let Some(g) = model.glimmer.as_mut() {
            if let Some(m) = &mut g.gpu { m.discover(path.as_ref(), &g.w)?; }
        }
        #[cfg(target_os = "macos")]
        if let Some(engine) = model.universal_metal.as_mut() {
            if engine.has_mtp()
                && std::env::var_os("NANOLLAMA_MTP_K").is_none()
                && std::env::var_os("NANOLLAMA_NO_GREEDY_TUNING").is_none()
            {
                engine.greedy_k = greedy_profile(
                    path.as_ref(),
                    &model.cfg.arch,
                    std::env::var_os("NANOLLAMA_NO_SWIFT_MTP").is_none(),
                );
            }
        }
        Ok(model)
    }

    fn load_nemochonk(
        dir: &Path,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
        lock_memory: bool,
        use_gpu: bool,
    ) -> Result<Self, String> {
        let dir_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("nemochonk")
            .to_string();
        let (tok_res, w_res) = std::thread::scope(|s| {
            let th = s.spawn(|| Tokenizer::from_tekken_json(&dir.join("tekken.json")));
            let wr = NemoChonkWeights::load(dir, ctx_override, kv_quant, lock_memory);
            let tr = th
                .join()
                .unwrap_or_else(|_| Err("tekken tokenizer thread panicked".into()));
            (tr, wr)
        });
        let tokenizer = tok_res?;
        let weights = w_res?;
        let cfg = weights.cfg.to_model_config(&dir_name);
        let gguf = GgufFile::empty_summary(
            weights.store.total_bytes,
            weights.store.total_params,
            "MXFP4",
        );
        let dummy = WeightRef {
            offset: 0,
            ty: GgmlType::F32,
            rows: 0,
            cols: 0,
            row_bytes: 0,
        };
        #[cfg(target_os = "macos")]
        let nemochonk_metal = if use_gpu {
            match NemoChonkMetalEngine::try_new(&weights) {
                Ok(opt) => opt,
                Err(e) => {
                    eprintln!("[nemochonk] Metal init skipped ({e}), falling back to CPU");
                    None
                }
            }
        } else {
            None
        };
        let _ = use_gpu;
        Ok(Self {
            #[cfg(target_os = "macos")]
            prefix_exchange: None,
            #[cfg(target_os = "macos")]
            inkling_metal: None,
            #[cfg(target_os = "macos")]
            universal_metal: None,
            #[cfg(target_os = "macos")]
            nemochonk_metal,
            gguf,
            cfg,
            tokenizer,
            token_embd: dummy,
            output_norm: Vec::new(),
            output_weight: dummy,
            layers: Vec::new(),
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
            glimmer: None,
            qwen4_cpu: None,
            inkling: None,
            nemochonk: Some(weights),
            decision: None,
            attn_temp_scale: 0.0,
            attn_temp_orig_ctx: 0,
            cpu_rope_inv_freqs: Vec::new(),
        })
    }

    #[allow(dead_code)]
    pub fn from_gguf(
        gguf: GgufFile,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
    ) -> Result<Self, String> {
        let use_gpu = std::env::var("NANOLLAMA_CPU").is_err();
        Self::from_gguf_opts(gguf, ctx_override, kv_quant, use_gpu)
    }

    pub fn from_gguf_opts(
        gguf: GgufFile,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
        use_gpu: bool,
    ) -> Result<Self, String> {
        let arch = gguf.architecture().to_string();
        if arch == "muse-glimmer" {
            let engine = crate::glimmer::Engine::load(&gguf, ctx_override, kv_quant, use_gpu)?;
            let tokenizer = Tokenizer::from_gguf(&gguf)?;
            let dummy = WeightRef { offset: 0, ty: GgmlType::F32, rows: 0, cols: 0, row_bytes: 0 };
            return Ok(Self {
                cfg: engine.w.cfg.clone(),
                glimmer: Some(Box::new(engine)),
                qwen4_cpu: None,
                #[cfg(target_os = "macos")]
                prefix_exchange: None,
                #[cfg(target_os = "macos")]
                inkling_metal: None,
                #[cfg(target_os = "macos")]
                universal_metal: None,
                #[cfg(target_os = "macos")]
                nemochonk_metal: None,
                gguf, tokenizer, token_embd: dummy, output_weight: dummy,
                output_norm: Vec::new(), layers: Vec::new(), rope_cos: Vec::new(), rope_sin: Vec::new(),
                inkling: None, nemochonk: None, decision: None,
                attn_temp_scale: 0.0, attn_temp_orig_ctx: 0, cpu_rope_inv_freqs: Vec::new(),
            });
        }
        if arch == "inkling2" || arch == "inkling2_loop" {
            let dummy = WeightRef {
                offset: 0,
                ty: GgmlType::F32,
                rows: 0,
                cols: 0,
                row_bytes: 0,
            };

            #[cfg(target_os = "macos")]
            if use_gpu {
                let (tok_res, metal_res) = std::thread::scope(|s| {
                    let t_handle = s.spawn(|| Tokenizer::from_gguf(&gguf));
                    let m_res = InklingWeights::load_params(&gguf, ctx_override, kv_quant).map(
                        |(params, cfg)| (InklingMetalEngine::try_new(&gguf, &params), cfg),
                    );
                    let tok_res = t_handle
                        .join()
                        .unwrap_or_else(|_| Err("tokenizer init thread panicked".into()));
                    (tok_res, m_res)
                });
                let tokenizer = tok_res?;
                let (try_eng, cfg) = metal_res?;
                match try_eng {
                    Ok(Some(metal_eng)) => {
                        return Ok(Self {
                            inkling_metal: Some(metal_eng),
                            universal_metal: None,
                            nemochonk_metal: None,
                            #[cfg(target_os = "macos")]
                            prefix_exchange: None,
                            gguf,
                            cfg,
                            tokenizer,
                            token_embd: dummy,
                            output_norm: Vec::new(),
                            output_weight: dummy,
                            layers: Vec::new(),
                            rope_cos: Vec::new(),
                            rope_sin: Vec::new(),
                            glimmer: None,
            qwen4_cpu: None,
                            inkling: None,
                            nemochonk: None,
                            decision: None,
                            attn_temp_scale: 0.0,
                            attn_temp_orig_ctx: 0,
                            cpu_rope_inv_freqs: Vec::new(),
                        });
                    }
                    Ok(None) => {}
                    Err(e) => {
                        eprintln!("[metal] init skipped ({e}), falling back to CPU");
                    }
                }
                let (ink, cfg) = InklingWeights::load(&gguf, ctx_override, kv_quant)?;
                return Ok(Self {
                    inkling_metal: None,
                    universal_metal: None,
                    nemochonk_metal: None,
                    #[cfg(target_os = "macos")]
                    prefix_exchange: None,
                    gguf,
                    cfg,
                    tokenizer,
                    token_embd: dummy,
                    output_norm: Vec::new(),
                    output_weight: dummy,
                    layers: Vec::new(),
                    rope_cos: Vec::new(),
                    rope_sin: Vec::new(),
                    glimmer: None,
            qwen4_cpu: None,
                    inkling: Some(ink),
                    nemochonk: None,
                    decision: None,
                    attn_temp_scale: 0.0,
                    attn_temp_orig_ctx: 0,
                    cpu_rope_inv_freqs: Vec::new(),
                });
            }
            let _ = use_gpu;
            let tokenizer = Tokenizer::from_gguf(&gguf)?;

            let (ink, cfg) = InklingWeights::load(&gguf, ctx_override, kv_quant)?;
            return Ok(Self {
                #[cfg(target_os = "macos")]
                inkling_metal: None,
                #[cfg(target_os = "macos")]
                universal_metal: None,
                #[cfg(target_os = "macos")]
                nemochonk_metal: None,
                #[cfg(target_os = "macos")]
                prefix_exchange: None,
                gguf,
                cfg,
                tokenizer,
                token_embd: dummy,
                output_norm: Vec::new(),
                output_weight: dummy,
                layers: Vec::new(),
                rope_cos: Vec::new(),
                rope_sin: Vec::new(),
                glimmer: None,
            qwen4_cpu: None,
                inkling: Some(ink),
                nemochonk: None,
                decision: None,
                attn_temp_scale: 0.0,
                attn_temp_orig_ctx: 0,
                cpu_rope_inv_freqs: Vec::new(),
            });
        }
        let decision = DecisionConfig::from_gguf(&gguf);
        #[cfg(target_os = "macos")]
        if UniversalMetalEngine::supports_arch(&arch)
            || (use_gpu && UniversalMetalEngine::supports_gemma3(&gguf))
            || (use_gpu && UniversalMetalEngine::supports_mistral3_decision(&gguf))
        {
            if !use_gpu {
                return Err(format!("architecture '{arch}' requires Metal GPU (remove --cpu / NANOLLAMA_CPU)"));
            }
            let (tok_res, eng_res) = std::thread::scope(|s| {
                let t_handle = s.spawn(|| Tokenizer::from_gguf(&gguf));
                let e_res = UniversalMetalEngine::new(&gguf, ctx_override, kv_quant);
                let tok_res = t_handle
                    .join()
                    .unwrap_or_else(|_| Err("tokenizer init thread panicked".into()));
                (tok_res, e_res)
            });
            let tokenizer = tok_res?;
            let (u_eng, cfg) = eng_res?;
            let dummy = WeightRef {
                offset: 0,
                ty: GgmlType::F32,
                rows: 0,
                cols: 0,
                row_bytes: 0,
            };
            return Ok(Self {
                inkling_metal: None,
                universal_metal: Some(u_eng),
                nemochonk_metal: None,
                #[cfg(target_os = "macos")]
                prefix_exchange: None,
                gguf,
                cfg,
                tokenizer,
                token_embd: dummy,
                output_norm: Vec::new(),
                output_weight: dummy,
                layers: Vec::new(),
                rope_cos: Vec::new(),
                rope_sin: Vec::new(),
                glimmer: None,
            qwen4_cpu: None,
                inkling: None,
                nemochonk: None,
                decision,
                attn_temp_scale: 0.0,
                attn_temp_orig_ctx: 0,
                cpu_rope_inv_freqs: Vec::new(),
            });
        }
        if arch == "qwen4exp" {
            let engine = crate::qwen4_cpu::Qwen4CpuEngine::load(&gguf, ctx_override, kv_quant)?;
            let tokenizer = Tokenizer::from_gguf(&gguf)?;
            let dummy = WeightRef { offset: 0, ty: GgmlType::F32, rows: 0, cols: 0, row_bytes: 0 };
            return Ok(Self {
                cfg: engine.cfg.clone(),
                glimmer: None,
                qwen4_cpu: Some(Box::new(engine)),
                #[cfg(target_os = "macos")]
                prefix_exchange: None,
                #[cfg(target_os = "macos")]
                inkling_metal: None,
                #[cfg(target_os = "macos")]
                universal_metal: None,
                #[cfg(target_os = "macos")]
                nemochonk_metal: None,
                gguf,
                tokenizer,
                token_embd: dummy,
                output_weight: dummy,
                output_norm: Vec::new(),
                layers: Vec::new(),
                rope_cos: Vec::new(),
                rope_sin: Vec::new(),
                inkling: None,
                nemochonk: None,
                decision: None,
                attn_temp_scale: 0.0,
                attn_temp_orig_ctx: 0,
                cpu_rope_inv_freqs: Vec::new(),
            });
        }
        let name = gguf
            .meta_str("general.name")
            .unwrap_or(&arch)
            .to_string();

        let meta_u = |suffix: &str| -> Option<usize> {
            gguf.meta_usize(&format!("{arch}.{suffix}"))
        };
        let meta_f = |suffix: &str| -> Option<f32> {
            gguf.meta_f32(&format!("{arch}.{suffix}"))
        };

        let token_embd_info = gguf
            .get_tensor("token_embd.weight")
            .ok_or("missing required tensor 'token_embd.weight'")?;
        let token_embd = WeightRef::from_tensor(token_embd_info)?;

        let vocab_size = token_embd.rows;
        let n_embd = meta_u("embedding_length").unwrap_or(token_embd.cols);
        let n_layer = meta_u("block_count")
            .ok_or_else(|| format!("missing '{arch}.block_count' metadata"))?;
        let n_head = meta_u("attention.head_count")
            .ok_or_else(|| format!("missing '{arch}.attention.head_count' metadata"))?;
        let n_head_kv = meta_u("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = meta_u("attention.key_length").unwrap_or(n_embd / n_head);
        let ffn_dim = meta_u("feed_forward_length").ok_or_else(|| {
            format!("missing '{arch}.feed_forward_length' metadata")
        })?;
        let train_ctx_len = meta_u("context_length").unwrap_or(2048);

        // Cap default context length to keep RAM low on 128K-context models unless overridden.
        // Non-causal decision models allocate no multi-layer KV cache, so they default up to 128K.
        let default_ctx = if decision.is_some() {
            train_ctx_len.min(131072)
        } else {
            train_ctx_len.min(4096)
        };
        let max_seq_len = ctx_override
            .unwrap_or(default_ctx)
            .clamp(32, train_ctx_len.max(32));

        let rms_eps = meta_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_theta = meta_f("rope.freq_base").unwrap_or(10_000.0);
        let rope_dim = meta_u("rope.dimension_count").unwrap_or(head_dim).min(head_dim);

        let rope_style = match arch.as_str() {
            "qwen2" | "qwen3" | "phi3" | "gemma" | "gemma2" | "starcoder2" | "falcon" => {
                RopeStyle::Neox
            }
            _ => RopeStyle::Norm,
        };

        let activation = match arch.as_str() {
            "gemma" | "gemma2" => Activation::GeLU,
            _ => Activation::SiLU,
        };

        let embd_scale = match arch.as_str() {
            "gemma" | "gemma2" => (n_embd as f32).sqrt(),
            _ => 1.0,
        };

        let attn_softcap = meta_f("attn_logit_softcapping").filter(|&v| v > 0.0);
        let final_softcap = meta_f("final_logit_softcapping").filter(|&v| v > 0.0);

        let cfg = ModelConfig {
            arch,
            name,
            vocab_size,
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            ffn_dim,
            max_seq_len,
            train_ctx_len,
            rms_eps,
            rope_theta,
            rope_dim,
            rope_style,
            activation,
            embd_scale,
            attn_softcap,
            final_softcap,
            kv_quant,
        };

        let output_norm = load_f32_vec(&gguf, "output_norm.weight")?;
        let output_weight = match gguf.get_tensor("output.weight") {
            Some(t) => WeightRef::from_tensor(t)?,
            None => token_embd, // Tied embeddings (SmolLM2, Llama-3.2-1B, Qwen2.5-0.5B)
        };

        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let attn_norm = load_f32_vec(&gguf, &format!("blk.{l}.attn_norm.weight"))?;
            let post_attn_norm =
                load_opt_f32_vec(&gguf, &format!("blk.{l}.post_attention_norm.weight"))?;

            let attn_proj = if let Some(t) = gguf.get_tensor(&format!("blk.{l}.attn_qkv.weight")) {
                AttnProj::FusedQkv {
                    wqkv: WeightRef::from_tensor(t)?,
                }
            } else {
                let wq = WeightRef::from_tensor(
                    gguf.get_tensor(&format!("blk.{l}.attn_q.weight"))
                        .ok_or_else(|| format!("missing blk.{l}.attn_q.weight"))?,
                )?;
                let wk = WeightRef::from_tensor(
                    gguf.get_tensor(&format!("blk.{l}.attn_k.weight"))
                        .ok_or_else(|| format!("missing blk.{l}.attn_k.weight"))?,
                )?;
                let wv = WeightRef::from_tensor(
                    gguf.get_tensor(&format!("blk.{l}.attn_v.weight"))
                        .ok_or_else(|| format!("missing blk.{l}.attn_v.weight"))?,
                )?;
                AttnProj::Split { wq, wk, wv }
            };

            let bq = load_opt_f32_vec(&gguf, &format!("blk.{l}.attn_q.bias"))?;
            let bk = load_opt_f32_vec(&gguf, &format!("blk.{l}.attn_k.bias"))?;
            let bv = load_opt_f32_vec(&gguf, &format!("blk.{l}.attn_v.bias"))?;
            let q_norm = load_opt_f32_vec(&gguf, &format!("blk.{l}.attn_q_norm.weight"))?;
            let k_norm = load_opt_f32_vec(&gguf, &format!("blk.{l}.attn_k_norm.weight"))?;

            let wo = WeightRef::from_tensor(
                gguf.get_tensor(&format!("blk.{l}.attn_output.weight"))
                    .ok_or_else(|| format!("missing blk.{l}.attn_output.weight"))?,
            )?;
            let bo = load_opt_f32_vec(&gguf, &format!("blk.{l}.attn_output.bias"))?;

            let ffn_norm = load_f32_vec(&gguf, &format!("blk.{l}.ffn_norm.weight"))?;
            let post_ffn_norm =
                load_opt_f32_vec(&gguf, &format!("blk.{l}.post_ffw_norm.weight"))?;

            let ffn_proj = if let Some(wg) = gguf.get_tensor(&format!("blk.{l}.ffn_gate.weight")) {
                let wu = gguf
                    .get_tensor(&format!("blk.{l}.ffn_up.weight"))
                    .ok_or_else(|| format!("missing blk.{l}.ffn_up.weight"))?;
                FfnProj::Split {
                    w_gate: WeightRef::from_tensor(wg)?,
                    w_up: WeightRef::from_tensor(wu)?,
                }
            } else if let Some(wgu) = gguf.get_tensor(&format!("blk.{l}.ffn_up.weight")) {
                FfnProj::FusedGateUp {
                    w_gate_up: WeightRef::from_tensor(wgu)?,
                }
            } else {
                return Err(format!("missing ffn weights for layer {l}"));
            };

            let w_down = WeightRef::from_tensor(
                gguf.get_tensor(&format!("blk.{l}.ffn_down.weight"))
                    .ok_or_else(|| format!("missing blk.{l}.ffn_down.weight"))?,
            )?;

            layers.push(LayerWeights {
                attn_norm,
                post_attn_norm,
                attn_proj,
                bq,
                bk,
                bv,
                q_norm,
                k_norm,
                wo,
                bo,
                ffn_norm,
                post_ffn_norm,
                ffn_proj,
                w_down,
            });
        }

        // Precompute RoPE cos/sin table (with optional Llama-3.1/3.2 `rope_freqs.weight` or YaRN scaling).
        let rope_factors = load_opt_f32_vec(&gguf, "rope_freqs.weight")?;
        let half_rope = rope_dim / 2;
        let rope_scaling_type = gguf.meta_str(&format!("{}.rope.scaling.type", cfg.arch));
        let attn_temp_scale = gguf
            .meta_f32(&format!("{}.attention.temperature_scale", cfg.arch))
            .unwrap_or(0.0);
        let attn_temp_orig_ctx = gguf
            .meta_usize(&format!("{}.rope.scaling.original_context_length", cfg.arch))
            .unwrap_or(train_ctx_len);
        let cpu_rope_inv_freqs: Vec<f32> = if rope_scaling_type == Some("yarn") {
            let factor = gguf
                .meta_f32(&format!("{}.rope.scaling.factor", cfg.arch))
                .unwrap_or(1.0) as f64;
            let beta_fast = gguf
                .meta_f32(&format!("{}.rope.scaling.yarn_beta_fast", cfg.arch))
                .unwrap_or(32.0) as f64;
            let beta_slow = gguf
                .meta_f32(&format!("{}.rope.scaling.yarn_beta_slow", cfg.arch))
                .unwrap_or(1.0) as f64;
            compute_yarn_inv_freqs(
                rope_dim,
                rope_theta as f64,
                factor,
                attn_temp_orig_ctx,
                beta_fast,
                beta_slow,
            )
        } else {
            (0..half_rope)
                .map(|i| {
                    let mut inv_freq =
                        1.0f64 / (rope_theta as f64).powf((2 * i) as f64 / rope_dim as f64);
                    if let Some(ref factors) = rope_factors {
                        if i < factors.len() && factors[i] != 0.0 {
                            inv_freq /= factors[i] as f64;
                        }
                    }
                    inv_freq as f32
                })
                .collect()
        };
        let (rope_cos, rope_sin) = if decision.is_some() {
            // Bidirectional decision models compute RoPE on the fly from `cpu_rope_inv_freqs`
            // using arbitrary per-token `position_ids` without allocating a 128K table.
            (Vec::new(), Vec::new())
        } else {
            let mut rope_cos = vec![0.0f32; max_seq_len * half_rope];
            let mut rope_sin = vec![0.0f32; max_seq_len * half_rope];
            for i in 0..half_rope {
                let inv_freq = if rope_scaling_type == Some("yarn") {
                    cpu_rope_inv_freqs[i] as f64
                } else {
                    let mut f =
                        1.0f64 / (rope_theta as f64).powf((2 * i) as f64 / rope_dim as f64);
                    if let Some(ref factors) = rope_factors {
                        if i < factors.len() && factors[i] != 0.0 {
                            f /= factors[i] as f64;
                        }
                    }
                    f
                };
                for pos in 0..max_seq_len {
                    let angle = (pos as f64) * inv_freq;
                    rope_cos[pos * half_rope + i] = angle.cos() as f32;
                    rope_sin[pos * half_rope + i] = angle.sin() as f32;
                }
            }
            (rope_cos, rope_sin)
        };

        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        Ok(Self {
            #[cfg(target_os = "macos")]
            inkling_metal: None,
            #[cfg(target_os = "macos")]
            universal_metal: None,
            #[cfg(target_os = "macos")]
            nemochonk_metal: None,
            #[cfg(target_os = "macos")]
            prefix_exchange: None,
            gguf,
            cfg,
            tokenizer,
            token_embd,
            output_norm,
            output_weight,
            layers,
            rope_cos,
            rope_sin,
            glimmer: None,
            qwen4_cpu: None,
            inkling: None,
            nemochonk: None,
            decision,
            attn_temp_scale,
            attn_temp_orig_ctx,
            cpu_rope_inv_freqs,
        })
    }

    pub fn report_glimmer(&self, _state: &RunState) {
        #[cfg(target_os = "macos")]
        if let Some(crate::glimmer::State::Metal(m)) = &_state.glimmer { m.report(); }
    }

    pub fn kv_label(&self) -> &'static str {
        #[cfg(target_os = "macos")]
        if self.glimmer.as_ref().is_some_and(|g| g.gpu.is_some()) { return "F16"; }
        if self.glimmer.is_some() { return "F32"; }
        match self.cfg.kv_quant {
            KvQuant::F16 => "F16",
            KvQuant::Q8_0 => "Q8_0",
        }
    }

    pub fn backend_label(&self) -> String {
        #[cfg(target_os = "macos")]
        if let Some(m) = self.glimmer.as_ref().and_then(|g| g.gpu.as_ref()) {
            let tag = if m.gemm.is_some() { "Metal 4 GPU" } else { "Metal GPU" };
            return format!("{tag} ({})", m.device.name);
        }
        #[cfg(target_os = "macos")]
        if let Some(ref m) = self.inkling_metal {
            return format!("Metal GPU ({})", m.device.name);
        }
        #[cfg(target_os = "macos")]
        if let Some(ref u) = self.universal_metal {
            return format!("Metal GPU ({})", u.device.name);
        }
        #[cfg(target_os = "macos")]
        if let Some(ref nc) = self.nemochonk_metal {
            let tag = if nc.has_metal4() { "Metal 4 GPU" } else { "Metal GPU" };
            return format!("{tag} ({})", nc.device_name());
        }
        crate::sys::simd_backend_name().to_string()
    }

    pub fn new_state(&self) -> RunState {
        self.try_new_state().expect("failed to allocate inference state")
    }

    pub fn try_new_state(&self) -> Result<RunState, String> {
        if let Some(q4) = &self.qwen4_cpu {
            let mut state = RunState::new(&ModelConfig { n_layer: 0, n_head: 0, ffn_dim: 0, ..self.cfg.clone() });
            state.qwen4_cpu = Some(Box::new(crate::qwen4_cpu::Qwen4CpuState::new(q4)));
            return Ok(state);
        }
        if let Some(g) = &self.glimmer {
            // The dedicated engine owns KV and scratch. Allocate only shared state here.
            let mut state = RunState::new(&ModelConfig { n_layer: 0, n_head: 0, ffn_dim: 0, ..self.cfg.clone() });
            state.glimmer = Some(g.state()?);
            return Ok(state);
        }
        #[cfg(target_os = "macos")]
        if let Some(ref m) = self.inkling_metal {
            return RunState::new_inkling_metal(m, &self.cfg);
        }
        #[cfg(target_os = "macos")]
        if let Some(ref u) = self.universal_metal {
            return RunState::new_universal_metal(u, &self.cfg);
        }
        #[cfg(target_os = "macos")]
        if let Some(ref nc) = self.nemochonk_metal {
            return RunState::new_nemochonk_metal(nc, &self.cfg);
        }
        Ok(if let Some(ref ink) = self.inkling {
            RunState::new_inkling(ink, &self.cfg)
        } else if let Some(ref nc) = self.nemochonk {
            RunState::new_nemochonk_cpu(nc, &self.cfg)
        } else if self.decision.is_some() {
            RunState::new_decision_cpu(&self.cfg)
        } else {
            RunState::new(&self.cfg)
        })
    }

    pub fn is_decision(&self) -> bool {
        self.decision.is_some()
    }

    /// Run a single-pass bidirectional / packed forward pass for a Decision / System One read.
    /// Returns raw (untempered) candidate logits for each question in `read.questions`.
    pub fn forward_decision(
        &self,
        state: &mut RunState,
        pool: &ThreadPool,
        read: &PreparedDecisionRead,
    ) -> Result<Vec<Vec<f32>>, String> {
        #[cfg(target_os = "macos")]
        if let Some(ref u) = self.universal_metal {
            let ust = state
                .universal_metal
                .as_mut()
                .ok_or("missing Universal Metal state")?;
            return u.forward_decision(
                ust,
                &read.input_ids,
                &read.position_ids,
                &read.segment_ids,
                &read.marks,
                read.is_packed,
                read.state_reads_questions,
                &read.candidate_ids,
            );
        }
        self.forward_decision_cpu(state, pool, read)
    }

    fn forward_decision_cpu(
        &self,
        state: &mut RunState,
        pool: &ThreadPool,
        read: &PreparedDecisionRead,
    ) -> Result<Vec<Vec<f32>>, String> {
        if self.layers.is_empty() {
            return Err("CPU decision inference is not available for this model backend".into());
        }
        let total_len = read.input_ids.len();
        let n_marks = read.marks.len();
        if total_len == 0
            || n_marks == 0
            || read.position_ids.len() != total_len
            || read.segment_ids.len() != total_len
            || read.candidate_ids.len() != n_marks
        {
            return Err("invalid decision forward inputs".into());
        }

        let mmap: &[u8] = &self.gguf.mmap;
        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let kv_mul = n_head / n_head_kv;
        let ffn_dim = self.cfg.ffn_dim;
        let half_rope = self.cfg.rope_dim / 2;
        let inv_sqrt_hd = 1.0 / (head_dim as f32).sqrt();

        // 1. Token embeddings for all positions
        let mut x_all = vec![0.0f32; total_len * n_embd];
        for (t, &tok) in read.input_ids.iter().enumerate() {
            let tok_idx = (tok as usize).min(self.cfg.vocab_size.saturating_sub(1));
            let row = &mut x_all[t * n_embd..(t + 1) * n_embd];
            dequantize_row(
                self.token_embd.ty,
                self.token_embd.row_slice(mmap, tok_idx),
                row,
            )?;
            if self.cfg.embd_scale != 1.0 {
                let s = self.cfg.embd_scale;
                for v in row.iter_mut() {
                    *v *= s;
                }
            }
        }

        let mut q_all = vec![0.0f32; total_len * q_dim];
        let mut k_all = vec![0.0f32; total_len * kv_dim];
        let mut v_all = vec![0.0f32; total_len * kv_dim];
        let mut attn_out = vec![0.0f32; total_len * q_dim];
        let mut cos_buf = vec![0.0f32; half_rope];
        let mut sin_buf = vec![0.0f32; half_rope];

        // 2. Transformer layers (bidirectional / packed attention)
        for layer in &self.layers {
            // 2a. QKV projections + RoPE + Ministral-3 Q-scaling for all tokens
            for t in 0..total_len {
                let xt = &x_all[t * n_embd..(t + 1) * n_embd];
                rmsnorm(&mut state.xb, xt, &layer.attn_norm, self.cfg.rms_eps);
                let qt = &mut q_all[t * q_dim..(t + 1) * q_dim];
                let kt = &mut k_all[t * kv_dim..(t + 1) * kv_dim];
                let vt = &mut v_all[t * kv_dim..(t + 1) * kv_dim];

                match &layer.attn_proj {
                    AttnProj::Split { wq, wk, wv } => {
                        let need_q8_0 =
                            prefers_q8_0(wq.ty) || prefers_q8_0(wk.ty) || prefers_q8_0(wv.ty);
                        let need_q8_k =
                            prefers_q8_k(wq.ty) || prefers_q8_k(wk.ty) || prefers_q8_k(wv.ty);
                        let n_q8_0 = n_embd / QK8_0;
                        let n_q8_k = n_embd / QK_K;
                        if need_q8_0 {
                            quantize_row_q8_0(&state.xb, &mut state.xq_8_0[..n_q8_0]);
                        }
                        if need_q8_k {
                            quantize_row_q8_k(&state.xb, &mut state.xq_8_k[..n_q8_k]);
                        }
                        let inp = QuantInput {
                            f32: &state.xb,
                            q8_0: &state.xq_8_0[..n_q8_0],
                            q8_k: &state.xq_8_k[..n_q8_k],
                        };
                        let total_rows = q_dim + kv_dim + kv_dim;
                        let q_ptr = SyncMutPtr(qt.as_mut_ptr());
                        let k_ptr = SyncMutPtr(kt.as_mut_ptr());
                        let v_ptr = SyncMutPtr(vt.as_mut_ptr());
                        let bq = layer.bq.as_deref();
                        let bk = layer.bk.as_deref();
                        let bv = layer.bv.as_deref();
                        pool.parallel_for(total_rows, |start, end| {
                            let mut r = start;
                            while r < end {
                                if r + 1 < end && r + 1 < q_dim {
                                    let (mut v0, mut v1) = vec_dot_2rows(
                                        wq.ty,
                                        wq.row_slice(mmap, r),
                                        wq.row_slice(mmap, r + 1),
                                        inp,
                                    );
                                    if let Some(b) = bq {
                                        v0 += b[r];
                                        v1 += b[r + 1];
                                    }
                                    unsafe {
                                        *q_ptr.ptr().add(r) = v0;
                                        *q_ptr.ptr().add(r + 1) = v1;
                                    }
                                    r += 2;
                                } else if r >= q_dim && r + 1 < end && r + 1 < q_dim + kv_dim {
                                    let kr = r - q_dim;
                                    let (mut v0, mut v1) = vec_dot_2rows(
                                        wk.ty,
                                        wk.row_slice(mmap, kr),
                                        wk.row_slice(mmap, kr + 1),
                                        inp,
                                    );
                                    if let Some(b) = bk {
                                        v0 += b[kr];
                                        v1 += b[kr + 1];
                                    }
                                    unsafe {
                                        *k_ptr.ptr().add(kr) = v0;
                                        *k_ptr.ptr().add(kr + 1) = v1;
                                    }
                                    r += 2;
                                } else if r >= q_dim + kv_dim && r + 1 < end {
                                    let vr = r - q_dim - kv_dim;
                                    let (mut v0, mut v1) = vec_dot_2rows(
                                        wv.ty,
                                        wv.row_slice(mmap, vr),
                                        wv.row_slice(mmap, vr + 1),
                                        inp,
                                    );
                                    if let Some(b) = bv {
                                        v0 += b[vr];
                                        v1 += b[vr + 1];
                                    }
                                    unsafe {
                                        *v_ptr.ptr().add(vr) = v0;
                                        *v_ptr.ptr().add(vr + 1) = v1;
                                    }
                                    r += 2;
                                } else if r < q_dim {
                                    let mut val = vec_dot_row(wq.ty, wq.row_slice(mmap, r), inp);
                                    if let Some(b) = bq {
                                        val += b[r];
                                    }
                                    unsafe { *q_ptr.ptr().add(r) = val };
                                    r += 1;
                                } else if r < q_dim + kv_dim {
                                    let kr = r - q_dim;
                                    let mut val = vec_dot_row(wk.ty, wk.row_slice(mmap, kr), inp);
                                    if let Some(b) = bk {
                                        val += b[kr];
                                    }
                                    unsafe { *k_ptr.ptr().add(kr) = val };
                                    r += 1;
                                } else {
                                    let vr = r - q_dim - kv_dim;
                                    let mut val = vec_dot_row(wv.ty, wv.row_slice(mmap, vr), inp);
                                    if let Some(b) = bv {
                                        val += b[vr];
                                    }
                                    unsafe { *v_ptr.ptr().add(vr) = val };
                                    r += 1;
                                }
                            }
                        });
                    }
                    AttnProj::FusedQkv { wqkv } => {
                        let n_q8_0 = n_embd / QK8_0;
                        let n_q8_k = n_embd / QK_K;
                        if prefers_q8_0(wqkv.ty) {
                            quantize_row_q8_0(&state.xb, &mut state.xq_8_0[..n_q8_0]);
                        }
                        if prefers_q8_k(wqkv.ty) {
                            quantize_row_q8_k(&state.xb, &mut state.xq_8_k[..n_q8_k]);
                        }
                        let inp = QuantInput {
                            f32: &state.xb,
                            q8_0: &state.xq_8_0[..n_q8_0],
                            q8_k: &state.xq_8_k[..n_q8_k],
                        };
                        let total_rows = q_dim + kv_dim + kv_dim;
                        let q_ptr = SyncMutPtr(qt.as_mut_ptr());
                        let k_ptr = SyncMutPtr(kt.as_mut_ptr());
                        let v_ptr = SyncMutPtr(vt.as_mut_ptr());
                        pool.parallel_for(total_rows, |start, end| {
                            for r in start..end {
                                let val = vec_dot_row(wqkv.ty, wqkv.row_slice(mmap, r), inp);
                                if r < q_dim {
                                    unsafe { *q_ptr.ptr().add(r) = val };
                                } else if r < q_dim + kv_dim {
                                    unsafe { *k_ptr.ptr().add(r - q_dim) = val };
                                } else {
                                    unsafe { *v_ptr.ptr().add(r - q_dim - kv_dim) = val };
                                }
                            }
                        });
                    }
                }

                if let Some(ref qn) = layer.q_norm {
                    for h in 0..n_head {
                        rmsnorm_inplace(&mut qt[h * head_dim..(h + 1) * head_dim], qn, self.cfg.rms_eps);
                    }
                }
                if let Some(ref kn) = layer.k_norm {
                    for h in 0..n_head_kv {
                        rmsnorm_inplace(&mut kt[h * head_dim..(h + 1) * head_dim], kn, self.cfg.rms_eps);
                    }
                }

                let pos = read.position_ids[t] as usize;
                let pos_f = pos as f32;
                for i in 0..half_rope {
                    let ang = pos_f * self.cpu_rope_inv_freqs[i];
                    let (s, c) = ang.sin_cos();
                    cos_buf[i] = c;
                    sin_buf[i] = s;
                }
                apply_rope(qt, n_head, head_dim, self.cfg.rope_dim, &cos_buf, &sin_buf, self.cfg.rope_style);
                apply_rope(kt, n_head_kv, head_dim, self.cfg.rope_dim, &cos_buf, &sin_buf, self.cfg.rope_style);
                let q_scale = ministral3_attn_scale(pos, self.attn_temp_scale, self.attn_temp_orig_ctx);
                if q_scale != 1.0 {
                    for v in qt.iter_mut() {
                        *v *= q_scale;
                    }
                }
            }

            // 2b. Bidirectional / packed multi-head attention across all total_len tokens
            let q_ref = &q_all;
            let k_ref = &k_all;
            let v_ref = &v_all;
            let segs = &read.segment_ids;
            let is_packed = read.is_packed;
            let state_reads_q = read.state_reads_questions;
            let attn_softcap = self.cfg.attn_softcap;
            let out_ptr = SyncMutPtr(attn_out.as_mut_ptr());
            let total_work = total_len * n_head;
            pool.parallel_for(total_work, |w_start, w_end| {
                let mut scores = vec![0.0f32; total_len];
                for idx in w_start..w_end {
                    let tq = idx / n_head;
                    let h = idx % n_head;
                    let kv_h = h / kv_mul;
                    let qs = if is_packed { segs[tq] } else { 0 };
                    let qh = &q_ref[tq * q_dim + h * head_dim..tq * q_dim + (h + 1) * head_dim];
                    for tk in 0..total_len {
                        let visible = if !is_packed {
                            true
                        } else {
                            let ks = segs[tk];
                            ks == 0 || qs == ks || (state_reads_q && qs == 0)
                        };
                        if visible {
                            let kh = &k_ref[tk * kv_dim + kv_h * head_dim
                                ..tk * kv_dim + (kv_h + 1) * head_dim];
                            let mut s = dot_f32_slices(qh, kh) * inv_sqrt_hd;
                            if let Some(cap) = attn_softcap {
                                s = (s / cap).tanh() * cap;
                            }
                            scores[tk] = s;
                        } else {
                            scores[tk] = f32::NEG_INFINITY;
                        }
                    }
                    softmax_inplace(&mut scores);
                    let out_h = unsafe {
                        std::slice::from_raw_parts_mut(
                            out_ptr.ptr().add(tq * q_dim + h * head_dim),
                            head_dim,
                        )
                    };
                    out_h.fill(0.0);
                    for tk in 0..total_len {
                        let a = scores[tk];
                        if a != 0.0 {
                            let vh = &v_ref[tk * kv_dim + kv_h * head_dim
                                ..tk * kv_dim + (kv_h + 1) * head_dim];
                            for d in 0..head_dim {
                                out_h[d] += a * vh[d];
                            }
                        }
                    }
                }
            });

            // 2c. Output projection + FFN for all tokens
            for t in 0..total_len {
                let xt = &mut x_all[t * n_embd..(t + 1) * n_embd];
                let wo_in = &attn_out[t * q_dim..(t + 1) * q_dim];
                let wo_q8_0 = q_dim / QK8_0;
                let wo_q8_k = q_dim / QK_K;
                if prefers_q8_0(layer.wo.ty) {
                    quantize_row_q8_0(wo_in, &mut state.xq_8_0[..wo_q8_0]);
                }
                if prefers_q8_k(layer.wo.ty) {
                    quantize_row_q8_k(wo_in, &mut state.xq_8_k[..wo_q8_k]);
                }
                let wo_inp = QuantInput {
                    f32: wo_in,
                    q8_0: &state.xq_8_0[..wo_q8_0],
                    q8_k: &state.xq_8_k[..wo_q8_k],
                };
                let wo = layer.wo;
                let bo = layer.bo.as_deref();
                if let Some(ref post_norm) = layer.post_attn_norm {
                    let xb_ptr = SyncMutPtr(state.xb.as_mut_ptr());
                    pool.parallel_for(n_embd, |start, end| {
                        for r in start..end {
                            let mut val = vec_dot_row(wo.ty, wo.row_slice(mmap, r), wo_inp);
                            if let Some(b) = bo {
                                val += b[r];
                            }
                            unsafe { *xb_ptr.ptr().add(r) = val };
                        }
                    });
                    rmsnorm_inplace(&mut state.xb, post_norm, self.cfg.rms_eps);
                    for i in 0..n_embd {
                        xt[i] += state.xb[i];
                    }
                } else {
                    let x_ptr = SyncMutPtr(xt.as_mut_ptr());
                    pool.parallel_for(n_embd, |start, end| {
                        let mut r = start;
                        while r + 1 < end {
                            let (mut v0, mut v1) = vec_dot_2rows(
                                wo.ty,
                                wo.row_slice(mmap, r),
                                wo.row_slice(mmap, r + 1),
                                wo_inp,
                            );
                            if let Some(b) = bo {
                                v0 += b[r];
                                v1 += b[r + 1];
                            }
                            unsafe {
                                *x_ptr.ptr().add(r) += v0;
                                *x_ptr.ptr().add(r + 1) += v1;
                            }
                            r += 2;
                        }
                        if r < end {
                            let mut val = vec_dot_row(wo.ty, wo.row_slice(mmap, r), wo_inp);
                            if let Some(b) = bo {
                                val += b[r];
                            }
                            unsafe { *x_ptr.ptr().add(r) += val };
                        }
                    });
                }

                // FFN
                rmsnorm(&mut state.xb, xt, &layer.ffn_norm, self.cfg.rms_eps);
                match &layer.ffn_proj {
                    FfnProj::Split { w_gate, w_up } => {
                        let need_q8_0 = prefers_q8_0(w_gate.ty) || prefers_q8_0(w_up.ty);
                        let need_q8_k = prefers_q8_k(w_gate.ty) || prefers_q8_k(w_up.ty);
                        let n_q8_0 = n_embd / QK8_0;
                        let n_q8_k = n_embd / QK_K;
                        if need_q8_0 {
                            quantize_row_q8_0(&state.xb, &mut state.xq_8_0[..n_q8_0]);
                        }
                        if need_q8_k {
                            quantize_row_q8_k(&state.xb, &mut state.xq_8_k[..n_q8_k]);
                        }
                        let inp = QuantInput {
                            f32: &state.xb,
                            q8_0: &state.xq_8_0[..n_q8_0],
                            q8_k: &state.xq_8_k[..n_q8_k],
                        };
                        let hb_ptr = SyncMutPtr(state.hb.as_mut_ptr());
                        let hb2_ptr = SyncMutPtr(state.hb2.as_mut_ptr());
                        pool.parallel_for(ffn_dim * 2, |start, end| {
                            let mut r = start;
                            while r < end {
                                if r + 1 < end && r + 1 < ffn_dim {
                                    let (v0, v1) = vec_dot_2rows(
                                        w_gate.ty,
                                        w_gate.row_slice(mmap, r),
                                        w_gate.row_slice(mmap, r + 1),
                                        inp,
                                    );
                                    unsafe {
                                        *hb_ptr.ptr().add(r) = v0;
                                        *hb_ptr.ptr().add(r + 1) = v1;
                                    }
                                    r += 2;
                                } else if r >= ffn_dim && r + 1 < end {
                                    let ur = r - ffn_dim;
                                    let (v0, v1) = vec_dot_2rows(
                                        w_up.ty,
                                        w_up.row_slice(mmap, ur),
                                        w_up.row_slice(mmap, ur + 1),
                                        inp,
                                    );
                                    unsafe {
                                        *hb2_ptr.ptr().add(ur) = v0;
                                        *hb2_ptr.ptr().add(ur + 1) = v1;
                                    }
                                    r += 2;
                                } else if r < ffn_dim {
                                    let v = vec_dot_row(w_gate.ty, w_gate.row_slice(mmap, r), inp);
                                    unsafe { *hb_ptr.ptr().add(r) = v };
                                    r += 1;
                                } else {
                                    let ur = r - ffn_dim;
                                    let v = vec_dot_row(w_up.ty, w_up.row_slice(mmap, ur), inp);
                                    unsafe { *hb2_ptr.ptr().add(ur) = v };
                                    r += 1;
                                }
                            }
                        });
                    }
                    FfnProj::FusedGateUp { w_gate_up } => {
                        let n_q8_0 = n_embd / QK8_0;
                        let n_q8_k = n_embd / QK_K;
                        if prefers_q8_0(w_gate_up.ty) {
                            quantize_row_q8_0(&state.xb, &mut state.xq_8_0[..n_q8_0]);
                        }
                        if prefers_q8_k(w_gate_up.ty) {
                            quantize_row_q8_k(&state.xb, &mut state.xq_8_k[..n_q8_k]);
                        }
                        let inp = QuantInput {
                            f32: &state.xb,
                            q8_0: &state.xq_8_0[..n_q8_0],
                            q8_k: &state.xq_8_k[..n_q8_k],
                        };
                        let hb_ptr = SyncMutPtr(state.hb.as_mut_ptr());
                        let hb2_ptr = SyncMutPtr(state.hb2.as_mut_ptr());
                        pool.parallel_for(ffn_dim * 2, |start, end| {
                            for r in start..end {
                                let v = vec_dot_row(w_gate_up.ty, w_gate_up.row_slice(mmap, r), inp);
                                if r < ffn_dim {
                                    unsafe { *hb_ptr.ptr().add(r) = v };
                                } else {
                                    unsafe { *hb2_ptr.ptr().add(r - ffn_dim) = v };
                                }
                            }
                        });
                    }
                }

                match self.cfg.activation {
                    Activation::SiLU => swiglu_inplace(&mut state.hb, &state.hb2),
                    Activation::GeLU => geglu_inplace(&mut state.hb, &state.hb2),
                }

                let wd = layer.w_down;
                let wd_q8_0 = ffn_dim / QK8_0;
                let wd_q8_k = ffn_dim / QK_K;
                if prefers_q8_0(wd.ty) {
                    quantize_row_q8_0(&state.hb, &mut state.xq_8_0[..wd_q8_0]);
                }
                if prefers_q8_k(wd.ty) {
                    quantize_row_q8_k(&state.hb, &mut state.xq_8_k[..wd_q8_k]);
                }
                let wd_inp = QuantInput {
                    f32: &state.hb,
                    q8_0: &state.xq_8_0[..wd_q8_0],
                    q8_k: &state.xq_8_k[..wd_q8_k],
                };
                if let Some(ref post_ffn) = layer.post_ffn_norm {
                    let xb_ptr = SyncMutPtr(state.xb.as_mut_ptr());
                    pool.parallel_for(n_embd, |start, end| {
                        for r in start..end {
                            let v = vec_dot_row(wd.ty, wd.row_slice(mmap, r), wd_inp);
                            unsafe { *xb_ptr.ptr().add(r) = v };
                        }
                    });
                    rmsnorm_inplace(&mut state.xb, post_ffn, self.cfg.rms_eps);
                    for i in 0..n_embd {
                        xt[i] += state.xb[i];
                    }
                } else {
                    let x_ptr = SyncMutPtr(xt.as_mut_ptr());
                    pool.parallel_for(n_embd, |start, end| {
                        let mut r = start;
                        while r + 1 < end {
                            let (v0, v1) = vec_dot_2rows(
                                wd.ty,
                                wd.row_slice(mmap, r),
                                wd.row_slice(mmap, r + 1),
                                wd_inp,
                            );
                            unsafe {
                                *x_ptr.ptr().add(r) += v0;
                                *x_ptr.ptr().add(r + 1) += v1;
                            }
                            r += 2;
                        }
                        if r < end {
                            let v = vec_dot_row(wd.ty, wd.row_slice(mmap, r), wd_inp);
                            unsafe { *x_ptr.ptr().add(r) += v };
                        }
                    });
                }
            }
        }

        // 3. Gather ONLY the M readout rows -> output_norm -> candidate lm_head rows
        let ow = self.output_weight;
        let o_q8_0 = n_embd / QK8_0;
        let o_q8_k = n_embd / QK_K;
        let final_softcap = self.cfg.final_softcap;
        let mut results = Vec::with_capacity(n_marks);
        for (&mark, cands) in read.marks.iter().zip(read.candidate_ids.iter()) {
            if mark == 0 || mark > total_len {
                return Err(format!("invalid readout mark {mark} for sequence length {total_len}"));
            }
            let src = &x_all[(mark - 1) * n_embd..mark * n_embd];
            rmsnorm(&mut state.xb, src, &self.output_norm, self.cfg.rms_eps);
            if prefers_q8_0(ow.ty) {
                quantize_row_q8_0(&state.xb, &mut state.xq_8_0[..o_q8_0]);
            }
            if prefers_q8_k(ow.ty) {
                quantize_row_q8_k(&state.xb, &mut state.xq_8_k[..o_q8_k]);
            }
            let o_inp = QuantInput {
                f32: &state.xb,
                q8_0: &state.xq_8_0[..o_q8_0],
                q8_k: &state.xq_8_k[..o_q8_k],
            };
            let mut scores = Vec::with_capacity(cands.len());
            for &cid in cands {
                let row_idx = cid as usize;
                if row_idx >= self.cfg.vocab_size {
                    scores.push(f32::NEG_INFINITY);
                } else {
                    let mut v = vec_dot_row(ow.ty, ow.row_slice(mmap, row_idx), o_inp);
                    if let Some(cap) = final_softcap {
                        v = (v / cap).tanh() * cap;
                    }
                    scores.push(v);
                }
            }
            results.push(scores);
        }
        Ok(results)
    }

    /// Only generation may speculate. Keep forward() a real logits API
    /// for scoring, prefill, embeddings and single-token callers.
    pub fn advance_generation(
        &self, state: &mut RunState, pool: &ThreadPool, token: u32, pos: usize,
        remaining: usize, sampler: &mut crate::sampler::Sampler,
        recent: &[u32], params: &crate::sampler::SamplingParams,
    ) -> Result<Option<u32>, String> {
        #[cfg(target_os = "macos")]
        if let (Some(g), Some(crate::glimmer::State::Metal(m))) =
            (&self.glimmer, &mut state.glimmer)
        {
            if m.has_draft() {
                return g.gpu.as_ref().unwrap().decode_step(&g.w, m, token, pos,
                    remaining, sampler, recent, params, &mut state.logits).map(Some);
            }
        }
        #[cfg(not(target_os = "macos"))]
        if let (Some(q), Some(qst)) = (self.qwen4_cpu.as_ref(), state.qwen4_cpu.as_mut()) {
            if q.has_mtp() {
                if let Some(m) = qst.mtp.as_mut() {
                    if let Some(tok) = m.verified_queue.pop_front() {
                        return Ok(Some(tok));
                    }
                }
                let rem_ctx = self.cfg.max_seq_len.saturating_sub(pos + 1);
                let k = q
                    .mtp_k_default()
                    .min(remaining.saturating_sub(1))
                    .min(rem_ctx);
                if k >= 1 {
                    let mut recent_vec = recent.to_vec();
                    let (accepted, bonus) = q.mtp_draft_and_verify(
                        &self.gguf, pool, qst, token, pos, k, sampler, &mut recent_vec, params,
                    )?;
                    if let Some(m) = qst.mtp.as_mut() {
                        m.verified_queue.extend(accepted);
                        m.verified_queue.push_back(bonus);
                        return Ok(m.verified_queue.pop_front());
                    }
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (remaining, sampler, recent, params);
        self.forward(state, pool, token, pos, true)?;
        Ok(None)
    }

    /// Run a single token forward pass at position `pos`.
    /// When `compute_logits` is false (e.g. during prompt prefill before the final token),
    /// skips the expensive vocabulary projection (`lm_head`).
    pub fn forward(
        &self,
        state: &mut RunState,
        pool: &ThreadPool,
        token: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<(), String> {
        if let Some(g) = &self.glimmer {
            let st = state.glimmer.as_mut().ok_or("missing Glimmer state")?;
            return g.forward(&self.gguf, pool, st, &[token], pos,
                compute_logits.then_some(&mut state.logits[..]), &mut state.x);
        }
        #[cfg(target_os = "macos")]
        if let Some(ref m) = self.inkling_metal {
            let mst = state
                .inkling_metal
                .as_mut()
                .ok_or("missing Inkling Metal state")?;
            let hidden = m.forward_single(mst, &mut state.logits, token, pos, compute_logits)?;
            if !compute_logits && !hidden.is_empty() {
                state.x.copy_from_slice(&hidden);
            }
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        if let Some(ref u) = self.universal_metal {
            let ust = state
                .universal_metal
                .as_mut()
                .ok_or("missing Universal Metal state")?;
            let hidden = u.forward_single(ust, &mut state.logits, token, pos, compute_logits)?;
            if !compute_logits && !hidden.is_empty() {
                state.x.copy_from_slice(&hidden);
            }
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        if let Some(ref nc) = self.nemochonk_metal {
            let nst = state
                .nemochonk_metal
                .as_mut()
                .ok_or("missing NemoChonk Metal state")?;
            return nc.forward_logits(nst, token, pos, &mut state.logits, compute_logits);
        }
        if let Some(ref q4) = self.qwen4_cpu {
            let st = state.qwen4_cpu.as_mut().ok_or("missing Qwen4 CPU state")?;
            return q4.forward_tokens(
                &self.gguf,
                pool,
                st,
                &[token],
                pos,
                compute_logits.then_some(&mut state.logits[..]),
            );
        }
        if let Some(ref nc) = self.nemochonk {
            let nst = state
                .nemochonk
                .as_mut()
                .ok_or("missing NemoChonk CPU state")?;
            return nc.forward_token_cpu(nst, pool, token, pos, &mut state.logits, compute_logits);
        }
        if let Some(ref ink) = self.inkling {
            let ink_st = state.inkling.as_mut().ok_or("missing Inkling state")?;
            let hidden = ink.forward(
                &self.gguf.mmap,
                ink_st,
                &mut state.logits,
                pool,
                token,
                pos,
                compute_logits,
            )?;
            if !compute_logits && !hidden.is_empty() {
                state.x.copy_from_slice(&hidden);
            }
            return Ok(());
        }
        if pos >= self.cfg.max_seq_len {
            return Err(format!(
                "sequence position {pos} exceeds configured context length {}",
                self.cfg.max_seq_len
            ));
        }
        let tok_idx = (token as usize).min(self.cfg.vocab_size.saturating_sub(1));
        let mmap: &[u8] = &self.gguf.mmap;

        // 1. Token embedding lookup directly from mmapped weights
        let emb_row = self.token_embd.row_slice(mmap, tok_idx);
        dequantize_row(self.token_embd.ty, emb_row, &mut state.x)?;
        if self.cfg.embd_scale != 1.0 {
            let s = self.cfg.embd_scale;
            for v in state.x.iter_mut() {
                *v *= s;
            }
        }

        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let kv_mul = n_head / n_head_kv;
        let ffn_dim = self.cfg.ffn_dim;
        let half_rope = self.cfg.rope_dim / 2;
        let rope_cos = &self.rope_cos[pos * half_rope..(pos + 1) * half_rope];
        let rope_sin = &self.rope_sin[pos * half_rope..(pos + 1) * half_rope];
        let inv_sqrt_hd = 1.0 / (head_dim as f32).sqrt();

        // 2. Transformer layers
        for (l, layer) in self.layers.iter().enumerate() {
            // Attention RMSNorm
            rmsnorm(&mut state.xb, &state.x, &layer.attn_norm, self.cfg.rms_eps);

            // QKV projection (quantize xb once, fused parallel dispatch!)
            match &layer.attn_proj {
                AttnProj::Split { wq, wk, wv } => {
                    let need_q8_0 =
                        prefers_q8_0(wq.ty) || prefers_q8_0(wk.ty) || prefers_q8_0(wv.ty);
                    let need_q8_k =
                        prefers_q8_k(wq.ty) || prefers_q8_k(wk.ty) || prefers_q8_k(wv.ty);
                    let n_q8_0 = n_embd / QK8_0;
                    let n_q8_k = n_embd / QK_K;
                    if need_q8_0 {
                        quantize_row_q8_0(&state.xb, &mut state.xq_8_0[..n_q8_0]);
                    }
                    if need_q8_k {
                        quantize_row_q8_k(&state.xb, &mut state.xq_8_k[..n_q8_k]);
                    }
                    let inp = QuantInput {
                        f32: &state.xb,
                        q8_0: &state.xq_8_0[..n_q8_0],
                        q8_k: &state.xq_8_k[..n_q8_k],
                    };
                    let total_rows = q_dim + kv_dim + kv_dim;
                    let q_ptr = SyncMutPtr(state.q.as_mut_ptr());
                    let k_ptr = SyncMutPtr(state.k.as_mut_ptr());
                    let v_ptr = SyncMutPtr(state.v.as_mut_ptr());
                    let bq = layer.bq.as_deref();
                    let bk = layer.bk.as_deref();
                    let bv = layer.bv.as_deref();

                    pool.parallel_for(total_rows, |start, end| {
                        let mut r = start;
                        while r < end {
                            if r + 1 < end && r + 1 < q_dim {
                                let (mut v0, mut v1) = vec_dot_2rows(
                                    wq.ty,
                                    wq.row_slice(mmap, r),
                                    wq.row_slice(mmap, r + 1),
                                    inp,
                                );
                                if let Some(b) = bq {
                                    v0 += b[r];
                                    v1 += b[r + 1];
                                }
                                unsafe {
                                    *q_ptr.ptr().add(r) = v0;
                                    *q_ptr.ptr().add(r + 1) = v1;
                                }
                                r += 2;
                            } else if r >= q_dim && r + 1 < end && r + 1 < q_dim + kv_dim {
                                let kr = r - q_dim;
                                let (mut v0, mut v1) = vec_dot_2rows(
                                    wk.ty,
                                    wk.row_slice(mmap, kr),
                                    wk.row_slice(mmap, kr + 1),
                                    inp,
                                );
                                if let Some(b) = bk {
                                    v0 += b[kr];
                                    v1 += b[kr + 1];
                                }
                                unsafe {
                                    *k_ptr.ptr().add(kr) = v0;
                                    *k_ptr.ptr().add(kr + 1) = v1;
                                }
                                r += 2;
                            } else if r >= q_dim + kv_dim && r + 1 < end {
                                let vr = r - q_dim - kv_dim;
                                let (mut v0, mut v1) = vec_dot_2rows(
                                    wv.ty,
                                    wv.row_slice(mmap, vr),
                                    wv.row_slice(mmap, vr + 1),
                                    inp,
                                );
                                if let Some(b) = bv {
                                    v0 += b[vr];
                                    v1 += b[vr + 1];
                                }
                                unsafe {
                                    *v_ptr.ptr().add(vr) = v0;
                                    *v_ptr.ptr().add(vr + 1) = v1;
                                }
                                r += 2;
                            } else if r < q_dim {
                                let mut val = vec_dot_row(wq.ty, wq.row_slice(mmap, r), inp);
                                if let Some(b) = bq {
                                    val += b[r];
                                }
                                unsafe { *q_ptr.ptr().add(r) = val };
                                r += 1;
                            } else if r < q_dim + kv_dim {
                                let kr = r - q_dim;
                                let mut val = vec_dot_row(wk.ty, wk.row_slice(mmap, kr), inp);
                                if let Some(b) = bk {
                                    val += b[kr];
                                }
                                unsafe { *k_ptr.ptr().add(kr) = val };
                                r += 1;
                            } else {
                                let vr = r - q_dim - kv_dim;
                                let mut val = vec_dot_row(wv.ty, wv.row_slice(mmap, vr), inp);
                                if let Some(b) = bv {
                                    val += b[vr];
                                }
                                unsafe { *v_ptr.ptr().add(vr) = val };
                                r += 1;
                            }
                        }
                    });
                }
                AttnProj::FusedQkv { wqkv } => {
                    let n_q8_0 = n_embd / QK8_0;
                    let n_q8_k = n_embd / QK_K;
                    if prefers_q8_0(wqkv.ty) {
                        quantize_row_q8_0(&state.xb, &mut state.xq_8_0[..n_q8_0]);
                    }
                    if prefers_q8_k(wqkv.ty) {
                        quantize_row_q8_k(&state.xb, &mut state.xq_8_k[..n_q8_k]);
                    }
                    let inp = QuantInput {
                        f32: &state.xb,
                        q8_0: &state.xq_8_0[..n_q8_0],
                        q8_k: &state.xq_8_k[..n_q8_k],
                    };
                    let total_rows = q_dim + kv_dim + kv_dim;
                    let q_ptr = SyncMutPtr(state.q.as_mut_ptr());
                    let k_ptr = SyncMutPtr(state.k.as_mut_ptr());
                    let v_ptr = SyncMutPtr(state.v.as_mut_ptr());
                    pool.parallel_for(total_rows, |start, end| {
                        for r in start..end {
                            let val = vec_dot_row(wqkv.ty, wqkv.row_slice(mmap, r), inp);
                            if r < q_dim {
                                unsafe { *q_ptr.ptr().add(r) = val };
                            } else if r < q_dim + kv_dim {
                                unsafe { *k_ptr.ptr().add(r - q_dim) = val };
                            } else {
                                unsafe { *v_ptr.ptr().add(r - q_dim - kv_dim) = val };
                            }
                        }
                    });
                }
            }

            // Optional per-head Q/K RMSNorm (Qwen3)
            if let Some(ref qn) = layer.q_norm {
                for h in 0..n_head {
                    let sl = &mut state.q[h * head_dim..(h + 1) * head_dim];
                    rmsnorm_inplace(sl, qn, self.cfg.rms_eps);
                }
            }
            if let Some(ref kn) = layer.k_norm {
                for h in 0..n_head_kv {
                    let sl = &mut state.k[h * head_dim..(h + 1) * head_dim];
                    rmsnorm_inplace(sl, kn, self.cfg.rms_eps);
                }
            }

            // Apply RoPE to Q and K heads
            apply_rope(
                &mut state.q,
                n_head,
                head_dim,
                self.cfg.rope_dim,
                rope_cos,
                rope_sin,
                self.cfg.rope_style,
            );
            apply_rope(
                &mut state.k,
                n_head_kv,
                head_dim,
                self.cfg.rope_dim,
                rope_cos,
                rope_sin,
                self.cfg.rope_style,
            );

            // Store quantized K, V into KV cache at `pos`
            state.store_kv(l, pos);

            // Multi-head / Grouped-Query Attention (parallel over query heads)
            let seq_len = pos + 1;
            let attn_softcap = self.cfg.attn_softcap;
            let q_slice: &[f32] = &state.q;
            let att_ptr = SyncMutPtr(state.att.as_mut_ptr());
            let out_ptr = SyncMutPtr(state.xb2.as_mut_ptr());
            let kv_ref = &state.kv;
            let layer_base = l * self.cfg.max_seq_len * kv_dim;
            let max_seq = self.cfg.max_seq_len;

            pool.parallel_for(n_head, |h_start, h_end| {
                for h in h_start..h_end {
                    let qh = &q_slice[h * head_dim..(h + 1) * head_dim];
                    let kv_h = h / kv_mul;
                    let kv_h_off = kv_h * head_dim;
                    let att = unsafe {
                        std::slice::from_raw_parts_mut(att_ptr.ptr().add(h * max_seq), seq_len)
                    };
                    let out_h = unsafe {
                        std::slice::from_raw_parts_mut(out_ptr.ptr().add(h * head_dim), head_dim)
                    };
                    out_h.fill(0.0);

                    match kv_ref {
                        KvStore::F16 { k, v } => {
                            for t in 0..seq_len {
                                let off = layer_base + t * kv_dim + kv_h_off;
                                let mut score = dot_f16_f32(&k[off..off + head_dim], qh) * inv_sqrt_hd;
                                if let Some(cap) = attn_softcap {
                                    score = (score / cap).tanh() * cap;
                                }
                                att[t] = score;
                            }
                            softmax_inplace(att);
                            for t in 0..seq_len {
                                let a = att[t];
                                if a != 0.0 {
                                    let off = layer_base + t * kv_dim + kv_h_off;
                                    axpy_f16(out_h, &v[off..off + head_dim], a);
                                }
                            }
                        }
                        KvStore::Q8_0 {
                            k_scales,
                            k_qs,
                            v_scales,
                            v_qs,
                        } => {
                            let h_blocks = head_dim / 32;
                            for t in 0..seq_len {
                                let off = layer_base + t * kv_dim + kv_h_off;
                                let boff = off / 32;
                                let mut score = dot_q8_head_f32(
                                    &k_scales[boff..boff + h_blocks],
                                    &k_qs[off..off + head_dim],
                                    qh,
                                ) * inv_sqrt_hd;
                                if let Some(cap) = attn_softcap {
                                    score = (score / cap).tanh() * cap;
                                }
                                att[t] = score;
                            }
                            softmax_inplace(att);
                            for t in 0..seq_len {
                                let a = att[t];
                                if a != 0.0 {
                                    let off = layer_base + t * kv_dim + kv_h_off;
                                    let boff = off / 32;
                                    axpy_q8_head(
                                        out_h,
                                        &v_scales[boff..boff + h_blocks],
                                        &v_qs[off..off + head_dim],
                                        a,
                                    );
                                }
                            }
                        }
                    }
                }
            });

            // Output projection `Wo` + residual connection
            let wo_in = &state.xb2[..q_dim];
            let wo_q8_0 = q_dim / QK8_0;
            let wo_q8_k = q_dim / QK_K;
            if prefers_q8_0(layer.wo.ty) {
                quantize_row_q8_0(wo_in, &mut state.xq_8_0[..wo_q8_0]);
            }
            if prefers_q8_k(layer.wo.ty) {
                quantize_row_q8_k(wo_in, &mut state.xq_8_k[..wo_q8_k]);
            }
            let wo_inp = QuantInput {
                f32: wo_in,
                q8_0: &state.xq_8_0[..wo_q8_0],
                q8_k: &state.xq_8_k[..wo_q8_k],
            };
            let wo = layer.wo;
            let bo = layer.bo.as_deref();

            if let Some(ref post_norm) = layer.post_attn_norm {
                // Gemma2 applies post-attention RMSNorm before adding residual
                let xb_ptr = SyncMutPtr(state.xb.as_mut_ptr());
                pool.parallel_for(n_embd, |start, end| {
                    for r in start..end {
                        let mut val = vec_dot_row(wo.ty, wo.row_slice(mmap, r), wo_inp);
                        if let Some(b) = bo {
                            val += b[r];
                        }
                        unsafe { *xb_ptr.ptr().add(r) = val };
                    }
                });
                rmsnorm_inplace(&mut state.xb, post_norm, self.cfg.rms_eps);
                for i in 0..n_embd {
                    state.x[i] += state.xb[i];
                }
            } else {
                // Fused Wo + residual add directly into `state.x` (2-row SIMD matvec)
                let x_ptr = SyncMutPtr(state.x.as_mut_ptr());
                pool.parallel_for(n_embd, |start, end| {
                    let mut r = start;
                    while r + 1 < end {
                        let (mut v0, mut v1) = vec_dot_2rows(
                            wo.ty,
                            wo.row_slice(mmap, r),
                            wo.row_slice(mmap, r + 1),
                            wo_inp,
                        );
                        if let Some(b) = bo {
                            v0 += b[r];
                            v1 += b[r + 1];
                        }
                        unsafe {
                            *x_ptr.ptr().add(r) += v0;
                            *x_ptr.ptr().add(r + 1) += v1;
                        }
                        r += 2;
                    }
                    if r < end {
                        let mut val = vec_dot_row(wo.ty, wo.row_slice(mmap, r), wo_inp);
                        if let Some(b) = bo {
                            val += b[r];
                        }
                        unsafe { *x_ptr.ptr().add(r) += val };
                    }
                });
            }

            // FFN RMSNorm
            rmsnorm(&mut state.xb, &state.x, &layer.ffn_norm, self.cfg.rms_eps);

            // Fused Gate + Up FFN projection (quantize xb once, single parallel 2-row dispatch!)
            match &layer.ffn_proj {
                FfnProj::Split { w_gate, w_up } => {
                    let need_q8_0 = prefers_q8_0(w_gate.ty) || prefers_q8_0(w_up.ty);
                    let need_q8_k = prefers_q8_k(w_gate.ty) || prefers_q8_k(w_up.ty);
                    let n_q8_0 = n_embd / QK8_0;
                    let n_q8_k = n_embd / QK_K;
                    if need_q8_0 {
                        quantize_row_q8_0(&state.xb, &mut state.xq_8_0[..n_q8_0]);
                    }
                    if need_q8_k {
                        quantize_row_q8_k(&state.xb, &mut state.xq_8_k[..n_q8_k]);
                    }
                    let inp = QuantInput {
                        f32: &state.xb,
                        q8_0: &state.xq_8_0[..n_q8_0],
                        q8_k: &state.xq_8_k[..n_q8_k],
                    };
                    let hb_ptr = SyncMutPtr(state.hb.as_mut_ptr());
                    let hb2_ptr = SyncMutPtr(state.hb2.as_mut_ptr());
                    pool.parallel_for(ffn_dim * 2, |start, end| {
                        let mut r = start;
                        while r < end {
                            if r + 1 < end && r + 1 < ffn_dim {
                                let (v0, v1) = vec_dot_2rows(
                                    w_gate.ty,
                                    w_gate.row_slice(mmap, r),
                                    w_gate.row_slice(mmap, r + 1),
                                    inp,
                                );
                                unsafe {
                                    *hb_ptr.ptr().add(r) = v0;
                                    *hb_ptr.ptr().add(r + 1) = v1;
                                }
                                r += 2;
                            } else if r >= ffn_dim && r + 1 < end {
                                let ur = r - ffn_dim;
                                let (v0, v1) = vec_dot_2rows(
                                    w_up.ty,
                                    w_up.row_slice(mmap, ur),
                                    w_up.row_slice(mmap, ur + 1),
                                    inp,
                                );
                                unsafe {
                                    *hb2_ptr.ptr().add(ur) = v0;
                                    *hb2_ptr.ptr().add(ur + 1) = v1;
                                }
                                r += 2;
                            } else if r < ffn_dim {
                                let v = vec_dot_row(w_gate.ty, w_gate.row_slice(mmap, r), inp);
                                unsafe { *hb_ptr.ptr().add(r) = v };
                                r += 1;
                            } else {
                                let ur = r - ffn_dim;
                                let v = vec_dot_row(w_up.ty, w_up.row_slice(mmap, ur), inp);
                                unsafe { *hb2_ptr.ptr().add(ur) = v };
                                r += 1;
                            }
                        }
                    });
                }
                FfnProj::FusedGateUp { w_gate_up } => {
                    let n_q8_0 = n_embd / QK8_0;
                    let n_q8_k = n_embd / QK_K;
                    if prefers_q8_0(w_gate_up.ty) {
                        quantize_row_q8_0(&state.xb, &mut state.xq_8_0[..n_q8_0]);
                    }
                    if prefers_q8_k(w_gate_up.ty) {
                        quantize_row_q8_k(&state.xb, &mut state.xq_8_k[..n_q8_k]);
                    }
                    let inp = QuantInput {
                        f32: &state.xb,
                        q8_0: &state.xq_8_0[..n_q8_0],
                        q8_k: &state.xq_8_k[..n_q8_k],
                    };
                    let hb_ptr = SyncMutPtr(state.hb.as_mut_ptr());
                    let hb2_ptr = SyncMutPtr(state.hb2.as_mut_ptr());
                    pool.parallel_for(ffn_dim * 2, |start, end| {
                        for r in start..end {
                            let v = vec_dot_row(w_gate_up.ty, w_gate_up.row_slice(mmap, r), inp);
                            if r < ffn_dim {
                                unsafe { *hb_ptr.ptr().add(r) = v };
                            } else {
                                unsafe { *hb2_ptr.ptr().add(r - ffn_dim) = v };
                            }
                        }
                    });
                }
            }

            // Gated activation (SwiGLU or GeGLU)
            match self.cfg.activation {
                Activation::SiLU => swiglu_inplace(&mut state.hb, &state.hb2),
                Activation::GeLU => geglu_inplace(&mut state.hb, &state.hb2),
            }

            // FFN Down projection + residual add
            let wd = layer.w_down;
            let wd_q8_0 = ffn_dim / QK8_0;
            let wd_q8_k = ffn_dim / QK_K;
            if prefers_q8_0(wd.ty) {
                quantize_row_q8_0(&state.hb, &mut state.xq_8_0[..wd_q8_0]);
            }
            if prefers_q8_k(wd.ty) {
                quantize_row_q8_k(&state.hb, &mut state.xq_8_k[..wd_q8_k]);
            }
            let wd_inp = QuantInput {
                f32: &state.hb,
                q8_0: &state.xq_8_0[..wd_q8_0],
                q8_k: &state.xq_8_k[..wd_q8_k],
            };

            if let Some(ref post_ffn) = layer.post_ffn_norm {
                let xb_ptr = SyncMutPtr(state.xb.as_mut_ptr());
                pool.parallel_for(n_embd, |start, end| {
                    for r in start..end {
                        let v = vec_dot_row(wd.ty, wd.row_slice(mmap, r), wd_inp);
                        unsafe { *xb_ptr.ptr().add(r) = v };
                    }
                });
                rmsnorm_inplace(&mut state.xb, post_ffn, self.cfg.rms_eps);
                for i in 0..n_embd {
                    state.x[i] += state.xb[i];
                }
            } else {
                let x_ptr = SyncMutPtr(state.x.as_mut_ptr());
                pool.parallel_for(n_embd, |start, end| {
                    let mut r = start;
                    while r + 1 < end {
                        let (v0, v1) = vec_dot_2rows(
                            wd.ty,
                            wd.row_slice(mmap, r),
                            wd.row_slice(mmap, r + 1),
                            wd_inp,
                        );
                        unsafe {
                            *x_ptr.ptr().add(r) += v0;
                            *x_ptr.ptr().add(r + 1) += v1;
                        }
                        r += 2;
                    }
                    if r < end {
                        let v = vec_dot_row(wd.ty, wd.row_slice(mmap, r), wd_inp);
                        unsafe { *x_ptr.ptr().add(r) += v };
                    }
                });
            }
        }

        // 3. Final RMSNorm
        rmsnorm_inplace(&mut state.x, &self.output_norm, self.cfg.rms_eps);

        if !compute_logits {
            return Ok(());
        }

        // 4. Classifier (`output.weight` / tied `token_embd.weight`) — 2-row SIMD matvec
        let ow = self.output_weight;
        let o_q8_0 = n_embd / QK8_0;
        let o_q8_k = n_embd / QK_K;
        if prefers_q8_0(ow.ty) {
            quantize_row_q8_0(&state.x, &mut state.xq_8_0[..o_q8_0]);
        }
        if prefers_q8_k(ow.ty) {
            quantize_row_q8_k(&state.x, &mut state.xq_8_k[..o_q8_k]);
        }
        let o_inp = QuantInput {
            f32: &state.x,
            q8_0: &state.xq_8_0[..o_q8_0],
            q8_k: &state.xq_8_k[..o_q8_k],
        };
        let logits_ptr = SyncMutPtr(state.logits.as_mut_ptr());
        let final_softcap = self.cfg.final_softcap;

        pool.parallel_for(self.cfg.vocab_size, |start, end| {
            let mut r = start;
            while r + 1 < end {
                let (mut v0, mut v1) = vec_dot_2rows(
                    ow.ty,
                    ow.row_slice(mmap, r),
                    ow.row_slice(mmap, r + 1),
                    o_inp,
                );
                if let Some(cap) = final_softcap {
                    v0 = (v0 / cap).tanh() * cap;
                    v1 = (v1 / cap).tanh() * cap;
                }
                unsafe {
                    *logits_ptr.ptr().add(r) = v0;
                    *logits_ptr.ptr().add(r + 1) = v1;
                }
                r += 2;
            }
            if r < end {
                let mut v = vec_dot_row(ow.ty, ow.row_slice(mmap, r), o_inp);
                if let Some(cap) = final_softcap {
                    v = (v / cap).tanh() * cap;
                }
                unsafe { *logits_ptr.ptr().add(r) = v };
            }
        });

        Ok(())
    }

    /// Prefill prompt tokens with automatic prefix KV cache reuse.
    /// Returns `(total_prompt_tokens, newly_evaluated_tokens, next_pos)`.
    pub fn prefill(
        &self,
        state: &mut RunState,
        pool: &ThreadPool,
        tokens: &[u32],
    ) -> Result<(usize, usize, usize), String> {
        if tokens.is_empty() {
            return Err("prompt produced 0 tokens".into());
        }
        let usable = tokens.len().min(self.cfg.max_seq_len);
        let prompt = &tokens[..usable];

        // Longest matching prefix in KV cache (always re-eval at least the last token for logits).
        // For recurrent ShortConv / GDN / SWA-ring models, only reuse exact continuation prefixes.
        let is_recurrent = self.inkling.is_some() || self.nemochonk.is_some() || self.qwen4_cpu.is_some() || {
            #[cfg(target_os = "macos")]
            {
                self.inkling_metal.is_some()
                    || self.nemochonk_metal.is_some()
                    || self
                        .universal_metal
                        .as_ref()
                        .is_some_and(|u| u.is_recurrent_arch())
            }
            #[cfg(not(target_os = "macos"))]
            {
                false
            }
        };
        let mut common = 0usize;
        if is_recurrent {
            if !state.cached_tokens.is_empty()
                && state.cached_tokens.len() < prompt.len()
                && prompt.starts_with(&state.cached_tokens)
            {
                common = state.cached_tokens.len();
            } else {
                state.clear_cache();
            }
        } else {
            let max_common = state
                .cached_tokens
                .len()
                .min(prompt.len().saturating_sub(1));
            while common < max_common && state.cached_tokens[common] == prompt[common] {
                common += 1;
            }
            if common < state.cached_tokens.len() {
                state.cached_bytes.clear();
            }
            state.cached_tokens.truncate(common);
        }

        if let Some(q4) = &self.qwen4_cpu {
            let st = state.qwen4_cpu.as_mut().ok_or("missing Qwen4 CPU state")?;
            q4.forward_tokens(&self.gguf, pool, st, &prompt[common..], common, Some(&mut state.logits))?;
            state.cached_tokens.extend_from_slice(&prompt[common..]);
            return Ok((usable, usable - common, usable));
        }

        if let Some(g) = &self.glimmer {
            let st = state.glimmer.as_mut().ok_or("missing Glimmer state")?;
            #[cfg(target_os = "macos")]
            if let crate::glimmer::State::Metal(m) = st {
                if !m.reusable(common) {
                    common = 0;
                    state.cached_tokens.clear();
                    state.cached_bytes.clear();
                }
            }
            g.forward(&self.gguf, pool, st, &prompt[common..], common,
                Some(&mut state.logits), &mut state.x)?;
            state.cached_tokens.extend_from_slice(&prompt[common..]);
            return Ok((usable, usable - common, usable));
        }

        #[cfg(target_os = "macos")]
        if let Some(ref m) = self.inkling_metal {
            let mst = state
                .inkling_metal
                .as_mut()
                .ok_or("missing Inkling Metal state")?;
            let suffix = &prompt[common..];
            m.prefill_batch(mst, &mut state.logits, suffix, common)?;
            state.cached_tokens.extend_from_slice(suffix);
            let evaluated = prompt.len() - common;
            return Ok((prompt.len(), evaluated, prompt.len()));
        }

        #[cfg(target_os = "macos")]
        if let Some(ref u) = self.universal_metal {
            let ust = state
                .universal_metal
                .as_mut()
                .ok_or("missing Universal Metal state")?;
            let suffix = &prompt[common..];
            u.prefill_batch(ust, &mut state.logits, suffix, common)?;
            state.cached_tokens.extend_from_slice(suffix);
            let evaluated = prompt.len() - common;
            return Ok((prompt.len(), evaluated, prompt.len()));
        }

        #[cfg(target_os = "macos")]
        if let Some(ref nc) = self.nemochonk_metal {
            let nst = state
                .nemochonk_metal
                .as_mut()
                .ok_or("missing NemoChonk Metal state")?;
            let suffix = &prompt[common..];
            nc.prefill_batch(nst, &mut state.logits, suffix, common)?;
            state.cached_tokens.extend_from_slice(suffix);
            let evaluated = prompt.len() - common;
            return Ok((prompt.len(), evaluated, prompt.len()));
        }

        let last_idx = prompt.len() - 1;
        for (i, &tok) in prompt.iter().enumerate().skip(common) {
            let compute_logits = i == last_idx;
            self.forward(state, pool, tok, i, compute_logits)?;
            state.cached_tokens.push(tok);
        }

        let evaluated = prompt.len() - common;
        Ok((prompt.len(), evaluated, prompt.len()))
    }

    #[cfg(target_os = "macos")]
    pub fn has_glimmer_metal(&self) -> bool {
        self.glimmer.as_ref().is_some_and(|g| g.gpu.is_some())
    }

    #[cfg(target_os = "macos")]
    pub fn prefill_image(
        &self, state: &mut RunState, tokens: &[u32], start: usize, rows: &[f32],
    ) -> Result<(usize, usize, usize), String> {
        if rows.is_empty() || rows.len() % self.cfg.n_embd != 0
            || start + rows.len() / self.cfg.n_embd > tokens.len()
            || tokens.len() >= self.cfg.max_seq_len {
            return Err("Invalid image prompt".into());
        }
        state.clear_cache();
        if let Some(g) = &self.glimmer {
            let gpu = g.gpu.as_ref().ok_or("Glimmer images require Metal")?;
            let Some(crate::glimmer::State::Metal(st)) = state.glimmer.as_mut() else {
                return Err("Missing Glimmer Metal state".into());
            };
            st.image_rows = Some((start, gpu.device.new_buffer_from_slice(rows)?));
            let result = gpu.forward(&g.w, st, tokens, 0, Some(&mut state.logits), &mut state.x);
            st.image_rows = None;
            result?;
            return Ok((tokens.len(), tokens.len(), tokens.len()));
        }
        if self.cfg.arch != "gemma4" || self.cfg.n_embd != crate::vision::OUTPUT {
            return Err("Invalid Gemma 4 image prompt".into());
        }
        let u = self.universal_metal.as_ref().ok_or("Image input requires Metal")?;
        let st = state.universal_metal.as_mut().ok_or("Missing Metal state")?;
        st.image_rows = Some((start, u.device.new_buffer_from_slice(rows)?));
        let result = u.prefill_batch(st, &mut state.logits, tokens, 0);
        st.image_rows = None;
        result?;
        Ok((tokens.len(), tokens.len(), tokens.len()))
    }

    #[cfg(target_os = "macos")]
    pub fn has_metal_greedy(&self) -> bool {
        self.inkling_metal.is_some()
            || self.universal_metal.is_some()
            || self.nemochonk_metal.is_some()
    }

    #[cfg(target_os = "macos")]
    pub fn has_metal_sample(&self) -> bool {
        self.inkling_metal.is_some()
            || self.universal_metal.is_some()
            || self.nemochonk_metal.is_some()
    }

    #[cfg(target_os = "macos")]
    pub fn prefer_long_matches(&self) -> bool {
        self.universal_metal.as_ref().is_some_and(|u| u.prefer_long_matches())
    }

    #[cfg(target_os = "macos")]
    pub fn lookup_limit(&self) -> usize {
        self.universal_metal.as_ref().map_or(0, |u| u.lookup_limit())
    }

    #[cfg(target_os = "macos")]
    pub fn supports_zero_cost_spec_verify(&self) -> bool {
        self.universal_metal
            .as_ref()
            .is_some_and(|u| u.supports_zero_cost_spec_verify())
    }

    #[cfg(target_os = "macos")]
    pub fn make_gpu_sample_params(
        &self,
        params: &crate::sampler::SamplingParams,
        out_slot: usize,
        seed: u64,
    ) -> crate::metal::GpuSampleParams {
        crate::metal::GpuSampleParams {
            vocab_size: self.cfg.vocab_size as u32,
            n_blocks: ((self.cfg.vocab_size + 1023) / 1024) as u32,
            out_slot: (out_slot & 3) as u32,
            top_k: params.top_k as u32,
            temperature: params.temperature,
            top_p: params.top_p,
            min_p: params.min_p,
            repeat_penalty: params.repeat_penalty,
            repeat_last_n: params.repeat_last_n as u32,
            rng_lo: seed as u32,
            rng_hi: (seed >> 32) as u32,
            _pad: 0,
        }
    }

    #[cfg(target_os = "macos")]
    pub fn seed_metal_recent_ring(&self, state: &mut RunState, tokens: &[u32]) {
        if let Some(ref m) = self.inkling_metal {
            if let Some(ref mut mst) = state.inkling_metal {
                m.seed_recent_ring(mst, tokens);
            }
        } else if let Some(ref u) = self.universal_metal {
            if let Some(ref mut ust) = state.universal_metal {
                u.seed_recent_ring(ust, tokens);
            }
        } else if let Some(ref nc) = self.nemochonk_metal {
            if let Some(ref mut nst) = state.nemochonk_metal {
                nc.seed_recent_ring(nst, tokens);
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn save_metal_checkpoint(&self, state: &mut RunState, slot: usize) -> Result<(), String> {
        if let Some(ref m) = self.inkling_metal {
            let mst = state.inkling_metal.as_mut().ok_or("missing Inkling Metal state")?;
            m.save_checkpoint(mst, slot)
        } else if let Some(ref u) = self.universal_metal {
            let ust = state.universal_metal.as_mut().ok_or("missing Universal Metal state")?;
            u.save_checkpoint(ust, slot)
        } else if let Some(ref nc) = self.nemochonk_metal {
            let nst = state.nemochonk_metal.as_mut().ok_or("missing NemoChonk Metal state")?;
            nc.save_checkpoint(nst, slot)
        } else {
            Ok(())
        }
    }

    pub(crate) fn session_cache_budget_bytes() -> usize {
        let mb: usize = std::env::var("NANOLLAMA_SESSION_CACHE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024);
        mb.saturating_mul(1024 * 1024)
    }

    #[cfg(target_os = "macos")]
    fn snapshot_size(&self, state: &RunState, tok_len: usize) -> usize {
        if let Some(ref m) = self.inkling_metal {
            state
                .inkling_metal
                .as_ref()
                .map_or(usize::MAX, |mst| m.snapshot_bytes_for_len(mst, tok_len))
        } else if let Some(ref u) = self.universal_metal {
            state
                .universal_metal
                .as_ref()
                .map_or(usize::MAX, |ust| u.snapshot_bytes_for_len(ust, tok_len))
        } else if let Some(ref nc) = self.nemochonk_metal {
            state
                .nemochonk_metal
                .as_ref()
                .map_or(usize::MAX, |nst| nc.snapshot_bytes_for_len(nst, tok_len))
        } else {
            0
        }
    }

    #[cfg(target_os = "macos")]
    fn snapshot(&self, state: &mut RunState, tok_len: usize) -> Result<(usize, MetalSessionSnap), String> {
        if let Some(ref m) = self.inkling_metal {
            state
                .inkling_metal
                .as_ref()
                .ok_or_else(|| "missing Inkling Metal state".to_string())
                .and_then(|mst| m.save_session_snapshot(mst, tok_len))
                .map(|s| (s.total_bytes, MetalSessionSnap::Inkling(s)))
        } else if let Some(ref u) = self.universal_metal {
            state
                .universal_metal
                .as_mut()
                .ok_or_else(|| "missing Universal Metal state".to_string())
                .and_then(|ust| u.save_session_snapshot(ust, tok_len))
                .map(|s| (s.total_bytes, MetalSessionSnap::Universal(s)))
        } else if let Some(ref nc) = self.nemochonk_metal {
            state
                .nemochonk_metal
                .as_ref()
                .ok_or_else(|| "missing NemoChonk Metal state".to_string())
                .and_then(|nst| nc.save_session_snapshot(nst, tok_len))
                .map(|s| (s.total_bytes, MetalSessionSnap::NemoChonk(s)))
        } else {
            Err("missing Metal engine".into())
        }
    }

    /// Lazily snapshot the outgoing live session's FULL GPU state into a 4-slot LRU pool
    /// ONLY on a genuine session switch (diverging prompt that misses live & local checkpoints).
    /// Prefers `ckpt_tokens[1]` (pre-assistant turn boundary) so stripped `<think>` blocks never
    /// invalidate the stashed session, falling back to `ckpt_tokens[0]` then `cached_tokens`.
    /// Zero allocation & zero cost on single-session runs!
    #[cfg(target_os = "macos")]
    fn maybe_stash_live_session(&self, state: &mut RunState) {
        const MAX_SESSION_SLOTS: usize = 4;
        let budget = Self::session_cache_budget_bytes();
        if budget == 0 {
            return;
        }
        // Choose the cleanest reusable boundary of the outgoing session:
        // 1) ckpt_tokens[1] (pre-assistant turn boundary — survives stripped <think>/edited replies!)
        // 2) ckpt_tokens[0] (system+tools boundary)
        // 3) cached_tokens (full live state, e.g. raw /api/generate)
        let (stash_slot, stash_toks, stash_bytes) = if state.ckpt_tokens[1].len() >= 64 {
            (Some(1usize), state.ckpt_tokens[1].clone(), state.ckpt_bytes[1].clone())
        } else if state.ckpt_tokens[0].len() >= 64 {
            (Some(0usize), state.ckpt_tokens[0].clone(), state.ckpt_bytes[0].clone())
        } else if state.cached_tokens.len() >= 64
            && state.kv_high_water <= state.cached_tokens.len()
        {
            (None, state.cached_tokens.clone(), state.cached_bytes.clone())
        } else {
            return;
        };
        let tok_len = stash_toks.len();
        if state.session_cache.iter().any(|e| e.tokens == stash_toks) {
            return;
        }
        let need_bytes = self.snapshot_size(state, tok_len);
        if need_bytes == 0 || need_bytes > budget {
            return;
        }

        // Evict LRU entries until we fit in budget & <= 4 slots
        loop {
            let cur_bytes: usize = state.session_cache.iter().map(|e| e.total_bytes).sum();
            let over_slots = state.session_cache.len() >= MAX_SESSION_SLOTS;
            let over_budget = cur_bytes.saturating_add(need_bytes) > budget;
            if !over_slots && !over_budget {
                break;
            }
            let Some(vi) = state
                .session_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
            else {
                return;
            };
            state.session_cache.remove(vi);
        }

        // If stashing a pre-assistant checkpoint slot, restore its recurrent+SWA state first
        // (linear full-attn KV [0..tok_len] & QSA caches are already intact in place; Metal
        // serializes the restore blit before the snapshot blit on the same command queue).
        if let Some(slot) = stash_slot {
            if self.restore_metal_checkpoint(state, slot).is_err() {
                return;
            }
        }

        let snap_res = self.snapshot(state, tok_len);
        if let Ok((total_bytes, snap)) = snap_res {
            state.session_tick = state.session_tick.wrapping_add(1);
            let tick = state.session_tick;
            state.session_cache.push(SessionCacheEntry {
                tokens: stash_toks,
                bytes: stash_bytes,
                last_used: tick,
                total_bytes,
                snap,
            });
        }
    }

    #[cfg(target_os = "macos")]
    fn restore_metal_session_snap(
        &self,
        state: &mut RunState,
        snap: &MetalSessionSnap,
    ) -> Result<(), String> {
        match snap {
            MetalSessionSnap::Inkling(s) => {
                let m = self.inkling_metal.as_ref().ok_or("missing Inkling Metal engine")?;
                let mst = state.inkling_metal.as_mut().ok_or("missing Inkling Metal state")?;
                m.restore_session_snapshot(mst, s)
            }
            MetalSessionSnap::Universal(s) => {
                let u = self.universal_metal.as_ref().ok_or("missing Universal Metal engine")?;
                let ust = state.universal_metal.as_mut().ok_or("missing Universal Metal state")?;
                u.restore_session_snapshot(ust, s)
            }
            MetalSessionSnap::NemoChonk(s) => {
                let nc = self.nemochonk_metal.as_ref().ok_or("missing NemoChonk Metal engine")?;
                let nst = state.nemochonk_metal.as_mut().ok_or("missing NemoChonk Metal state")?;
                nc.restore_session_snapshot(nst, s)
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn restore_metal_checkpoint(&self, state: &mut RunState, slot: usize) -> Result<(), String> {
        if let Some(ref m) = self.inkling_metal {
            let mst = state.inkling_metal.as_mut().ok_or("missing Inkling Metal state")?;
            m.restore_checkpoint(mst, slot)
        } else if let Some(ref u) = self.universal_metal {
            let ust = state.universal_metal.as_mut().ok_or("missing Universal Metal state")?;
            u.restore_checkpoint(ust, slot)
        } else if let Some(ref nc) = self.nemochonk_metal {
            let nst = state.nemochonk_metal.as_mut().ok_or("missing NemoChonk Metal state")?;
            nc.restore_checkpoint(nst, slot)
        } else {
            Ok(())
        }
    }

    #[cfg(target_os = "macos")]
    fn prefill_metal_hidden(
        &self,
        state: &mut RunState,
        tokens: &[u32],
        pos_start: usize,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if let Some(ref m) = self.inkling_metal {
            let mst = state.inkling_metal.as_mut().ok_or("missing Inkling Metal state")?;
            m.prefill_hidden_batch(mst, tokens, pos_start)
        } else if let Some(ref u) = self.universal_metal {
            let ust = state.universal_metal.as_mut().ok_or("missing Universal Metal state")?;
            u.prefill_hidden_batch(ust, tokens, pos_start)
        } else if let Some(ref nc) = self.nemochonk_metal {
            let nst = state.nemochonk_metal.as_mut().ok_or("missing NemoChonk Metal state")?;
            nc.prefill_hidden_batch(nst, tokens, pos_start)
        } else {
            Err("missing Metal engine".into())
        }
    }

    #[cfg(target_os = "macos")]
    pub fn has_recurrent_state(&self) -> bool {
        self.inkling_metal.is_some()
            || self.nemochonk_metal.is_some()
            || self
                .universal_metal
                .as_ref()
                .is_some_and(|u| u.has_recurrent_state())
    }

    #[cfg(target_os = "macos")]
    pub fn swa_rewind_margin(&self) -> usize {
        if self.inkling_metal.is_some() || self.nemochonk_metal.is_some() {
            return 0;
        }
        self.universal_metal
            .as_ref()
            .map_or(usize::MAX, |u| u.swa_rewind_margin(self.cfg.max_seq_len))
    }

    /// System, turn and interior document checkpoints are valid only on exact token prefixes.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub fn submit_prefill_metal_sample_ckpt(
        &self,
        state: &mut RunState,
        tokens: &[u32],
        prompt_bytes: &[u8],
        sys_tok_len: usize,
        sys_bytes_len: usize,
        turn_tok_len: usize,
        turn_bytes_len: usize,
        sample: crate::metal::GpuSampleParams,
    ) -> Result<(usize, usize, usize, crate::metal::PendingGreedy), String> {
        if tokens.is_empty() {
            return Err("prompt produced 0 tokens".into());
        }
        let usable = tokens.len().min(self.cfg.max_seq_len);
        let prompt = &tokens[..usable];
        let sys_t = if sys_tok_len > 0 && sys_tok_len < usable {
            sys_tok_len
        } else {
            0
        };
        let turn_t = if turn_tok_len > sys_t && turn_tok_len < usable {
            turn_tok_len
        } else if turn_tok_len == usable && usable > sys_t + 1 {
            // Turn boundary lands right at prompt end (e.g. Gemma-4 post-tool-response with thinking off):
            // checkpoint at usable - 1 so the entire multi-turn history stays safely checkpointed!
            usable - 1
        } else {
            0
        };

        let is_recurrent = self.inkling_metal.is_some()
            || self.nemochonk_metal.is_some()
            || self
                .universal_metal
                .as_ref()
                .is_some_and(|u| u.is_recurrent_arch());
        let has_recurrent = self.has_recurrent_state();
        let swa_margin = self.swa_rewind_margin();

        // Pick the longest valid cached state among live (exact prefix OR SWA-safe LCP rewind for pure KV
        // transformers like Gemma-4!), 4-slot LRU multi-session pool, turn_ckpt (slot 1), sys_ckpt (slot 0).
        let (live_len, live_is_lcp) = if !state.cached_tokens.is_empty() {
            if state.cached_tokens.len() < prompt.len()
                && prompt.starts_with(&state.cached_tokens)
                && state.kv_high_water.saturating_sub(state.cached_tokens.len()) <= swa_margin
            {
                (state.cached_tokens.len(), false)
            } else if !has_recurrent {
                let max_lcp = state
                    .cached_tokens
                    .len()
                    .min(prompt.len().saturating_sub(1));
                let mut lcp = 0usize;
                while lcp < max_lcp && state.cached_tokens[lcp] == prompt[lcp] {
                    lcp += 1;
                }
                if lcp >= 32 && state.kv_high_water.saturating_sub(lcp) <= swa_margin {
                    (lcp, true)
                } else {
                    (0, false)
                }
            } else {
                (0, false)
            }
        } else {
            (0, false)
        };
        let best_sess = state
            .session_cache
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                if e.tokens.is_empty() {
                    return None;
                }
                if e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                    Some((i, e.tokens.len()))
                } else if !is_recurrent {
                    let max_lcp = e.tokens.len().min(prompt.len().saturating_sub(1));
                    let mut lcp = 0usize;
                    while lcp < max_lcp && e.tokens[lcp] == prompt[lcp] {
                        lcp += 1;
                    }
                    (lcp >= 64).then_some((i, lcp))
                } else {
                    None
                }
            })
            .max_by_key(|&(_, l)| l);
        // Slot 2 is token-only. Never splice text at an interior BPE boundary.
        let (slot, ckpt_len) = best_checkpoint(&state.ckpt_tokens, prompt);
        let local_hit = live_len.max(ckpt_len);
        let sess_hit = best_sess.map_or(0, |(_, l)| l);
        let best = local_hit.max(sess_hit);
        let boundary = turn_t.saturating_sub(64);
        let document = boundary.saturating_sub(sys_t) >= 512;
        // For pure KV, keep the original prefill shape. Import the complete turn
        // and rewind only within the spare capacity of every sliding window.
        let publish_at = if !document { sys_t } else if has_recurrent { boundary } else { turn_t };
        // Serialize only construction of the first shared prefix. Drop the lock
        // before the tail or decode. Waiters recheck exact tokens after waking.
        let mut exchange = self
            .prefix_exchange
            .as_ref()
            .filter(|_| publish_at >= 512 && best < publish_at)
            .and_then(|x| x.0.lock().ok());
        let shared = exchange.as_ref().and_then(|cell| cell.as_ref()).and_then(|e| {
            let n = if has_recurrent {
                if !prompt.starts_with(&e.tokens) { return None; }
                e.tokens.len()
            } else {
                e.tokens.iter().zip(&prompt[..usable-1]).take_while(|(a,b)| a == b).count()
            };
            (n >= 512 && n > best && n < usable && e.tokens.len() - n <= swa_margin)
                .then(|| (e.clone(), n))
        });
        if shared.is_some()
            || (exchange.is_some() && {
                let n = self.snapshot_size(state, publish_at);
                n == 0 || n > Self::session_cache_budget_bytes()
            })
        {
            exchange = None;
        }
        let mut common = 0usize;
        if let Some((entry, matched)) = shared {
            state.clear_cache();
            self.restore_metal_session_snap(state, &entry.snap)?;
            common = matched;
            state.cached_tokens.extend_from_slice(&entry.tokens[..matched]);
            state.note_kv_written(entry.tokens.len());
            if has_recurrent {
                let i = if common == sys_t { 0 } else { 2 };
                self.save_metal_checkpoint(state, i)?;
                state.ckpt_tokens[i].extend_from_slice(&entry.tokens);
                state.ckpt_high_water[i] = common;
            }
        } else if local_hit > 0 && local_hit >= sess_hit {
            if live_len >= ckpt_len {
                common = live_len;
                if live_is_lcp {
                    state.cached_tokens.truncate(live_len);
                    state.cached_bytes.clear();
                }
            } else {
                self.restore_metal_checkpoint(state, slot)?;
                common = ckpt_len;
                state.cached_tokens.clone_from(&state.ckpt_tokens[slot]);
                state.cached_bytes.clone_from(&state.ckpt_bytes[slot]);
                state.kv_high_water = state.ckpt_high_water[slot].max(common);
            }
        } else {
            // Genuine session switch! Pop winning LRU entry first (freeing its VRAM budget),
            // stash the outgoing session (preferring clean pre-assistant turn_ckpt), then restore.
            let restore_entry = best_sess.map(|(si, matched)| (state.session_cache.remove(si), matched));
            self.maybe_stash_live_session(state);
            if let Some((mut entry, matched)) = restore_entry {
                self.restore_metal_session_snap(state, &entry.snap)?;
                common = matched;
                let entry_len = entry.tokens.len();
                if matched == entry_len {
                    state.cached_tokens = entry.tokens;
                    state.cached_bytes = entry.bytes;
                } else {
                    entry.tokens.truncate(matched);
                    state.cached_tokens = entry.tokens;
                    state.cached_bytes.clear();
                }
                state.kv_high_water = entry_len;
            } else {
                state.clear_cache();
            }
        }

        // A checkpoint owns only recurrent and circular data. Its linear KV
        // must still be present, including after restoring another session.
        for i in 0..state.ckpt_tokens.len() {
            if !prompt[..common].starts_with(&state.ckpt_tokens[i]) {
                state.ckpt_tokens[i].clear();
                state.ckpt_bytes[i].clear();
                state.ckpt_high_water[i] = 0;
            }
        }
        let mut cur = common;
        if sys_t > cur {
            self.prefill_metal_hidden(state, &prompt[cur..sys_t], cur)?;
            state.cached_tokens.extend_from_slice(&prompt[cur..sys_t]);
            state.note_kv_written(sys_t);
            self.save_metal_checkpoint(state, 0)?;
            state.ckpt_high_water[0] = state.kv_high_water;
            state.ckpt_tokens[0].clear();
            state.ckpt_tokens[0].extend_from_slice(&prompt[..sys_t]);
            state.ckpt_bytes[0].clear();
            if sys_bytes_len <= prompt_bytes.len() && usable == tokens.len() {
                state.ckpt_bytes[0].extend_from_slice(&prompt_bytes[..sys_bytes_len]);
            }
            cur = sys_t;
        }
        // Recurrent layers cannot rewind to an arbitrary common token like dense KV.
        // Keep one interior state before a short variable question on long turns.
        if document && has_recurrent && boundary > cur && state.ckpt_tokens[2].is_empty() {
            self.prefill_metal_hidden(state, &prompt[cur..boundary], cur)?;
            state.cached_tokens.extend_from_slice(&prompt[cur..boundary]);
            state.note_kv_written(boundary);
            self.save_metal_checkpoint(state, 2)?;
            state.ckpt_high_water[2] = state.kv_high_water;
            state.ckpt_tokens[2].extend_from_slice(&prompt[..boundary]);
            cur = boundary;
        }
        let mut publish = |st: &mut RunState, pos: usize| {
            if pos == publish_at {
                if let Some(mut cell) = exchange.take() {
                    if let Ok((total_bytes, snap)) = self.snapshot(st, pos) {
                        *cell = Some(std::sync::Arc::new(SessionCacheEntry {
                            tokens: prompt[..pos].to_vec(),
                            bytes: Vec::new(),
                            total_bytes,
                            last_used: 0,
                            snap,
                        }));
                    }
                }
            }
        };
        publish(state, cur);
        if turn_t > cur {
            self.prefill_metal_hidden(state, &prompt[cur..turn_t], cur)?;
            state.cached_tokens.extend_from_slice(&prompt[cur..turn_t]);
            state.note_kv_written(turn_t);
            self.save_metal_checkpoint(state, 1)?;
            state.ckpt_high_water[1] = state.kv_high_water;
            state.ckpt_tokens[1].clear();
            state.ckpt_tokens[1].extend_from_slice(&prompt[..turn_t]);
            state.ckpt_bytes[1].clear();
            if turn_t == turn_tok_len && turn_bytes_len <= prompt_bytes.len() && usable == tokens.len() {
                state.ckpt_bytes[1].extend_from_slice(&prompt_bytes[..turn_bytes_len]);
            }
            cur = turn_t;
            publish(state, cur);
        }
        drop(exchange);

        self.seed_metal_recent_ring(state, prompt);
        let suffix = &prompt[cur..];
        let pending = if let Some(ref m) = self.inkling_metal {
            let mst = state
                .inkling_metal
                .as_mut()
                .ok_or("missing Inkling Metal state")?;
            m.submit_prefill_batch_sample(mst, suffix, cur, sample)?
        } else if let Some(ref u) = self.universal_metal {
            let ust = state
                .universal_metal
                .as_mut()
                .ok_or("missing Universal Metal state")?;
            u.submit_prefill_batch_sample(ust, suffix, cur, sample)?
        } else if let Some(ref nc) = self.nemochonk_metal {
            let nst = state
                .nemochonk_metal
                .as_mut()
                .ok_or("missing NemoChonk Metal state")?;
            nc.submit_prefill_batch_sample(nst, suffix, cur, sample)?
        } else {
            return Err("missing Metal engine".into());
        };
        state.cached_tokens.extend_from_slice(suffix);
        state.note_kv_written(prompt.len());
        let evaluated = prompt.len() - common;
        if std::env::var_os("NANOLLAMA_CACHE_TRACE").is_some() {
            eprintln!("MEASURE {} {} {}", prompt.len(), evaluated, common);
        }
        Ok((prompt.len(), evaluated, prompt.len(), pending))
    }

    #[cfg(target_os = "macos")]
    pub fn release_prefill_scratch(&self, state: &mut RunState) {
        if let (Some(ref u), Some(ref mut ust)) = (&self.universal_metal, &mut state.universal_metal) {
            let _ = u.release_prefill_scratch(ust);
        }
        if let (Some(ref m), Some(ref mut mst)) = (&self.inkling_metal, &mut state.inkling_metal) {
            m.release_prefill_scratch(mst);
        }
        if let (Some(ref nc), Some(ref mut nst)) = (&self.nemochonk_metal, &mut state.nemochonk_metal) {
            nc.release_prefill_scratch(nst);
        }
    }

    #[cfg(target_os = "macos")]
    pub fn submit_chained_metal_sample(
        &self,
        state: &mut RunState,
        in_slot: usize,
        pos: usize,
        sample: crate::metal::GpuSampleParams,
    ) -> Result<crate::metal::PendingGreedy, String> {
        if let Some(ref m) = self.inkling_metal {
            let mst = state
                .inkling_metal
                .as_mut()
                .ok_or("missing Inkling Metal state")?;
            m.submit_chained_sample(mst, in_slot, pos, sample)
        } else if let Some(ref u) = self.universal_metal {
            let ust = state
                .universal_metal
                .as_mut()
                .ok_or("missing Universal Metal state")?;
            u.submit_chained_sample(ust, in_slot, pos, sample)
        } else if let Some(ref nc) = self.nemochonk_metal {
            let nst = state
                .nemochonk_metal
                .as_mut()
                .ok_or("missing NemoChonk Metal state")?;
            nc.submit_chained_sample(nst, in_slot, pos, sample)
        } else {
            Err("missing Metal engine".into())
        }
    }

    #[cfg(target_os = "macos")]
    pub fn submit_token_metal_sample(
        &self,
        state: &mut RunState,
        token: u32,
        pos: usize,
        sample: crate::metal::GpuSampleParams,
    ) -> Result<crate::metal::PendingGreedy, String> {
        if let Some(ref m) = self.inkling_metal {
            let mst = state
                .inkling_metal
                .as_mut()
                .ok_or("missing Inkling Metal state")?;
            m.submit_token_sample(mst, token, pos, sample)
        } else if let Some(ref u) = self.universal_metal {
            let ust = state
                .universal_metal
                .as_mut()
                .ok_or("missing Universal Metal state")?;
            u.submit_token_sample(ust, token, pos, sample)
        } else if let Some(ref nc) = self.nemochonk_metal {
            let nst = state
                .nemochonk_metal
                .as_mut()
                .ok_or("missing NemoChonk Metal state")?;
            nc.submit_token_sample(nst, token, pos, sample)
        } else {
            Err("missing Metal engine".into())
        }
    }

    #[cfg(target_os = "macos")]
    pub fn has_mtp(&self) -> bool {
        self.universal_metal
            .as_ref()
            .is_some_and(|u| u.has_mtp())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn has_mtp(&self) -> bool {
        self.qwen4_cpu.as_ref().is_some_and(|q| q.has_mtp())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn mtp_k_default(&self) -> usize {
        self.qwen4_cpu.as_ref().map_or(0, |q| q.mtp_k_default())
    }

    #[cfg(not(target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_draft_and_verify_cpu(
        &self,
        state: &mut RunState,
        pool: &ThreadPool,
        cur_tok: u32,
        pos_start: usize,
        k_draft: usize,
        sampler: &mut crate::sampler::Sampler,
        recent_tokens: &mut Vec<u32>,
        params: &crate::sampler::SamplingParams,
    ) -> Result<(Vec<u32>, u32), String> {
        let q = self.qwen4_cpu.as_ref().ok_or("CPU MTP requires Qwen4CpuEngine")?;
        let qst = state.qwen4_cpu.as_mut().ok_or("missing Qwen4CpuState")?;
        q.mtp_draft_and_verify(&self.gguf, pool, qst, cur_tok, pos_start, k_draft, sampler, recent_tokens, params)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn mtp_stats(&self, state: &RunState) -> Option<(u64, u64, u64)> {
        state
            .qwen4_cpu
            .as_ref()
            .and_then(|q| q.mtp.as_ref())
            .filter(|m| m.total_rounds > 0)
            .map(|m| (m.total_accepted, m.total_drafts, m.total_rounds))
    }

    #[cfg(target_os = "macos")]
    pub fn greedy_k(&self) -> Option<usize> {
        self.universal_metal.as_ref().and_then(|u| u.greedy_k)
    }

    #[cfg(target_os = "macos")]
    pub fn mtp_k_default(&self) -> usize {
        self.mtp_k_for_temperature(0.0)
    }

    #[cfg(target_os = "macos")]
    pub fn mtp_k_for_temperature(&self, temperature: f32) -> usize {
        if temperature <= 1e-5 {
            if let Some(k) = self.greedy_k() {
                return k;
            }
        }
        self.universal_metal
            .as_ref()
            .map_or(0, |u| u.mtp_k_default())
    }

    #[cfg(target_os = "macos")]
    pub fn adjust_mtp_reconcile_for_stop(&self, state: &mut RunState, n_used: usize, k_draft: usize) {
        if let (Some(u), Some(ust)) = (self.universal_metal.as_ref(), state.universal_metal.as_mut()) {
            u.adjust_mtp_reconcile_for_stop(ust, n_used, k_draft);
        }
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_draft_and_verify(
        &self,
        state: &mut RunState,
        cur_tok: u32,
        pos_start: usize,
        k_draft: usize,
        sampler: &mut crate::sampler::Sampler,
        recent_tokens: &mut Vec<u32>,
        params: &crate::sampler::SamplingParams,
    ) -> Result<(Vec<u32>, u32), String> {
        let u = self
            .universal_metal
            .as_ref()
            .ok_or("MTP speculative decode requires Universal Metal engine")?;
        let ust = state
            .universal_metal
            .as_mut()
            .ok_or("missing Universal Metal state")?;
        u.mtp_draft_and_verify(ust, cur_tok, pos_start, k_draft, sampler, recent_tokens, params)
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub fn verify_speculative_batch(
        &self,
        state: &mut RunState,
        tokens: &[u32],
        pos_start: usize,
        sampler: &mut crate::sampler::Sampler,
        draft: &[u32],
        recent_tokens: &mut Vec<u32>,
        params: &crate::sampler::SamplingParams,
    ) -> Result<(usize, u32), String> {
        let u = self
            .universal_metal
            .as_ref()
            .ok_or("speculative verify requires Universal Metal engine")?;
        let ust = state
            .universal_metal
            .as_mut()
            .ok_or("missing Universal Metal state")?;
        u.verify_speculative_batch(ust, tokens, pos_start, sampler, draft, recent_tokens, params)
    }

    /// Submit batched Metal GPU prefill with on-GPU greedy argmax into `argmax_out[out_slot & 3]`.
    /// Returns immediately after committing the final chunk so caller can chain token 1 with 0 bubble!
    #[cfg(target_os = "macos")]
    pub fn submit_prefill_metal_greedy(
        &self,
        state: &mut RunState,
        tokens: &[u32],
        out_slot: usize,
    ) -> Result<(usize, usize, usize, crate::metal::PendingGreedy), String> {
        if tokens.is_empty() {
            return Err("prompt produced 0 tokens".into());
        }
        let usable = tokens.len().min(self.cfg.max_seq_len);
        let prompt = &tokens[..usable];

        let mut common = 0usize;
        if !state.cached_tokens.is_empty()
            && state.cached_tokens.len() < prompt.len()
            && prompt.starts_with(&state.cached_tokens)
        {
            common = state.cached_tokens.len();
        } else {
            state.clear_cache();
        }

        let suffix = &prompt[common..];
        let pending = if let Some(ref m) = self.inkling_metal {
            let mst = state
                .inkling_metal
                .as_mut()
                .ok_or("missing Inkling Metal state")?;
            m.submit_prefill_batch_greedy(mst, suffix, common, out_slot)?
        } else if let Some(ref u) = self.universal_metal {
            let ust = state
                .universal_metal
                .as_mut()
                .ok_or("missing Universal Metal state")?;
            u.submit_prefill_batch_greedy(ust, suffix, common, out_slot)?
        } else if let Some(ref nc) = self.nemochonk_metal {
            let nst = state
                .nemochonk_metal
                .as_mut()
                .ok_or("missing NemoChonk Metal state")?;
            nc.submit_prefill_batch_greedy(nst, suffix, common, out_slot)?
        } else {
            return Err("missing Metal engine".into());
        };
        state.cached_tokens.extend_from_slice(suffix);
        let evaluated = prompt.len() - common;
        if std::env::var_os("NANOLLAMA_CACHE_TRACE").is_some() {
            eprintln!("MEASURE {} {} {}", prompt.len(), evaluated, common);
        }
        Ok((prompt.len(), evaluated, prompt.len(), pending))
    }

    #[cfg(target_os = "macos")]
    pub fn submit_chained_metal_greedy(
        &self,
        state: &mut RunState,
        in_slot: usize,
        pos: usize,
        out_slot: usize,
    ) -> Result<crate::metal::PendingGreedy, String> {
        if let Some(ref m) = self.inkling_metal {
            let mst = state
                .inkling_metal
                .as_mut()
                .ok_or("missing Inkling Metal state")?;
            m.submit_chained_greedy(mst, in_slot, pos, out_slot)
        } else if let Some(ref u) = self.universal_metal {
            let ust = state
                .universal_metal
                .as_mut()
                .ok_or("missing Universal Metal state")?;
            u.submit_chained_greedy(ust, in_slot, pos, out_slot)
        } else if let Some(ref nc) = self.nemochonk_metal {
            let nst = state
                .nemochonk_metal
                .as_mut()
                .ok_or("missing NemoChonk Metal state")?;
            nc.submit_chained_greedy(nst, in_slot, pos, out_slot)
        } else {
            Err("missing Metal engine".into())
        }
    }

    #[cfg(target_os = "macos")]
    pub fn finish_metal_greedy(
        &self,
        state: &RunState,
        pending: crate::metal::PendingGreedy,
    ) -> Result<u32, String> {
        if let Some(ref m) = self.inkling_metal {
            let mst = state
                .inkling_metal
                .as_ref()
                .ok_or("missing Inkling Metal state")?;
            Ok(m.finish_greedy(mst, pending))
        } else if let Some(ref u) = self.universal_metal {
            let ust = state
                .universal_metal
                .as_ref()
                .ok_or("missing Universal Metal state")?;
            Ok(u.finish_greedy(ust, pending))
        } else if let Some(ref nc) = self.nemochonk_metal {
            let nst = state
                .nemochonk_metal
                .as_ref()
                .ok_or("missing NemoChonk Metal state")?;
            Ok(nc.finish_greedy(nst, pending))
        } else {
            Err("missing Metal engine".into())
        }
    }

    /// Compute an L2-normalized dense embedding vector for the input text.
    pub fn embed(
        &self,
        state: &mut RunState,
        pool: &ThreadPool,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("empty input for embedding".into());
        }
        state.clear_cache();
        let usable = tokens.len().min(self.cfg.max_seq_len);
        for (pos, &tok) in tokens[..usable].iter().enumerate() {
            self.forward(state, pool, tok, pos, false)?;
            state.cached_tokens.push(tok);
        }
        let mut emb = state.x.clone();
        let norm = dot_f32_slices(&emb, &emb).sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for v in emb.iter_mut() {
                *v *= inv;
            }
        }
        Ok(emb)
    }
}

#[inline]
fn apply_rope(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    cos: &[f32],
    sin: &[f32],
    style: RopeStyle,
) {
    let half = rope_dim / 2;
    match style {
        RopeStyle::Norm => {
            for h in 0..n_heads {
                let head = &mut vec[h * head_dim..(h + 1) * head_dim];
                for i in 0..half {
                    let x0 = head[2 * i];
                    let x1 = head[2 * i + 1];
                    let c = cos[i];
                    let s = sin[i];
                    head[2 * i] = x0 * c - x1 * s;
                    head[2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
        RopeStyle::Neox => {
            for h in 0..n_heads {
                let head = &mut vec[h * head_dim..(h + 1) * head_dim];
                for i in 0..half {
                    let x0 = head[i];
                    let x1 = head[i + half];
                    let c = cos[i];
                    let s = sin[i];
                    head[i] = x0 * c - x1 * s;
                    head[i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
}

fn load_f32_vec(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let t = gguf
        .get_tensor(name)
        .ok_or_else(|| format!("missing required tensor '{name}'"))?;
    let mut out = vec![0.0f32; t.n_elements()];
    dequantize_row(t.ggml_type, gguf.tensor_bytes(t), &mut out)?;
    Ok(out)
}

fn load_opt_f32_vec(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>, String> {
    match gguf.get_tensor(name) {
        Some(t) => {
            let mut out = vec![0.0f32; t.n_elements()];
            dequantize_row(t.ggml_type, gguf.tensor_bytes(t), &mut out)?;
            Ok(Some(out))
        }
        None => Ok(None),
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T> Sync for SyncMutPtr<T> {}
unsafe impl<T> Send for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline(always)]
    unsafe fn ptr(self) -> *mut T {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_str(buf, v);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn build_tiny_gguf(path: &Path) {
        let vocab = ["<s>", "</s>", "▁", "h", "i", "!", "▁h", "▁hi"];
        let n_vocab = vocab.len();
        let n_embd = 32usize;
        let n_head = 2usize;
        let n_kv = 1usize;
        let head_dim = 16usize;
        let ffn_dim = 64usize;

        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut seed = 12345u64;
        let mut gen = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((seed >> 33) as f32) / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };

        tensors.push(("token_embd.weight".into(), vec![n_embd, n_vocab], gen(n_embd * n_vocab, 0.2)));
        tensors.push(("output_norm.weight".into(), vec![n_embd], vec![1.0; n_embd]));
        tensors.push(("blk.0.attn_norm.weight".into(), vec![n_embd], vec![1.0; n_embd]));
        tensors.push(("blk.0.attn_q.weight".into(), vec![n_embd, n_head * head_dim], gen(n_embd * n_head * head_dim, 0.1)));
        tensors.push(("blk.0.attn_k.weight".into(), vec![n_embd, n_kv * head_dim], gen(n_embd * n_kv * head_dim, 0.1)));
        tensors.push(("blk.0.attn_v.weight".into(), vec![n_embd, n_kv * head_dim], gen(n_embd * n_kv * head_dim, 0.1)));
        tensors.push(("blk.0.attn_output.weight".into(), vec![n_head * head_dim, n_embd], gen(n_head * head_dim * n_embd, 0.1)));
        tensors.push(("blk.0.ffn_norm.weight".into(), vec![n_embd], vec![1.0; n_embd]));
        tensors.push(("blk.0.ffn_gate.weight".into(), vec![n_embd, ffn_dim], gen(n_embd * ffn_dim, 0.1)));
        tensors.push(("blk.0.ffn_up.weight".into(), vec![n_embd, ffn_dim], gen(n_embd * ffn_dim, 0.1)));
        tensors.push(("blk.0.ffn_down.weight".into(), vec![ffn_dim, n_embd], gen(ffn_dim * n_embd, 0.1)));

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&13u64.to_le_bytes()); // 13 KV metadata items

        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_str(&mut buf, "general.name", "tiny-test");
        push_kv_u32(&mut buf, "llama.context_length", 64);
        push_kv_u32(&mut buf, "llama.embedding_length", n_embd as u32);
        push_kv_u32(&mut buf, "llama.block_count", 1);
        push_kv_u32(&mut buf, "llama.feed_forward_length", ffn_dim as u32);
        push_kv_u32(&mut buf, "llama.attention.head_count", n_head as u32);
        push_kv_u32(&mut buf, "llama.attention.head_count_kv", n_kv as u32);
        push_kv_f32(&mut buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        push_kv_str(&mut buf, "tokenizer.ggml.model", "llama");
        push_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 0);
        push_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 1);
        // tokens array
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        buf.extend_from_slice(&(n_vocab as u64).to_le_bytes());
        for t in &vocab {
            push_str(&mut buf, t);
        }

        // Tensor headers with 32-byte aligned offsets
        let mut rel_offset = 0u64;
        let mut data_blob = Vec::new();
        for (name, dims, vals) in &tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&rel_offset.to_le_bytes());

            let byte_len = vals.len() * 4;
            for &v in vals {
                data_blob.extend_from_slice(&v.to_le_bytes());
            }
            let pad = (32 - (byte_len % 32)) % 32;
            data_blob.resize(data_blob.len() + pad, 0);
            rel_offset += (byte_len + pad) as u64;
        }

        // Pad header to 32-byte alignment
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&data_blob);

        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn synthetic_gguf_e2e_and_prefix_cache() {
        let tmp = std::env::temp_dir().join("nanollama_tiny_test.gguf");
        build_tiny_gguf(&tmp);

        let model = Model::load(&tmp, Some(64), KvQuant::F16, false).unwrap();
        let pool = ThreadPool::new(2);
        let mut st_full = model.new_state();
        let mut st_cached = model.new_state();

        let toks = model.tokenizer.encode("hi hi!", true);
        assert!(toks.len() >= 4, "got toks={toks:?}");

        // Full prefill
        model.prefill(&mut st_full, &pool, &toks).unwrap();
        assert!(st_full.logits.iter().all(|v| v.is_finite()));

        // Incremental prefix-cached prefill must produce identical logits!
        model.prefill(&mut st_cached, &pool, &toks[..2]).unwrap();
        let (_, eval_cnt, _) = model.prefill(&mut st_cached, &pool, &toks).unwrap();
        assert!(eval_cnt < toks.len());
        for (a, b) in st_full.logits.iter().zip(&st_cached.logits) {
            assert!((a - b).abs() < 1e-4, "prefix cache mismatch: {a} vs {b}");
        }

        // Embedding vector must be L2-normalized
        let emb = model.embed(&mut st_full, &pool, &toks).unwrap();
        let norm = dot_f32_slices(&emb, &emb).sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

        let _ = std::fs::remove_file(&tmp);
    }

    fn build_tiny_mistral3_decision_gguf(path: &Path) {
        let n_embd = 128usize;
        let n_head = 2usize;
        let n_kv = 1usize;
        let head_dim = 128usize;
        let ffn_dim = 256usize;
        let n_vocab = 128usize;

        let mut vocab: Vec<String> = (0..n_vocab).map(|i| format!("<t{i}>")).collect();
        vocab[10] = "<|im_start|>".into();
        vocab[11] = "<|im_end|>".into();
        vocab[12] = "<think>".into();
        vocab[13] = "</think>".into();
        vocab[100] = "<SPECIAL_100>".into();
        vocab[101] = "<SPECIAL_101>".into();
        vocab[65] = "A".into();
        vocab[66] = "B".into();

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            push_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, v);
        };
        let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
            push_str(buf, k);
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let push_kv_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
            push_str(buf, k);
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.push(u8::from(v));
        };

        let mut seed: u64 = 0x51a7_d3c1;
        let mut gen = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((seed >> 33) as f32) / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };

        let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("token_embd.weight".into(), vec![n_embd, n_vocab], gen(n_embd * n_vocab, 0.25)),
            ("output_norm.weight".into(), vec![n_embd], vec![1.0; n_embd]),
            ("output.weight".into(), vec![n_embd, n_vocab], gen(n_embd * n_vocab, 0.2)),
            ("blk.0.attn_norm.weight".into(), vec![n_embd], vec![1.0; n_embd]),
            ("blk.0.attn_q.weight".into(), vec![n_embd, n_head * head_dim], gen(n_embd * n_head * head_dim, 0.08)),
            ("blk.0.attn_k.weight".into(), vec![n_embd, n_kv * head_dim], gen(n_embd * n_kv * head_dim, 0.08)),
            ("blk.0.attn_v.weight".into(), vec![n_embd, n_kv * head_dim], gen(n_embd * n_kv * head_dim, 0.08)),
            ("blk.0.attn_output.weight".into(), vec![n_head * head_dim, n_embd], gen(n_head * head_dim * n_embd, 0.08)),
            ("blk.0.ffn_norm.weight".into(), vec![n_embd], vec![1.0; n_embd]),
            ("blk.0.ffn_gate.weight".into(), vec![n_embd, ffn_dim], gen(n_embd * ffn_dim, 0.08)),
            ("blk.0.ffn_up.weight".into(), vec![n_embd, ffn_dim], gen(n_embd * ffn_dim, 0.08)),
            ("blk.0.ffn_down.weight".into(), vec![ffn_dim, n_embd], gen(ffn_dim * n_embd, 0.08)),
        ];

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&23u64.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", "mistral3");
        push_kv_str(&mut buf, "general.name", "tiny-decision-test");
        push_kv_u32(&mut buf, "mistral3.context_length", 131072);
        push_kv_u32(&mut buf, "mistral3.embedding_length", n_embd as u32);
        push_kv_u32(&mut buf, "mistral3.block_count", 1);
        push_kv_u32(&mut buf, "mistral3.feed_forward_length", ffn_dim as u32);
        push_kv_u32(&mut buf, "mistral3.attention.head_count", n_head as u32);
        push_kv_u32(&mut buf, "mistral3.attention.head_count_kv", n_kv as u32);
        push_kv_u32(&mut buf, "mistral3.attention.key_length", head_dim as u32);
        push_kv_f32(&mut buf, "mistral3.attention.layer_norm_rms_epsilon", 1e-5);
        push_kv_bool(&mut buf, "mistral3.attention.causal", false);
        push_kv_f32(&mut buf, "mistral3.attention.temperature_scale", 0.1);
        push_kv_f32(&mut buf, "mistral3.rope.freq_base", 5_000_000.0);
        push_kv_u32(&mut buf, "mistral3.rope.dimension_count", head_dim as u32);
        push_kv_str(&mut buf, "mistral3.rope.scaling.type", "yarn");
        push_kv_f32(&mut buf, "mistral3.rope.scaling.factor", 16.0);
        push_kv_u32(&mut buf, "mistral3.rope.scaling.original_context_length", 16384);
        push_kv_str(&mut buf, "mistral3.decision.type", "nvidia-nemotron-decision");
        push_kv_u32(&mut buf, "mistral3.decision.state_end_token_id", 101);
        push_kv_u32(&mut buf, "tokenizer.ggml.mask_token_id", 100);
        push_kv_str(&mut buf, "tokenizer.ggml.model", "llama");
        push_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        // tokens array
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(n_vocab as u64).to_le_bytes());
        for t in &vocab {
            push_str(&mut buf, t);
        }

        let mut rel_offset = 0u64;
        let mut data_blob = Vec::new();
        for (name, dims, vals) in &tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&rel_offset.to_le_bytes());
            let byte_len = vals.len() * 4;
            for &v in vals {
                data_blob.extend_from_slice(&v.to_le_bytes());
            }
            let pad = (32 - (byte_len % 32)) % 32;
            data_blob.resize(data_blob.len() + pad, 0);
            rel_offset += (byte_len + pad) as u64;
        }
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&data_blob);
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn synthetic_mistral3_decision_gpu_cpu_parity_and_masks() {
        let tmp = std::env::temp_dir().join("nanollama_tiny_decision_test.gguf");
        build_tiny_mistral3_decision_gguf(&tmp);

        let cpu_m = Model::load_with_gpu(&tmp, Some(256), KvQuant::F16, false, false).unwrap();
        assert!(cpu_m.is_decision());
        let pool = ThreadPool::new(2);
        let mut cpu_st = cpu_m.new_state();
        assert_eq!(cpu_st.kv_cache_bytes(), 0);

        #[cfg(target_os = "macos")]
        let gpu_m = Model::load_with_gpu(&tmp, Some(256), KvQuant::F16, false, true).unwrap();
        #[cfg(target_os = "macos")]
        let mut gpu_st = gpu_m.new_state();
        #[cfg(target_os = "macos")]
        assert!(gpu_st.kv_cache_bytes() <= 64);

        let make_read = |q2_tok: u32, is_packed: bool, state_reads_q: bool| PreparedDecisionRead {
            // 6 state tokens (seg 0) + 4 q1 tokens (seg 1) + 4 q2 tokens (seg 2) = 14 tokens
            input_ids: vec![10, 2, 3, 4, 5, 101, 20, 21, 22, 100, q2_tok, 31, 32, 100],
            position_ids: if is_packed {
                vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 7, 8, 9]
            } else {
                (0..14).collect()
            },
            segment_ids: if is_packed {
                vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
            } else {
                vec![0; 14]
            },
            is_packed,
            state_reads_questions: state_reads_q,
            marks: vec![10, 14],
            candidate_ids: vec![vec![65, 66], vec![65, 66]],
            questions: Vec::new(),
        };

        for (is_packed, state_reads_q) in [(false, true), (true, false), (true, true)] {
            let r = make_read(30, is_packed, state_reads_q);
            let lc = cpu_m.forward_decision(&mut cpu_st, &pool, &r).unwrap();
            assert_eq!(lc.len(), 2);
            #[cfg(target_os = "macos")]
            {
                let lg = gpu_m.forward_decision(&mut gpu_st, &pool, &r).unwrap();
                for (row_c, row_g) in lc.iter().zip(&lg) {
                    for (&a, &b) in row_c.iter().zip(row_g) {
                        assert!(
                            (a - b).abs() < 2e-3,
                            "GPU/CPU decision mismatch (packed={is_packed} srq={state_reads_q}): {a} vs {b}"
                        );
                    }
                }
            }
        }

        // Verify packed isolation: in `state_sees_no_questions`, mutating Q2 MUST NOT change Q1 logits!
        let r_no_a = make_read(30, true, false);
        let r_no_b = make_read(55, true, false);
        let l_no_a = cpu_m.forward_decision(&mut cpu_st, &pool, &r_no_a).unwrap();
        let l_no_b = cpu_m.forward_decision(&mut cpu_st, &pool, &r_no_b).unwrap();
        for (&a, &b) in l_no_a[0].iter().zip(&l_no_b[0]) {
            assert!((a - b).abs() < 1e-6, "Q2 leaked into Q1 under state_sees_no_questions: {a} vs {b}");
        }
        #[cfg(target_os = "macos")]
        {
            let g_no_a = gpu_m.forward_decision(&mut gpu_st, &pool, &r_no_a).unwrap();
            let g_no_b = gpu_m.forward_decision(&mut gpu_st, &pool, &r_no_b).unwrap();
            for (&a, &b) in g_no_a[0].iter().zip(&g_no_b[0]) {
                assert!((a - b).abs() < 1e-5, "GPU Q2 leaked into Q1 under state_sees_no_questions: {a} vs {b}");
            }
        }

        let _ = std::fs::remove_file(&tmp);
    }
}


/// Prompt-local drafts. Only the target verifier can commit generated tokens.
#[cfg(target_os = "macos")]
pub struct Lookup {
    index: crate::sampler::PromptLookup,
    max_draft: usize,
    draft: Vec<u32>,
    batch: Vec<u32>,
}

#[cfg(target_os = "macos")]
impl Lookup {
    pub fn new(model: &Model, prompt: &[u32]) -> Option<Self> {
        // Small Gemma 4 benefits more from keeping two GPU steps in flight.
        if model.cfg.arch == "gemma4" && model.cfg.n_embd <= 2560 {
            return None;
        }
        let max_draft = model.lookup_limit();
        if max_draft == 0 || model.has_mtp() || std::env::var_os("NANOLLAMA_NO_PLD").is_some() {
            return None;
        }
        Some(Self {
            index: crate::sampler::PromptLookup::new(prompt)
                .with_cycles(max_draft > 5)
                .with_long_matches(model.prefer_long_matches()),
            max_draft,
            draft: Vec::with_capacity(15),
            batch: Vec::with_capacity(16),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        model: &Model,
        state: &mut RunState,
        current: u32,
        pos: usize,
        remaining: usize,
        sampler: &mut crate::sampler::Sampler,
        recent: &mut Vec<u32>,
        params: &crate::sampler::SamplingParams,
    ) -> Result<(Vec<u32>, u32), String> {
        self.index.push(current);
        let k = self.max_draft
            .min(self.index.max_k())
            .min(remaining.saturating_sub(1))
            .min(model.cfg.max_seq_len.saturating_sub(pos + 1));
        if k >= 2 && self.index.propose_with_2gram(k, 2, true, &mut self.draft) {
            self.batch.clear();
            self.batch.push(current);
            self.batch.extend_from_slice(&self.draft);
            let (n, bonus) = model.verify_speculative_batch(
                state, &self.batch, pos, sampler, &self.draft, recent, params,
            )?;
            state.note_kv_written(pos + self.batch.len());
            self.index.record_outcome(n);
            for &tok in &self.draft[..n] {
                self.index.push(tok);
            }
            return Ok((self.draft[..n].to_vec(), bonus));
        }
        if params.repeat_penalty != 1.0 {
            model.seed_metal_recent_ring(state, recent);
        }
        let sp = model.make_gpu_sample_params(params, 0, 1);
        let pending = model.submit_token_metal_sample(state, current, pos, sp)?;
        Ok((Vec::new(), model.finish_metal_greedy(state, pending)?))
    }
}
