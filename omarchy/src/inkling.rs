//! Bare-metal native engine for Thinking Machines Lab's Inkling 2 (`inkling2` & `inkling2_loop`).
//!
//! Faithfully implements the full architecture with zero external crates:
//! - Looped Transformer core (24 physical layers -> 48 logical visits via 3-pass core [6..18))
//! - Cross-pass gated message controllers (low-rank gain/forget tanh gates)
//! - Block Attention Residuals (`attn_res_block_size = 6`)
//! - Causal ShortConv (static + input-dependent dynamic per-head taps) on K, V, attn_out, ffn_out
//! - Relative-position attention bias + per-query attention sinks + L2 Q/K/R clipping + V RMSNorm
//! - Hybrid Sliding-Window (SWA=1024) + Full log-scaled attention
//! - 80-expert top-4 Sparse MoE with sigmoid routing, bias, SiTU activation, and per-expert `.scale`
//! - Zero-copy mmapped Q2_0 / IQ1_S / Q4_0 / Q8_0 / Q2_K weights + F16/Q8_0 ring-buffered KV cache

use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::model::{KvQuant, ModelConfig};
use crate::pool::ThreadPool;
use crate::quant::{
    dequantize_row, f32_to_f16, prefers_q8_0, prefers_q8_k, quantize_row_q8_0, quantize_row_q8_k,
    BlockQ8K, BlockQ8_0, QK8_0, QK_K,
};
use crate::simd::{
    axpy_f16, axpy_q8_head, dot_f16_f32, dot_f32_slices, dot_q8_head_f32, rmsnorm, rmsnorm_inplace,
    softmax_inplace, vec_dot_2rows, vec_dot_row, QuantInput,
};

#[derive(Clone, Copy)]
struct W2D {
    offset: usize,
    ty: GgmlType,
    rows: usize,
    row_bytes: usize,
}

impl W2D {
    fn from_tensor(t: &TensorInfo) -> Result<Self, String> {
        if t.n_dims < 2 {
            return Err(format!("expected 2D tensor for '{}'", t.name));
        }
        let cols = t.dims[0];
        let rows = t.dims[1];
        let row_bytes = t.ggml_type.row_bytes(cols);
        Ok(Self {
            offset: t.data_offset,
            ty: t.ggml_type,
            rows,
            row_bytes,
        })
    }

    #[inline(always)]
    fn row<'a>(&self, mmap: &'a [u8], r: usize) -> &'a [u8] {
        let s = self.offset + r * self.row_bytes;
        &mmap[s..s + self.row_bytes]
    }
}

#[derive(Clone, Copy)]
struct W3D {
    offset: usize,
    ty: GgmlType,
    row_bytes: usize,
    exp_bytes: usize,
}

impl W3D {
    fn from_tensor(t: &TensorInfo) -> Result<Self, String> {
        if t.n_dims < 3 {
            return Err(format!("expected 3D tensor for '{}'", t.name));
        }
        let cols = t.dims[0];
        let rows = t.dims[1];
        let row_bytes = t.ggml_type.row_bytes(cols);
        let exp_bytes = rows * row_bytes;
        Ok(Self {
            offset: t.data_offset,
            ty: t.ggml_type,
            row_bytes,
            exp_bytes,
        })
    }

    #[inline(always)]
    fn row<'a>(&self, mmap: &'a [u8], exp: usize, r: usize) -> &'a [u8] {
        let s = self.offset + exp * self.exp_bytes + r * self.row_bytes;
        &mmap[s..s + self.row_bytes]
    }
}

struct PhysLayer {
    is_swa: bool,
    // Attention norms (SWA uses attn_norm; full uses separate q/k/v inp norms)
    attn_norm: Option<Vec<f32>>,
    q_inp_norm: Option<Vec<f32>>,
    k_inp_norm: Option<Vec<f32>>,
    v_inp_norm: Option<Vec<f32>>,
    // Attention projections
    wq: W2D,
    wk: W2D,
    wv: W2D,
    wo: W2D,
    w_gate: W2D,
    w_rel: W2D,
    w_sink: W2D,
    // Full-attn dynamic conv projections
    k_conv_proj: Option<W2D>,
    v_conv_proj: Option<W2D>,
    // Clips & relative position table
    q_clip: Vec<f32>,   // [n_head * head_dim]
    rel_clip: Vec<f32>, // [n_head * n_rel]
    rel_bias: Vec<f32>, // [n_extent * n_rel]
    rel_extent: usize,
    // ShortConv weights
    k_conv: Vec<f32>,         // [kv_dim * l_cache]
    v_conv: Vec<f32>,         // [kv_dim * l_cache]
    attn_post_conv: Vec<f32>, // [n_embd * l_cache]
    ffn_post_conv: Vec<f32>,  // [n_embd * l_cache]
    // Block attention residual queries
    attn_res_query: Option<Vec<f32>>, // [1 or 3, n_embd]
    ffn_res_query: Vec<f32>,          // [n_embd]
    // MoE
    ffn_norm: Vec<f32>,
    ffn_gate_inp: W2D,
    exp_probs_b: Option<Vec<f32>>,
    gate_up_exps: W3D,
    gate_up_scale: Option<Vec<f32>>,
    down_exps: W3D,
    down_scale: Option<Vec<f32>>,
}

struct LoopLayer {
    msg_query: Vec<f32>, // [4 * n_embd]
    ctrl_down: [W2D; 4],
    ctrl_gain: [W2D; 4],
    ctrl_forget: [W2D; 4],
}

#[derive(Clone, Copy)]
pub struct InklingParams {
    pub is_loop: bool,
    pub n_phys: usize,
    pub n_slots: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub gate_rank: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff_exp: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub vocab_unpadded: usize,
    pub n_rel: usize,
    pub n_swa: usize,
    pub l_cache: usize,
    pub attn_res_block_size: usize,
    pub rms_eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub expert_weights_scale: f32,
    pub final_softcap: f32,
}

pub struct InklingWeights {
    pub p: InklingParams,
    token_embd: W2D,
    token_embd_norm: Vec<f32>,
    output_weight: W2D,
    output_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    layers: Vec<PhysLayer>,
    loop_layers: Vec<LoopLayer>,
    slot_is_swa: Vec<bool>,
}

enum SlotKv {
    F16 {
        k: Vec<u16>,
        v: Vec<u16>,
        cap: usize,
    },
    Q8_0 {
        k_scales: Vec<f32>,
        k_qs: Vec<i8>,
        v_scales: Vec<f32>,
        v_qs: Vec<i8>,
        cap: usize,
    },
}

pub struct InklingState {
    // Active scratch buffers
    x: Vec<f32>,
    in_q: Vec<f32>,
    in_k: Vec<f32>,
    in_v: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    r_vec: Vec<f32>,
    sinks: Vec<f32>,
    attn_gate: Vec<f32>,
    attn_out: Vec<f32>,
    k_dyn: Vec<f32>,
    v_dyn: Vec<f32>,
    att_scores: Vec<f32>, // [n_head * max_seq_len]
    router_logits: Vec<f32>,
    moe_gate_up: Vec<f32>, // [n_expert_used * 2 * n_ff_exp]
    moe_act: Vec<f32>,     // [n_expert_used * n_ff_exp]
    moe_out: Vec<f32>,
    ctrl_in: Vec<f32>,     // [2 * n_embd]
    ctrl_h: Vec<f32>,      // [gate_rank]
    ctrl_gain: Vec<f32>,   // [n_embd]
    ctrl_forget: Vec<f32>, // [n_embd]
    xq_8_0: Vec<BlockQ8_0>,
    xq_8_k: Vec<BlockQ8K>,
    xq_exp_8_0: Vec<BlockQ8_0>, // [n_expert_used * (n_ff_exp / 32)]
    xq_exp_8_k: Vec<BlockQ8K>,
    // Per-slot KV caches (SWA slots ring-buffered to n_swa!)
    slot_kv: Vec<SlotKv>,
    // Per-slot ShortConv histories: [n_slots * conv_channels * (l_cache - 1)]
    conv_hist: Vec<f32>,
    conv_channels: usize,
    kv_dim: usize,
    max_seq_len: usize,
}

impl InklingState {
    pub fn new(w: &InklingWeights, cfg: &ModelConfig) -> Self {
        let p = &w.p;
        let q_dim = p.n_head * p.head_dim;
        let kv_dim = p.n_head_kv * p.head_dim;
        let max_in = (2 * p.n_embd).max(q_dim).max(p.n_ff_exp);
        let q8_0_blocks = (max_in + QK8_0 - 1) / QK8_0;
        let q8_k_blocks = (max_in + QK_K - 1) / QK_K;
        let exp_q8_0_blocks = p.n_expert_used * ((p.n_ff_exp + QK8_0 - 1) / QK8_0);
        let exp_q8_k_blocks = p.n_expert_used * ((p.n_ff_exp + QK_K - 1) / QK_K);

        let mut slot_kv = Vec::with_capacity(p.n_slots);
        for &is_swa in &w.slot_is_swa {
            let cap = if is_swa {
                cfg.max_seq_len.min(p.n_swa)
            } else {
                cfg.max_seq_len
            };
            let elems = cap * kv_dim;
            let skv = match cfg.kv_quant {
                KvQuant::F16 => SlotKv::F16 {
                    k: vec![0u16; elems],
                    v: vec![0u16; elems],
                    cap,
                },
                KvQuant::Q8_0 => {
                    if p.head_dim % 32 == 0 {
                        SlotKv::Q8_0 {
                            k_scales: vec![0.0f32; elems / 32],
                            k_qs: vec![0i8; elems],
                            v_scales: vec![0.0f32; elems / 32],
                            v_qs: vec![0i8; elems],
                            cap,
                        }
                    } else {
                        SlotKv::F16 {
                            k: vec![0u16; elems],
                            v: vec![0u16; elems],
                            cap,
                        }
                    }
                }
            };
            slot_kv.push(skv);
        }

        let conv_channels = 2 * kv_dim + 2 * p.n_embd;
        let conv_hist = vec![0.0f32; p.n_slots * conv_channels * (p.l_cache - 1)];

        Self {
            x: vec![0.0; p.n_embd],
            in_q: vec![0.0; p.n_embd],
            in_k: vec![0.0; p.n_embd],
            in_v: vec![0.0; p.n_embd],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            r_vec: vec![0.0; p.n_head * p.n_rel],
            sinks: vec![0.0; p.n_head],
            attn_gate: vec![0.0; q_dim],
            attn_out: vec![0.0; q_dim],
            k_dyn: vec![0.0; p.l_cache * p.n_head_kv],
            v_dyn: vec![0.0; p.l_cache * p.n_head_kv],
            att_scores: vec![0.0; p.n_head * cfg.max_seq_len],
            router_logits: vec![0.0; p.n_expert],
            moe_gate_up: vec![0.0; p.n_expert_used * 2 * p.n_ff_exp],
            moe_act: vec![0.0; p.n_expert_used * p.n_ff_exp],
            moe_out: vec![0.0; p.n_embd],
            ctrl_in: vec![0.0; 2 * p.n_embd],
            ctrl_h: vec![0.0; p.gate_rank.max(1)],
            ctrl_gain: vec![0.0; p.n_embd],
            ctrl_forget: vec![0.0; p.n_embd],
            xq_8_0: vec![BlockQ8_0::default(); q8_0_blocks],
            xq_8_k: vec![BlockQ8K::default(); q8_k_blocks],
            xq_exp_8_0: vec![BlockQ8_0::default(); exp_q8_0_blocks],
            xq_exp_8_k: vec![BlockQ8K::default(); exp_q8_k_blocks],
            slot_kv,
            conv_hist,
            conv_channels,
            kv_dim,
            max_seq_len: cfg.max_seq_len,
        }
    }

    pub fn clear_state(&mut self) {
        self.conv_hist.fill(0.0);
    }

    pub fn kv_cache_bytes(&self) -> usize {
        let kv_b: usize = self
            .slot_kv
            .iter()
            .map(|s| match s {
                SlotKv::F16 { k, v, .. } => (k.len() + v.len()) * 2,
                SlotKv::Q8_0 {
                    k_scales,
                    k_qs,
                    v_scales,
                    v_qs,
                    ..
                } => (k_scales.len() + v_scales.len()) * 4 + k_qs.len() + v_qs.len(),
            })
            .sum();
        kv_b + self.conv_hist.len() * 4
    }

    pub fn scratch_bytes(&self) -> usize {
        (self.x.len()
            + self.in_q.len()
            + self.in_k.len()
            + self.in_v.len()
            + self.q.len()
            + self.k.len()
            + self.v.len()
            + self.r_vec.len()
            + self.sinks.len()
            + self.attn_gate.len()
            + self.attn_out.len()
            + self.k_dyn.len()
            + self.v_dyn.len()
            + self.att_scores.len()
            + self.router_logits.len()
            + self.moe_gate_up.len()
            + self.moe_act.len()
            + self.moe_out.len()
            + self.ctrl_in.len()
            + self.ctrl_h.len()
            + self.ctrl_gain.len()
            + self.ctrl_forget.len())
            * 4
            + (self.xq_8_0.len() + self.xq_exp_8_0.len()) * std::mem::size_of::<BlockQ8_0>()
            + (self.xq_8_k.len() + self.xq_exp_8_k.len()) * std::mem::size_of::<BlockQ8K>()
    }

    #[inline]
    fn store_slot_kv(&mut self, slot: usize, pos: usize) {
        let kv_dim = self.kv_dim;
        match &mut self.slot_kv[slot] {
            SlotKv::F16 { k, v, cap } => {
                let idx = pos % *cap;
                let base = idx * kv_dim;
                for i in 0..kv_dim {
                    k[base + i] = f32_to_f16(self.k[i]);
                    v[base + i] = f32_to_f16(self.v[i]);
                }
            }
            SlotKv::Q8_0 {
                k_scales,
                k_qs,
                v_scales,
                v_qs,
                cap,
            } => {
                let idx = pos % *cap;
                let base = idx * kv_dim;
                quantize_kv(&self.k, &mut k_scales[base / 32..(base + kv_dim) / 32], &mut k_qs[base..base + kv_dim]);
                quantize_kv(&self.v, &mut v_scales[base / 32..(base + kv_dim) / 32], &mut v_qs[base..base + kv_dim]);
            }
        }
    }
}

#[inline]
fn quantize_kv(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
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

impl InklingWeights {
    pub fn load_params(
        gguf: &GgufFile,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
    ) -> Result<(InklingParams, ModelConfig), String> {
        let arch = gguf.architecture().to_string();
        let is_loop = arch == "inkling2_loop";
        let name = gguf.meta_str("general.name").unwrap_or(&arch).to_string();

        let mu = |s: &str| gguf.meta_usize(&format!("{arch}.{s}"));
        let mf = |s: &str| gguf.meta_f32(&format!("{arch}.{s}"));

        let n_phys = mu("block_count").ok_or("missing block_count")?;
        let n_embd = mu("embedding_length").ok_or("missing embedding_length")?;
        let n_head = mu("attention.head_count").ok_or("missing attention.head_count")?;
        let n_head_kv = mu("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = mu("attention.key_length").unwrap_or(n_embd / n_head);
        let n_ff_exp = mu("expert_feed_forward_length")
            .or_else(|| mu("feed_forward_length"))
            .ok_or("missing expert_feed_forward_length")?;
        let n_expert = mu("expert_count").ok_or("missing expert_count")?;
        let n_expert_used = mu("expert_used_count").ok_or("missing expert_used_count")?;
        let train_ctx_len = mu("context_length").unwrap_or(4096);
        let max_seq_len = ctx_override
            .unwrap_or_else(|| train_ctx_len.min(4096))
            .clamp(32, train_ctx_len.max(32));

        let vocab_unpadded = mu("vocab_size_unpadded").ok_or("missing vocab_size_unpadded")?;
        let n_rel = mu("attention.relative_length").unwrap_or(16);
        let n_swa = mu("attention.sliding_window").unwrap_or(1024);
        let l_cache = mu("shortconv.l_cache").unwrap_or(4);
        let attn_res_block_size = mu("attn_res.block_size").unwrap_or(6);
        let rms_eps = mf("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let qk_clip = mf("attention.qk_clip").unwrap_or(22.627417);
        let rel_clip = mf("attention.relative_clip").unwrap_or(8.0);
        let log_scale_floor = mf("attention.log_scale_floor").unwrap_or(8192.0);
        let log_scale_alpha = mf("attention.log_scale_alpha").unwrap_or(0.1);
        let situ_beta = mf("activation.situ_beta").unwrap_or(4.0);
        let situ_linear_beta = mf("activation.situ_linear_beta").unwrap_or(25.0);
        let expert_weights_scale = mf("expert_weights_scale").unwrap_or(8.0);
        let final_softcap = mf("final_logit_softcapping").unwrap_or(30.0);

        let (core_start, core_end, n_passes, gate_rank) = if is_loop {
            (
                mu("loop.start").ok_or("missing loop.start")?,
                mu("loop.end").ok_or("missing loop.end")?,
                mu("loop.count").ok_or("missing loop.count")?,
                mu("loop.gate_rank").ok_or("missing loop.gate_rank")?,
            )
        } else {
            (0, 0, 1, 0)
        };
        let n_slots = if is_loop {
            n_phys + (n_passes - 1) * (core_end - core_start)
        } else {
            n_phys
        };

        let cfg = ModelConfig {
            arch,
            name,
            vocab_size: vocab_unpadded,
            n_embd,
            n_layer: n_slots,
            n_head,
            n_head_kv,
            head_dim,
            ffn_dim: n_ff_exp,
            max_seq_len,
            train_ctx_len,
            rms_eps,
            rope_theta: 0.0,
            rope_dim: 0,
            rope_style: crate::model::RopeStyle::Norm,
            activation: crate::model::Activation::SiLU,
            embd_scale: 1.0,
            attn_softcap: None,
            final_softcap: if final_softcap > 0.0 {
                Some(final_softcap)
            } else {
                None
            },
            kv_quant,
        };

        let p = InklingParams {
            is_loop,
            n_phys,
            n_slots,
            core_start,
            core_end,
            n_passes,
            gate_rank,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_ff_exp,
            n_expert,
            n_expert_used,
            vocab_unpadded,
            n_rel,
            n_swa,
            l_cache,
            attn_res_block_size,
            rms_eps,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            situ_beta,
            situ_linear_beta,
            expert_weights_scale,
            final_softcap,
        };

        Ok((p, cfg))
    }

    pub fn load(
        gguf: &GgufFile,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
    ) -> Result<(Self, ModelConfig), String> {
        let arch = gguf.architecture().to_string();
        let is_loop = arch == "inkling2_loop";
        let name = gguf.meta_str("general.name").unwrap_or(&arch).to_string();

        let mu = |s: &str| gguf.meta_usize(&format!("{arch}.{s}"));
        let mf = |s: &str| gguf.meta_f32(&format!("{arch}.{s}"));

        let n_phys = mu("block_count").ok_or("missing block_count")?;
        let n_embd = mu("embedding_length").ok_or("missing embedding_length")?;
        let n_head = mu("attention.head_count").ok_or("missing attention.head_count")?;
        let n_head_kv = mu("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = mu("attention.key_length").unwrap_or(n_embd / n_head);
        let n_ff_exp = mu("expert_feed_forward_length")
            .or_else(|| mu("feed_forward_length"))
            .ok_or("missing expert_feed_forward_length")?;
        let n_expert = mu("expert_count").ok_or("missing expert_count")?;
        let n_expert_used = mu("expert_used_count").ok_or("missing expert_used_count")?;
        let train_ctx_len = mu("context_length").unwrap_or(4096);
        let max_seq_len = ctx_override
            .unwrap_or_else(|| train_ctx_len.min(4096))
            .clamp(32, train_ctx_len.max(32));

        let vocab_unpadded = mu("vocab_size_unpadded").ok_or("missing vocab_size_unpadded")?;
        let n_rel = mu("attention.relative_length").unwrap_or(16);
        let n_rel_extent = mu("attention.relative_extent").unwrap_or(1024);
        let n_swa = mu("attention.sliding_window").unwrap_or(1024);
        let l_cache = mu("shortconv.l_cache").unwrap_or(4);
        let attn_res_block_size = mu("attn_res.block_size").unwrap_or(6);
        let rms_eps = mf("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let qk_clip = mf("attention.qk_clip").unwrap_or(22.627417);
        let rel_clip = mf("attention.relative_clip").unwrap_or(8.0);
        let log_scale_floor = mf("attention.log_scale_floor").unwrap_or(8192.0);
        let log_scale_alpha = mf("attention.log_scale_alpha").unwrap_or(0.1);
        let situ_beta = mf("activation.situ_beta").unwrap_or(4.0);
        let situ_linear_beta = mf("activation.situ_linear_beta").unwrap_or(25.0);
        let expert_weights_scale = mf("expert_weights_scale").unwrap_or(8.0);
        let final_softcap = mf("final_logit_softcapping").unwrap_or(30.0);

        let (core_start, core_end, n_passes, gate_rank) = if is_loop {
            (
                mu("loop.start").ok_or("missing loop.start")?,
                mu("loop.end").ok_or("missing loop.end")?,
                mu("loop.count").ok_or("missing loop.count")?,
                mu("loop.gate_rank").ok_or("missing loop.gate_rank")?,
            )
        } else {
            (0, 0, 1, 0)
        };
        let n_slots = if is_loop {
            n_phys + (n_passes - 1) * (core_end - core_start)
        } else {
            n_phys
        };

        let swa_pattern = gguf
            .meta_bool_array(&format!("{arch}.attention.sliding_window_pattern"))
            .ok_or("missing attention.sliding_window_pattern")?;
        if swa_pattern.len() < n_phys {
            return Err("sliding_window_pattern shorter than block_count".into());
        }

        let mut slot_is_swa = Vec::with_capacity(n_slots);
        for il in 0..n_slots {
            let phys = if il < n_phys {
                il
            } else {
                core_start + (il - n_phys) % (core_end - core_start)
            };
            slot_is_swa.push(swa_pattern[phys]);
        }

        let token_embd = W2D::from_tensor(
            gguf.get_tensor("token_embd.weight")
                .ok_or("missing token_embd.weight")?,
        )?;
        let token_embd_norm = load_f32(gguf, "token_embd_norm.weight")?;
        let output_weight = W2D::from_tensor(
            gguf.get_tensor("output.weight")
                .ok_or("missing output.weight")?,
        )?;
        let output_norm = load_f32(gguf, "output_norm.weight")?;
        let output_res_query = load_f32(gguf, "output_res_query.weight")?;

        let mut layers = Vec::with_capacity(n_phys);
        for i in 0..n_phys {
            let is_swa = swa_pattern[i];
            let (attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, k_conv_proj, v_conv_proj) =
                if is_swa {
                    (
                        Some(load_f32(gguf, &format!("blk.{i}.attn_norm.weight"))?),
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(load_f32(gguf, &format!("blk.{i}.attn_q_inp_norm.weight"))?),
                        Some(load_f32(gguf, &format!("blk.{i}.attn_k_inp_norm.weight"))?),
                        Some(load_f32(gguf, &format!("blk.{i}.attn_v_inp_norm.weight"))?),
                        Some(load_w2d(gguf, &format!("blk.{i}.attn_k_conv_proj.weight"))?),
                        Some(load_w2d(gguf, &format!("blk.{i}.attn_v_conv_proj.weight"))?),
                    )
                };

            let rel_extent = if is_swa { n_swa } else { n_rel_extent };

            layers.push(PhysLayer {
                is_swa,
                attn_norm,
                q_inp_norm,
                k_inp_norm,
                v_inp_norm,
                wq: load_w2d(gguf, &format!("blk.{i}.attn_q.weight"))?,
                wk: load_w2d(gguf, &format!("blk.{i}.attn_k.weight"))?,
                wv: load_w2d(gguf, &format!("blk.{i}.attn_v.weight"))?,
                wo: load_w2d(gguf, &format!("blk.{i}.attn_output.weight"))?,
                w_gate: load_w2d(gguf, &format!("blk.{i}.attn_gate.weight"))?,
                w_rel: load_w2d(gguf, &format!("blk.{i}.attn_rel.weight"))?,
                w_sink: load_w2d(gguf, &format!("blk.{i}.attn_sink_proj.weight"))?,
                k_conv_proj,
                v_conv_proj,
                q_clip: load_f32(gguf, &format!("blk.{i}.attn_q_clip.weight"))?,
                rel_clip: load_f32(gguf, &format!("blk.{i}.attn_rel_clip.weight"))?,
                rel_bias: load_f32(gguf, &format!("blk.{i}.attn_rel_bias.weight"))?,
                rel_extent,
                k_conv: load_f32(gguf, &format!("blk.{i}.attn_k_conv.weight"))?,
                v_conv: load_f32(gguf, &format!("blk.{i}.attn_v_conv.weight"))?,
                attn_post_conv: load_f32(gguf, &format!("blk.{i}.attn_post_conv.weight"))?,
                ffn_post_conv: load_f32(gguf, &format!("blk.{i}.ffn_post_conv.weight"))?,
                attn_res_query: if i > 0 {
                    Some(load_f32(gguf, &format!("blk.{i}.attn_res_query.weight"))?)
                } else {
                    None
                },
                ffn_res_query: load_f32(gguf, &format!("blk.{i}.ffn_res_query.weight"))?,
                ffn_norm: load_f32(gguf, &format!("blk.{i}.ffn_norm.weight"))?,
                ffn_gate_inp: load_w2d(gguf, &format!("blk.{i}.ffn_gate_inp.weight"))?,
                exp_probs_b: load_opt_f32(gguf, &format!("blk.{i}.exp_probs_b.bias"))?,
                gate_up_exps: load_w3d(gguf, &format!("blk.{i}.ffn_gate_up_exps.weight"))?,
                gate_up_scale: load_opt_f32(gguf, &format!("blk.{i}.ffn_gate_up_exps.scale"))?,
                down_exps: load_w3d(gguf, &format!("blk.{i}.ffn_down_exps.weight"))?,
                down_scale: load_opt_f32(gguf, &format!("blk.{i}.ffn_down_exps.scale"))?,
            });
        }

        let mut loop_layers = Vec::new();
        if is_loop {
            loop_layers.reserve(core_end - core_start);
            let names = ["q", "k", "v", "ffn"];
            for il in core_start..core_end {
                let msg_query = load_f32(gguf, &format!("blk.{il}.loop_msg_query.weight"))?;
                let mut ctrl_down = [W2D { offset: 0, ty: GgmlType::F32, rows: 0, row_bytes: 0 }; 4];
                let mut ctrl_gain = [W2D { offset: 0, ty: GgmlType::F32, rows: 0, row_bytes: 0 }; 4];
                let mut ctrl_forget = [W2D { offset: 0, ty: GgmlType::F32, rows: 0, row_bytes: 0 }; 4];
                for c in 0..4 {
                    let cn = names[c];
                    ctrl_down[c] = load_w2d(gguf, &format!("blk.{il}.loop_{cn}_ctrl_down.weight"))?;
                    ctrl_gain[c] = load_w2d(gguf, &format!("blk.{il}.loop_{cn}_ctrl_gain.weight"))?;
                    ctrl_forget[c] =
                        load_w2d(gguf, &format!("blk.{il}.loop_{cn}_ctrl_forget.weight"))?;
                }
                loop_layers.push(LoopLayer {
                    msg_query,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                });
            }
        }

        let cfg = ModelConfig {
            arch,
            name,
            vocab_size: vocab_unpadded,
            n_embd,
            n_layer: n_slots,
            n_head,
            n_head_kv,
            head_dim,
            ffn_dim: n_ff_exp,
            max_seq_len,
            train_ctx_len,
            rms_eps,
            rope_theta: 0.0,
            rope_dim: 0,
            rope_style: crate::model::RopeStyle::Norm,
            activation: crate::model::Activation::SiLU,
            embd_scale: 1.0,
            attn_softcap: None,
            final_softcap: if final_softcap > 0.0 {
                Some(final_softcap)
            } else {
                None
            },
            kv_quant,
        };

        let p = InklingParams {
            is_loop,
            n_phys,
            n_slots,
            core_start,
            core_end,
            n_passes,
            gate_rank,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_ff_exp,
            n_expert,
            n_expert_used,
            vocab_unpadded,
            n_rel,
            n_swa,
            l_cache,
            attn_res_block_size,
            rms_eps,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            situ_beta,
            situ_linear_beta,
            expert_weights_scale,
            final_softcap,
        };

        Ok((
            Self {
                p,
                token_embd,
                token_embd_norm,
                output_weight,
                output_norm,
                output_res_query,
                layers,
                loop_layers,
                slot_is_swa,
            },
            cfg,
        ))
    }

    pub fn forward(
        &self,
        mmap: &[u8],
        st: &mut InklingState,
        logits: &mut [f32],
        pool: &ThreadPool,
        token: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<Vec<f32>, String> {
        let p = &self.p;
        if pos >= st.max_seq_len {
            return Err(format!(
                "sequence position {pos} exceeds configured context length {}",
                st.max_seq_len
            ));
        }

        // 1. Token embedding + RMSNorm
        let tok_idx = (token as usize).min(p.vocab_unpadded.saturating_sub(1));
        dequantize_row(self.token_embd.ty, self.token_embd.row(mmap, tok_idx), &mut st.x)?;
        rmsnorm_inplace(&mut st.x, &self.token_embd_norm, p.rms_eps);

        // Log-scaled position multiplier `tau` for full-attention layers
        let tau = 1.0
            + p.log_scale_alpha
                * (((pos + 1) as f32 / p.log_scale_floor).max(1.0)).ln();

        // Block attention residual bank (each entry is a saved [n_embd] vector, normalized in mix())
        let mut blocks: Vec<Vec<f32>> = Vec::with_capacity(12);

        if p.is_loop {
            // Prelude: [0..core_start)
            for il in 0..p.core_start {
                self.run_layer(mmap, st, pool, il, il, pos, tau, &mut blocks, None);
            }

            // Looped Core: [core_start..core_end) executed n_passes times
            let prelude = st.x.clone();
            let prelude_blocks = blocks.clone();
            let mut bank: Vec<Vec<f32>> = Vec::new();
            let mut bank_out: Vec<f32> = Vec::new();

            for pass in 0..p.n_passes {
                if pass > 0 {
                    bank.clear();
                    if blocks.len() > prelude_blocks.len() + 1 {
                        bank.extend_from_slice(&blocks[prelude_blocks.len() + 1..]);
                    }
                    bank_out.clear();
                    bank_out.extend_from_slice(&st.x);
                    st.x.copy_from_slice(&prelude);
                    blocks.clear();
                    blocks.extend_from_slice(&prelude_blocks);
                }

                for ip in p.core_start..p.core_end {
                    let slot = if pass == 0 {
                        ip
                    } else {
                        p.n_phys + (pass - 1) * (p.core_end - p.core_start) + (ip - p.core_start)
                    };
                    if pass == 0 {
                        self.run_layer(mmap, st, pool, slot, ip, pos, tau, &mut blocks, None);
                    } else {
                        let loop_l = &self.loop_layers[ip - p.core_start];
                        let msgs = mix_states(&bank, &bank_out, &loop_l.msg_query, 4, p.n_embd);
                        self.run_layer(
                            mmap,
                            st,
                            pool,
                            slot,
                            ip,
                            pos,
                            tau,
                            &mut blocks,
                            Some((&msgs, loop_l)),
                        );
                    }
                }
            }

            // Postlude: [core_end..n_phys)
            for il in p.core_end..p.n_phys {
                self.run_layer(mmap, st, pool, il, il, pos, tau, &mut blocks, None);
            }
        } else {
            for il in 0..p.n_phys {
                self.run_layer(mmap, st, pool, il, il, pos, tau, &mut blocks, None);
            }
        }

        // Output residual mix + final RMSNorm
        let final_mixed = mix_states(&blocks, &st.x, &self.output_res_query, 1, p.n_embd);
        rmsnorm(&mut st.x, &final_mixed[..p.n_embd], &self.output_norm, p.rms_eps);

        if !compute_logits {
            return Ok(st.x.clone());
        }

        // LM head over unpadded vocab [0..vocab_unpadded) + final logit softcapping
        let ow = self.output_weight;
        let o_q8_0 = p.n_embd / QK8_0;
        let o_q8_k = p.n_embd / QK_K;
        if prefers_q8_0(ow.ty) {
            quantize_row_q8_0(&st.x, &mut st.xq_8_0[..o_q8_0]);
        }
        if prefers_q8_k(ow.ty) {
            quantize_row_q8_k(&st.x, &mut st.xq_8_k[..o_q8_k]);
        }
        let o_inp = QuantInput {
            f32: &st.x,
            q8_0: &st.xq_8_0[..o_q8_0],
            q8_k: &st.xq_8_k[..o_q8_k],
        };
        let l_ptr = SyncPtr(logits.as_mut_ptr());
        let cap = p.final_softcap;

        pool.parallel_for(p.vocab_unpadded, |start, end| {
            let mut r = start;
            while r + 1 < end {
                let (mut v0, mut v1) =
                    vec_dot_2rows(ow.ty, ow.row(mmap, r), ow.row(mmap, r + 1), o_inp);
                if cap > 0.0 {
                    v0 = (v0 / cap).tanh() * cap;
                    v1 = (v1 / cap).tanh() * cap;
                }
                unsafe {
                    *l_ptr.ptr().add(r) = v0;
                    *l_ptr.ptr().add(r + 1) = v1;
                }
                r += 2;
            }
            if r < end {
                let mut v = vec_dot_row(ow.ty, ow.row(mmap, r), o_inp);
                if cap > 0.0 {
                    v = (v / cap).tanh() * cap;
                }
                unsafe { *l_ptr.ptr().add(r) = v };
            }
        });

        Ok(Vec::new())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        mmap: &[u8],
        st: &mut InklingState,
        pool: &ThreadPool,
        slot: usize,
        phys: usize,
        pos: usize,
        tau: f32,
        blocks: &mut Vec<Vec<f32>>,
        loop_ctx: Option<(&[f32], &LoopLayer)>,
    ) {
        let p = &self.p;
        let layer = &self.layers[phys];
        let n_embd = p.n_embd;
        let n_head = p.n_head;
        let n_head_kv = p.n_head_kv;
        let head_dim = p.head_dim;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let kv_mul = n_head / n_head_kv;
        let n_rel = p.n_rel;

        // Save layer input for block residual boundary
        let inp_sa = st.x.clone();

        // 1. Attention residual mix -> in_q, in_k, in_v
        if let Some(ref rq) = layer.attn_res_query {
            let nq = if layer.is_swa { 1 } else { 3 };
            let mixed = mix_states(blocks, &st.x, rq, nq, n_embd);
            if layer.is_swa {
                st.in_q.copy_from_slice(&mixed[..n_embd]);
                st.in_k.copy_from_slice(&mixed[..n_embd]);
                st.in_v.copy_from_slice(&mixed[..n_embd]);
            } else {
                st.in_q.copy_from_slice(&mixed[0..n_embd]);
                st.in_k.copy_from_slice(&mixed[n_embd..2 * n_embd]);
                st.in_v.copy_from_slice(&mixed[2 * n_embd..3 * n_embd]);
            }
        } else {
            st.in_q.copy_from_slice(&st.x);
            st.in_k.copy_from_slice(&st.x);
            st.in_v.copy_from_slice(&st.x);
        }

        // Cross-pass loop control gates for Q, K, V
        if let Some((msgs, loop_l)) = loop_ctx {
            apply_loop_control(mmap, st, pool, 0, &msgs[0..n_embd], loop_l, n_embd, p.gate_rank);
            apply_loop_control(mmap, st, pool, 1, &msgs[n_embd..2 * n_embd], loop_l, n_embd, p.gate_rank);
            apply_loop_control(mmap, st, pool, 2, &msgs[2 * n_embd..3 * n_embd], loop_l, n_embd, p.gate_rank);
        }

        // Input RMSNorms
        let shared_qkv_inp = layer.is_swa && loop_ctx.is_none();
        if shared_qkv_inp {
            let norm_w = layer.attn_norm.as_deref().unwrap();
            rmsnorm_inplace(&mut st.in_q, norm_w, p.rms_eps);
        } else if layer.is_swa {
            let norm_w = layer.attn_norm.as_deref().unwrap();
            rmsnorm_inplace(&mut st.in_q, norm_w, p.rms_eps);
            rmsnorm_inplace(&mut st.in_k, norm_w, p.rms_eps);
            rmsnorm_inplace(&mut st.in_v, norm_w, p.rms_eps);
        } else {
            rmsnorm_inplace(&mut st.in_q, layer.q_inp_norm.as_deref().unwrap(), p.rms_eps);
            rmsnorm_inplace(&mut st.in_k, layer.k_inp_norm.as_deref().unwrap(), p.rms_eps);
            rmsnorm_inplace(&mut st.in_v, layer.v_inp_norm.as_deref().unwrap(), p.rms_eps);
        }

        // 2. Attention Projections (Q, K, V, R, attn_gate, sinks, optional dynamic conv taps)
        let n_q8_0 = n_embd / QK8_0;
        let n_q8_k = n_embd / QK_K;
        let rel_dim = n_head * n_rel;

        if shared_qkv_inp {
            // Single quantization & fused parallel dispatch for all 6 matrices!
            let need_q8_0 = prefers_q8_0(layer.wq.ty)
                || prefers_q8_0(layer.wk.ty)
                || prefers_q8_0(layer.wv.ty)
                || prefers_q8_0(layer.w_rel.ty)
                || prefers_q8_0(layer.w_gate.ty)
                || prefers_q8_0(layer.w_sink.ty);
            let need_q8_k = prefers_q8_k(layer.wq.ty)
                || prefers_q8_k(layer.wk.ty)
                || prefers_q8_k(layer.wv.ty)
                || prefers_q8_k(layer.w_rel.ty)
                || prefers_q8_k(layer.w_gate.ty)
                || prefers_q8_k(layer.w_sink.ty);
            if need_q8_0 {
                quantize_row_q8_0(&st.in_q, &mut st.xq_8_0[..n_q8_0]);
            }
            if need_q8_k {
                quantize_row_q8_k(&st.in_q, &mut st.xq_8_k[..n_q8_k]);
            }
            let inp = QuantInput {
                f32: &st.in_q,
                q8_0: &st.xq_8_0[..n_q8_0],
                q8_k: &st.xq_8_k[..n_q8_k],
            };
            let o1 = q_dim;
            let o2 = o1 + kv_dim;
            let o3 = o2 + kv_dim;
            let o4 = o3 + rel_dim;
            let o5 = o4 + q_dim;
            let total = o5 + n_head;
            let qp = SyncPtr(st.q.as_mut_ptr());
            let kp = SyncPtr(st.k.as_mut_ptr());
            let vp = SyncPtr(st.v.as_mut_ptr());
            let rp = SyncPtr(st.r_vec.as_mut_ptr());
            let gp = SyncPtr(st.attn_gate.as_mut_ptr());
            let sp = SyncPtr(st.sinks.as_mut_ptr());

            pool.parallel_for(total, |start, end| {
                let mut r = start;
                while r < end {
                    if r < o1 {
                        let e = end.min(o1);
                        while r + 1 < e {
                            let (v0, v1) = vec_dot_2rows(layer.wq.ty, layer.wq.row(mmap, r), layer.wq.row(mmap, r + 1), inp);
                            unsafe { *qp.ptr().add(r) = v0; *qp.ptr().add(r + 1) = v1; }
                            r += 2;
                        }
                        if r < e {
                            unsafe { *qp.ptr().add(r) = vec_dot_row(layer.wq.ty, layer.wq.row(mmap, r), inp); }
                            r += 1;
                        }
                    } else if r < o2 {
                        let e = end.min(o2);
                        while r + 1 < e {
                            let k0 = r - o1;
                            let (v0, v1) = vec_dot_2rows(layer.wk.ty, layer.wk.row(mmap, k0), layer.wk.row(mmap, k0 + 1), inp);
                            unsafe { *kp.ptr().add(k0) = v0; *kp.ptr().add(k0 + 1) = v1; }
                            r += 2;
                        }
                        if r < e {
                            let k0 = r - o1;
                            unsafe { *kp.ptr().add(k0) = vec_dot_row(layer.wk.ty, layer.wk.row(mmap, k0), inp); }
                            r += 1;
                        }
                    } else if r < o3 {
                        let e = end.min(o3);
                        while r + 1 < e {
                            let v_i = r - o2;
                            let (v0, v1) = vec_dot_2rows(layer.wv.ty, layer.wv.row(mmap, v_i), layer.wv.row(mmap, v_i + 1), inp);
                            unsafe { *vp.ptr().add(v_i) = v0; *vp.ptr().add(v_i + 1) = v1; }
                            r += 2;
                        }
                        if r < e {
                            let v_i = r - o2;
                            unsafe { *vp.ptr().add(v_i) = vec_dot_row(layer.wv.ty, layer.wv.row(mmap, v_i), inp); }
                            r += 1;
                        }
                    } else if r < o4 {
                        let e = end.min(o4);
                        while r + 1 < e {
                            let ri = r - o3;
                            let (v0, v1) = vec_dot_2rows(layer.w_rel.ty, layer.w_rel.row(mmap, ri), layer.w_rel.row(mmap, ri + 1), inp);
                            unsafe { *rp.ptr().add(ri) = v0; *rp.ptr().add(ri + 1) = v1; }
                            r += 2;
                        }
                        if r < e {
                            let ri = r - o3;
                            unsafe { *rp.ptr().add(ri) = vec_dot_row(layer.w_rel.ty, layer.w_rel.row(mmap, ri), inp); }
                            r += 1;
                        }
                    } else if r < o5 {
                        let e = end.min(o5);
                        while r + 1 < e {
                            let gi = r - o4;
                            let (v0, v1) = vec_dot_2rows(layer.w_gate.ty, layer.w_gate.row(mmap, gi), layer.w_gate.row(mmap, gi + 1), inp);
                            unsafe { *gp.ptr().add(gi) = v0; *gp.ptr().add(gi + 1) = v1; }
                            r += 2;
                        }
                        if r < e {
                            let gi = r - o4;
                            unsafe { *gp.ptr().add(gi) = vec_dot_row(layer.w_gate.ty, layer.w_gate.row(mmap, gi), inp); }
                            r += 1;
                        }
                    } else {
                        let si = r - o5;
                        unsafe { *sp.ptr().add(si) = vec_dot_row(layer.w_sink.ty, layer.w_sink.row(mmap, si), inp); }
                        r += 1;
                    }
                }
            });
        } else {
            // Separate in_q, in_k, in_v (full-attention layers or pass > 0 looped SWA layers)
            // Group 1 (uses in_q): Q, R, attn_gate, sinks
            {
                let need_q8_0 = prefers_q8_0(layer.wq.ty)
                    || prefers_q8_0(layer.w_rel.ty)
                    || prefers_q8_0(layer.w_gate.ty)
                    || prefers_q8_0(layer.w_sink.ty);
                let need_q8_k = prefers_q8_k(layer.wq.ty)
                    || prefers_q8_k(layer.w_rel.ty)
                    || prefers_q8_k(layer.w_gate.ty)
                    || prefers_q8_k(layer.w_sink.ty);
                if need_q8_0 {
                    quantize_row_q8_0(&st.in_q, &mut st.xq_8_0[..n_q8_0]);
                }
                if need_q8_k {
                    quantize_row_q8_k(&st.in_q, &mut st.xq_8_k[..n_q8_k]);
                }
                let inp = QuantInput {
                    f32: &st.in_q,
                    q8_0: &st.xq_8_0[..n_q8_0],
                    q8_k: &st.xq_8_k[..n_q8_k],
                };
                let o1 = q_dim;
                let o2 = o1 + rel_dim;
                let o3 = o2 + q_dim;
                let total = o3 + n_head;
                let qp = SyncPtr(st.q.as_mut_ptr());
                let rp = SyncPtr(st.r_vec.as_mut_ptr());
                let gp = SyncPtr(st.attn_gate.as_mut_ptr());
                let sp = SyncPtr(st.sinks.as_mut_ptr());

                pool.parallel_for(total, |start, end| {
                    let mut r = start;
                    while r < end {
                        if r < o1 {
                            let e = end.min(o1);
                            while r + 1 < e {
                                let (v0, v1) = vec_dot_2rows(layer.wq.ty, layer.wq.row(mmap, r), layer.wq.row(mmap, r + 1), inp);
                                unsafe { *qp.ptr().add(r) = v0; *qp.ptr().add(r + 1) = v1; }
                                r += 2;
                            }
                            if r < e {
                                unsafe { *qp.ptr().add(r) = vec_dot_row(layer.wq.ty, layer.wq.row(mmap, r), inp); }
                                r += 1;
                            }
                        } else if r < o2 {
                            let e = end.min(o2);
                            while r + 1 < e {
                                let ri = r - o1;
                                let (v0, v1) = vec_dot_2rows(layer.w_rel.ty, layer.w_rel.row(mmap, ri), layer.w_rel.row(mmap, ri + 1), inp);
                                unsafe { *rp.ptr().add(ri) = v0; *rp.ptr().add(ri + 1) = v1; }
                                r += 2;
                            }
                            if r < e {
                                let ri = r - o1;
                                unsafe { *rp.ptr().add(ri) = vec_dot_row(layer.w_rel.ty, layer.w_rel.row(mmap, ri), inp); }
                                r += 1;
                            }
                        } else if r < o3 {
                            let e = end.min(o3);
                            while r + 1 < e {
                                let gi = r - o2;
                                let (v0, v1) = vec_dot_2rows(layer.w_gate.ty, layer.w_gate.row(mmap, gi), layer.w_gate.row(mmap, gi + 1), inp);
                                unsafe { *gp.ptr().add(gi) = v0; *gp.ptr().add(gi + 1) = v1; }
                                r += 2;
                            }
                            if r < e {
                                let gi = r - o2;
                                unsafe { *gp.ptr().add(gi) = vec_dot_row(layer.w_gate.ty, layer.w_gate.row(mmap, gi), inp); }
                                r += 1;
                            }
                        } else {
                            let si = r - o3;
                            unsafe { *sp.ptr().add(si) = vec_dot_row(layer.w_sink.ty, layer.w_sink.row(mmap, si), inp); }
                            r += 1;
                        }
                    }
                });
            }

            // Group 2 (uses in_k): K (+ optional dynamic k_conv_proj)
            {
                let dyn_rows = layer.k_conv_proj.map(|w| w.rows).unwrap_or(0);
                if prefers_q8_0(layer.wk.ty) || layer.k_conv_proj.is_some_and(|w| prefers_q8_0(w.ty)) {
                    quantize_row_q8_0(&st.in_k, &mut st.xq_8_0[..n_q8_0]);
                }
                if prefers_q8_k(layer.wk.ty) || layer.k_conv_proj.is_some_and(|w| prefers_q8_k(w.ty)) {
                    quantize_row_q8_k(&st.in_k, &mut st.xq_8_k[..n_q8_k]);
                }
                let inp = QuantInput {
                    f32: &st.in_k,
                    q8_0: &st.xq_8_0[..n_q8_0],
                    q8_k: &st.xq_8_k[..n_q8_k],
                };
                let kp = SyncPtr(st.k.as_mut_ptr());
                let dp = SyncPtr(st.k_dyn.as_mut_ptr());
                let kcp = layer.k_conv_proj;
                pool.parallel_for(kv_dim + dyn_rows, |start, end| {
                    let mut r = start;
                    while r < end {
                        if r < kv_dim {
                            let e = end.min(kv_dim);
                            while r + 1 < e {
                                let (v0, v1) = vec_dot_2rows(layer.wk.ty, layer.wk.row(mmap, r), layer.wk.row(mmap, r + 1), inp);
                                unsafe { *kp.ptr().add(r) = v0; *kp.ptr().add(r + 1) = v1; }
                                r += 2;
                            }
                            if r < e {
                                unsafe { *kp.ptr().add(r) = vec_dot_row(layer.wk.ty, layer.wk.row(mmap, r), inp); }
                                r += 1;
                            }
                        } else if let Some(w) = kcp {
                            let di = r - kv_dim;
                            unsafe { *dp.ptr().add(di) = vec_dot_row(w.ty, w.row(mmap, di), inp); }
                            r += 1;
                        } else {
                            break;
                        }
                    }
                });
            }

            // Group 3 (uses in_v): V (+ optional dynamic v_conv_proj)
            {
                let dyn_rows = layer.v_conv_proj.map(|w| w.rows).unwrap_or(0);
                if prefers_q8_0(layer.wv.ty) || layer.v_conv_proj.is_some_and(|w| prefers_q8_0(w.ty)) {
                    quantize_row_q8_0(&st.in_v, &mut st.xq_8_0[..n_q8_0]);
                }
                if prefers_q8_k(layer.wv.ty) || layer.v_conv_proj.is_some_and(|w| prefers_q8_k(w.ty)) {
                    quantize_row_q8_k(&st.in_v, &mut st.xq_8_k[..n_q8_k]);
                }
                let inp = QuantInput {
                    f32: &st.in_v,
                    q8_0: &st.xq_8_0[..n_q8_0],
                    q8_k: &st.xq_8_k[..n_q8_k],
                };
                let vp = SyncPtr(st.v.as_mut_ptr());
                let dp = SyncPtr(st.v_dyn.as_mut_ptr());
                let vcp = layer.v_conv_proj;
                pool.parallel_for(kv_dim + dyn_rows, |start, end| {
                    let mut r = start;
                    while r < end {
                        if r < kv_dim {
                            let e = end.min(kv_dim);
                            while r + 1 < e {
                                let (v0, v1) = vec_dot_2rows(layer.wv.ty, layer.wv.row(mmap, r), layer.wv.row(mmap, r + 1), inp);
                                unsafe { *vp.ptr().add(r) = v0; *vp.ptr().add(r + 1) = v1; }
                                r += 2;
                            }
                            if r < e {
                                unsafe { *vp.ptr().add(r) = vec_dot_row(layer.wv.ty, layer.wv.row(mmap, r), inp); }
                                r += 1;
                            }
                        } else if let Some(w) = vcp {
                            let di = r - kv_dim;
                            unsafe { *dp.ptr().add(di) = vec_dot_row(w.ty, w.row(mmap, di), inp); }
                            r += 1;
                        } else {
                            break;
                        }
                    }
                });
            }
        }

        // 3. Causal ShortConv on K & V
        let h_len = p.l_cache - 1;
        let slot_conv_base = slot * st.conv_channels * h_len;
        short_conv_inplace(
            &mut st.k,
            &layer.k_conv,
            if layer.is_swa { None } else { Some((&st.k_dyn, n_head_kv)) },
            &mut st.conv_hist[slot_conv_base..slot_conv_base + kv_dim * h_len],
            p.l_cache,
        );
        let v_conv_off = slot_conv_base + kv_dim * h_len;
        short_conv_inplace(
            &mut st.v,
            &layer.v_conv,
            if layer.is_swa { None } else { Some((&st.v_dyn, n_head_kv)) },
            &mut st.conv_hist[v_conv_off..v_conv_off + kv_dim * h_len],
            p.l_cache,
        );

        // 4. Per-head L2 clipping (Q, K, R) & V no-gamma RMSNorm
        for h in 0..n_head {
            let qh = &mut st.q[h * head_dim..(h + 1) * head_dim];
            let sc = &layer.q_clip[h * head_dim..(h + 1) * head_dim];
            clip_head(qh, Some(sc), p.qk_clip);

            let rh = &mut st.r_vec[h * n_rel..(h + 1) * n_rel];
            let rsc = &layer.rel_clip[h * n_rel..(h + 1) * n_rel];
            clip_head(rh, Some(rsc), p.rel_clip);
        }
        for h in 0..n_head_kv {
            let kh = &mut st.k[h * head_dim..(h + 1) * head_dim];
            clip_head(kh, None, p.qk_clip);

            let vh = &mut st.v[h * head_dim..(h + 1) * head_dim];
            rms_norm_no_gamma_inplace(vh, p.rms_eps);
        }

        // Log-scaled position multiplier on full-attention layers
        if !layer.is_swa && tau != 1.0 {
            for v in st.q.iter_mut() {
                *v *= tau;
            }
            for v in st.r_vec.iter_mut() {
                *v *= tau;
            }
        }

        // 5. Store K, V into this slot's KV cache
        st.store_slot_kv(slot, pos);

        // 6. Multi-head GQA with Relative-Position Bias + Attention Sink
        let start_t = if layer.is_swa {
            pos.saturating_sub(p.n_swa - 1)
        } else {
            0
        };
        let n_attend = pos - start_t + 1;
        let inv_sqrt_hd = 1.0 / (head_dim as f32).sqrt();
        let q_sl: &[f32] = &st.q;
        let r_sl: &[f32] = &st.r_vec;
        let sinks_sl: &[f32] = &st.sinks;
        let rel_bias = &layer.rel_bias;
        let rel_extent = layer.rel_extent;
        let kv_ref = &st.slot_kv[slot];
        let att_ptr = SyncPtr(st.att_scores.as_mut_ptr());
        let out_ptr = SyncPtr(st.attn_out.as_mut_ptr());
        let max_seq = st.max_seq_len;

        pool.parallel_for(n_head, |h_start, h_end| {
            for h in h_start..h_end {
                let qh = &q_sl[h * head_dim..(h + 1) * head_dim];
                let rh = &r_sl[h * n_rel..(h + 1) * n_rel];
                let kv_h_off = (h / kv_mul) * head_dim;
                let sink_t = sinks_sl[h];
                let scores =
                    unsafe { std::slice::from_raw_parts_mut(att_ptr.ptr().add(h * max_seq), n_attend) };
                let out_h =
                    unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(h * head_dim), head_dim) };
                out_h.fill(0.0);

                let mut max_s = sink_t;
                match kv_ref {
                    SlotKv::F16 { k, v, cap } => {
                        for (idx_a, t) in (start_t..=pos).enumerate() {
                            let kv_off = (t % *cap) * kv_dim + kv_h_off;
                            let mut s = dot_f16_f32(&k[kv_off..kv_off + head_dim], qh) * inv_sqrt_hd;
                            let dist = pos - t;
                            if dist < rel_extent {
                                s += dot_f32_slices(&rel_bias[dist * n_rel..(dist + 1) * n_rel], rh);
                            }
                            if s > max_s {
                                max_s = s;
                            }
                            scores[idx_a] = s;
                        }
                        let mut denom = (sink_t - max_s).exp();
                        for s in scores.iter_mut() {
                            let e = (*s - max_s).exp();
                            *s = e;
                            denom += e;
                        }
                        let inv_d = 1.0 / denom;
                        for (idx_a, t) in (start_t..=pos).enumerate() {
                            let a = scores[idx_a] * inv_d;
                            if a != 0.0 {
                                let kv_off = (t % *cap) * kv_dim + kv_h_off;
                                axpy_f16(out_h, &v[kv_off..kv_off + head_dim], a);
                            }
                        }
                    }
                    SlotKv::Q8_0 {
                        k_scales,
                        k_qs,
                        v_scales,
                        v_qs,
                        cap,
                    } => {
                        let hb = head_dim / 32;
                        for (idx_a, t) in (start_t..=pos).enumerate() {
                            let kv_off = (t % *cap) * kv_dim + kv_h_off;
                            let boff = kv_off / 32;
                            let mut s = dot_q8_head_f32(
                                &k_scales[boff..boff + hb],
                                &k_qs[kv_off..kv_off + head_dim],
                                qh,
                            ) * inv_sqrt_hd;
                            let dist = pos - t;
                            if dist < rel_extent {
                                s += dot_f32_slices(&rel_bias[dist * n_rel..(dist + 1) * n_rel], rh);
                            }
                            if s > max_s {
                                max_s = s;
                            }
                            scores[idx_a] = s;
                        }
                        let mut denom = (sink_t - max_s).exp();
                        for s in scores.iter_mut() {
                            let e = (*s - max_s).exp();
                            *s = e;
                            denom += e;
                        }
                        let inv_d = 1.0 / denom;
                        for (idx_a, t) in (start_t..=pos).enumerate() {
                            let a = scores[idx_a] * inv_d;
                            if a != 0.0 {
                                let kv_off = (t % *cap) * kv_dim + kv_h_off;
                                let boff = kv_off / 32;
                                axpy_q8_head(
                                    out_h,
                                    &v_scales[boff..boff + hb],
                                    &v_qs[kv_off..kv_off + head_dim],
                                    a,
                                );
                            }
                        }
                    }
                }
            }
        });

        // 7. Sigmoid Attention Gate -> Wo -> attn_post_conv
        for i in 0..q_dim {
            st.attn_out[i] *= 1.0 / (1.0 + (-st.attn_gate[i]).exp());
        }
        let wo_q8_0 = q_dim / QK8_0;
        let wo_q8_k = q_dim / QK_K;
        if prefers_q8_0(layer.wo.ty) {
            quantize_row_q8_0(&st.attn_out, &mut st.xq_8_0[..wo_q8_0]);
        }
        if prefers_q8_k(layer.wo.ty) {
            quantize_row_q8_k(&st.attn_out, &mut st.xq_8_k[..wo_q8_k]);
        }
        let wo_inp = QuantInput {
            f32: &st.attn_out,
            q8_0: &st.xq_8_0[..wo_q8_0],
            q8_k: &st.xq_8_k[..wo_q8_k],
        };
        let x_ptr = SyncPtr(st.x.as_mut_ptr());
        let wo = layer.wo;
        pool.parallel_for(n_embd, |start, end| {
            let mut r = start;
            while r + 1 < end {
                let (v0, v1) = vec_dot_2rows(wo.ty, wo.row(mmap, r), wo.row(mmap, r + 1), wo_inp);
                unsafe {
                    *x_ptr.ptr().add(r) = v0;
                    *x_ptr.ptr().add(r + 1) = v1;
                }
                r += 2;
            }
            if r < end {
                unsafe { *x_ptr.ptr().add(r) = vec_dot_row(wo.ty, wo.row(mmap, r), wo_inp) };
            }
        });

        let attn_post_off = slot_conv_base + 2 * kv_dim * h_len;
        short_conv_inplace(
            &mut st.x,
            &layer.attn_post_conv,
            None,
            &mut st.conv_hist[attn_post_off..attn_post_off + n_embd * h_len],
            p.l_cache,
        );

        // 8. Block attention residual boundary
        if phys % p.attn_res_block_size == 0 {
            blocks.push(inp_sa);
        } else {
            for i in 0..n_embd {
                st.x[i] += inp_sa[i];
            }
        }
        let ffn_inp = st.x.clone();

        // 9. MoE FFN input residual mix + optional loop control + RMSNorm
        let ffn_mixed = mix_states(blocks, &ffn_inp, &layer.ffn_res_query, 1, n_embd);
        st.in_q.copy_from_slice(&ffn_mixed[..n_embd]);
        if let Some((msgs, loop_l)) = loop_ctx {
            apply_loop_control(
                mmap,
                st,
                pool,
                3,
                &msgs[3 * n_embd..4 * n_embd],
                loop_l,
                n_embd,
                p.gate_rank,
            );
        }
        rmsnorm_inplace(&mut st.in_q, &layer.ffn_norm, p.rms_eps);

        // 10. Router + Top-K (4 of 80 experts) with sigmoid gating & bias
        if prefers_q8_0(layer.ffn_gate_inp.ty) || prefers_q8_0(layer.gate_up_exps.ty) {
            quantize_row_q8_0(&st.in_q, &mut st.xq_8_0[..n_q8_0]);
        }
        if prefers_q8_k(layer.ffn_gate_inp.ty) || prefers_q8_k(layer.gate_up_exps.ty) {
            quantize_row_q8_k(&st.in_q, &mut st.xq_8_k[..n_q8_k]);
        }
        let moe_inp = QuantInput {
            f32: &st.in_q,
            q8_0: &st.xq_8_0[..n_q8_0],
            q8_k: &st.xq_8_k[..n_q8_k],
        };
        let r_ptr = SyncPtr(st.router_logits.as_mut_ptr());
        let w_gate_inp = layer.ffn_gate_inp;
        pool.parallel_for(p.n_expert, |start, end| {
            let mut e = start;
            while e + 1 < end {
                let (l0, l1) = vec_dot_2rows(
                    w_gate_inp.ty,
                    w_gate_inp.row(mmap, e),
                    w_gate_inp.row(mmap, e + 1),
                    moe_inp,
                );
                unsafe {
                    *r_ptr.ptr().add(e) = 1.0 / (1.0 + (-l0).exp());
                    *r_ptr.ptr().add(e + 1) = 1.0 / (1.0 + (-l1).exp());
                }
                e += 2;
            }
            if e < end {
                let l = vec_dot_row(w_gate_inp.ty, w_gate_inp.row(mmap, e), moe_inp);
                unsafe { *r_ptr.ptr().add(e) = 1.0 / (1.0 + (-l).exp()) };
            }
        });

        // Pick top-k by `prob + bias` (keep unbiased `prob` as expert weight)
        let k_used = p.n_expert_used;
        let mut top_exp = [0usize; 8];
        let mut top_sel = [f32::NEG_INFINITY; 8];
        for e in 0..p.n_expert {
            let sel = st.router_logits[e]
                + layer.exp_probs_b.as_ref().map_or(0.0, |b| b[e]);
            if sel > top_sel[k_used - 1] {
                let mut pos_k = k_used - 1;
                while pos_k > 0 && sel > top_sel[pos_k - 1] {
                    top_sel[pos_k] = top_sel[pos_k - 1];
                    top_exp[pos_k] = top_exp[pos_k - 1];
                    pos_k -= 1;
                }
                top_sel[pos_k] = sel;
                top_exp[pos_k] = e;
            }
        }
        let mut top_w = [0.0f32; 8];
        let mut w_sum = 0.0f32;
        for j in 0..k_used {
            let w = st.router_logits[top_exp[j]];
            top_w[j] = w;
            w_sum += w;
        }
        let norm_factor = p.expert_weights_scale / (w_sum + 1e-20);
        for j in 0..k_used {
            top_w[j] *= norm_factor;
        }

        // 11. Fused parallel Gate+Up across ALL selected experts in ONE barrier!
        let n_ff = p.n_ff_exp;
        let gu_rows = 2 * n_ff;
        let gu = layer.gate_up_exps;
        let gu_scales = layer.gate_up_scale.as_deref();
        let gu_ptr = SyncPtr(st.moe_gate_up.as_mut_ptr());

        pool.parallel_for(k_used * gu_rows, |start, end| {
            let mut idx = start;
            while idx < end {
                let j = idx / gu_rows;
                let r = idx % gu_rows;
                let exp = top_exp[j];
                let sc = gu_scales.map_or(1.0, |s| s[exp]);
                let exp_end = ((j + 1) * gu_rows).min(end);
                let mut cur_r = r;
                while idx + 1 < exp_end {
                    let (v0, v1) = vec_dot_2rows(
                        gu.ty,
                        gu.row(mmap, exp, cur_r),
                        gu.row(mmap, exp, cur_r + 1),
                        moe_inp,
                    );
                    unsafe {
                        *gu_ptr.ptr().add(idx) = v0 * sc;
                        *gu_ptr.ptr().add(idx + 1) = v1 * sc;
                    }
                    idx += 2;
                    cur_r += 2;
                }
                if idx < exp_end {
                    let v = vec_dot_row(gu.ty, gu.row(mmap, exp, cur_r), moe_inp);
                    unsafe { *gu_ptr.ptr().add(idx) = v * sc };
                    idx += 1;
                }
            }
        });

        // 12. SiTU activation: beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
        let beta = p.situ_beta;
        let inv_beta = 1.0 / beta;
        let lb = p.situ_linear_beta;
        let inv_lb = if lb > 0.0 { 1.0 / lb } else { 0.0 };
        for j in 0..k_used {
            let gate = &st.moe_gate_up[j * gu_rows..j * gu_rows + n_ff];
            let up = &st.moe_gate_up[j * gu_rows + n_ff..(j + 1) * gu_rows];
            let dst = &mut st.moe_act[j * n_ff..(j + 1) * n_ff];
            for i in 0..n_ff {
                let g = gate[i];
                let act = beta * (g * inv_beta).tanh() * (1.0 / (1.0 + (-g).exp()));
                let u = if lb > 0.0 {
                    lb * (up[i] * inv_lb).tanh()
                } else {
                    up[i]
                };
                dst[i] = act * u;
            }
        }

        // 13. Quantize each expert's activation & run fused parallel Down projection across all 4 experts!
        let wd = layer.down_exps;
        let down_scales = layer.down_scale.as_deref();
        let d_q8_0 = n_ff / QK8_0;
        let d_q8_k = n_ff / QK_K;
        if prefers_q8_0(wd.ty) {
            for j in 0..k_used {
                quantize_row_q8_0(
                    &st.moe_act[j * n_ff..(j + 1) * n_ff],
                    &mut st.xq_exp_8_0[j * d_q8_0..(j + 1) * d_q8_0],
                );
            }
        }
        if prefers_q8_k(wd.ty) {
            for j in 0..k_used {
                quantize_row_q8_k(
                    &st.moe_act[j * n_ff..(j + 1) * n_ff],
                    &mut st.xq_exp_8_k[j * d_q8_k..(j + 1) * d_q8_k],
                );
            }
        }

        let moe_act_sl: &[f32] = &st.moe_act;
        let xq_exp_0: &[BlockQ8_0] = &st.xq_exp_8_0;
        let xq_exp_k: &[BlockQ8K] = &st.xq_exp_8_k;
        let mout_ptr = SyncPtr(st.moe_out.as_mut_ptr());

        pool.parallel_for(n_embd, |start, end| {
            let mut r = start;
            while r + 1 < end {
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                for j in 0..k_used {
                    let exp = top_exp[j];
                    let w = top_w[j] * down_scales.map_or(1.0, |s| s[exp]);
                    let einp = QuantInput {
                        f32: &moe_act_sl[j * n_ff..(j + 1) * n_ff],
                        q8_0: &xq_exp_0[j * d_q8_0..(j + 1) * d_q8_0],
                        q8_k: &xq_exp_k[j * d_q8_k..(j + 1) * d_q8_k],
                    };
                    let (v0, v1) =
                        vec_dot_2rows(wd.ty, wd.row(mmap, exp, r), wd.row(mmap, exp, r + 1), einp);
                    acc0 += w * v0;
                    acc1 += w * v1;
                }
                unsafe {
                    *mout_ptr.ptr().add(r) = acc0;
                    *mout_ptr.ptr().add(r + 1) = acc1;
                }
                r += 2;
            }
            if r < end {
                let mut acc = 0.0f32;
                for j in 0..k_used {
                    let exp = top_exp[j];
                    let w = top_w[j] * down_scales.map_or(1.0, |s| s[exp]);
                    let einp = QuantInput {
                        f32: &moe_act_sl[j * n_ff..(j + 1) * n_ff],
                        q8_0: &xq_exp_0[j * d_q8_0..(j + 1) * d_q8_0],
                        q8_k: &xq_exp_k[j * d_q8_k..(j + 1) * d_q8_k],
                    };
                    acc += w * vec_dot_row(wd.ty, wd.row(mmap, exp, r), einp);
                }
                unsafe { *mout_ptr.ptr().add(r) = acc };
            }
        });

        // 14. FFN post ShortConv + residual add
        let ffn_post_off = slot_conv_base + (2 * kv_dim + n_embd) * h_len;
        short_conv_inplace(
            &mut st.moe_out,
            &layer.ffn_post_conv,
            None,
            &mut st.conv_hist[ffn_post_off..ffn_post_off + n_embd * h_len],
            p.l_cache,
        );
        for i in 0..n_embd {
            st.x[i] = ffn_inp[i] + st.moe_out[i];
        }
    }
}

/// Mix `[blocks..., cur]` via depth attention using learned queries (RMS-normalized states, eps=1e-6).
fn mix_states(
    blocks: &[Vec<f32>],
    cur: &[f32],
    queries: &[f32],
    n_queries: usize,
    n_embd: usize,
) -> Vec<f32> {
    let n_states = blocks.len() + 1;
    let mut norm_states = vec![0.0f32; n_states * n_embd];
    for (i, b) in blocks.iter().enumerate() {
        rms_norm_no_gamma_copy(&mut norm_states[i * n_embd..(i + 1) * n_embd], b, 1e-6);
    }
    rms_norm_no_gamma_copy(
        &mut norm_states[blocks.len() * n_embd..n_states * n_embd],
        cur,
        1e-6,
    );

    let inv_sqrt_d = 1.0 / (n_embd as f32).sqrt();
    let mut out = vec![0.0f32; n_queries * n_embd];
    let mut scores = [0.0f32; 32];
    let sc = &mut scores[..n_states];

    for q_idx in 0..n_queries {
        let q = &queries[q_idx * n_embd..(q_idx + 1) * n_embd];
        for s in 0..n_states {
            sc[s] = dot_f32_slices(&norm_states[s * n_embd..(s + 1) * n_embd], q) * inv_sqrt_d;
        }
        softmax_inplace(sc);
        let dst = &mut out[q_idx * n_embd..(q_idx + 1) * n_embd];
        for s in 0..n_states {
            let w = sc[s];
            let src = &norm_states[s * n_embd..(s + 1) * n_embd];
            for i in 0..n_embd {
                dst[i] += w * src[i];
            }
        }
    }
    out
}

/// Looped cross-pass message controller: `out = (1 - forget)*cur + gain*msg`.
#[allow(clippy::too_many_arguments)]
fn apply_loop_control(
    mmap: &[u8],
    st: &mut InklingState,
    pool: &ThreadPool,
    ctrl: usize,
    msg: &[f32],
    loop_l: &LoopLayer,
    n_embd: usize,
    rank: usize,
) {
    let cur_slice: &[f32] = match ctrl {
        0 | 3 => &st.in_q,
        1 => &st.in_k,
        _ => &st.in_v,
    };

    // [rms_norm(cur); rms_norm(msg)]
    rms_norm_no_gamma_copy(&mut st.ctrl_in[0..n_embd], cur_slice, 1e-6);
    rms_norm_no_gamma_copy(&mut st.ctrl_in[n_embd..2 * n_embd], msg, 1e-6);

    let wd = loop_l.ctrl_down[ctrl];
    let d_q8_0 = (2 * n_embd) / QK8_0;
    let d_q8_k = (2 * n_embd) / QK_K;
    if prefers_q8_0(wd.ty) {
        quantize_row_q8_0(&st.ctrl_in, &mut st.xq_8_0[..d_q8_0]);
    }
    if prefers_q8_k(wd.ty) {
        quantize_row_q8_k(&st.ctrl_in, &mut st.xq_8_k[..d_q8_k]);
    }
    let inp_d = QuantInput {
        f32: &st.ctrl_in,
        q8_0: &st.xq_8_0[..d_q8_0],
        q8_k: &st.xq_8_k[..d_q8_k],
    };
    let h_ptr = SyncPtr(st.ctrl_h.as_mut_ptr());
    pool.parallel_for(rank, |start, end| {
        let mut r = start;
        while r + 1 < end {
            let (v0, v1) = vec_dot_2rows(wd.ty, wd.row(mmap, r), wd.row(mmap, r + 1), inp_d);
            unsafe {
                *h_ptr.ptr().add(r) = v0;
                *h_ptr.ptr().add(r + 1) = v1;
            }
            r += 2;
        }
        if r < end {
            unsafe { *h_ptr.ptr().add(r) = vec_dot_row(wd.ty, wd.row(mmap, r), inp_d) };
        }
    });

    // gain & forget projections in one fused dispatch
    let wg = loop_l.ctrl_gain[ctrl];
    let wf = loop_l.ctrl_forget[ctrl];
    let r_q8_0 = rank / QK8_0;
    let r_q8_k = rank / QK_K;
    if prefers_q8_0(wg.ty) || prefers_q8_0(wf.ty) {
        quantize_row_q8_0(&st.ctrl_h[..rank], &mut st.xq_8_0[..r_q8_0]);
    }
    if prefers_q8_k(wg.ty) || prefers_q8_k(wf.ty) {
        quantize_row_q8_k(&st.ctrl_h[..rank], &mut st.xq_8_k[..r_q8_k]);
    }
    let inp_h = QuantInput {
        f32: &st.ctrl_h[..rank],
        q8_0: &st.xq_8_0[..r_q8_0],
        q8_k: &st.xq_8_k[..r_q8_k],
    };
    let g_ptr = SyncPtr(st.ctrl_gain.as_mut_ptr());
    let f_ptr = SyncPtr(st.ctrl_forget.as_mut_ptr());
    pool.parallel_for(2 * n_embd, |start, end| {
        for idx in start..end {
            if idx < n_embd {
                let v = vec_dot_row(wg.ty, wg.row(mmap, idx), inp_h).tanh();
                unsafe { *g_ptr.ptr().add(idx) = v };
            } else {
                let fi = idx - n_embd;
                let v = vec_dot_row(wf.ty, wf.row(mmap, fi), inp_h).tanh();
                unsafe { *f_ptr.ptr().add(fi) = v };
            }
        }
    });

    let cur_mut: &mut [f32] = match ctrl {
        0 | 3 => &mut st.in_q,
        1 => &mut st.in_k,
        _ => &mut st.in_v,
    };
    for i in 0..n_embd {
        let c = cur_mut[i];
        cur_mut[i] = c - st.ctrl_forget[i] * c + st.ctrl_gain[i] * msg[i];
    }
}

/// Causal short convolution with optional input-dependent per-head dynamic taps + residual + scaling.
fn short_conv_inplace(
    cur: &mut [f32],
    weight: &[f32],
    dynamic: Option<(&[f32], usize)>,
    hist: &mut [f32],
    l_cache: usize,
) {
    let h_len = l_cache - 1;
    let n_ch = cur.len();
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * l_cache + 1) as f32).sqrt();

    if let Some((dyn_taps, n_heads)) = dynamic {
        let head_dim = n_ch / n_heads;
        for ch in 0..n_ch {
            let x_cur = cur[ch];
            let h = &mut hist[ch * h_len..(ch + 1) * h_len];
            let w = &weight[ch * l_cache..(ch + 1) * l_cache];
            let head = ch / head_dim;
            let dt = &dyn_taps[head * l_cache..(head + 1) * l_cache];

            // Static conv: h[0..h_len] * w[0..h_len] + x_cur * w[h_len]
            let mut sum = x_cur * w[h_len];
            for k in 0..h_len {
                sum += h[k] * w[k];
            }
            // Dynamic taps: lag 0 -> x_cur, lag 1 -> h[h_len - 1], ..., lag h_len -> h[0]
            sum += dt[0] * x_cur;
            for lag in 1..l_cache {
                sum += dt[lag] * h[h_len - lag];
            }

            // Shift history window forward
            for k in 0..h_len - 1 {
                h[k] = h[k + 1];
            }
            h[h_len - 1] = x_cur;

            cur[ch] = (x_cur + sum) * scale;
        }
    } else {
        for ch in 0..n_ch {
            let x_cur = cur[ch];
            let h = &mut hist[ch * h_len..(ch + 1) * h_len];
            let w = &weight[ch * l_cache..(ch + 1) * l_cache];

            let mut sum = x_cur * w[h_len];
            for k in 0..h_len {
                sum += h[k] * w[k];
            }

            for k in 0..h_len - 1 {
                h[k] = h[k + 1];
            }
            h[h_len - 1] = x_cur;

            cur[ch] = (x_cur + sum) * scale;
        }
    }
}

#[inline]
fn clip_head(v: &mut [f32], scale: Option<&[f32]>, threshold: f32) {
    if let Some(sc) = scale {
        for i in 0..v.len() {
            v[i] *= sc[i];
        }
    }
    let norm = dot_f32_slices(v, v).sqrt();
    if norm > threshold {
        let factor = threshold / norm;
        for x in v.iter_mut() {
            *x *= factor;
        }
    }
}

#[inline]
fn rms_norm_no_gamma_inplace(x: &mut [f32], eps: f32) {
    let ss = dot_f32_slices(x, x);
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
fn rms_norm_no_gamma_copy(out: &mut [f32], x: &[f32], eps: f32) {
    let ss = dot_f32_slices(x, x);
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv;
    }
}

fn load_w2d(gguf: &GgufFile, name: &str) -> Result<W2D, String> {
    let t = gguf
        .get_tensor(name)
        .ok_or_else(|| format!("missing tensor '{name}'"))?;
    W2D::from_tensor(t)
}

fn load_w3d(gguf: &GgufFile, name: &str) -> Result<W3D, String> {
    let t = gguf
        .get_tensor(name)
        .ok_or_else(|| format!("missing tensor '{name}'"))?;
    W3D::from_tensor(t)
}

fn load_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let t = gguf
        .get_tensor(name)
        .ok_or_else(|| format!("missing tensor '{name}'"))?;
    let mut out = vec![0.0f32; t.n_elements()];
    dequantize_row(t.ggml_type, gguf.tensor_bytes(t), &mut out)?;
    Ok(out)
}

fn load_opt_f32(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>, String> {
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
struct SyncPtr<T>(*mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    #[inline(always)]
    unsafe fn ptr(self) -> *mut T {
        self.0
    }
}
