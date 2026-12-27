//! Bare-metal Apple Silicon Metal / Metal 4 GPU engine for Mistral 5 NemoChonk
//! (`NemoChonk-Nano-95B-A7B-Preview`).
//!
//! Zero-copy `MTLBuffer` binding over all mmapped safetensors shards, compact
//! 48-byte per-expert MXFP4 descriptor table, Metal 4 `mpp::tensor_ops::matmul2d`
//! BF16 prefill GEMMs, fused 3-stream wide residual + RMSNorm, single-pass
//! register-resident rank-3 Householder Gated DeltaProduct (GDP), DSA sparse
//! NoPE MQA + exact 4-pass radix top-k Lightning Indexer, and zero-bubble
//! pipelined on-GPU greedy/stochastic sampling.

#![cfg(target_os = "macos")]
#![allow(dead_code)]

use crate::metal::{
    AutoreleasePool, GpuSampleParams, MetalBuffer, MetalComputeEncoder, MetalDevice, MetalPipeline,
    MetalQueue, MetalResidencySet, MtlSize, PendingGreedy,
};
use crate::nemochonk::{
    NemoBlockWeights, NemoChonkConfig, NemoChonkWeights, NemoFfnWeights, NemoMixerWeights,
    StDtype, StTensorRef,
};

const NEMOCHONK_METAL_SRC: &str = include_str!("nemochonk.metal");
const NEMOCHONK_M4_METAL_SRC: &str = include_str!("nemochonk_m4.metal");

/// Prefill chunk size (keeps prefill scratch well under ~150 MB even at 95B scale).
const PREFILL_CHUNK: usize = 128;
const DSA_DECODE_SPLITS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
struct NcEmbedParams {
    emb_off: u64,
    dim: u32,
    vocab_size: u32,
    num_streams: u32,
    t: u32,
    tok_slot: u32,
    use_slot: u32,
    dtype: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcWideParams {
    dim: u32,
    num_streams: u32,
    t: u32,
    eps: f32,
    max_forget: f32,
    do_write: u32,
    has_extra_upd: u32,
    num_reads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcLayerNormParams {
    dim: u32,
    t: u32,
    out_row_offset: u32,
    out_f16: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcLinearParams {
    w_off: u64,
    rows: u32,
    cols: u32,
    t: u32,
    out_stride: u32,
    out_col_off: u32,
    add_res: u32,
    clamp_relu2: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcMultiSlot {
    w_off: u64,
    w_shard: u32,
    rows: u32,
    row_base: u32,
    dst_buf: u32,
    dst_col_off: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcMultiMatvecParams {
    cols: u32,
    n_slots: u32,
    _pad0: u32,
    _pad1: u32,
    slots: [NcMultiSlot; 6],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcM4GemmParams {
    w_off: u64,
    rows: u32,
    cols: u32,
    t: u32,
    out_stride: u32,
    out_col_off: u32,
    add_res: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcActParams {
    n: u32,
    clamp_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcGdpConvParams {
    conv_dim: u32,
    kernel_size: u32,
    t: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcGdpStepParams {
    n_heads: u32,
    dk: u32,
    dv: u32,
    num_householder: u32,
    q_dim: u32,
    k_dim: u32,
    conv_dim: u32,
    t: u32,
    v_tile_size: u32,
    has_lower_bound: u32,
    lower_bound: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcGdpNormParams {
    n_heads: u32,
    dv: u32,
    t: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcDsaKvWriteParams {
    head_dim: u32,
    pos_start: u32,
    t: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcIndexerScoreParams {
    dsa_n_heads: u32,
    dsa_head_dim: u32,
    pos_start: u32,
    t: u32,
    max_keys: u32,
    w_scale: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcTopkParams {
    pos_start: u32,
    t: u32,
    max_keys: u32,
    topk: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcDsaAttnParams {
    n_heads: u32,
    head_dim: u32,
    pos_start: u32,
    t: u32,
    dsa_topk: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcDsaSplitParams {
    n_heads: u32,
    head_dim: u32,
    seq_len: u32,
    dsa_topk: u32,
    n_splits: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcRouterParams {
    num_experts: u32,
    top_k: u32,
    t: u32,
    routed_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcMxfp4ExpertDesc {
    w1_off: u64,
    s1_off: u64,
    w2_off: u64,
    s2_off: u64,
    w1_shard: u32,
    s1_shard: u32,
    w2_shard: u32,
    s2_shard: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcMoeMxfp4Params {
    rows: u32,
    cols: u32,
    top_k: u32,
    t: u32,
    is_w2: u32,
    clamp_scale: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcMoeReduceParams {
    latent_dim: u32,
    top_k: u32,
    t: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcArgmaxParams {
    n: u32,
    out_slot: u32,
}

#[path = "nemo_edit.rs"]
mod nemo_edit;

struct GpuWideConn {
    edit: Option<std::sync::Arc<nemo_edit::Edit>>,
    read_off: usize,
    write_off: usize,
    ret_off: usize,
}

struct GpuGdpWeights {
    wq: StTensorRef,
    wk: StTensorRef,
    wv: StTensorRef,
    wo_gate: StTensorRef,
    wo: StTensorRef,
    w_beta: StTensorRef,
    w_decay: StTensorRef,
    conv_w_off: usize,
    a_log_off: usize,
    dt_bias_off: usize,
    o_norm_off: usize,
}

struct GpuDsaIndexer {
    q_norm_w_off: usize,
    q_norm_b_off: usize,
    wq_b: StTensorRef,
    wk: StTensorRef,
    weights_proj: StTensorRef,
    k_norm_w_off: usize,
    k_norm_b_off: usize,
}

struct GpuDsaWeights {
    wq: StTensorRef,
    wk: StTensorRef,
    wv: StTensorRef,
    wo: StTensorRef,
    indexer: Option<GpuDsaIndexer>,
}

enum GpuMixer {
    Gdp(GpuGdpWeights),
    Dsa(GpuDsaWeights),
}

struct GpuDenseFfn {
    w1: StTensorRef,
    w2: StTensorRef,
}

struct GpuMoeFfn {
    shortcut_read_off: usize,
    shortcut_norm_off: usize,
    gate: StTensorRef,
    router_biases_off: usize,
    routed_down: StTensorRef,
    routed_norm_off: usize,
    routed_up: StTensorRef,
    shared_w1: StTensorRef,
    shared_w2: StTensorRef,
    /// Byte offset into `expert_descs_buf` for this MoE layer's `num_experts` descriptors.
    expert_descs_off: usize,
}

enum GpuFfn {
    None,
    Dense(GpuDenseFfn),
    MoE(GpuMoeFfn),
}

struct GpuBlock {
    mixer_slot: usize,
    attn_conn: GpuWideConn,
    attn_norm_off: usize,
    mixer: GpuMixer,
    ffn_conn: Option<GpuWideConn>,
    ffn_norm_off: Option<usize>,
    ffn: GpuFfn,
}

pub struct NemoChonkSessionSnapshot {
    pub tok_len: usize,
    pub total_bytes: usize,
    gdp_conv: MetalBuffer,
    gdp_ssm: MetalBuffer,
    dsa_k: MetalBuffer,
    dsa_v: MetalBuffer,
    dsa_idx_k: MetalBuffer,
}

struct PrefillScratch {
    cap: usize,
    streams: MetalBuffer,
    x_norm: MetalBuffer,
    x_shortcut: MetalBuffer,
    x_half: MetalBuffer,
    mixer_out: MetalBuffer,
    ffn_out: MetalBuffer,
    ffn_h: MetalBuffer,
    gdp_qkv: MetalBuffer,
    gdp_gate: MetalBuffer,
    gdp_decay: MetalBuffer,
    gdp_beta: MetalBuffer,
    gdp_o: MetalBuffer,
    dsa_q: MetalBuffer,
    dsa_k: MetalBuffer,
    dsa_v: MetalBuffer,
    dsa_o: MetalBuffer,
    idx_q_in: MetalBuffer,
    idx_q: MetalBuffer,
    idx_k: MetalBuffer,
    idx_w: MetalBuffer,
    idx_scores: MetalBuffer,
    idx_topk: MetalBuffer,
    moe_logits: MetalBuffer,
    moe_top_ids: MetalBuffer,
    moe_top_weights: MetalBuffer,
    moe_latent: MetalBuffer,
    moe_exp_h: MetalBuffer,
    moe_exp_out: MetalBuffer,
    moe_routed_up: MetalBuffer,
    moe_shared_h: MetalBuffer,
    moe_shared_out: MetalBuffer,
}

pub struct NemoChonkMetalState {
    // Persistent recurrent & KV caches
    gdp_conv_state: MetalBuffer,
    gdp_ssm_state: MetalBuffer,
    dsa_k_cache: MetalBuffer,
    dsa_v_cache: MetalBuffer,
    dsa_idx_k_cache: MetalBuffer,
    // Decode (T = 1) scratch
    streams: MetalBuffer,
    x_norm: MetalBuffer,
    x_shortcut: MetalBuffer,
    mixer_out: MetalBuffer,
    ffn_out: MetalBuffer,
    ffn_h: MetalBuffer,
    gdp_qkv: MetalBuffer,
    gdp_gate: MetalBuffer,
    gdp_decay: MetalBuffer,
    gdp_beta: MetalBuffer,
    gdp_o: MetalBuffer,
    dsa_q: MetalBuffer,
    dsa_k: MetalBuffer,
    dsa_v: MetalBuffer,
    dsa_o: MetalBuffer,
    dsa_part_o: MetalBuffer,
    dsa_part_m: MetalBuffer,
    dsa_part_l: MetalBuffer,
    idx_q_in: MetalBuffer,
    idx_q: MetalBuffer,
    idx_k: MetalBuffer,
    idx_w: MetalBuffer,
    idx_scores: MetalBuffer,
    idx_topk: MetalBuffer,
    moe_logits: MetalBuffer,
    moe_top_ids: MetalBuffer,
    moe_top_weights: MetalBuffer,
    moe_latent: MetalBuffer,
    moe_exp_h: MetalBuffer,
    moe_exp_out: MetalBuffer,
    moe_routed_up: MetalBuffer,
    moe_shared_h: MetalBuffer,
    moe_shared_out: MetalBuffer,
    // Logits & on-GPU sampling
    logits_buf: MetalBuffer,
    argmax_vals: MetalBuffer,
    argmax_ids: MetalBuffer,
    argmax_out: MetalBuffer,
    tok_input_buf: MetalBuffer,
    recent_ring: MetalBuffer,
    // Lazy prefill chunk scratch & 3-slot recurrent checkpoints
    prefill: Option<PrefillScratch>,
    ckpt_gdp_conv: [Option<MetalBuffer>; 3],
    ckpt_gdp_ssm: [Option<MetalBuffer>; 3],
    needs_clear: bool,
}

impl NemoChonkMetalState {
    pub fn mark_clear(&mut self) {
        self.needs_clear = true;
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.gdp_conv_state.len()
            + self.gdp_ssm_state.len()
            + self.dsa_k_cache.len()
            + self.dsa_v_cache.len()
            + self.dsa_idx_k_cache.len()
    }

    pub fn scratch_bytes(&self) -> usize {
        let mut s = self.streams.len()
            + self.x_norm.len()
            + self.x_shortcut.len()
            + self.mixer_out.len()
            + self.ffn_out.len()
            + self.ffn_h.len()
            + self.gdp_qkv.len()
            + self.logits_buf.len();
        if let Some(ref pf) = self.prefill {
            s += pf.streams.len()
                + pf.x_norm.len()
                + pf.x_half.len()
                + pf.ffn_h.len()
                + pf.gdp_qkv.len()
                + pf.idx_scores.len()
                + pf.moe_exp_h.len();
        }
        s
    }

    pub fn has_large_prefill_scratch(&self) -> bool {
        self.prefill.is_some()
    }
}

pub struct NemoChonkMetalEngine {
    pub device: MetalDevice,
    queue: MetalQueue,
    pub cfg: NemoChonkConfig,
    /// Zero-copy buffers wrapping `w.store.shards` (1..=4 shards).
    shard_bufs: Vec<MetalBuffer>,
    /// Packed 1D F32 weights (norms, wide logits, conv1d weights, decay params, router biases).
    params_buf: MetalBuffer,
    /// Compact 48-byte `NcMxfp4ExpertDesc` table for all MoE layers.
    expert_descs_buf: MetalBuffer,
    _residency: Option<MetalResidencySet>,
    tok_embeddings: StTensorRef,
    output_weight: StTensorRef,
    wide_readout_off: usize,
    final_norm_off: usize,
    blocks: Vec<GpuBlock>,
    // Compute pipelines
    p_embed: MetalPipeline,
    p_wide: MetalPipeline,
    p_layernorm: MetalPipeline,
    p_bf16_matvec: MetalPipeline,
    p_bf16_matvec_multi: MetalPipeline,
    p_bf16_gemm: MetalPipeline,
    p_bf16_gemm_m4: Option<MetalPipeline>,
    p_f32_to_f16: MetalPipeline,
    p_clamped_relu2: MetalPipeline,
    p_gdp_conv: MetalPipeline,
    p_gdp_rec: MetalPipeline,
    p_gdp_onorm: MetalPipeline,
    p_dsa_kv_write: MetalPipeline,
    p_idx_scores: MetalPipeline,
    p_idx_topk: MetalPipeline,
    p_dsa_attn: MetalPipeline,
    p_dsa_split: MetalPipeline,
    p_dsa_merge: MetalPipeline,
    p_moe_router: MetalPipeline,
    p_moe_mxfp4: MetalPipeline,
    p_moe_reduce: MetalPipeline,
    p_argmax1: MetalPipeline,
    p_argmax2: MetalPipeline,
    p_repeat_pen: MetalPipeline,
    p_sample1: MetalPipeline,
    p_sample2: MetalPipeline,
}

impl NemoChonkMetalEngine {
    /// Attach before creating any session state. Mixer and FFN share a basis per block.
    pub fn attach_edit(&mut self, path: &std::path::Path, scale: f32) -> Result<(), String> {
        if self.cfg.dim != 3072 || self.blocks.len() != 40 || self.cfg.num_experts != 512
            || self.cfg.num_residual_streams != 3
        {
            return Err("this edit requires NemoChonk Nano 95B-A7B Preview".into());
        }
        if self.blocks.iter().any(|b| b.attn_conn.edit.is_some()) {
            return Err("NemoChonk edit already loaded".into());
        }
        let edits = nemo_edit::load(&self.device, path, scale)?;
        eprintln!("[nemochonk] v2 residual edit on {} blocks (scale {scale})", edits.len());
        for (index, edit) in edits {
            let block = &mut self.blocks[index];
            if let Some(ffn) = &mut block.ffn_conn {
                ffn.edit = Some(edit.clone());
            }
            block.attn_conn.edit = Some(edit);
        }
        Ok(())
    }

    pub fn try_new(w: &NemoChonkWeights) -> Result<Option<Self>, String> {
        if w.store.shards.len() > 4 {
            return Err(format!(
                "NemoChonk Metal supports up to 4 safetensors shards, got {}",
                w.store.shards.len()
            ));
        }
        let device = match MetalDevice::system_default() {
            Ok(d) => d,
            Err(_) => return Ok(None),
        };
        let queue = device.new_queue()?;

        // Zero-copy wrap every mmapped safetensors shard.
        let mut shard_bufs = Vec::with_capacity(w.store.shards.len());
        for m in &w.store.shards {
            let buf = unsafe { device.new_buffer_no_copy(m.as_ptr(), m.len())? };
            shard_bufs.push(buf);
        }

        // Compile main Metal 3.x library + optional Metal 4 matmul2d library.
        let lib = device.compile_library(NEMOCHONK_METAL_SRC)?;
        let p_embed = device.new_pipeline(&lib, "nc_embed_wide_init")?;
        let p_wide = device.new_pipeline(&lib, "nc_wide_write_read_rmsnorm")?;
        let p_layernorm = device.new_pipeline(&lib, "nc_layernorm")?;
        let p_bf16_matvec = device.new_pipeline(&lib, "nc_bf16_matvec")?;
        let p_bf16_matvec_multi = device.new_pipeline(&lib, "nc_bf16_matvec_multi")?;
        let p_bf16_gemm = device.new_pipeline(&lib, "nc_bf16_gemm")?;
        let p_f32_to_f16 = device.new_pipeline(&lib, "nc_f32_to_f16")?;
        let p_clamped_relu2 = device.new_pipeline(&lib, "nc_clamped_relu2_inplace")?;
        let p_gdp_conv = device.new_pipeline(&lib, "nc_gdp_conv1d_silu")?;
        let p_gdp_rec = device.new_pipeline(&lib, "nc_gdp_recurrence")?;
        let p_gdp_onorm = device.new_pipeline(&lib, "nc_gdp_o_norm_gated")?;
        let p_dsa_kv_write = device.new_pipeline(&lib, "nc_dsa_kv_write")?;
        let p_idx_scores = device.new_pipeline(&lib, "nc_dsa_indexer_scores")?;
        let p_idx_topk = device.new_pipeline(&lib, "nc_dsa_indexer_topk")?;
        let p_dsa_attn = device.new_pipeline(&lib, "nc_dsa_mqa_attn")?;
        let p_dsa_split = device.new_pipeline(&lib, "nc_dsa_mqa_decode_split")?;
        let p_dsa_merge = device.new_pipeline(&lib, "nc_dsa_mqa_decode_merge")?;
        let p_moe_router = device.new_pipeline(&lib, "nc_moe_router_topk")?;
        let p_moe_mxfp4 = device.new_pipeline(&lib, "nc_mxfp4_moe_proj")?;
        let p_moe_reduce = device.new_pipeline(&lib, "nc_moe_reduce_rmsnorm")?;
        let p_argmax1 = device.new_pipeline(&lib, "nc_argmax_stage1")?;
        let p_argmax2 = device.new_pipeline(&lib, "nc_argmax_stage2")?;
        let p_repeat_pen = device.new_pipeline(&lib, "nc_apply_repeat_penalty")?;
        let p_sample1 = device.new_pipeline(&lib, "nc_sample_stage1")?;
        let p_sample2 = device.new_pipeline(&lib, "nc_sample_stage2")?;

        let p_bf16_gemm_m4 = if device.supports_metal4()
            && std::env::var_os("NANOLLAMA_DISABLE_M4").is_none()
        {
            match device
                .compile_library_metal4(NEMOCHONK_M4_METAL_SRC)
                .and_then(|l4| device.new_pipeline(&l4, "nc_bf16_gemm_m4"))
            {
                Ok(p) => Some(p),
                Err(e) => {
                    eprintln!("[nemochonk] Metal 4 matmul2d skipped ({e}), using Metal 3 GEMM");
                    None
                }
            }
        } else {
            None
        };

        // Pack all small F32 1D vectors into one contiguous MetalBuffer (16-byte aligned).
        let mut pdata: Vec<f32> = Vec::with_capacity(4 * 1024 * 1024);
        let push_f32s = |dst: &mut Vec<f32>, src: &[f32]| -> usize {
            while (dst.len() * 4) % 16 != 0 {
                dst.push(0.0);
            }
            let off = dst.len() * 4;
            dst.extend_from_slice(src);
            off
        };

        let wide_readout_off = push_f32s(&mut pdata, &w.wide_readout_logit);
        let final_norm_off = push_f32s(&mut pdata, &w.final_norm_w);

        let mut all_descs: Vec<NcMxfp4ExpertDesc> = Vec::new();
        let mut blocks = Vec::with_capacity(w.blocks.len());

        for blk in &w.blocks {
            blocks.push(build_gpu_block(blk, &mut pdata, &mut all_descs, &push_f32s));
        }

        if all_descs.is_empty() {
            all_descs.push(NcMxfp4ExpertDesc {
                w1_off: 0,
                s1_off: 0,
                w2_off: 0,
                s2_off: 0,
                w1_shard: 0,
                s1_shard: 0,
                w2_shard: 0,
                s2_shard: 0,
            });
        }

        let params_buf = device.new_buffer_from_slice(&pdata)?;
        let expert_descs_buf = device.new_buffer_from_slice(&all_descs)?;

        let mut pin_refs: Vec<&MetalBuffer> = shard_bufs.iter().collect();
        pin_refs.push(&params_buf);
        pin_refs.push(&expert_descs_buf);
        let residency = device.new_residency_set(&pin_refs);
        if let Some(ref rs) = residency {
            queue.add_residency_set(rs);
        }

        Ok(Some(Self {
            device,
            queue,
            cfg: w.cfg.clone(),
            shard_bufs,
            params_buf,
            expert_descs_buf,
            _residency: residency,
            tok_embeddings: w.tok_embeddings,
            output_weight: w.output_weight,
            wide_readout_off,
            final_norm_off,
            blocks,
            p_embed,
            p_wide,
            p_layernorm,
            p_bf16_matvec,
            p_bf16_matvec_multi,
            p_bf16_gemm,
            p_bf16_gemm_m4,
            p_f32_to_f16,
            p_clamped_relu2,
            p_gdp_conv,
            p_gdp_rec,
            p_gdp_onorm,
            p_dsa_kv_write,
            p_idx_scores,
            p_idx_topk,
            p_dsa_attn,
            p_dsa_split,
            p_dsa_merge,
            p_moe_router,
            p_moe_mxfp4,
            p_moe_reduce,
            p_argmax1,
            p_argmax2,
            p_repeat_pen,
            p_sample1,
            p_sample2,
        }))
    }

    pub fn device_name(&self) -> &str {
        &self.device.name
    }

    pub fn has_metal4(&self) -> bool {
        self.p_bf16_gemm_m4.is_some()
    }

    #[inline]
    fn shard_buf(&self, idx: u16) -> &MetalBuffer {
        &self.shard_bufs[(idx as usize).min(self.shard_bufs.len() - 1)]
    }

    fn alloc_zero(&self, bytes: usize) -> Result<MetalBuffer, String> {
        let len = bytes.max(64);
        let buf = self.device.new_buffer_shared(len)?;
        unsafe {
            std::ptr::write_bytes(buf.as_mut_ptr(), 0, len);
        }
        Ok(buf)
    }

    fn alloc_private(&self, bytes: usize) -> Result<MetalBuffer, String> {
        self.device.new_buffer_private(bytes.max(64))
    }

    pub fn new_state(&self) -> Result<NemoChonkMetalState, String> {
        let c = &self.cfg;
        let conv_dim = c.gdp_conv_dim();
        let conv_hist = c.gdp_conv_kernel.saturating_sub(1);
        let gdp_conv_bytes = c.n_gdp_layers.max(1) * conv_dim * conv_hist * 4;
        let gdp_ssm_bytes =
            c.n_gdp_layers.max(1) * c.gdp_n_v_heads * c.gdp_v_head_dim * c.gdp_qk_head_dim * 4;
        let dsa_kv_bytes = c.n_dsa_layers.max(1) * c.max_seq_len * c.head_dim * 2;
        let dsa_idx_bytes = c.n_dsa_layers.max(1) * c.max_seq_len * c.dsa_head_dim * 2;

        let n_blocks = (c.vocab_size + 1023) / 1024;
        let mut st = NemoChonkMetalState {
            gdp_conv_state: self.alloc_private(gdp_conv_bytes)?,
            gdp_ssm_state: self.alloc_private(gdp_ssm_bytes)?,
            dsa_k_cache: self.alloc_private(dsa_kv_bytes)?,
            dsa_v_cache: self.alloc_private(dsa_kv_bytes)?,
            dsa_idx_k_cache: self.alloc_private(dsa_idx_bytes)?,
            streams: self.alloc_private(c.num_residual_streams * c.dim * 4)?,
            x_norm: self.alloc_private(c.dim * 4)?,
            x_shortcut: self.alloc_private(c.dim * 4)?,
            mixer_out: self.alloc_private(c.dim * 4)?,
            ffn_out: self.alloc_private(c.dim * 4)?,
            ffn_h: self.alloc_private(c.hidden_dim * 4)?,
            gdp_qkv: self.alloc_private(conv_dim * 4)?,
            gdp_gate: self.alloc_private(c.gdp_out_dim() * 4)?,
            gdp_decay: self.alloc_private(c.gdp_n_v_heads * 4)?,
            gdp_beta: self.alloc_private(c.gdp_n_v_heads * c.gdp_num_householder * 4)?,
            gdp_o: self.alloc_private(c.gdp_out_dim() * 4)?,
            dsa_q: self.alloc_private(c.n_heads * c.head_dim * 4)?,
            dsa_k: self.alloc_private(c.head_dim * 4)?,
            dsa_v: self.alloc_private(c.head_dim * 4)?,
            dsa_o: self.alloc_private(c.n_heads * c.head_dim * 4)?,
            dsa_part_o: self.alloc_private(c.n_heads * DSA_DECODE_SPLITS * c.head_dim * 4)?,
            dsa_part_m: self.alloc_private(c.n_heads * DSA_DECODE_SPLITS * 4)?,
            dsa_part_l: self.alloc_private(c.n_heads * DSA_DECODE_SPLITS * 4)?,
            idx_q_in: self.alloc_private(c.dim * 4)?,
            idx_q: self.alloc_private(c.dsa_n_heads * c.dsa_head_dim * 4)?,
            idx_k: self.alloc_private(c.dsa_head_dim * 4)?,
            idx_w: self.alloc_private(c.dsa_n_heads * 4)?,
            idx_scores: self.alloc_private(c.max_seq_len * 4)?,
            idx_topk: self.alloc_private(c.dsa_topk * 4)?,
            moe_logits: self.alloc_private(c.num_experts.max(1) * 4)?,
            moe_top_ids: self.alloc_private(c.num_experts_per_tok.max(1) * 4)?,
            moe_top_weights: self.alloc_private(c.num_experts_per_tok.max(1) * 4)?,
            moe_latent: self.alloc_private(c.expert_latent_dim.max(1) * 4)?,
            moe_exp_h: self.alloc_private(c.num_experts_per_tok.max(1) * c.expert_hidden_dim.max(1) * 4)?,
            moe_exp_out: self.alloc_private(c.num_experts_per_tok.max(1) * c.expert_latent_dim.max(1) * 4)?,
            moe_routed_up: self.alloc_private(c.dim * 4)?,
            moe_shared_h: self.alloc_private(c.expert_hidden_dim.max(1) * 4)?,
            moe_shared_out: self.alloc_private(c.dim * 4)?,
            logits_buf: self.alloc_zero(c.vocab_size * 4)?,
            argmax_vals: self.alloc_private(n_blocks * 4 * 4)?,
            argmax_ids: self.alloc_private(n_blocks * 4 * 4)?,
            argmax_out: self.alloc_zero(16)?,
            tok_input_buf: self.alloc_zero(PREFILL_CHUNK.max(64) * 4)?,
            recent_ring: self.alloc_zero(257 * 4)?,
            prefill: None,
            ckpt_gdp_conv: [None, None, None],
            ckpt_gdp_ssm: [None, None, None],
            needs_clear: true,
        };
        self.clear_cache(&mut st);
        Ok(st)
    }

    fn ensure_prefill_scratch<'a>(
        &self,
        st: &'a mut NemoChonkMetalState,
        cap: usize,
    ) -> Result<&'a PrefillScratch, String> {
        let need = st.prefill.as_ref().is_none_or(|p| p.cap < cap);
        if need {
            let c = &self.cfg;
            let conv_dim = c.gdp_conv_dim();
            let max_x_cols = c
                .dim
                .max(c.hidden_dim)
                .max(c.expert_hidden_dim)
                .max(c.n_heads * c.head_dim)
                .max(c.gdp_out_dim());
            st.prefill = Some(PrefillScratch {
                cap,
                streams: self.alloc_private(cap * c.num_residual_streams * c.dim * 4)?,
                x_norm: self.alloc_private(cap * c.dim * 4)?,
                x_shortcut: self.alloc_private(cap * c.dim * 4)?,
                x_half: self.alloc_private(cap * max_x_cols * 2)?,
                mixer_out: self.alloc_private(cap * c.dim * 4)?,
                ffn_out: self.alloc_private(cap * c.dim * 4)?,
                ffn_h: self.alloc_private(cap * c.hidden_dim * 4)?,
                gdp_qkv: self.alloc_private(cap * conv_dim * 4)?,
                gdp_gate: self.alloc_private(cap * c.gdp_out_dim() * 4)?,
                gdp_decay: self.alloc_private(cap * c.gdp_n_v_heads * 4)?,
                gdp_beta: self.alloc_private(cap * c.gdp_n_v_heads * c.gdp_num_householder * 4)?,
                gdp_o: self.alloc_private(cap * c.gdp_out_dim() * 4)?,
                dsa_q: self.alloc_private(cap * c.n_heads * c.head_dim * 4)?,
                dsa_k: self.alloc_private(cap * c.head_dim * 4)?,
                dsa_v: self.alloc_private(cap * c.head_dim * 4)?,
                dsa_o: self.alloc_private(cap * c.n_heads * c.head_dim * 4)?,
                idx_q_in: self.alloc_private(cap * c.dim * 4)?,
                idx_q: self.alloc_private(cap * c.dsa_n_heads * c.dsa_head_dim * 4)?,
                idx_k: self.alloc_private(cap * c.dsa_head_dim * 4)?,
                idx_w: self.alloc_private(cap * c.dsa_n_heads * 4)?,
                idx_scores: self.alloc_private(cap * c.max_seq_len * 4)?,
                idx_topk: self.alloc_private(cap * c.dsa_topk * 4)?,
                moe_logits: self.alloc_private(cap * c.num_experts.max(1) * 4)?,
                moe_top_ids: self.alloc_private(cap * c.num_experts_per_tok.max(1) * 4)?,
                moe_top_weights: self.alloc_private(cap * c.num_experts_per_tok.max(1) * 4)?,
                moe_latent: self.alloc_private(cap * c.expert_latent_dim.max(1) * 4)?,
                moe_exp_h: self.alloc_private(
                    cap * c.num_experts_per_tok.max(1) * c.expert_hidden_dim.max(1) * 4,
                )?,
                moe_exp_out: self.alloc_private(
                    cap * c.num_experts_per_tok.max(1) * c.expert_latent_dim.max(1) * 4,
                )?,
                moe_routed_up: self.alloc_private(cap * c.dim * 4)?,
                moe_shared_h: self.alloc_private(cap * c.expert_hidden_dim.max(1) * 4)?,
                moe_shared_out: self.alloc_private(cap * c.dim * 4)?,
            });
        }
        Ok(st.prefill.as_ref().unwrap())
    }

    pub fn release_prefill_scratch(&self, st: &mut NemoChonkMetalState) {
        st.prefill = None;
    }

    pub fn clear_cache(&self, st: &mut NemoChonkMetalState) {
        let _pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&_pool);
        let blit = cb.blit_encoder();
        blit.fill_buffer(&st.gdp_conv_state, 0, st.gdp_conv_state.len(), 0);
        blit.fill_buffer(&st.gdp_ssm_state, 0, st.gdp_ssm_state.len(), 0);
        blit.end();
        cb.commit();
        cb.wait_until_completed();
        st.needs_clear = false;
    }

    #[inline]
    fn maybe_clear(&self, st: &mut NemoChonkMetalState) {
        if st.needs_clear {
            self.clear_cache(st);
        }
    }

    pub fn seed_recent_ring(&self, st: &mut NemoChonkMetalState, tokens: &[u32]) {
        let keep = tokens.len().min(256);
        let start = tokens.len() - keep;
        unsafe {
            let ring = st.recent_ring.as_mut_slice::<u32>(257);
            ring[0] = keep as u32;
            ring[1..1 + keep].copy_from_slice(&tokens[start..]);
        }
    }

    pub fn save_checkpoint(&self, st: &mut NemoChonkMetalState, slot: usize) -> Result<(), String> {
        let slot = slot % 3;
        if st.ckpt_gdp_conv[slot].is_none() {
            st.ckpt_gdp_conv[slot] = Some(self.device.new_buffer_private(st.gdp_conv_state.len())?);
            st.ckpt_gdp_ssm[slot] = Some(self.device.new_buffer_private(st.gdp_ssm_state.len())?);
        }
        let _pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&_pool);
        let blit = cb.blit_encoder();
        blit.copy_buffer(
            &st.gdp_conv_state,
            0,
            st.ckpt_gdp_conv[slot].as_ref().unwrap(),
            0,
            st.gdp_conv_state.len(),
        );
        blit.copy_buffer(
            &st.gdp_ssm_state,
            0,
            st.ckpt_gdp_ssm[slot].as_ref().unwrap(),
            0,
            st.gdp_ssm_state.len(),
        );
        blit.end();
        cb.commit();
        Ok(())
    }

    pub fn restore_checkpoint(
        &self,
        st: &mut NemoChonkMetalState,
        slot: usize,
    ) -> Result<(), String> {
        let slot = slot % 3;
        let (Some(ref conv), Some(ref ssm)) = (&st.ckpt_gdp_conv[slot], &st.ckpt_gdp_ssm[slot])
        else {
            return Err(format!("NemoChonk checkpoint slot {slot} empty"));
        };
        let _pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&_pool);
        let blit = cb.blit_encoder();
        blit.copy_buffer(conv, 0, &st.gdp_conv_state, 0, st.gdp_conv_state.len());
        blit.copy_buffer(ssm, 0, &st.gdp_ssm_state, 0, st.gdp_ssm_state.len());
        blit.end();
        cb.commit();
        st.needs_clear = false;
        Ok(())
    }

    pub fn snapshot_bytes_for_len(&self, st: &NemoChonkMetalState, tok_len: usize) -> usize {
        let c = &self.cfg;
        let kv_bytes = c.n_dsa_layers * tok_len * c.head_dim * 2;
        let idx_bytes = c.n_dsa_layers * tok_len * c.dsa_head_dim * 2;
        st.gdp_conv_state.len() + st.gdp_ssm_state.len() + 2 * kv_bytes + idx_bytes
    }

    pub fn save_session_snapshot(
        &self,
        st: &NemoChonkMetalState,
        tok_len: usize,
    ) -> Result<NemoChonkSessionSnapshot, String> {
        let c = &self.cfg;
        let kv_per_layer = tok_len * c.head_dim * 2;
        let idx_per_layer = tok_len * c.dsa_head_dim * 2;
        let gdp_conv = self.device.new_buffer_private(st.gdp_conv_state.len())?;
        let gdp_ssm = self.device.new_buffer_private(st.gdp_ssm_state.len())?;
        let dsa_k = self.device.new_buffer_private((c.n_dsa_layers * kv_per_layer).max(64))?;
        let dsa_v = self.device.new_buffer_private((c.n_dsa_layers * kv_per_layer).max(64))?;
        let dsa_idx_k =
            self.device.new_buffer_private((c.n_dsa_layers * idx_per_layer).max(64))?;

        let _pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&_pool);
        let blit = cb.blit_encoder();
        blit.copy_buffer(&st.gdp_conv_state, 0, &gdp_conv, 0, st.gdp_conv_state.len());
        blit.copy_buffer(&st.gdp_ssm_state, 0, &gdp_ssm, 0, st.gdp_ssm_state.len());
        if tok_len > 0 {
            let full_kv_layer = c.max_seq_len * c.head_dim * 2;
            let full_idx_layer = c.max_seq_len * c.dsa_head_dim * 2;
            for l in 0..c.n_dsa_layers {
                blit.copy_buffer(&st.dsa_k_cache, l * full_kv_layer, &dsa_k, l * kv_per_layer, kv_per_layer);
                blit.copy_buffer(&st.dsa_v_cache, l * full_kv_layer, &dsa_v, l * kv_per_layer, kv_per_layer);
                blit.copy_buffer(&st.dsa_idx_k_cache, l * full_idx_layer, &dsa_idx_k, l * idx_per_layer, idx_per_layer);
            }
        }
        blit.end();
        cb.commit();
        cb.wait_until_completed();

        let total_bytes =
            gdp_conv.len() + gdp_ssm.len() + dsa_k.len() + dsa_v.len() + dsa_idx_k.len();
        Ok(NemoChonkSessionSnapshot {
            tok_len,
            total_bytes,
            gdp_conv,
            gdp_ssm,
            dsa_k,
            dsa_v,
            dsa_idx_k,
        })
    }

    pub fn restore_session_snapshot(
        &self,
        st: &mut NemoChonkMetalState,
        snap: &NemoChonkSessionSnapshot,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let tok_len = snap.tok_len.min(c.max_seq_len);
        let kv_per_layer = tok_len * c.head_dim * 2;
        let idx_per_layer = tok_len * c.dsa_head_dim * 2;
        let full_kv_layer = c.max_seq_len * c.head_dim * 2;
        let full_idx_layer = c.max_seq_len * c.dsa_head_dim * 2;

        let _pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&_pool);
        let blit = cb.blit_encoder();
        blit.copy_buffer(&snap.gdp_conv, 0, &st.gdp_conv_state, 0, st.gdp_conv_state.len());
        blit.copy_buffer(&snap.gdp_ssm, 0, &st.gdp_ssm_state, 0, st.gdp_ssm_state.len());
        if tok_len > 0 {
            for l in 0..c.n_dsa_layers {
                blit.copy_buffer(&snap.dsa_k, l * kv_per_layer, &st.dsa_k_cache, l * full_kv_layer, kv_per_layer);
                blit.copy_buffer(&snap.dsa_v, l * kv_per_layer, &st.dsa_v_cache, l * full_kv_layer, kv_per_layer);
                blit.copy_buffer(&snap.dsa_idx_k, l * idx_per_layer, &st.dsa_idx_k_cache, l * full_idx_layer, idx_per_layer);
            }
        }
        blit.end();
        cb.commit();
        st.needs_clear = false;
        Ok(())
    }

    // ========================================================================
    // Internal Kernel Encoding Helpers
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_t1(
        &self,
        enc: &MetalComputeEncoder,
        w: &StTensorRef,
        x: &MetalBuffer,
        y: &MetalBuffer,
        out_col_off: usize,
        add_res: bool,
        clamp_relu2: f32,
    ) {
        let rows = w.shape[0] as u32;
        let cols = w.shape[1] as u32;
        let p = NcLinearParams {
            w_off: w.offset as u64,
            rows,
            cols,
            t: 1,
            out_stride: rows,
            out_col_off: out_col_off as u32,
            add_res: add_res as u32,
            clamp_relu2,
            _pad: 0,
        };
        enc.set_pipeline(&self.p_bf16_matvec);
        enc.set_buffer(self.shard_buf(w.shard), 0, 0);
        enc.set_buffer(x, 0, 1);
        enc.set_buffer(y, 0, 2);
        enc.set_bytes(&p, 3);
        enc.dispatch_threadgroups(MtlSize::new(((rows + 7) / 8) as usize, 1, 1), MtlSize::new(128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_multi_t1(
        &self,
        enc: &MetalComputeEncoder,
        cols: usize,
        x: &MetalBuffer,
        y0: &MetalBuffer,
        y1: &MetalBuffer,
        y2: &MetalBuffer,
        y3: &MetalBuffer,
        items: &[(&StTensorRef, u32, usize)], // (weight, dst_buf_idx 0..3, dst_col_off)
    ) {
        debug_assert!(!items.is_empty() && items.len() <= 6);
        let zero = NcMultiSlot {
            w_off: 0,
            w_shard: 0,
            rows: 0,
            row_base: 0,
            dst_buf: 0,
            dst_col_off: 0,
            _pad: 0,
        };
        let mut slots = [zero; 6];
        let mut row_base = 0u32;
        for (i, &(w, dst_buf, dst_col_off)) in items.iter().enumerate() {
            let rows = w.shape[0] as u32;
            slots[i] = NcMultiSlot {
                w_off: w.offset as u64,
                w_shard: w.shard as u32,
                rows,
                row_base,
                dst_buf,
                dst_col_off: dst_col_off as u32,
                _pad: 0,
            };
            row_base += (rows + 7) & !7;
        }
        let p = NcMultiMatvecParams {
            cols: cols as u32,
            n_slots: items.len() as u32,
            _pad0: 0,
            _pad1: 0,
            slots,
        };
        let s0 = self.shard_buf(0);
        let s1 = self.shard_buf(1.min(self.shard_bufs.len() - 1) as u16);
        let s2 = self.shard_buf(2.min(self.shard_bufs.len() - 1) as u16);
        let s3 = self.shard_buf(3.min(self.shard_bufs.len() - 1) as u16);
        enc.set_pipeline(&self.p_bf16_matvec_multi);
        enc.set_buffer(s0, 0, 0);
        enc.set_buffer(s1, 0, 1);
        enc.set_buffer(s2, 0, 2);
        enc.set_buffer(s3, 0, 3);
        enc.set_buffer(x, 0, 4);
        enc.set_buffer(y0, 0, 5);
        enc.set_buffer(y1, 0, 6);
        enc.set_buffer(y2, 0, 7);
        enc.set_buffer(y3, 0, 8);
        enc.set_bytes(&p, 9);
        enc.dispatch_threadgroups(MtlSize::new((row_base / 8) as usize, 1, 1), MtlSize::new(128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_batch(
        &self,
        enc: &MetalComputeEncoder,
        w: &StTensorRef,
        x_f32: &MetalBuffer,
        x_half: &MetalBuffer,
        x_half_ready: bool,
        y: &MetalBuffer,
        t: usize,
        out_stride: usize,
        out_col_off: usize,
        add_res: bool,
        clamp_relu2: f32,
    ) {
        let rows = w.shape[0] as u32;
        let cols = w.shape[1] as u32;
        if let Some(ref p_m4) = self.p_bf16_gemm_m4 {
            if t >= 8 && rows >= 32 && cols >= 64 {
                if !x_half_ready {
                    let n = (t * cols as usize) as u32;
                    enc.set_pipeline(&self.p_f32_to_f16);
                    enc.set_buffer(x_f32, 0, 0);
                    enc.set_buffer(x_half, 0, 1);
                    enc.set_bytes(&n, 2);
                    enc.dispatch_threads(MtlSize::new(n as usize, 1, 1), MtlSize::new(256, 1, 1));
                }
                let pm = NcM4GemmParams {
                    w_off: w.offset as u64,
                    rows,
                    cols,
                    t: t as u32,
                    out_stride: out_stride as u32,
                    out_col_off: out_col_off as u32,
                    add_res: add_res as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                enc.set_pipeline(p_m4);
                enc.set_buffer(self.shard_buf(w.shard), 0, 0);
                enc.set_buffer(x_half, 0, 1);
                enc.set_buffer(y, 0, 2);
                enc.set_bytes(&pm, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new((t + 63) / 64, ((rows as usize) + 31) / 32, 1),
                    MtlSize::new(128, 1, 1),
                );
                if clamp_relu2 > 0.0 {
                    debug_assert_eq!(out_stride, rows as usize);
                    debug_assert_eq!(out_col_off, 0);
                    let act = NcActParams {
                        n: (t * rows as usize) as u32,
                        clamp_scale: clamp_relu2,
                    };
                    enc.set_pipeline(&self.p_clamped_relu2);
                    enc.set_buffer(y, 0, 0);
                    enc.set_bytes(&act, 1);
                    enc.dispatch_threads(
                        MtlSize::new(act.n as usize, 1, 1),
                        MtlSize::new(256, 1, 1),
                    );
                }
                return;
            }
        }
        let p = NcLinearParams {
            w_off: w.offset as u64,
            rows,
            cols,
            t: t as u32,
            out_stride: out_stride as u32,
            out_col_off: out_col_off as u32,
            add_res: add_res as u32,
            clamp_relu2,
            _pad: 0,
        };
        enc.set_pipeline(&self.p_bf16_gemm);
        enc.set_buffer(self.shard_buf(w.shard), 0, 0);
        enc.set_buffer(x_f32, 0, 1);
        enc.set_buffer(y, 0, 2);
        enc.set_bytes(&p, 3);
        enc.dispatch_threadgroups(
            MtlSize::new(((rows + 3) / 4) as usize, (t + 3) / 4, 1),
            MtlSize::new(128, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_wide_op(
        &self,
        enc: &MetalComputeEncoder,
        streams: &MetalBuffer,
        update: &MetalBuffer,
        extra_upd: &MetalBuffer,
        write_conn: Option<&GpuWideConn>,
        has_extra_upd: bool,
        read1: Option<(usize, usize, &MetalBuffer)>,
        read2: Option<(usize, usize, &MetalBuffer)>,
        t: usize,
    ) {
        let c = &self.cfg;
        let (do_write, w_off, r_off) = match write_conn {
            Some(wc) => (1u32, wc.write_off, wc.ret_off),
            None => (0u32, 0usize, 0usize),
        };
        let num_reads = if read2.is_some() {
            2u32
        } else if read1.is_some() {
            1u32
        } else {
            0u32
        };
        let (rd1_off, nw1_off, out1) = read1.unwrap_or((0, 0, update));
        let (rd2_off, nw2_off, out2) = read2.unwrap_or((0, 0, update));
        // The edit kernel consumes the optional shared branch along with the routed one.
        let mut has_extra_upd = has_extra_upd;
        if let Some(edit) = write_conn.and_then(|wc| wc.edit.as_ref()) {
            edit.encode(enc, update, has_extra_upd.then_some(extra_upd), t);
            has_extra_upd = false;
        }
        let p = NcWideParams {
            dim: c.dim as u32,
            num_streams: c.num_residual_streams as u32,
            t: t as u32,
            eps: c.norm_eps,
            max_forget: c.wide_residual_max_forget,
            do_write,
            has_extra_upd: has_extra_upd as u32,
            num_reads,
        };
        enc.set_pipeline(&self.p_wide);
        enc.set_buffer(streams, 0, 0);
        enc.set_buffer(update, 0, 1);
        enc.set_buffer(extra_upd, 0, 2);
        enc.set_buffer(&self.params_buf, w_off, 3);
        enc.set_buffer(&self.params_buf, r_off, 4);
        enc.set_buffer(&self.params_buf, rd1_off, 5);
        enc.set_buffer(&self.params_buf, nw1_off, 6);
        enc.set_buffer(out1, 0, 7);
        enc.set_buffer(&self.params_buf, rd2_off, 8);
        enc.set_buffer(&self.params_buf, nw2_off, 9);
        enc.set_buffer(out2, 0, 10);
        enc.set_bytes(&p, 11);
        enc.dispatch_threadgroups(MtlSize::new(t, 1, 1), MtlSize::new(256, 1, 1));
    }

    fn encode_mxfp4_moe_steps(
        &self,
        enc: &MetalComputeEncoder,
        moe: &GpuMoeFfn,
        top_ids: &MetalBuffer,
        top_weights: &MetalBuffer,
        latent: &MetalBuffer,
        exp_h: &MetalBuffer,
        exp_out: &MetalBuffer,
        t: usize,
    ) {
        let c = &self.cfg;
        let s0 = self.shard_buf(0);
        let s1 = self.shard_buf(1);
        let s2 = self.shard_buf(2);
        let s3 = self.shard_buf(3);

        // w1 + clamped_relu2
        let pw1 = NcMoeMxfp4Params {
            rows: c.expert_hidden_dim as u32,
            cols: c.expert_latent_dim as u32,
            top_k: c.num_experts_per_tok as u32,
            t: t as u32,
            is_w2: 0,
            clamp_scale: c.clamp_scale,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_pipeline(&self.p_moe_mxfp4);
        enc.set_buffer(s0, 0, 0);
        enc.set_buffer(s1, 0, 1);
        enc.set_buffer(s2, 0, 2);
        enc.set_buffer(s3, 0, 3);
        enc.set_buffer(&self.expert_descs_buf, moe.expert_descs_off, 4);
        enc.set_buffer(top_ids, 0, 5);
        enc.set_buffer(latent, 0, 6);
        enc.set_buffer(exp_h, 0, 7);
        enc.set_bytes(&pw1, 8);
        enc.dispatch_threadgroups(
            MtlSize::new((c.expert_hidden_dim + 7) / 8, c.num_experts_per_tok, t),
            MtlSize::new(128, 1, 1),
        );

        // w2
        let pw2 = NcMoeMxfp4Params {
            rows: c.expert_latent_dim as u32,
            cols: c.expert_hidden_dim as u32,
            top_k: c.num_experts_per_tok as u32,
            t: t as u32,
            is_w2: 1,
            clamp_scale: c.clamp_scale,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_buffer(exp_h, 0, 6);
        enc.set_buffer(exp_out, 0, 7);
        enc.set_bytes(&pw2, 8);
        enc.dispatch_threadgroups(
            MtlSize::new((c.expert_latent_dim + 7) / 8, c.num_experts_per_tok, t),
            MtlSize::new(128, 1, 1),
        );

        // Weighted sum across top_k + routed_expert_norm RMSNorm -> latent
        let pr = NcMoeReduceParams {
            latent_dim: c.expert_latent_dim as u32,
            top_k: c.num_experts_per_tok as u32,
            t: t as u32,
            eps: c.norm_eps,
        };
        enc.set_pipeline(&self.p_moe_reduce);
        enc.set_buffer(exp_out, 0, 0);
        enc.set_buffer(top_weights, 0, 1);
        enc.set_buffer(&self.params_buf, moe.routed_norm_off, 2);
        enc.set_buffer(latent, 0, 3);
        enc.set_bytes(&pr, 4);
        enc.dispatch_threadgroups(MtlSize::new(t, 1, 1), MtlSize::new(256, 1, 1));
    }

    // ========================================================================
    // Full Decode Step (T = 1)
    // ========================================================================

    fn encode_decode_t1(
        &self,
        enc: &MetalComputeEncoder,
        st: &NemoChonkMetalState,
        tok_buf: &MetalBuffer,
        tok_slot: usize,
        use_slot: bool,
        pos: usize,
        compute_logits: bool,
    ) {
        let c = &self.cfg;
        let conv_dim = c.gdp_conv_dim();
        let conv_hist = c.gdp_conv_kernel.saturating_sub(1);
        let q_dim = c.gdp_q_dim();
        let k_dim = c.gdp_k_dim();
        let seq_len = pos + 1;

        // 1. Embedding -> 3-stream wide residual init
        let ep = NcEmbedParams {
            emb_off: self.tok_embeddings.offset as u64,
            dim: c.dim as u32,
            vocab_size: c.vocab_size as u32,
            num_streams: c.num_residual_streams as u32,
            t: 1,
            tok_slot: tok_slot as u32,
            use_slot: use_slot as u32,
            dtype: if self.tok_embeddings.dtype == StDtype::BF16 { 0 } else { 1 },
            _pad: 0,
        };
        enc.set_pipeline(&self.p_embed);
        enc.set_buffer(self.shard_buf(self.tok_embeddings.shard), 0, 0);
        enc.set_buffer(tok_buf, 0, 1);
        enc.set_buffer(&st.streams, 0, 2);
        enc.set_bytes(&ep, 3);
        enc.dispatch_threads(MtlSize::new(c.dim, 1, 1), MtlSize::new(256.min(c.dim), 1, 1));

        // Initial read for block 0
        if let Some(b0) = self.blocks.first() {
            let r2 = match &b0.ffn {
                GpuFfn::MoE(m) => Some((m.shortcut_read_off, m.shortcut_norm_off, &st.x_shortcut)),
                _ => None,
            };
            self.encode_wide_op(
                enc,
                &st.streams,
                &st.mixer_out,
                &st.mixer_out,
                None,
                false,
                Some((b0.attn_conn.read_off, b0.attn_norm_off, &st.x_norm)),
                r2,
                1,
            );
        }

        // 2. All 40 decoder blocks
        for (bi, blk) in self.blocks.iter().enumerate() {
            // Mixer
            match &blk.mixer {
                GpuMixer::Gdp(gdp) => {
                    self.encode_linear_multi_t1(
                        enc,
                        c.dim,
                        &st.x_norm,
                        &st.gdp_qkv,
                        &st.gdp_gate,
                        &st.gdp_decay,
                        &st.gdp_beta,
                        &[
                            (&gdp.wq, 0, 0),
                            (&gdp.wk, 0, q_dim),
                            (&gdp.wv, 0, q_dim + k_dim),
                            (&gdp.wo_gate, 1, 0),
                            (&gdp.w_decay, 2, 0),
                            (&gdp.w_beta, 3, 0),
                        ],
                    );

                    let conv_state_off = blk.mixer_slot * conv_dim * conv_hist * 4;
                    let cp = NcGdpConvParams {
                        conv_dim: conv_dim as u32,
                        kernel_size: c.gdp_conv_kernel as u32,
                        t: 1,
                        _pad: 0,
                    };
                    enc.set_pipeline(&self.p_gdp_conv);
                    enc.set_buffer(&st.gdp_qkv, 0, 0);
                    enc.set_buffer(&st.gdp_conv_state, conv_state_off, 1);
                    enc.set_buffer(&self.params_buf, gdp.conv_w_off, 2);
                    enc.set_bytes(&cp, 3);
                    enc.dispatch_threads(MtlSize::new(conv_dim, 1, 1), MtlSize::new(256, 1, 1));

                    let ssm_off = blk.mixer_slot * c.gdp_n_v_heads * c.gdp_v_head_dim * c.gdp_qk_head_dim * 4;
                    let v_tile = 16usize.min(c.gdp_v_head_dim);
                    let sp = NcGdpStepParams {
                        n_heads: c.gdp_n_v_heads as u32,
                        dk: c.gdp_qk_head_dim as u32,
                        dv: c.gdp_v_head_dim as u32,
                        num_householder: c.gdp_num_householder as u32,
                        q_dim: q_dim as u32,
                        k_dim: k_dim as u32,
                        conv_dim: conv_dim as u32,
                        t: 1,
                        v_tile_size: v_tile as u32,
                        has_lower_bound: c.gdp_decay_lower_bound.is_some() as u32,
                        lower_bound: c.gdp_decay_lower_bound.unwrap_or(0.0),
                        _pad: 0.0,
                    };
                    enc.set_pipeline(&self.p_gdp_rec);
                    enc.set_buffer(&st.gdp_qkv, 0, 0);
                    enc.set_buffer(&st.gdp_decay, 0, 1);
                    enc.set_buffer(&st.gdp_beta, 0, 2);
                    enc.set_buffer(&self.params_buf, gdp.a_log_off, 3);
                    enc.set_buffer(&self.params_buf, gdp.dt_bias_off, 4);
                    enc.set_buffer(&st.gdp_ssm_state, ssm_off, 5);
                    enc.set_buffer(&st.gdp_o, 0, 6);
                    enc.set_bytes(&sp, 7);
                    enc.dispatch_threadgroups(
                        MtlSize::new(c.gdp_n_v_heads, (c.gdp_v_head_dim + v_tile - 1) / v_tile, 1),
                        MtlSize::new(128, 1, 1),
                    );

                    let np = NcGdpNormParams {
                        n_heads: c.gdp_n_v_heads as u32,
                        dv: c.gdp_v_head_dim as u32,
                        t: 1,
                        eps: c.norm_eps,
                    };
                    enc.set_pipeline(&self.p_gdp_onorm);
                    enc.set_buffer(&st.gdp_o, 0, 0);
                    enc.set_buffer(&st.gdp_gate, 0, 1);
                    enc.set_buffer(&self.params_buf, gdp.o_norm_off, 2);
                    enc.set_bytes(&np, 3);
                    enc.dispatch_threadgroups(MtlSize::new(c.gdp_n_v_heads, 1, 1), MtlSize::new(64, 1, 1));

                    self.encode_linear_t1(enc, &gdp.wo, &st.gdp_o, &st.mixer_out, 0, false, 0.0);
                }
                GpuMixer::Dsa(dsa) => {
                    if let Some(ref idx) = dsa.indexer {
                        self.encode_linear_multi_t1(
                            enc,
                            c.dim,
                            &st.x_norm,
                            &st.dsa_q,
                            &st.dsa_k,
                            &st.dsa_v,
                            &st.idx_k,
                            &[
                                (&dsa.wq, 0, 0),
                                (&dsa.wk, 1, 0),
                                (&dsa.wv, 2, 0),
                                (&idx.wk, 3, 0),
                            ],
                        );
                    } else {
                        self.encode_linear_multi_t1(
                            enc,
                            c.dim,
                            &st.x_norm,
                            &st.dsa_q,
                            &st.dsa_k,
                            &st.dsa_v,
                            &st.dsa_v,
                            &[(&dsa.wq, 0, 0), (&dsa.wk, 1, 0), (&dsa.wv, 2, 0)],
                        );
                    }

                    let kv_layer_off = blk.mixer_slot * c.max_seq_len * c.head_dim * 2;
                    let kwp = NcDsaKvWriteParams {
                        head_dim: c.head_dim as u32,
                        pos_start: pos as u32,
                        t: 1,
                        _pad: 0,
                    };
                    enc.set_pipeline(&self.p_dsa_kv_write);
                    enc.set_buffer(&st.dsa_k, 0, 0);
                    enc.set_buffer(&st.dsa_v, 0, 1);
                    enc.set_buffer(&st.dsa_k_cache, kv_layer_off, 2);
                    enc.set_buffer(&st.dsa_v_cache, kv_layer_off, 3);
                    enc.set_bytes(&kwp, 4);
                    enc.dispatch_threads(MtlSize::new(c.head_dim, 1, 1), MtlSize::new(c.head_dim.min(256), 1, 1));

                    if let Some(ref idx) = dsa.indexer {
                        let idx_layer_off = blk.mixer_slot * c.max_seq_len * c.dsa_head_dim * 2;
                        let lnp_k = NcLayerNormParams {
                            dim: c.dsa_head_dim as u32,
                            t: 1,
                            out_row_offset: pos as u32,
                            out_f16: 1,
                            eps: c.dsa_norm_eps,
                            _pad: 0,
                        };
                        enc.set_pipeline(&self.p_layernorm);
                        enc.set_buffer(&st.idx_k, 0, 0);
                        enc.set_buffer(&self.params_buf, idx.k_norm_w_off, 1);
                        enc.set_buffer(&self.params_buf, idx.k_norm_b_off, 2);
                        enc.set_buffer(&st.dsa_idx_k_cache, idx_layer_off, 3);
                        enc.set_bytes(&lnp_k, 4);
                        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));

                        if seq_len > c.dsa_topk {
                            let lnp_q = NcLayerNormParams {
                                dim: c.dim as u32,
                                t: 1,
                                out_row_offset: 0,
                                out_f16: 0,
                                eps: c.dsa_norm_eps,
                                _pad: 0,
                            };
                            enc.set_pipeline(&self.p_layernorm);
                            enc.set_buffer(&st.x_norm, 0, 0);
                            enc.set_buffer(&self.params_buf, idx.q_norm_w_off, 1);
                            enc.set_buffer(&self.params_buf, idx.q_norm_b_off, 2);
                            enc.set_buffer(&st.idx_q_in, 0, 3);
                            enc.set_bytes(&lnp_q, 4);
                            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));

                            self.encode_linear_t1(enc, &idx.wq_b, &st.idx_q_in, &st.idx_q, 0, false, 0.0);
                            self.encode_linear_t1(enc, &idx.weights_proj, &st.x_norm, &st.idx_w, 0, false, 0.0);

                            let scp = NcIndexerScoreParams {
                                dsa_n_heads: c.dsa_n_heads as u32,
                                dsa_head_dim: c.dsa_head_dim as u32,
                                pos_start: pos as u32,
                                t: 1,
                                max_keys: seq_len as u32,
                                w_scale: (c.dsa_head_dim as f32).powf(-0.5)
                                    * (c.dsa_n_heads as f32).powf(-0.5),
                                _pad0: 0,
                                _pad1: 0,
                            };
                            enc.set_pipeline(&self.p_idx_scores);
                            enc.set_buffer(&st.idx_q, 0, 0);
                            enc.set_buffer(&st.idx_w, 0, 1);
                            enc.set_buffer(&st.dsa_idx_k_cache, idx_layer_off, 2);
                            enc.set_buffer(&st.idx_scores, 0, 3);
                            enc.set_bytes(&scp, 4);
                            enc.dispatch_threadgroups(
                                MtlSize::new((seq_len + 3) / 4, 1, 1),
                                MtlSize::new(128, 1, 1),
                            );

                            let tkp = NcTopkParams {
                                pos_start: pos as u32,
                                t: 1,
                                max_keys: seq_len as u32,
                                topk: c.dsa_topk as u32,
                            };
                            enc.set_pipeline(&self.p_idx_topk);
                            enc.set_buffer(&st.idx_scores, 0, 0);
                            enc.set_buffer(&st.idx_topk, 0, 1);
                            enc.set_bytes(&tkp, 2);
                            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
                        }
                    }

                    // Split-K flash-decoding MQA attention
                    let eff_len = seq_len.min(c.dsa_topk);
                    if eff_len >= 64 {
                        let spp = NcDsaSplitParams {
                            n_heads: c.n_heads as u32,
                            head_dim: c.head_dim as u32,
                            seq_len: seq_len as u32,
                            dsa_topk: c.dsa_topk as u32,
                            n_splits: DSA_DECODE_SPLITS as u32,
                            scale: (c.head_dim as f32).powf(-0.5),
                            _pad0: 0,
                            _pad1: 0,
                        };
                        enc.set_pipeline(&self.p_dsa_split);
                        enc.set_buffer(&st.dsa_q, 0, 0);
                        enc.set_buffer(&st.dsa_k_cache, kv_layer_off, 1);
                        enc.set_buffer(&st.dsa_v_cache, kv_layer_off, 2);
                        enc.set_buffer(&st.idx_topk, 0, 3);
                        enc.set_buffer(&st.dsa_part_o, 0, 4);
                        enc.set_buffer(&st.dsa_part_m, 0, 5);
                        enc.set_buffer(&st.dsa_part_l, 0, 6);
                        enc.set_bytes(&spp, 7);
                        enc.dispatch_threadgroups(
                            MtlSize::new(c.n_heads, DSA_DECODE_SPLITS, 1),
                            MtlSize::new(256, 1, 1),
                        );

                        enc.set_pipeline(&self.p_dsa_merge);
                        enc.set_buffer(&st.dsa_part_o, 0, 0);
                        enc.set_buffer(&st.dsa_part_m, 0, 1);
                        enc.set_buffer(&st.dsa_part_l, 0, 2);
                        enc.set_buffer(&st.dsa_o, 0, 3);
                        enc.set_bytes(&spp, 4);
                        enc.dispatch_threadgroups(MtlSize::new(c.n_heads, 1, 1), MtlSize::new(256, 1, 1));
                    } else {
                        let ap = NcDsaAttnParams {
                            n_heads: c.n_heads as u32,
                            head_dim: c.head_dim as u32,
                            pos_start: pos as u32,
                            t: 1,
                            dsa_topk: c.dsa_topk as u32,
                            scale: (c.head_dim as f32).powf(-0.5),
                            _pad0: 0,
                            _pad1: 0,
                        };
                        enc.set_pipeline(&self.p_dsa_attn);
                        enc.set_buffer(&st.dsa_q, 0, 0);
                        enc.set_buffer(&st.dsa_k_cache, kv_layer_off, 1);
                        enc.set_buffer(&st.dsa_v_cache, kv_layer_off, 2);
                        enc.set_buffer(&st.idx_topk, 0, 3);
                        enc.set_buffer(&st.dsa_o, 0, 4);
                        enc.set_bytes(&ap, 5);
                        enc.dispatch_threadgroups(MtlSize::new(c.n_heads, 1, 1), MtlSize::new(256, 1, 1));
                    }

                    self.encode_linear_t1(enc, &dsa.wo, &st.dsa_o, &st.mixer_out, 0, false, 0.0);
                }
            }

            // Determine next block's reads (or final readout on last block).
            let next_reads: (Option<(usize, usize, &MetalBuffer)>, Option<(usize, usize, &MetalBuffer)>) =
                if bi + 1 < self.blocks.len() {
                    let nb = &self.blocks[bi + 1];
                    let r1 = Some((nb.attn_conn.read_off, nb.attn_norm_off, &st.x_norm));
                    let r2 = match &nb.ffn {
                        GpuFfn::MoE(m) => Some((m.shortcut_read_off, m.shortcut_norm_off, &st.x_shortcut)),
                        _ => None,
                    };
                    (r1, r2)
                } else if compute_logits {
                    (Some((self.wide_readout_off, self.final_norm_off, &st.x_norm)), None)
                } else {
                    (None, None)
                };

            // FFN or direct mixer-to-next-block write+read fusion
            match &blk.ffn {
                GpuFfn::None => {
                    self.encode_wide_op(
                        enc,
                        &st.streams,
                        &st.mixer_out,
                        &st.mixer_out,
                        Some(&blk.attn_conn),
                        false,
                        next_reads.0,
                        next_reads.1,
                        1,
                    );
                }
                GpuFfn::Dense(dense) => {
                    let fc = blk.ffn_conn.as_ref().unwrap();
                    let fnw = blk.ffn_norm_off.unwrap();
                    // Write mixer update & read FFN input
                    self.encode_wide_op(
                        enc,
                        &st.streams,
                        &st.mixer_out,
                        &st.mixer_out,
                        Some(&blk.attn_conn),
                        false,
                        Some((fc.read_off, fnw, &st.x_norm)),
                        None,
                        1,
                    );
                    self.encode_linear_t1(enc, &dense.w1, &st.x_norm, &st.ffn_h, 0, false, c.clamp_scale);
                    self.encode_linear_t1(enc, &dense.w2, &st.ffn_h, &st.ffn_out, 0, false, 0.0);
                    // Write FFN update & read next block's inputs
                    self.encode_wide_op(
                        enc,
                        &st.streams,
                        &st.ffn_out,
                        &st.ffn_out,
                        Some(fc),
                        false,
                        next_reads.0,
                        next_reads.1,
                        1,
                    );
                }
                GpuFfn::MoE(moe) => {
                    let fc = blk.ffn_conn.as_ref().unwrap();
                    let fnw = blk.ffn_norm_off.unwrap();
                    // Write mixer update & read POST-mixer shared-expert input (`x_shortcut` stays untouched!)
                    self.encode_wide_op(
                        enc,
                        &st.streams,
                        &st.mixer_out,
                        &st.mixer_out,
                        Some(&blk.attn_conn),
                        false,
                        Some((fc.read_off, fnw, &st.x_norm)),
                        None,
                        1,
                    );

                    // Shared expert (BF16)
                    self.encode_linear_t1(enc, &moe.shared_w1, &st.x_norm, &st.moe_shared_h, 0, false, c.clamp_scale);
                    self.encode_linear_t1(enc, &moe.shared_w2, &st.moe_shared_h, &st.moe_shared_out, 0, false, 0.0);

                    // Routed experts (fused gate + down_proj on shortcut input -> top-10 MXFP4 -> norm -> up_proj)
                    self.encode_linear_multi_t1(
                        enc,
                        c.dim,
                        &st.x_shortcut,
                        &st.moe_logits,
                        &st.moe_latent,
                        &st.moe_latent,
                        &st.moe_latent,
                        &[(&moe.gate, 0, 0), (&moe.routed_down, 1, 0)],
                    );

                    let rp = NcRouterParams {
                        num_experts: c.num_experts as u32,
                        top_k: c.num_experts_per_tok as u32,
                        t: 1,
                        routed_scale: c.routed_scale,
                    };
                    enc.set_pipeline(&self.p_moe_router);
                    enc.set_buffer(&st.moe_logits, 0, 0);
                    enc.set_buffer(&self.params_buf, moe.router_biases_off, 1);
                    enc.set_buffer(&st.moe_top_ids, 0, 2);
                    enc.set_buffer(&st.moe_top_weights, 0, 3);
                    enc.set_bytes(&rp, 4);
                    enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

                    self.encode_mxfp4_moe_steps(
                        enc,
                        moe,
                        &st.moe_top_ids,
                        &st.moe_top_weights,
                        &st.moe_latent,
                        &st.moe_exp_h,
                        &st.moe_exp_out,
                        1,
                    );

                    self.encode_linear_t1(enc, &moe.routed_up, &st.moe_latent, &st.moe_routed_up, 0, false, 0.0);

                    // Fused write (routed_up + shared_out) & next block read
                    self.encode_wide_op(
                        enc,
                        &st.streams,
                        &st.moe_routed_up,
                        &st.moe_shared_out,
                        Some(fc),
                        true,
                        next_reads.0,
                        next_reads.1,
                        1,
                    );
                }
            }
        }

        if compute_logits {
            self.encode_linear_t1(enc, &self.output_weight, &st.x_norm, &st.logits_buf, 0, false, 0.0);
        }
    }

    // ========================================================================
    // Batched Prefill Chunk (1 <= T <= PREFILL_CHUNK)
    // ========================================================================

    fn encode_prefill_chunk(
        &self,
        enc: &MetalComputeEncoder,
        st: &NemoChonkMetalState,
        pf: &PrefillScratch,
        t: usize,
        pos_start: usize,
        compute_last_logits: bool,
    ) {
        let c = &self.cfg;
        let conv_dim = c.gdp_conv_dim();
        let conv_hist = c.gdp_conv_kernel.saturating_sub(1);
        let q_dim = c.gdp_q_dim();
        let k_dim = c.gdp_k_dim();
        let max_keys = pos_start + t;

        // 1. Embedding -> 3-stream wide residual init
        let ep = NcEmbedParams {
            emb_off: self.tok_embeddings.offset as u64,
            dim: c.dim as u32,
            vocab_size: c.vocab_size as u32,
            num_streams: c.num_residual_streams as u32,
            t: t as u32,
            tok_slot: 0,
            use_slot: 0,
            dtype: if self.tok_embeddings.dtype == StDtype::BF16 { 0 } else { 1 },
            _pad: 0,
        };
        enc.set_pipeline(&self.p_embed);
        enc.set_buffer(self.shard_buf(self.tok_embeddings.shard), 0, 0);
        enc.set_buffer(&st.tok_input_buf, 0, 1);
        enc.set_buffer(&pf.streams, 0, 2);
        enc.set_bytes(&ep, 3);
        enc.dispatch_threads(MtlSize::new(c.dim, t, 1), MtlSize::new(256.min(c.dim), 1, 1));

        // Initial read for block 0
        if let Some(b0) = self.blocks.first() {
            let r2 = match &b0.ffn {
                GpuFfn::MoE(m) => Some((m.shortcut_read_off, m.shortcut_norm_off, &pf.x_shortcut)),
                _ => None,
            };
            self.encode_wide_op(
                enc,
                &pf.streams,
                &pf.mixer_out,
                &pf.mixer_out,
                None,
                false,
                Some((b0.attn_conn.read_off, b0.attn_norm_off, &pf.x_norm)),
                r2,
                t,
            );
        }

        // 2. All 40 decoder blocks
        for (bi, blk) in self.blocks.iter().enumerate() {
            match &blk.mixer {
                GpuMixer::Gdp(gdp) => {
                    // Convert x_norm -> x_half ONCE for all 6 GDP input projections!
                    let x_ready = self.p_bf16_gemm_m4.is_some() && t >= 8;
                    if x_ready {
                        let n = (t * c.dim) as u32;
                        enc.set_pipeline(&self.p_f32_to_f16);
                        enc.set_buffer(&pf.x_norm, 0, 0);
                        enc.set_buffer(&pf.x_half, 0, 1);
                        enc.set_bytes(&n, 2);
                        enc.dispatch_threads(MtlSize::new(n as usize, 1, 1), MtlSize::new(256, 1, 1));
                    }
                    self.encode_linear_batch(enc, &gdp.wq, &pf.x_norm, &pf.x_half, x_ready, &pf.gdp_qkv, t, conv_dim, 0, false, 0.0);
                    self.encode_linear_batch(enc, &gdp.wk, &pf.x_norm, &pf.x_half, x_ready, &pf.gdp_qkv, t, conv_dim, q_dim, false, 0.0);
                    self.encode_linear_batch(enc, &gdp.wv, &pf.x_norm, &pf.x_half, x_ready, &pf.gdp_qkv, t, conv_dim, q_dim + k_dim, false, 0.0);
                    self.encode_linear_batch(enc, &gdp.wo_gate, &pf.x_norm, &pf.x_half, x_ready, &pf.gdp_gate, t, c.gdp_out_dim(), 0, false, 0.0);
                    self.encode_linear_batch(enc, &gdp.w_decay, &pf.x_norm, &pf.x_half, x_ready, &pf.gdp_decay, t, c.gdp_n_v_heads, 0, false, 0.0);
                    self.encode_linear_batch(enc, &gdp.w_beta, &pf.x_norm, &pf.x_half, x_ready, &pf.gdp_beta, t, c.gdp_n_v_heads * c.gdp_num_householder, 0, false, 0.0);

                    let conv_state_off = blk.mixer_slot * conv_dim * conv_hist * 4;
                    let cp = NcGdpConvParams {
                        conv_dim: conv_dim as u32,
                        kernel_size: c.gdp_conv_kernel as u32,
                        t: t as u32,
                        _pad: 0,
                    };
                    enc.set_pipeline(&self.p_gdp_conv);
                    enc.set_buffer(&pf.gdp_qkv, 0, 0);
                    enc.set_buffer(&st.gdp_conv_state, conv_state_off, 1);
                    enc.set_buffer(&self.params_buf, gdp.conv_w_off, 2);
                    enc.set_bytes(&cp, 3);
                    enc.dispatch_threads(MtlSize::new(conv_dim, 1, 1), MtlSize::new(256, 1, 1));

                    let ssm_off = blk.mixer_slot * c.gdp_n_v_heads * c.gdp_v_head_dim * c.gdp_qk_head_dim * 4;
                    let v_tile = 16usize.min(c.gdp_v_head_dim);
                    let sp = NcGdpStepParams {
                        n_heads: c.gdp_n_v_heads as u32,
                        dk: c.gdp_qk_head_dim as u32,
                        dv: c.gdp_v_head_dim as u32,
                        num_householder: c.gdp_num_householder as u32,
                        q_dim: q_dim as u32,
                        k_dim: k_dim as u32,
                        conv_dim: conv_dim as u32,
                        t: t as u32,
                        v_tile_size: v_tile as u32,
                        has_lower_bound: c.gdp_decay_lower_bound.is_some() as u32,
                        lower_bound: c.gdp_decay_lower_bound.unwrap_or(0.0),
                        _pad: 0.0,
                    };
                    enc.set_pipeline(&self.p_gdp_rec);
                    enc.set_buffer(&pf.gdp_qkv, 0, 0);
                    enc.set_buffer(&pf.gdp_decay, 0, 1);
                    enc.set_buffer(&pf.gdp_beta, 0, 2);
                    enc.set_buffer(&self.params_buf, gdp.a_log_off, 3);
                    enc.set_buffer(&self.params_buf, gdp.dt_bias_off, 4);
                    enc.set_buffer(&st.gdp_ssm_state, ssm_off, 5);
                    enc.set_buffer(&pf.gdp_o, 0, 6);
                    enc.set_bytes(&sp, 7);
                    enc.dispatch_threadgroups(
                        MtlSize::new(c.gdp_n_v_heads, (c.gdp_v_head_dim + v_tile - 1) / v_tile, 1),
                        MtlSize::new(128, 1, 1),
                    );

                    let np = NcGdpNormParams {
                        n_heads: c.gdp_n_v_heads as u32,
                        dv: c.gdp_v_head_dim as u32,
                        t: t as u32,
                        eps: c.norm_eps,
                    };
                    enc.set_pipeline(&self.p_gdp_onorm);
                    enc.set_buffer(&pf.gdp_o, 0, 0);
                    enc.set_buffer(&pf.gdp_gate, 0, 1);
                    enc.set_buffer(&self.params_buf, gdp.o_norm_off, 2);
                    enc.set_bytes(&np, 3);
                    enc.dispatch_threadgroups(MtlSize::new(c.gdp_n_v_heads, t, 1), MtlSize::new(64, 1, 1));

                    self.encode_linear_batch(enc, &gdp.wo, &pf.gdp_o, &pf.x_half, false, &pf.mixer_out, t, c.dim, 0, false, 0.0);
                }
                GpuMixer::Dsa(dsa) => {
                    let x_ready = self.p_bf16_gemm_m4.is_some() && t >= 8;
                    if x_ready {
                        let n = (t * c.dim) as u32;
                        enc.set_pipeline(&self.p_f32_to_f16);
                        enc.set_buffer(&pf.x_norm, 0, 0);
                        enc.set_buffer(&pf.x_half, 0, 1);
                        enc.set_bytes(&n, 2);
                        enc.dispatch_threads(MtlSize::new(n as usize, 1, 1), MtlSize::new(256, 1, 1));
                    }
                    self.encode_linear_batch(enc, &dsa.wq, &pf.x_norm, &pf.x_half, x_ready, &pf.dsa_q, t, c.n_heads * c.head_dim, 0, false, 0.0);
                    self.encode_linear_batch(enc, &dsa.wk, &pf.x_norm, &pf.x_half, x_ready, &pf.dsa_k, t, c.head_dim, 0, false, 0.0);
                    self.encode_linear_batch(enc, &dsa.wv, &pf.x_norm, &pf.x_half, x_ready, &pf.dsa_v, t, c.head_dim, 0, false, 0.0);

                    let kv_layer_off = blk.mixer_slot * c.max_seq_len * c.head_dim * 2;
                    let kwp = NcDsaKvWriteParams {
                        head_dim: c.head_dim as u32,
                        pos_start: pos_start as u32,
                        t: t as u32,
                        _pad: 0,
                    };
                    enc.set_pipeline(&self.p_dsa_kv_write);
                    enc.set_buffer(&pf.dsa_k, 0, 0);
                    enc.set_buffer(&pf.dsa_v, 0, 1);
                    enc.set_buffer(&st.dsa_k_cache, kv_layer_off, 2);
                    enc.set_buffer(&st.dsa_v_cache, kv_layer_off, 3);
                    enc.set_bytes(&kwp, 4);
                    enc.dispatch_threads(MtlSize::new(c.head_dim, t, 1), MtlSize::new(c.head_dim.min(256), 1, 1));

                    if let Some(ref idx) = dsa.indexer {
                        let idx_layer_off = blk.mixer_slot * c.max_seq_len * c.dsa_head_dim * 2;
                        self.encode_linear_batch(enc, &idx.wk, &pf.x_norm, &pf.x_half, x_ready, &pf.idx_k, t, c.dsa_head_dim, 0, false, 0.0);
                        let lnp_k = NcLayerNormParams {
                            dim: c.dsa_head_dim as u32,
                            t: t as u32,
                            out_row_offset: pos_start as u32,
                            out_f16: 1,
                            eps: c.dsa_norm_eps,
                            _pad: 0,
                        };
                        enc.set_pipeline(&self.p_layernorm);
                        enc.set_buffer(&pf.idx_k, 0, 0);
                        enc.set_buffer(&self.params_buf, idx.k_norm_w_off, 1);
                        enc.set_buffer(&self.params_buf, idx.k_norm_b_off, 2);
                        enc.set_buffer(&st.dsa_idx_k_cache, idx_layer_off, 3);
                        enc.set_bytes(&lnp_k, 4);
                        enc.dispatch_threadgroups(MtlSize::new(t, 1, 1), MtlSize::new(128, 1, 1));

                        if max_keys > c.dsa_topk {
                            let lnp_q = NcLayerNormParams {
                                dim: c.dim as u32,
                                t: t as u32,
                                out_row_offset: 0,
                                out_f16: 0,
                                eps: c.dsa_norm_eps,
                                _pad: 0,
                            };
                            enc.set_pipeline(&self.p_layernorm);
                            enc.set_buffer(&pf.x_norm, 0, 0);
                            enc.set_buffer(&self.params_buf, idx.q_norm_w_off, 1);
                            enc.set_buffer(&self.params_buf, idx.q_norm_b_off, 2);
                            enc.set_buffer(&pf.idx_q_in, 0, 3);
                            enc.set_bytes(&lnp_q, 4);
                            enc.dispatch_threadgroups(MtlSize::new(t, 1, 1), MtlSize::new(128, 1, 1));

                            self.encode_linear_batch(enc, &idx.wq_b, &pf.idx_q_in, &pf.x_half, false, &pf.idx_q, t, c.dsa_n_heads * c.dsa_head_dim, 0, false, 0.0);
                            self.encode_linear_batch(enc, &idx.weights_proj, &pf.x_norm, &pf.x_half, false, &pf.idx_w, t, c.dsa_n_heads, 0, false, 0.0);

                            let scp = NcIndexerScoreParams {
                                dsa_n_heads: c.dsa_n_heads as u32,
                                dsa_head_dim: c.dsa_head_dim as u32,
                                pos_start: pos_start as u32,
                                t: t as u32,
                                max_keys: max_keys as u32,
                                w_scale: (c.dsa_head_dim as f32).powf(-0.5)
                                    * (c.dsa_n_heads as f32).powf(-0.5),
                                _pad0: 0,
                                _pad1: 0,
                            };
                            enc.set_pipeline(&self.p_idx_scores);
                            enc.set_buffer(&pf.idx_q, 0, 0);
                            enc.set_buffer(&pf.idx_w, 0, 1);
                            enc.set_buffer(&st.dsa_idx_k_cache, idx_layer_off, 2);
                            enc.set_buffer(&pf.idx_scores, 0, 3);
                            enc.set_bytes(&scp, 4);
                            enc.dispatch_threadgroups(
                                MtlSize::new((max_keys + 3) / 4, t, 1),
                                MtlSize::new(128, 1, 1),
                            );

                            let tkp = NcTopkParams {
                                pos_start: pos_start as u32,
                                t: t as u32,
                                max_keys: max_keys as u32,
                                topk: c.dsa_topk as u32,
                            };
                            enc.set_pipeline(&self.p_idx_topk);
                            enc.set_buffer(&pf.idx_scores, 0, 0);
                            enc.set_buffer(&pf.idx_topk, 0, 1);
                            enc.set_bytes(&tkp, 2);
                            enc.dispatch_threadgroups(MtlSize::new(t, 1, 1), MtlSize::new(256, 1, 1));
                        }
                    }

                    let ap = NcDsaAttnParams {
                        n_heads: c.n_heads as u32,
                        head_dim: c.head_dim as u32,
                        pos_start: pos_start as u32,
                        t: t as u32,
                        dsa_topk: c.dsa_topk as u32,
                        scale: (c.head_dim as f32).powf(-0.5),
                        _pad0: 0,
                        _pad1: 0,
                    };
                    enc.set_pipeline(&self.p_dsa_attn);
                    enc.set_buffer(&pf.dsa_q, 0, 0);
                    enc.set_buffer(&st.dsa_k_cache, kv_layer_off, 1);
                    enc.set_buffer(&st.dsa_v_cache, kv_layer_off, 2);
                    enc.set_buffer(&pf.idx_topk, 0, 3);
                    enc.set_buffer(&pf.dsa_o, 0, 4);
                    enc.set_bytes(&ap, 5);
                    enc.dispatch_threadgroups(MtlSize::new(c.n_heads, t, 1), MtlSize::new(256, 1, 1));

                    self.encode_linear_batch(enc, &dsa.wo, &pf.dsa_o, &pf.x_half, false, &pf.mixer_out, t, c.dim, 0, false, 0.0);
                }
            }

            let next_reads: (Option<(usize, usize, &MetalBuffer)>, Option<(usize, usize, &MetalBuffer)>) =
                if bi + 1 < self.blocks.len() {
                    let nb = &self.blocks[bi + 1];
                    let r1 = Some((nb.attn_conn.read_off, nb.attn_norm_off, &pf.x_norm));
                    let r2 = match &nb.ffn {
                        GpuFfn::MoE(m) => Some((m.shortcut_read_off, m.shortcut_norm_off, &pf.x_shortcut)),
                        _ => None,
                    };
                    (r1, r2)
                } else if compute_last_logits {
                    (Some((self.wide_readout_off, self.final_norm_off, &pf.x_norm)), None)
                } else {
                    (None, None)
                };

            match &blk.ffn {
                GpuFfn::None => {
                    self.encode_wide_op(
                        enc,
                        &pf.streams,
                        &pf.mixer_out,
                        &pf.mixer_out,
                        Some(&blk.attn_conn),
                        false,
                        next_reads.0,
                        next_reads.1,
                        t,
                    );
                }
                GpuFfn::Dense(dense) => {
                    let fc = blk.ffn_conn.as_ref().unwrap();
                    let fnw = blk.ffn_norm_off.unwrap();
                    self.encode_wide_op(
                        enc,
                        &pf.streams,
                        &pf.mixer_out,
                        &pf.mixer_out,
                        Some(&blk.attn_conn),
                        false,
                        Some((fc.read_off, fnw, &pf.x_norm)),
                        None,
                        t,
                    );
                    self.encode_linear_batch(enc, &dense.w1, &pf.x_norm, &pf.x_half, false, &pf.ffn_h, t, c.hidden_dim, 0, false, c.clamp_scale);
                    self.encode_linear_batch(enc, &dense.w2, &pf.ffn_h, &pf.x_half, false, &pf.ffn_out, t, c.dim, 0, false, 0.0);
                    self.encode_wide_op(
                        enc,
                        &pf.streams,
                        &pf.ffn_out,
                        &pf.ffn_out,
                        Some(fc),
                        false,
                        next_reads.0,
                        next_reads.1,
                        t,
                    );
                }
                GpuFfn::MoE(moe) => {
                    let fc = blk.ffn_conn.as_ref().unwrap();
                    let fnw = blk.ffn_norm_off.unwrap();
                    self.encode_wide_op(
                        enc,
                        &pf.streams,
                        &pf.mixer_out,
                        &pf.mixer_out,
                        Some(&blk.attn_conn),
                        false,
                        Some((fc.read_off, fnw, &pf.x_norm)),
                        None,
                        t,
                    );

                    // Shared expert
                    self.encode_linear_batch(enc, &moe.shared_w1, &pf.x_norm, &pf.x_half, false, &pf.moe_shared_h, t, c.expert_hidden_dim, 0, false, c.clamp_scale);
                    self.encode_linear_batch(enc, &moe.shared_w2, &pf.moe_shared_h, &pf.x_half, false, &pf.moe_shared_out, t, c.dim, 0, false, 0.0);

                    // Routed experts (shortcut)
                    let sc_ready = self.p_bf16_gemm_m4.is_some() && t >= 8;
                    if sc_ready {
                        let n = (t * c.dim) as u32;
                        enc.set_pipeline(&self.p_f32_to_f16);
                        enc.set_buffer(&pf.x_shortcut, 0, 0);
                        enc.set_buffer(&pf.x_half, 0, 1);
                        enc.set_bytes(&n, 2);
                        enc.dispatch_threads(MtlSize::new(n as usize, 1, 1), MtlSize::new(256, 1, 1));
                    }
                    self.encode_linear_batch(enc, &moe.gate, &pf.x_shortcut, &pf.x_half, sc_ready, &pf.moe_logits, t, c.num_experts, 0, false, 0.0);
                    self.encode_linear_batch(enc, &moe.routed_down, &pf.x_shortcut, &pf.x_half, sc_ready, &pf.moe_latent, t, c.expert_latent_dim, 0, false, 0.0);

                    let rp = NcRouterParams {
                        num_experts: c.num_experts as u32,
                        top_k: c.num_experts_per_tok as u32,
                        t: t as u32,
                        routed_scale: c.routed_scale,
                    };
                    enc.set_pipeline(&self.p_moe_router);
                    enc.set_buffer(&pf.moe_logits, 0, 0);
                    enc.set_buffer(&self.params_buf, moe.router_biases_off, 1);
                    enc.set_buffer(&pf.moe_top_ids, 0, 2);
                    enc.set_buffer(&pf.moe_top_weights, 0, 3);
                    enc.set_bytes(&rp, 4);
                    enc.dispatch_threadgroups(MtlSize::new(t, 1, 1), MtlSize::new(256, 1, 1));

                    self.encode_mxfp4_moe_steps(
                        enc,
                        moe,
                        &pf.moe_top_ids,
                        &pf.moe_top_weights,
                        &pf.moe_latent,
                        &pf.moe_exp_h,
                        &pf.moe_exp_out,
                        t,
                    );

                    self.encode_linear_batch(enc, &moe.routed_up, &pf.moe_latent, &pf.x_half, false, &pf.moe_routed_up, t, c.dim, 0, false, 0.0);

                    self.encode_wide_op(
                        enc,
                        &pf.streams,
                        &pf.moe_routed_up,
                        &pf.moe_shared_out,
                        Some(fc),
                        true,
                        next_reads.0,
                        next_reads.1,
                        t,
                    );
                }
            }
        }

        if compute_last_logits {
            // Only project the LAST token (row t - 1) through 262K lm_head!
            let last_x_off = (t - 1) * c.dim * 4;
            let p = NcLinearParams {
                w_off: self.output_weight.offset as u64,
                rows: self.output_weight.shape[0] as u32,
                cols: self.output_weight.shape[1] as u32,
                t: 1,
                out_stride: self.output_weight.shape[0] as u32,
                out_col_off: 0,
                add_res: 0,
                clamp_relu2: 0.0,
                _pad: 0,
            };
            enc.set_pipeline(&self.p_bf16_matvec);
            enc.set_buffer(self.shard_buf(self.output_weight.shard), 0, 0);
            enc.set_buffer(&pf.x_norm, last_x_off, 1);
            enc.set_buffer(&st.logits_buf, 0, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(
                MtlSize::new(((p.rows + 7) / 8) as usize, 1, 1),
                MtlSize::new(128, 1, 1),
            );
        }
    }

    fn encode_argmax(&self, enc: &MetalComputeEncoder, st: &NemoChonkMetalState, out_slot: usize) {
        let vocab = self.cfg.vocab_size as u32;
        let n_blocks = (vocab + 1023) / 1024;
        let p1 = NcArgmaxParams {
            n: vocab,
            out_slot: out_slot as u32,
        };
        enc.set_pipeline(&self.p_argmax1);
        enc.set_buffer(&st.logits_buf, 0, 0);
        enc.set_buffer(&st.argmax_vals, 0, 1);
        enc.set_buffer(&st.argmax_ids, 0, 2);
        enc.set_bytes(&p1, 3);
        enc.dispatch_threadgroups(MtlSize::new(n_blocks as usize, 1, 1), MtlSize::new(256, 1, 1));

        let p2 = NcArgmaxParams {
            n: n_blocks,
            out_slot: out_slot as u32,
        };
        enc.set_pipeline(&self.p_argmax2);
        enc.set_buffer(&st.argmax_vals, 0, 0);
        enc.set_buffer(&st.argmax_ids, 0, 1);
        enc.set_buffer(&st.argmax_out, 0, 2);
        enc.set_bytes(&p2, 3);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
    }

    fn encode_sample(
        &self,
        enc: &MetalComputeEncoder,
        st: &NemoChonkMetalState,
        sample: GpuSampleParams,
    ) {
        if sample.is_pure_greedy() {
            self.encode_argmax(enc, st, sample.out_slot as usize);
            return;
        }
        let n_blocks = ((self.cfg.vocab_size + 1023) / 1024) as u32;
        if sample.repeat_penalty > 1.0 && sample.repeat_last_n > 0 {
            enc.set_pipeline(&self.p_repeat_pen);
            enc.set_buffer(&st.logits_buf, 0, 0);
            enc.set_buffer(&st.recent_ring, 0, 1);
            enc.set_bytes(&sample, 2);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(32, 1, 1));
        }
        if sample.is_greedy() {
            self.encode_argmax(enc, st, sample.out_slot as usize);
            return;
        }
        enc.set_pipeline(&self.p_sample1);
        enc.set_buffer(&st.logits_buf, 0, 0);
        enc.set_buffer(&st.argmax_vals, 0, 1);
        enc.set_buffer(&st.argmax_ids, 0, 2);
        enc.set_bytes(&sample, 3);
        enc.dispatch_threadgroups(MtlSize::new(n_blocks as usize, 1, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&self.p_sample2);
        enc.set_buffer(&st.argmax_vals, 0, 0);
        enc.set_buffer(&st.argmax_ids, 0, 1);
        enc.set_buffer(&st.argmax_out, 0, 2);
        enc.set_buffer(&st.recent_ring, 0, 3);
        enc.set_bytes(&sample, 4);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(32, 1, 1));
    }

    // ========================================================================
    // Public Synchronous & Zero-Bubble Pipelined API
    // ========================================================================

    pub fn forward_logits(
        &self,
        st: &mut NemoChonkMetalState,
        token: u32,
        pos: usize,
        out_logits: &mut [f32],
        compute_logits: bool,
    ) -> Result<(), String> {
        self.maybe_clear(st);
        if pos >= self.cfg.max_seq_len {
            return Err(format!(
                "position {pos} exceeds context length {}",
                self.cfg.max_seq_len
            ));
        }
        unsafe {
            st.tok_input_buf.as_mut_slice::<u32>(1)[0] = token;
        }
        let _pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&_pool);
        let enc = cb.compute_encoder();
        self.encode_decode_t1(&enc, st, &st.tok_input_buf, 0, false, pos, compute_logits);
        enc.end();
        cb.commit();
        cb.wait_until_completed();
        if compute_logits {
            unsafe {
                let src = st.logits_buf.as_slice::<f32>(self.cfg.vocab_size);
                out_logits[..self.cfg.vocab_size].copy_from_slice(src);
            }
        }
        Ok(())
    }

    pub fn prefill_hidden_batch(
        &self,
        st: &mut NemoChonkMetalState,
        tokens: &[u32],
        pos_start: usize,
    ) -> Result<(), String> {
        self.maybe_clear(st);
        if tokens.is_empty() {
            return Ok(());
        }
        if pos_start + tokens.len() > self.cfg.max_seq_len {
            return Err(format!(
                "prefill end {} exceeds context length {}",
                pos_start + tokens.len(),
                self.cfg.max_seq_len
            ));
        }
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = (tokens.len() - offset).min(PREFILL_CHUNK);
            if chunk == 1 {
                unsafe {
                    st.tok_input_buf.as_mut_slice::<u32>(1)[0] = tokens[offset];
                }
                let _pool = AutoreleasePool::new();
                let cb = self.queue.command_buffer(&_pool);
                let enc = cb.compute_encoder();
                self.encode_decode_t1(
                    &enc,
                    st,
                    &st.tok_input_buf,
                    0,
                    false,
                    pos_start + offset,
                    false,
                );
                enc.end();
                cb.commit();
                cb.wait_until_completed();
            } else {
                let _ = self.ensure_prefill_scratch(st, chunk)?;
                let pf = st.prefill.as_ref().unwrap();
                unsafe {
                    st.tok_input_buf.as_mut_slice::<u32>(chunk)
                        .copy_from_slice(&tokens[offset..offset + chunk]);
                }
                let _pool = AutoreleasePool::new();
                let cb = self.queue.command_buffer(&_pool);
                let enc = cb.compute_encoder();
                self.encode_prefill_chunk(&enc, st, pf, chunk, pos_start + offset, false);
                enc.end();
                cb.commit();
                cb.wait_until_completed();
            }
            offset += chunk;
        }
        Ok(())
    }

    pub fn prefill_batch(
        &self,
        st: &mut NemoChonkMetalState,
        out_logits: &mut [f32],
        tokens: &[u32],
        pos_start: usize,
    ) -> Result<(), String> {
        self.maybe_clear(st);
        if tokens.is_empty() {
            return Ok(());
        }
        if pos_start + tokens.len() > self.cfg.max_seq_len {
            return Err(format!(
                "prefill end {} exceeds context length {}",
                pos_start + tokens.len(),
                self.cfg.max_seq_len
            ));
        }
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = (tokens.len() - offset).min(PREFILL_CHUNK);
            let is_last = offset + chunk == tokens.len();
            if chunk == 1 {
                unsafe {
                    st.tok_input_buf.as_mut_slice::<u32>(1)[0] = tokens[offset];
                }
                let _pool = AutoreleasePool::new();
                let cb = self.queue.command_buffer(&_pool);
                let enc = cb.compute_encoder();
                self.encode_decode_t1(
                    &enc,
                    st,
                    &st.tok_input_buf,
                    0,
                    false,
                    pos_start + offset,
                    is_last,
                );
                enc.end();
                cb.commit();
                cb.wait_until_completed();
            } else {
                let _ = self.ensure_prefill_scratch(st, chunk)?;
                let pf = st.prefill.as_ref().unwrap();
                unsafe {
                    st.tok_input_buf.as_mut_slice::<u32>(chunk)
                        .copy_from_slice(&tokens[offset..offset + chunk]);
                }
                let _pool = AutoreleasePool::new();
                let cb = self.queue.command_buffer(&_pool);
                let enc = cb.compute_encoder();
                self.encode_prefill_chunk(&enc, st, pf, chunk, pos_start + offset, is_last);
                enc.end();
                cb.commit();
                cb.wait_until_completed();
            }
            offset += chunk;
        }
        unsafe {
            let src = st.logits_buf.as_slice::<f32>(self.cfg.vocab_size);
            out_logits[..self.cfg.vocab_size].copy_from_slice(src);
        }
        Ok(())
    }

    pub fn submit_prefill_batch_greedy(
        &self,
        st: &mut NemoChonkMetalState,
        tokens: &[u32],
        pos_start: usize,
        out_slot: usize,
    ) -> Result<PendingGreedy, String> {
        let sp = GpuSampleParams {
            vocab_size: self.cfg.vocab_size as u32,
            n_blocks: ((self.cfg.vocab_size + 1023) / 1024) as u32,
            out_slot: (out_slot & 3) as u32,
            top_k: 1,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            rng_lo: 0,
            rng_hi: 0,
            _pad: 0,
        };
        self.submit_prefill_batch_sample(st, tokens, pos_start, sp)
    }

    pub fn submit_prefill_batch_sample(
        &self,
        st: &mut NemoChonkMetalState,
        tokens: &[u32],
        pos_start: usize,
        sample: GpuSampleParams,
    ) -> Result<PendingGreedy, String> {
        self.maybe_clear(st);
        if tokens.is_empty() {
            return Err("empty prefill tokens".into());
        }
        if pos_start + tokens.len() > self.cfg.max_seq_len {
            return Err(format!(
                "prefill end {} exceeds context length {}",
                pos_start + tokens.len(),
                self.cfg.max_seq_len
            ));
        }
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = (tokens.len() - offset).min(PREFILL_CHUNK);
            let is_last = offset + chunk == tokens.len();
            if chunk == 1 {
                unsafe {
                    st.tok_input_buf.as_mut_slice::<u32>(1)[0] = tokens[offset];
                }
                let _pool = AutoreleasePool::new();
                let cb = self.queue.command_buffer(&_pool);
                let enc = cb.compute_encoder();
                self.encode_decode_t1(
                    &enc,
                    st,
                    &st.tok_input_buf,
                    0,
                    false,
                    pos_start + offset,
                    is_last,
                );
                if is_last {
                    self.encode_sample(&enc, st, sample);
                }
                enc.end();
                cb.commit();
                if is_last {
                    return Ok(PendingGreedy {
                        cb: cb.retain_owned(),
                        pos: pos_start + offset,
                        t_len: 1,
                        out_slot: (sample.out_slot & 3) as usize,
                    });
                }
                cb.wait_until_completed();
            } else {
                let _ = self.ensure_prefill_scratch(st, chunk)?;
                let pf = st.prefill.as_ref().unwrap();
                unsafe {
                    st.tok_input_buf.as_mut_slice::<u32>(chunk)
                        .copy_from_slice(&tokens[offset..offset + chunk]);
                }
                let _pool = AutoreleasePool::new();
                let cb = self.queue.command_buffer(&_pool);
                let enc = cb.compute_encoder();
                self.encode_prefill_chunk(&enc, st, pf, chunk, pos_start + offset, is_last);
                if is_last {
                    self.encode_sample(&enc, st, sample);
                }
                enc.end();
                cb.commit();
                if is_last {
                    return Ok(PendingGreedy {
                        cb: cb.retain_owned(),
                        pos: pos_start + offset,
                        t_len: chunk,
                        out_slot: (sample.out_slot & 3) as usize,
                    });
                }
                cb.wait_until_completed();
            }
            offset += chunk;
        }
        unreachable!()
    }

    pub fn submit_chained_greedy(
        &self,
        st: &mut NemoChonkMetalState,
        in_slot: usize,
        pos: usize,
        out_slot: usize,
    ) -> Result<PendingGreedy, String> {
        if pos >= self.cfg.max_seq_len {
            return Err(format!(
                "position {pos} exceeds context length {}",
                self.cfg.max_seq_len
            ));
        }
        let _pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&_pool);
        let enc = cb.compute_encoder();
        self.encode_decode_t1(&enc, st, &st.argmax_out, in_slot & 3, true, pos, true);
        self.encode_argmax(&enc, st, out_slot & 3);
        enc.end();
        cb.commit();
        Ok(PendingGreedy {
            cb: cb.retain_owned(),
            pos,
            t_len: 1,
            out_slot: out_slot & 3,
        })
    }

    pub fn submit_chained_sample(
        &self,
        st: &mut NemoChonkMetalState,
        in_slot: usize,
        pos: usize,
        sample: GpuSampleParams,
    ) -> Result<PendingGreedy, String> {
        if pos >= self.cfg.max_seq_len {
            return Err(format!(
                "position {pos} exceeds context length {}",
                self.cfg.max_seq_len
            ));
        }
        let _pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&_pool);
        let enc = cb.compute_encoder();
        self.encode_decode_t1(&enc, st, &st.argmax_out, in_slot & 3, true, pos, true);
        self.encode_sample(&enc, st, sample);
        enc.end();
        cb.commit();
        Ok(PendingGreedy {
            cb: cb.retain_owned(),
            pos,
            t_len: 1,
            out_slot: (sample.out_slot & 3) as usize,
        })
    }

    pub fn submit_token_sample(
        &self,
        st: &mut NemoChonkMetalState,
        token: u32,
        pos: usize,
        sample: GpuSampleParams,
    ) -> Result<PendingGreedy, String> {
        self.maybe_clear(st);
        if pos >= self.cfg.max_seq_len {
            return Err(format!(
                "position {pos} exceeds context length {}",
                self.cfg.max_seq_len
            ));
        }
        unsafe {
            st.tok_input_buf.as_mut_slice::<u32>(1)[0] = token;
        }
        let _pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&_pool);
        let enc = cb.compute_encoder();
        self.encode_decode_t1(&enc, st, &st.tok_input_buf, 0, false, pos, true);
        self.encode_sample(&enc, st, sample);
        enc.end();
        cb.commit();
        Ok(PendingGreedy {
            cb: cb.retain_owned(),
            pos,
            t_len: 1,
            out_slot: (sample.out_slot & 3) as usize,
        })
    }

    pub fn finish_greedy(&self, st: &NemoChonkMetalState, pending: PendingGreedy) -> u32 {
        pending.cb.wait_until_completed();
        unsafe { st.argmax_out.as_slice::<u32>(4)[pending.out_slot & 3] }
    }
}

fn build_gpu_block<F>(
    blk: &NemoBlockWeights,
    pdata: &mut Vec<f32>,
    all_descs: &mut Vec<NcMxfp4ExpertDesc>,
    push_f32s: &F,
) -> GpuBlock
where
    F: Fn(&mut Vec<f32>, &[f32]) -> usize,
{
    let attn_conn = GpuWideConn {
        edit: None,
        read_off: push_f32s(pdata, &blk.attn_conn.read_logit),
        write_off: push_f32s(pdata, &blk.attn_conn.write_logit),
        ret_off: push_f32s(pdata, &blk.attn_conn.retention_logit),
    };
    let attn_norm_off = push_f32s(pdata, &blk.attn_norm_w);

    let mixer = match &blk.mixer {
        NemoMixerWeights::Gdp(g) => GpuMixer::Gdp(GpuGdpWeights {
            wq: g.wq,
            wk: g.wk,
            wv: g.wv,
            wo_gate: g.wo_gate,
            wo: g.wo,
            w_beta: g.w_beta,
            w_decay: g.w_decay,
            conv_w_off: push_f32s(pdata, &g.conv1d_w),
            a_log_off: push_f32s(pdata, &g.a_log),
            dt_bias_off: push_f32s(pdata, &g.dt_bias),
            o_norm_off: push_f32s(pdata, &g.o_norm_w),
        }),
        NemoMixerWeights::Dsa(d) => GpuMixer::Dsa(GpuDsaWeights {
            wq: d.wq,
            wk: d.wk,
            wv: d.wv,
            wo: d.wo,
            indexer: d.indexer.as_ref().map(|ix| GpuDsaIndexer {
                q_norm_w_off: push_f32s(pdata, &ix.q_input_norm_w),
                q_norm_b_off: push_f32s(pdata, &ix.q_input_norm_b),
                wq_b: ix.wq_b,
                wk: ix.wk,
                weights_proj: ix.weights_proj,
                k_norm_w_off: push_f32s(pdata, &ix.k_norm_w),
                k_norm_b_off: push_f32s(pdata, &ix.k_norm_b),
            }),
        }),
    };

    let ffn_conn = blk.ffn_conn.as_ref().map(|fc| GpuWideConn {
        edit: None,
        read_off: push_f32s(pdata, &fc.read_logit),
        write_off: push_f32s(pdata, &fc.write_logit),
        ret_off: push_f32s(pdata, &fc.retention_logit),
    });
    let ffn_norm_off = blk.ffn_norm_w.as_ref().map(|nw| push_f32s(pdata, nw));

    let ffn = match &blk.ffn {
        NemoFfnWeights::None => GpuFfn::None,
        NemoFfnWeights::Dense(d) => GpuFfn::Dense(GpuDenseFfn { w1: d.w1, w2: d.w2 }),
        NemoFfnWeights::MoE(m) => {
            let desc_off = all_descs.len() * std::mem::size_of::<NcMxfp4ExpertDesc>();
            for ex in &m.experts {
                all_descs.push(NcMxfp4ExpertDesc {
                    w1_off: ex.w1.offset as u64,
                    s1_off: ex.w1_scale.offset as u64,
                    w2_off: ex.w2.offset as u64,
                    s2_off: ex.w2_scale.offset as u64,
                    w1_shard: ex.w1.shard as u32,
                    s1_shard: ex.w1_scale.shard as u32,
                    w2_shard: ex.w2.shard as u32,
                    s2_shard: ex.w2_scale.shard as u32,
                });
            }
            GpuFfn::MoE(GpuMoeFfn {
                shortcut_read_off: push_f32s(pdata, &m.shortcut_read_logit),
                shortcut_norm_off: push_f32s(pdata, &m.shortcut_norm_w),
                gate: m.gate,
                router_biases_off: push_f32s(pdata, &m.router_biases),
                routed_down: m.routed_down,
                routed_norm_off: push_f32s(pdata, &m.routed_norm_w),
                routed_up: m.routed_up,
                shared_w1: m.shared_w1,
                shared_w2: m.shared_w2,
                expert_descs_off: desc_off,
            })
        }
    };

    GpuBlock {
        mixer_slot: blk.spec.mixer_slot,
        attn_conn,
        attn_norm_off,
        mixer,
        ffn_conn,
        ffn_norm_off,
        ffn,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::KvQuant;
    use crate::nemochonk::{test_helpers::build_synthetic_nemochonk_dir, NemoChonkCpuState};
    use crate::pool::ThreadPool;

    #[test]
    fn synthetic_nemochonk_metal_vs_cpu_decode_and_prefill_parity() {
        let dir = std::env::temp_dir().join("nanollama_syn_nemochonk_metal");
        build_synthetic_nemochonk_dir(&dir);
        let w = NemoChonkWeights::load(&dir, Some(64), KvQuant::F16, false).unwrap();
        let Some(eng) = NemoChonkMetalEngine::try_new(&w).unwrap() else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };

        // 10 tokens -> crosses dsa_topk = 4 (exercises BOTH dense causal and sparse top-4 DSA,
        // Metal 4 matmul2d prefill when T >= 8, cross-shard MXFP4 MoE, GDP rank-3 Householder,
        // and 3-stream wide residual)!
        let tokens = [1u32, 72, 101, 108, 108, 111, 32, 87, 111, 114];
        let pool = ThreadPool::new(2);

        // CPU reference
        let mut cpu_st = NemoChonkCpuState::new(&w.cfg);
        let mut cpu_logits = vec![0.0f32; w.cfg.vocab_size];
        for (pos, &tok) in tokens.iter().enumerate() {
            w.forward_token_cpu(&mut cpu_st, &pool, tok, pos, &mut cpu_logits, pos + 1 == tokens.len())
                .unwrap();
        }

        // GPU token-by-token decode
        let mut gpu_st = eng.new_state().unwrap();
        let mut gpu_dec_logits = vec![0.0f32; w.cfg.vocab_size];
        for (pos, &tok) in tokens.iter().enumerate() {
            eng.forward_logits(&mut gpu_st, tok, pos, &mut gpu_dec_logits, pos + 1 == tokens.len())
                .unwrap();
        }

        // GPU batched prefill (T = 10 -> triggers Metal 4 matmul2d on M5 Max!)
        let mut gpu_pf_st = eng.new_state().unwrap();
        let mut gpu_pf_logits = vec![0.0f32; w.cfg.vocab_size];
        eng.prefill_batch(&mut gpu_pf_st, &mut gpu_pf_logits, &tokens, 0)
            .unwrap();

        let max_diff_dec = cpu_logits
            .iter()
            .zip(&gpu_dec_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_pf = cpu_logits
            .iter()
            .zip(&gpu_pf_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_diff_dec < 2e-3,
            "NemoChonk Metal decode vs CPU max_diff={max_diff_dec}"
        );
        assert!(
            max_diff_pf < 2e-2,
            "NemoChonk Metal prefill vs CPU max_diff={max_diff_pf}"
        );

        // Verify chained on-GPU greedy decode matches CPU step-for-step!
        let mut gpu_pipe = eng.new_state().unwrap();
        let p0 = eng.submit_prefill_batch_greedy(&mut gpu_pipe, &tokens, 0, 0).unwrap();
        let t0 = eng.finish_greedy(&gpu_pipe, p0);
        let p1 = eng.submit_chained_greedy(&mut gpu_pipe, 0, tokens.len(), 1).unwrap();
        let t1 = eng.finish_greedy(&gpu_pipe, p1);

        let cpu_t0 = cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(t0, cpu_t0, "first greedy token mismatch GPU={t0} vs CPU={cpu_t0}");
        w.forward_token_cpu(&mut cpu_st, &pool, cpu_t0, tokens.len(), &mut cpu_logits, true)
            .unwrap();
        let cpu_t1 = cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(t1, cpu_t1, "chained greedy token mismatch GPU={t1} vs CPU={cpu_t1}");

        // Verify checkpoint save/restore restores identical next token.
        let mut ck_st = eng.new_state().unwrap();
        eng.prefill_hidden_batch(&mut ck_st, &tokens[..6], 0).unwrap();
        eng.save_checkpoint(&mut ck_st, 0).unwrap();
        eng.prefill_hidden_batch(&mut ck_st, &[99, 98], 6).unwrap();
        eng.restore_checkpoint(&mut ck_st, 0).unwrap();
        let mut ck_logits = vec![0.0f32; w.cfg.vocab_size];
        eng.prefill_batch(&mut ck_st, &mut ck_logits, &tokens[6..], 6).unwrap();
        let ck_diff = gpu_pf_logits
            .iter()
            .zip(&ck_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(ck_diff < 5e-3, "checkpoint restore max_diff={ck_diff}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
