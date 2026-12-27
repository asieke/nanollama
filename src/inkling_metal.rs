//! Zero-dependency bare-metal Apple Metal GPU inference engine for Inkling 2 (`inkling2` & `inkling2_loop`).
//!
//! - Zero-copy `mmap` -> single `MTLBuffer` (`newBufferWithBytesNoCopy`)
//! - 100% GPU-resident 48-layer forward pass inside a single `MTLComputeCommandEncoder`
//! - Fused decode kernels: fused QKV/R/Gate/Sink, fused ShortConv+Clip+VNorm+KV, online FlashAttention
//!   with relative bias + sinks + sigmoid gate, fused MoE Gate+Up+SiTU, fused MoE Down+reduce
//! - Batched prefill via `simdgroup_half8x8`/`simdgroup_float8x8` GEMM + GPU token-grouped MoE

#![cfg(target_os = "macos")]

use crate::gguf::{GgmlType, GgufFile};
use crate::inkling::InklingParams;
use crate::metal::{
    AutoreleasePool, GpuSampleParams, MetalBuffer, MetalComputeEncoder, MetalDevice, MetalPipeline,
    MetalQueue, MetalResidencySet, MtlSize, OwnedMetalCmdBuf,
};
use crate::model::ModelConfig;
use std::time::Instant;

const INKLING_MSL: &str = include_str!("inkling.metal");
const INKLING_M4_MSL: &str = include_str!("inkling_m4.metal");
const PREFILL_CHUNK: usize = 1024;

#[inline]
const fn align64(x: usize) -> usize {
    (x + 63) & !63
}

/// Handle to an in-flight asynchronous GPU forward pass + greedy argmax.
pub use crate::metal::PendingGreedy;

#[derive(Clone, Copy)]
enum InputTokens<'a> {
    HostSlot(&'a [u32], usize),
    ArgmaxSlot(usize),
}

#[derive(Clone, Copy)]
enum OutputMode {
    CpuLogits,
    GpuSample(GpuSampleParams),
    Hidden,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedParams {
    emb_off: u64,
    norm_off: u64,
    n_embd: u32,
    vocab_unpadded: u32,
    rms_eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MixParams {
    queries_off: u64,
    norm0_off: u64,
    norm1_off: u64,
    norm2_off: u64,
    n_blocks: u32,
    n_queries: u32,
    n_embd: u32,
    t_len: u32,
    block_stride: u32,
    block_start: u32,
    apply_norm: u32,
    rms_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParams {
    norm0_off: u64,
    norm1_off: u64,
    norm2_off: u64,
    n_embd: u32,
    t_len: u32,
    separate_norms: u32,
    rms_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LoopPrepParams {
    n_embd: u32,
    t_len: u32,
    cur_broadcast: u32,
    msg_base_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct F32MvMultiParams {
    w_off: [u64; 3],
    n: u32,
    k: u32,
    x_stride: u32,
    y_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LoopApplyParams {
    gain_off: [u64; 3],
    forget_off: [u64; 3],
    n_embd: u32,
    rank: u32,
    t_len: u32,
    msg_base_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SegDesc {
    w_off: u64,
    row_start: u32,
    row_end: u32,
    inp_idx: u32,
    out_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FusedAttnProjParams {
    segs: [SegDesc; 8],
    n_segs: u32,
    n_embd: u32,
    total_rows: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q8MvParams {
    w_off: u64,
    n: u32,
    k: u32,
    softcap: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DecodePostQkvParams {
    k_conv_off: u64,
    v_conv_off: u64,
    q_clip_off: u64,
    rel_clip_off: u64,
    kv_slot_off: u64,
    conv_hist_base: u64,
    kv_cap: u32,
    pos: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    n_rel: u32,
    l_cache: u32,
    is_swa: u32,
    qk_clip: f32,
    rel_clip: f32,
    rms_eps: f32,
    tau: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BatchedPostQkvParams {
    k_conv_off: u64,
    v_conv_off: u64,
    q_clip_off: u64,
    rel_clip_off: u64,
    kv_slot_off: u64,
    conv_hist_base: u64,
    kv_cap: u32,
    pos_start: u32,
    t_len: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    n_rel: u32,
    l_cache: u32,
    is_swa: u32,
    qk_clip: f32,
    rel_clip: f32,
    rms_eps: f32,
    log_scale_floor: f32,
    log_scale_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UpdateHistParams {
    hist_off: u64,
    n_ch: u32,
    t_len: u32,
    l_cache: u32,
    k_used: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnParams {
    rel_bias_off: u64,
    kv_slot_off: u64,
    kv_cap: u32,
    pos_start: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent: u32,
    n_swa: u32,
    is_swa: u32,
    inv_sqrt_hd: f32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GqaSplitParams {
    rel_bias_off: u64,
    kv_slot_off: u64,
    kv_cap: u32,
    pos: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    n_rel: u32,
    rel_extent: u32,
    n_swa: u32,
    is_swa: u32,
    n_splits: u32,
    inv_sqrt_hd: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostAttnResParams {
    conv_w_off: u64,
    hist_off: u64,
    n_embd: u32,
    t_len: u32,
    l_cache: u32,
    is_block_boundary: u32,
    block_dst_slot: u32,
    block_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WoPostAttnDecodeParams {
    w_off: u64,
    conv_w_off: u64,
    hist_off: u64,
    n_embd: u32,
    q_dim: u32,
    l_cache: u32,
    is_block_boundary: u32,
    block_dst_slot: u32,
    block_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DenseSeg {
    w_off: u64,
    row_start: u32,
    row_end: u32,
    inp_idx: u32,
    out_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FusedDenseMmParams {
    segs: [DenseSeg; 8],
    n_segs: u32,
    t_len: u32,
    k: u32,
    total_tiles_n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostFfnReduceParams {
    conv_w_off: u64,
    hist_off: u64,
    n_embd: u32,
    t_len: u32,
    l_cache: u32,
    k_used: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RouterTopkParams {
    bias_off: u64,
    n_expert: u32,
    k_used: u32,
    weights_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeGateUpDecodeParams {
    w_off: u64,
    scale_off: u64,
    n_embd: u32,
    n_ff: u32,
    situ_beta: f32,
    situ_inv_beta: f32,
    situ_lb: f32,
    situ_inv_lb: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeDownFusedDecodeParams {
    w_off: u64,
    scale_off: u64,
    conv_w_off: u64,
    hist_off: u64,
    n_embd: u32,
    n_ff: u32,
    k_used: u32,
    l_cache: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GatherHalfParams {
    total_pairs: u32,
    k: u32,
    k_used: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q8MmParams {
    w_off: u64,
    t_len: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct F32MmParams {
    w_off: u64,
    t_len: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct F32MmMultiParams {
    w_off: [u64; 3],
    t_len: u32,
    n: u32,
    k: u32,
    x_stride: u32,
    y_stride: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeTileBuildParams {
    t_len: u32,
    k_used: u32,
    n_expert: u32,
    tile_size: u32,
    grid_y_gu: u32,
    grid_y_dn: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MoeMmParams {
    w_off: u64,
    scale_off: u64,
    n: u32,
    k: u32,
    k_used: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SituBatchedParams {
    n_ff: u32,
    beta: f32,
    inv_beta: f32,
    lb: f32,
    inv_lb: f32,
}

struct PhysLayerOffs {
    is_swa: bool,
    attn_norm: u64,
    q_inp_norm: u64,
    k_inp_norm: u64,
    v_inp_norm: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    wo: u64,
    w_gate: u64,
    w_rel: u64,
    w_sink: u64,
    k_conv_proj: u64,
    k_conv_proj_rows: u32,
    v_conv_proj: u64,
    v_conv_proj_rows: u32,
    q_clip: u64,
    rel_clip: u64,
    rel_bias: u64,
    rel_extent: u32,
    k_conv: u64,
    v_conv: u64,
    attn_post_conv: u64,
    ffn_post_conv: u64,
    attn_res_query: u64, // 0 for layer 0
    ffn_res_query: u64,
    ffn_norm: u64,
    ffn_gate_inp: u64,
    exp_probs_b: u64,
    gate_up_exps: u64,
    gate_up_scale: u64,
    down_exps: u64,
    down_scale: u64,
}

struct LoopLayerOffs {
    msg_query: u64,
    ctrl_down: [u64; 4],
    ctrl_gain: [u64; 4],
    ctrl_forget: [u64; 4],
}

struct Metal4Pipelines {
    q8_0_mm_dh64_2sg: MetalPipeline,
    q8_0_mm_dh128: MetalPipeline,
    fused_dense_dh64_2sg: MetalPipeline,
    fused_dense_dh128: MetalPipeline,
    f32_mm_tensor: MetalPipeline,
    loop_ctrl_apply_m4: Option<MetalPipeline>,
    moe_dh_k64_n16: MetalPipeline,
    moe_dh_k64_n32: MetalPipeline,
    moe_dh_k64_n64: MetalPipeline,
    flash_prefill_m4: MetalPipeline,
}

struct Pipelines {
    embed_rmsnorm: MetalPipeline,
    mix_states: MetalPipeline,
    mix_states_dec_1pass: MetalPipeline,
    rmsnorm_multi: MetalPipeline,
    loop_ctrl_prep: Option<MetalPipeline>,
    f32_mv_multi: MetalPipeline,
    loop_ctrl_apply: Option<MetalPipeline>,
    fused_attn_proj: MetalPipeline,
    q8_0_mv: MetalPipeline,
    wo_post_attn_dec: MetalPipeline,
    decode_post_qkv: MetalPipeline,
    batched_post_qkv: MetalPipeline,
    update_kv_hist: MetalPipeline,
    flash_attn: MetalPipeline,
    gqa_flash_split: MetalPipeline,
    gqa_flash_reduce: MetalPipeline,
    gqa_flash_prefill: MetalPipeline,
    post_attn_conv_res_2d: MetalPipeline,
    update_ch_hist: MetalPipeline,
    post_ffn_reduce_conv_add_2d: MetalPipeline,
    update_moe_hist: MetalPipeline,
    router_topk: MetalPipeline,
    moe_gate_up_situ_dec: MetalPipeline,
    moe_down_fused_dec: MetalPipeline,
    f32_to_f16: MetalPipeline,
    gather_x_to_half: MetalPipeline,
    situ_to_half: MetalPipeline,
    q8_0_mm: Option<MetalPipeline>,
    f32_mm: Option<MetalPipeline>,
    moe_build_tiles: MetalPipeline,
    moe_mm_q8_0: Option<MetalPipeline>,
    situ_batched: Option<MetalPipeline>,
    argmax_stage1: MetalPipeline,
    argmax_stage2: MetalPipeline,
    apply_repeat_penalty: MetalPipeline,
    sample_prep: MetalPipeline,
    sample_collect: MetalPipeline,
    sample_draw: MetalPipeline,
    copy_f32: MetalPipeline,
    m4: Option<Metal4Pipelines>,
}

pub struct InklingMetalEngine {
    pub device: MetalDevice,
    pub queue: MetalQueue,
    /// Zero-copy view over `gguf.mmap` — MUST drop before `gguf`!
    weights_buf: MetalBuffer,
    _residency: Option<MetalResidencySet>,
    pso: Pipelines,
    pub p: InklingParams,
    token_embd_off: u64,
    token_embd_norm_off: u64,
    output_weight_off: u64,
    output_norm_off: u64,
    output_res_query_off: u64,
    layers: Vec<PhysLayerOffs>,
    loop_layers: Vec<LoopLayerOffs>,
    slot_is_swa: Vec<bool>,
    pub profile: bool,
}

/// Batch-sized GPU scratch workspace.
/// Tier 1 (`cap == 1`): permanent ~1 MB SLC-hot decode workspace.
/// Tier 2 (`cap > 1`): lazily allocated prefill workspace, dropped immediately via `release_prefill_scratch`.
struct InklingBatchScratch {
    cap: usize,
    x: MetalBuffer,
    prelude: MetalBuffer,
    blocks: MetalBuffer,
    bank_blocks: MetalBuffer,
    bank_out: MetalBuffer,
    msgs: MetalBuffer,
    in_qkv: MetalBuffer, // [3, B, n_embd]
    ctrl_in: MetalBuffer,
    ctrl_h: MetalBuffer,
    q: MetalBuffer,
    k: MetalBuffer,
    v: MetalBuffer,
    r_vec: MetalBuffer,
    sinks: MetalBuffer,
    attn_gate: MetalBuffer,
    attn_out: MetalBuffer,
    k_dyn: MetalBuffer,
    v_dyn: MetalBuffer,
    router_logits: MetalBuffer,
    top_exp: MetalBuffer,
    top_w: MetalBuffer,
    moe_act: MetalBuffer, // decode [k_used, n_ff] f32 OR prefill [B * k_used, n_ff] half/f32
    moe_down_unsorted: MetalBuffer, // [B * k_used, n_embd]
    // Prefill-only MoE & Direct-Half scratch (16B placeholders when cap == 1)
    moe_tiles: MetalBuffer,
    moe_hids: MetalBuffer,
    moe_n_tiles: MetalBuffer,
    moe_gu_sorted: MetalBuffer,
    half_scratch: MetalBuffer,
    bytes: usize,
}

/// GPU-resident KV cache, ShortConv history, and two-tier (SLC-hot decode + releasable prefill) scratch buffers.
pub struct InklingMetalState {
    // Persistent recurrent & KV caches (Private GPU memory)
    kv_k: MetalBuffer,
    kv_v: MetalBuffer,
    slot_kv_off: Vec<u64>, // in half elements
    slot_kv_cap: Vec<u32>,
    conv_hist: MetalBuffer,
    conv_channels: usize,
    kv_cache_bytes: usize,
    max_seq_len: usize,

    // Shared host/GPU tiny I/O buffers
    tokens_buf: MetalBuffer, // [2 * PREFILL_CHUNK] u32 (2-slot async ping-pong!)
    logits_buf: MetalBuffer, // [vocab_unpadded] f32
    hidden_buf: MetalBuffer, // [n_embd] f32 (for embed)
    argmax_out: MetalBuffer, // [4] u32 (GPU greedy/sample output slots!)

    // Fixed decode & helper scratch (Private)
    attn_proj: MetalBuffer,         // contiguous 256B-aligned decode Q/K/V/Gate/Rel/Sink/Kdyn/Vdyn
    attn_part_o: MetalBuffer,       // [n_head, 32, 128] f32
    attn_part_ml: MetalBuffer,      // [n_head, 32, 2] f32
    moe_indirect_args: MetalBuffer, // [8] u32 (two MTLDispatchThreadgroupsIndirectArguments)
    argmax_vals: MetalBuffer,       // [256] f32
    argmax_idxs: MetalBuffer,       // [256] u32
    recent_ring: MetalBuffer,       // [68] u32 shared
    sample_meta: MetalBuffer,       // [4] u32 private
    sample_cands_id: MetalBuffer,   // [1024] u32 private
    sample_cands_val: MetalBuffer,  // [1024] f32 private
    checkpoints: [Option<InklingCheckpoint>; 3],
    fixed_scratch_bytes: usize,

    // Two-tier GPU scratch: permanent SLC-hot cap=1 decode + lazily allocated releasable prefill
    max_blocks: usize,
    dec: InklingBatchScratch,
    prefill: Option<InklingBatchScratch>,
    needs_clear: bool,
}

struct InklingCheckpoint {
    conv_hist: MetalBuffer,
    swa_k: Option<MetalBuffer>,
    swa_v: Option<MetalBuffer>,
}

/// Complete GPU-resident snapshot of an active Inkling-2 session (`[0..tok_len]` KV + ShortConv history)
/// for O(1) GPU-blit multi-session LRU prefix caching!
pub struct InklingSessionSnapshot {
    pub tok_len: usize,
    pub total_bytes: usize,
    kv_k: MetalBuffer,
    kv_v: MetalBuffer,
    conv_hist: MetalBuffer,
}

impl InklingMetalEngine {
    /// Attempt to initialize zero-copy Metal GPU engine for an Inkling-2 GGUF.
    /// Returns `Ok(None)` if the model uses quantization types not supported by the Metal path.
    pub fn try_new(gguf: &GgufFile, p: &InklingParams) -> Result<Option<Self>, String> {
        // Verify supported dimensions & tensor types (Q8_0 matrices + F32 norms/router/loop)
        if p.head_dim != 128
            || p.l_cache != 4
            || p.n_expert > 256
            || p.n_expert_used > 16
            || p.n_embd % 32 != 0
            || p.n_ff_exp % 32 != 0
            || (p.is_loop && p.gate_rank % 4 != 0)
        {
            return Ok(None);
        }

        let check_q8 = |name: &str| -> Result<Option<u64>, String> {
            let t = gguf
                .get_tensor(name)
                .ok_or_else(|| format!("missing tensor '{name}'"))?;
            if t.ggml_type != GgmlType::Q8_0 {
                return Ok(None);
            }
            Ok(Some(t.data_offset as u64))
        };
        let check_f32 = |name: &str| -> Result<Option<u64>, String> {
            let t = gguf
                .get_tensor(name)
                .ok_or_else(|| format!("missing tensor '{name}'"))?;
            if t.ggml_type != GgmlType::F32 {
                return Ok(None);
            }
            Ok(Some(t.data_offset as u64))
        };
        let check_opt_f32 = |name: &str| -> Result<Option<u64>, String> {
            match gguf.get_tensor(name) {
                Some(t) => {
                    if t.ggml_type != GgmlType::F32 {
                        return Ok(None);
                    }
                    Ok(Some(t.data_offset as u64))
                }
                None => Ok(Some(0)),
            }
        };

        macro_rules! req_q8 {
            ($name:expr) => {
                match check_q8($name)? {
                    Some(off) => off,
                    None => return Ok(None),
                }
            };
        }
        macro_rules! req_f32 {
            ($name:expr) => {
                match check_f32($name)? {
                    Some(off) => off,
                    None => return Ok(None),
                }
            };
        }
        macro_rules! opt_f32 {
            ($name:expr) => {
                match check_opt_f32($name)? {
                    Some(off) => off,
                    None => return Ok(None),
                }
            };
        }

        let token_embd_off = req_q8!("token_embd.weight");
        let token_embd_norm_off = req_f32!("token_embd_norm.weight");
        let output_weight_off = req_q8!("output.weight");
        let output_norm_off = req_f32!("output_norm.weight");
        let output_res_query_off = req_f32!("output_res_query.weight");

        let arch = gguf.architecture();
        let swa_pattern = gguf
            .meta_bool_array(&format!("{arch}.attention.sliding_window_pattern"))
            .ok_or("missing sliding_window_pattern")?;
        let n_rel_extent = gguf
            .meta_usize(&format!("{arch}.attention.relative_extent"))
            .unwrap_or(1024);

        let mut layers = Vec::with_capacity(p.n_phys);
        for i in 0..p.n_phys {
            let is_swa = swa_pattern[i];
            let (attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, k_conv_proj, k_conv_proj_rows, v_conv_proj, v_conv_proj_rows) =
                if is_swa {
                    (req_f32!(&format!("blk.{i}.attn_norm.weight")), 0, 0, 0, 0, 0, 0, 0)
                } else {
                    let kc_name = format!("blk.{i}.attn_k_conv_proj.weight");
                    let vc_name = format!("blk.{i}.attn_v_conv_proj.weight");
                    let kc_off = req_q8!(&kc_name);
                    let vc_off = req_q8!(&vc_name);
                    let kc_rows = gguf.get_tensor(&kc_name).unwrap().dims[1] as u32;
                    let vc_rows = gguf.get_tensor(&vc_name).unwrap().dims[1] as u32;
                    (
                        0,
                        req_f32!(&format!("blk.{i}.attn_q_inp_norm.weight")),
                        req_f32!(&format!("blk.{i}.attn_k_inp_norm.weight")),
                        req_f32!(&format!("blk.{i}.attn_v_inp_norm.weight")),
                        kc_off,
                        kc_rows,
                        vc_off,
                        vc_rows,
                    )
                };

            layers.push(PhysLayerOffs {
                is_swa,
                attn_norm,
                q_inp_norm,
                k_inp_norm,
                v_inp_norm,
                wq: req_q8!(&format!("blk.{i}.attn_q.weight")),
                wk: req_q8!(&format!("blk.{i}.attn_k.weight")),
                wv: req_q8!(&format!("blk.{i}.attn_v.weight")),
                wo: req_q8!(&format!("blk.{i}.attn_output.weight")),
                w_gate: req_q8!(&format!("blk.{i}.attn_gate.weight")),
                w_rel: req_q8!(&format!("blk.{i}.attn_rel.weight")),
                w_sink: req_q8!(&format!("blk.{i}.attn_sink_proj.weight")),
                k_conv_proj,
                k_conv_proj_rows,
                v_conv_proj,
                v_conv_proj_rows,
                q_clip: req_f32!(&format!("blk.{i}.attn_q_clip.weight")),
                rel_clip: req_f32!(&format!("blk.{i}.attn_rel_clip.weight")),
                rel_bias: req_f32!(&format!("blk.{i}.attn_rel_bias.weight")),
                rel_extent: if is_swa { p.n_swa as u32 } else { n_rel_extent as u32 },
                k_conv: req_f32!(&format!("blk.{i}.attn_k_conv.weight")),
                v_conv: req_f32!(&format!("blk.{i}.attn_v_conv.weight")),
                attn_post_conv: req_f32!(&format!("blk.{i}.attn_post_conv.weight")),
                ffn_post_conv: req_f32!(&format!("blk.{i}.ffn_post_conv.weight")),
                attn_res_query: if i > 0 {
                    req_f32!(&format!("blk.{i}.attn_res_query.weight"))
                } else {
                    0
                },
                ffn_res_query: req_f32!(&format!("blk.{i}.ffn_res_query.weight")),
                ffn_norm: req_f32!(&format!("blk.{i}.ffn_norm.weight")),
                ffn_gate_inp: req_f32!(&format!("blk.{i}.ffn_gate_inp.weight")),
                exp_probs_b: opt_f32!(&format!("blk.{i}.exp_probs_b.bias")),
                gate_up_exps: req_q8!(&format!("blk.{i}.ffn_gate_up_exps.weight")),
                gate_up_scale: opt_f32!(&format!("blk.{i}.ffn_gate_up_exps.scale")),
                down_exps: req_q8!(&format!("blk.{i}.ffn_down_exps.weight")),
                down_scale: opt_f32!(&format!("blk.{i}.ffn_down_exps.scale")),
            });
        }

        let mut loop_layers = Vec::new();
        if p.is_loop {
            let names = ["q", "k", "v", "ffn"];
            for il in p.core_start..p.core_end {
                let msg_query = req_f32!(&format!("blk.{il}.loop_msg_query.weight"));
                let mut ctrl_down = [0u64; 4];
                let mut ctrl_gain = [0u64; 4];
                let mut ctrl_forget = [0u64; 4];
                for c in 0..4 {
                    let cn = names[c];
                    ctrl_down[c] = req_f32!(&format!("blk.{il}.loop_{cn}_ctrl_down.weight"));
                    ctrl_gain[c] = req_f32!(&format!("blk.{il}.loop_{cn}_ctrl_gain.weight"));
                    ctrl_forget[c] = req_f32!(&format!("blk.{il}.loop_{cn}_ctrl_forget.weight"));
                }
                loop_layers.push(LoopLayerOffs {
                    msg_query,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                });
            }
        }

        let mut slot_is_swa = Vec::with_capacity(p.n_slots);
        for il in 0..p.n_slots {
            let phys = if il < p.n_phys {
                il
            } else {
                p.core_start + (il - p.n_phys) % (p.core_end - p.core_start)
            };
            slot_is_swa.push(swa_pattern[phys]);
        }

        let t0 = Instant::now();
        let device = MetalDevice::system_default()?;
        let queue = device.new_queue()?;

        // Overlap zero-copy mmap binding + residency wiring with MSL 3 + Metal 4 compilation!
        let want_m4 = device.supports_metal4() && std::env::var("NANOLLAMA_NO_M4").is_err();
        let (buf_res, lib_res, lib4_res) = std::thread::scope(|s| {
            let hb = s.spawn(|| -> Result<(MetalBuffer, Option<MetalResidencySet>), String> {
                let wb = unsafe { device.new_buffer_no_copy(gguf.mmap.as_ptr(), gguf.mmap.len())? };
                let rset = device.new_residency_set(&[&wb]);
                if let Some(ref r) = rset {
                    queue.add_residency_set(r);
                }
                Ok((wb, rset))
            });
            let h4 = if want_m4 {
                Some(s.spawn(|| device.compile_library_metal4(INKLING_M4_MSL)))
            } else {
                None
            };
            let lib3 = device.compile_library(INKLING_MSL);
            let lib4 = h4.map(|h| h.join().unwrap_or_else(|_| Err("M4 compile thread panicked".into())));
            let buf = hb.join().unwrap_or_else(|_| Err("weights bind thread panicked".into()));
            (buf, lib3, lib4)
        });
        let (weights_buf, residency) = buf_res?;
        let lib = lib_res?;
        let lib4_ok = match lib4_res {
            Some(Ok(l4)) => Some(l4),
            Some(Err(e)) => {
                eprintln!("[metal] Metal 4 tensor ops unavailable ({e}), falling back to MSL 3");
                None
            }
            None => None,
        };

        // Build ALL active MSL 3 + Metal 4 PSOs concurrently across up to 8 worker threads!
        let mut jobs: Vec<(bool, &'static str, bool)> = Vec::with_capacity(56);
        let mut add_job = |is_m4: bool, name: &'static str, needed: bool| -> usize {
            let idx = jobs.len();
            jobs.push((is_m4, name, needed));
            idx
        };

        let is_loop = p.is_loop;
        let has_lib4 = lib4_ok.is_some();

        // MSL 3 active pipelines
        let j_embed_rmsnorm = add_job(false, "embed_rmsnorm_q8_0", true);
        let j_mix_states = add_job(false, "mix_states_kernel", true);
        let j_mix_states_dec_1pass = add_job(false, "mix_states_dec_1pass", true);
        let j_rmsnorm_multi = add_job(false, "rmsnorm_multi_kernel", true);
        let j_loop_ctrl_prep = add_job(false, "loop_ctrl_prep", is_loop);
        let j_f32_mv_multi = add_job(false, "f32_mv_multi", true);
        let j_loop_ctrl_apply = add_job(false, "loop_ctrl_apply_fused", is_loop);
        let j_fused_attn_proj = add_job(false, "fused_attn_proj_q8_0", true);
        let j_q8_0_mv = add_job(false, "q8_0_mv", true);
        let j_wo_post_attn_dec = add_job(false, "wo_post_attn_conv_res_decode", true);
        let j_decode_post_qkv = add_job(false, "decode_post_qkv_fused", true);
        let j_batched_post_qkv = add_job(false, "batched_post_qkv_fused", true);
        let j_update_kv_hist = add_job(false, "update_kv_conv_hist", true);
        let j_flash_attn = add_job(false, "inkling_flash_attn", true);
        let j_gqa_flash_split = add_job(false, "gqa_flash_decode_split", true);
        let j_gqa_flash_reduce = add_job(false, "gqa_flash_decode_reduce_gate", true);
        let j_gqa_flash_prefill = add_job(false, "gqa_flash_prefill_4q", true);
        let j_post_attn_conv_res_2d = add_job(false, "post_attn_conv_res_2d", true);
        let j_update_ch_hist = add_job(false, "update_ch_conv_hist", true);
        let j_post_ffn_reduce_conv_add_2d = add_job(false, "post_ffn_reduce_conv_add_2d", true);
        let j_update_moe_hist = add_job(false, "update_moe_conv_hist", true);
        let j_router_topk = add_job(false, "router_topk", true);
        let j_moe_gate_up_situ_dec = add_job(false, "moe_gate_up_situ_decode_q8_0", true);
        let j_moe_down_fused_dec = add_job(false, "moe_down_fused_conv_add_decode", true);
        let j_f32_to_f16 = add_job(false, "f32_to_f16_vec4", has_lib4);
        let j_gather_x_to_half = add_job(false, "gather_x_to_half", has_lib4);
        let j_situ_to_half = add_job(false, "situ_to_half", has_lib4);
        let j_q8_0_mm = add_job(false, "q8_0_mm", !has_lib4);
        let j_f32_mm = add_job(false, "f32_mm", !has_lib4);
        let j_moe_build_tiles = add_job(false, "moe_build_tiles", true);
        let j_moe_mm_q8_0 = add_job(false, "moe_mm_q8_0", !has_lib4);
        let j_situ_batched = add_job(false, "situ_batched", !has_lib4);
        let j_argmax_stage1 = add_job(false, "argmax_stage1", true);
        let j_argmax_stage2 = add_job(false, "argmax_stage2", true);
        let j_apply_repeat_penalty = add_job(false, "apply_repeat_penalty", true);
        let j_sample_prep = add_job(false, "sample_prep", true);
        let j_sample_collect = add_job(false, "sample_collect", true);
        let j_sample_draw = add_job(false, "sample_draw", true);
        let j_copy_f32 = add_job(false, "copy_f32", true);

        // Metal 4 active pipelines
        let j_m4_mm_dh64 = add_job(true, "q8_0_mm_dh64_k64_2sg", has_lib4);
        let j_m4_mm_dh128 = add_job(true, "q8_0_mm_dh128_k64", has_lib4);
        let j_m4_fused_dh64 = add_job(true, "fused_dense_dh64_k64_2sg", has_lib4);
        let j_m4_fused_dh128 = add_job(true, "fused_dense_dh128_k64", has_lib4);
        let j_m4_f32_mm = add_job(true, "f32_mm_tensor_32x32x64", has_lib4);
        let j_m4_loop_apply = add_job(true, "loop_ctrl_apply_m4", has_lib4 && is_loop && p.gate_rank == 64);
        let j_m4_moe_n16 = add_job(true, "moe_dh_k64_n16_sg2", has_lib4);
        let j_m4_moe_n32 = add_job(true, "moe_dh_k64_n32_sg2", has_lib4);
        let j_m4_moe_n64 = add_job(true, "moe_dh_k64_n64_sg2", has_lib4);
        let j_m4_flash = add_job(true, "flash_prefill_m4", has_lib4);

        let (mut built, m4_err) = {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Mutex;

            let active: Vec<usize> = jobs
                .iter()
                .enumerate()
                .filter_map(|(i, &(is_m4, _, needed))| {
                    if needed && (!is_m4 || lib4_ok.is_some()) {
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect();
            let slots: Vec<Mutex<Option<MetalPipeline>>> =
                (0..jobs.len()).map(|_| Mutex::new(None)).collect();
            let err3: Mutex<Option<String>> = Mutex::new(None);
            let err4: Mutex<Option<String>> = Mutex::new(None);
            let cursor = AtomicUsize::new(0);
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
                .clamp(1, 8)
                .min(active.len().max(1));

            std::thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| loop {
                        let pos = cursor.fetch_add(1, Ordering::Relaxed);
                        if pos >= active.len() {
                            break;
                        }
                        let idx = active[pos];
                        let (is_m4, name, _) = jobs[idx];
                        let target_lib = if is_m4 { lib4_ok.as_ref().unwrap() } else { &lib };
                        match device.new_pipeline(target_lib, name) {
                            Ok(pso) => {
                                *slots[idx].lock().unwrap() = Some(pso);
                            }
                            Err(e) => {
                                let mut g = if is_m4 {
                                    err4.lock().unwrap()
                                } else {
                                    err3.lock().unwrap()
                                };
                                if g.is_none() {
                                    *g = Some(format!("{name}: {e}"));
                                }
                            }
                        }
                    });
                }
            });

            if let Some(e) = err3.into_inner().unwrap() {
                return Err(e);
            }
            let out: Vec<Option<MetalPipeline>> = slots
                .into_iter()
                .map(|m| m.into_inner().unwrap())
                .collect();
            (out, err4.into_inner().unwrap())
        };

        let mut take = |idx: usize| -> Option<MetalPipeline> { built[idx].take() };
        let m4 = if has_lib4 {
            if let Some(e) = m4_err {
                eprintln!("[metal] Metal 4 pipeline creation failed ({e}), falling back to MSL 3");
                None
            } else {
                Some(Metal4Pipelines {
                    q8_0_mm_dh64_2sg: take(j_m4_mm_dh64).unwrap(),
                    q8_0_mm_dh128: take(j_m4_mm_dh128).unwrap(),
                    fused_dense_dh64_2sg: take(j_m4_fused_dh64).unwrap(),
                    fused_dense_dh128: take(j_m4_fused_dh128).unwrap(),
                    f32_mm_tensor: take(j_m4_f32_mm).unwrap(),
                    loop_ctrl_apply_m4: take(j_m4_loop_apply),
                    moe_dh_k64_n16: take(j_m4_moe_n16).unwrap(),
                    moe_dh_k64_n32: take(j_m4_moe_n32).unwrap(),
                    moe_dh_k64_n64: take(j_m4_moe_n64).unwrap(),
                    flash_prefill_m4: take(j_m4_flash).unwrap(),
                })
            }
        } else {
            None
        };
        let has_m4 = m4.is_some();

        // If Metal 4 PSOs failed after lib4 compiled, lazily compile the 4 MSL 3 prefill fallbacks.
        let q8_0_mm = if !has_m4 {
            Some(match take(j_q8_0_mm) {
                Some(p) => p,
                None => device.new_pipeline(&lib, "q8_0_mm")?,
            })
        } else {
            None
        };
        let f32_mm = if !has_m4 {
            Some(match take(j_f32_mm) {
                Some(p) => p,
                None => device.new_pipeline(&lib, "f32_mm")?,
            })
        } else {
            None
        };
        let moe_mm_q8_0 = if !has_m4 {
            Some(match take(j_moe_mm_q8_0) {
                Some(p) => p,
                None => device.new_pipeline(&lib, "moe_mm_q8_0")?,
            })
        } else {
            None
        };
        let situ_batched = if !has_m4 {
            Some(match take(j_situ_batched) {
                Some(p) => p,
                None => device.new_pipeline(&lib, "situ_batched")?,
            })
        } else {
            None
        };

        let pso = Pipelines {
            embed_rmsnorm: take(j_embed_rmsnorm).unwrap(),
            mix_states: take(j_mix_states).unwrap(),
            mix_states_dec_1pass: take(j_mix_states_dec_1pass).unwrap(),
            rmsnorm_multi: take(j_rmsnorm_multi).unwrap(),
            loop_ctrl_prep: take(j_loop_ctrl_prep),
            f32_mv_multi: take(j_f32_mv_multi).unwrap(),
            loop_ctrl_apply: take(j_loop_ctrl_apply),
            fused_attn_proj: take(j_fused_attn_proj).unwrap(),
            q8_0_mv: take(j_q8_0_mv).unwrap(),
            wo_post_attn_dec: take(j_wo_post_attn_dec).unwrap(),
            decode_post_qkv: take(j_decode_post_qkv).unwrap(),
            batched_post_qkv: take(j_batched_post_qkv).unwrap(),
            update_kv_hist: take(j_update_kv_hist).unwrap(),
            flash_attn: take(j_flash_attn).unwrap(),
            gqa_flash_split: take(j_gqa_flash_split).unwrap(),
            gqa_flash_reduce: take(j_gqa_flash_reduce).unwrap(),
            gqa_flash_prefill: take(j_gqa_flash_prefill).unwrap(),
            post_attn_conv_res_2d: take(j_post_attn_conv_res_2d).unwrap(),
            update_ch_hist: take(j_update_ch_hist).unwrap(),
            post_ffn_reduce_conv_add_2d: take(j_post_ffn_reduce_conv_add_2d).unwrap(),
            update_moe_hist: take(j_update_moe_hist).unwrap(),
            router_topk: take(j_router_topk).unwrap(),
            moe_gate_up_situ_dec: take(j_moe_gate_up_situ_dec).unwrap(),
            moe_down_fused_dec: take(j_moe_down_fused_dec).unwrap(),
            f32_to_f16: match take(j_f32_to_f16) {
                Some(p) => p,
                None => device.new_pipeline(&lib, "f32_to_f16_vec4")?,
            },
            gather_x_to_half: match take(j_gather_x_to_half) {
                Some(p) => p,
                None => device.new_pipeline(&lib, "gather_x_to_half")?,
            },
            situ_to_half: match take(j_situ_to_half) {
                Some(p) => p,
                None => device.new_pipeline(&lib, "situ_to_half")?,
            },
            q8_0_mm,
            f32_mm,
            moe_build_tiles: take(j_moe_build_tiles).unwrap(),
            moe_mm_q8_0,
            situ_batched,
            argmax_stage1: take(j_argmax_stage1).unwrap(),
            argmax_stage2: take(j_argmax_stage2).unwrap(),
            apply_repeat_penalty: take(j_apply_repeat_penalty).unwrap(),
            sample_prep: take(j_sample_prep).unwrap(),
            sample_collect: take(j_sample_collect).unwrap(),
            sample_draw: take(j_sample_draw).unwrap(),
            copy_f32: take(j_copy_f32).unwrap(),
            m4,
        };

        let profile = std::env::var("NANOLLAMA_PROFILE").is_ok();
        eprintln!(
            "[metal] {} zero-copy {:.2} GB mmap bound ({}) in {:.1} ms",
            device.name,
            gguf.mmap.len() as f64 / (1024.0 * 1024.0 * 1024.0),
            if has_m4 { "Metal 4 TensorOps" } else { "Metal 3 simdgroup" },
            t0.elapsed().as_secs_f64() * 1e3
        );

        Ok(Some(Self {
            device,
            queue,
            weights_buf,
            _residency: residency,
            pso,
            p: InklingParams { ..*p },
            token_embd_off,
            token_embd_norm_off,
            output_weight_off,
            output_norm_off,
            output_res_query_off,
            layers,
            loop_layers,
            slot_is_swa,
            profile,
        }))
    }

    pub fn new_state(&self, cfg: &ModelConfig) -> Result<InklingMetalState, String> {
        let p = &self.p;
        let kv_dim = p.n_head_kv * p.head_dim;

        // Compute total F16 KV cache elements across all slots.
        // SWA slots allocate `n_swa + PREFILL_CHUNK` ring headroom so batched prefill
        // writing `[pos_start .. pos_start + T)` NEVER overwrites live SWA history
        // `[pos_start + 1 - n_swa .. pos_start)` needed by FlashAttention in the same chunk!
        let mut slot_kv_off = Vec::with_capacity(p.n_slots);
        let mut slot_kv_cap = Vec::with_capacity(p.n_slots);
        let mut total_kv_elems = 0usize;
        for &is_swa in &self.slot_is_swa {
            let cap = if is_swa {
                cfg.max_seq_len.min(p.n_swa + PREFILL_CHUNK)
            } else {
                cfg.max_seq_len
            };
            slot_kv_off.push(total_kv_elems as u64);
            slot_kv_cap.push(cap as u32);
            total_kv_elems += cap * kv_dim;
        }

        let kv_k = self.device.new_buffer_private(total_kv_elems * 2)?;
        let kv_v = self.device.new_buffer_private(total_kv_elems * 2)?;

        let conv_channels = 2 * kv_dim + 2 * p.n_embd;
        let conv_hist_bytes = p.n_slots * conv_channels * (p.l_cache - 1) * 4;
        let conv_hist = self.device.new_buffer_private(conv_hist_bytes)?;

        let kv_cache_bytes = total_kv_elems * 4 + conv_hist_bytes;

        let tokens_buf = self.device.new_buffer_shared(2 * PREFILL_CHUNK * 4)?;
        let logits_buf = self.device.new_buffer_shared(p.vocab_unpadded * 4)?;
        let hidden_buf = self.device.new_buffer_shared(p.n_embd * 4)?;
        let argmax_out = self.device.new_buffer_shared(16)?;
        let q_dim = p.n_head * p.head_dim;
        let rel_dim = p.n_head * p.n_rel;
        let dyn_dim = p.n_head_kv * p.l_cache;
        let dec_proj_floats = align64(q_dim) * 2
            + align64(kv_dim) * 2
            + align64(rel_dim)
            + align64(p.n_head)
            + align64(dyn_dim) * 2;
        let attn_proj = self.device.new_buffer_private(dec_proj_floats * 4)?;
        let attn_part_o = self.device.new_buffer_private(p.n_head * 32 * 128 * 4)?;
        let attn_part_ml = self.device.new_buffer_private(p.n_head * 32 * 2 * 4)?;
        let moe_indirect_args = self.device.new_buffer_private(32)?;
        let argmax_vals = self.device.new_buffer_private(256 * 4)?;
        let argmax_idxs = self.device.new_buffer_private(256 * 4)?;
        let recent_ring = self.device.new_buffer_shared(68 * 4)?;
        unsafe {
            recent_ring.as_mut_slice::<u32>(68).fill(0);
        }
        let sample_meta = self.device.new_buffer_private(4 * 4)?;
        let sample_cands_id = self.device.new_buffer_private(1024 * 4)?;
        let sample_cands_val = self.device.new_buffer_private(1024 * 4)?;

        let fixed_scratch_bytes = tokens_buf.len()
            + logits_buf.len()
            + hidden_buf.len()
            + argmax_out.len()
            + attn_proj.len()
            + attn_part_o.len()
            + attn_part_ml.len()
            + moe_indirect_args.len()
            + argmax_vals.len()
            + argmax_idxs.len()
            + recent_ring.len()
            + sample_meta.len()
            + sample_cands_id.len()
            + sample_cands_val.len();

        let max_blocks = (p.n_phys / p.attn_res_block_size) + 4;
        let dec = self.alloc_workspace(1, max_blocks)?;

        Ok(InklingMetalState {
            kv_k,
            kv_v,
            slot_kv_off,
            slot_kv_cap,
            conv_hist,
            conv_channels,
            kv_cache_bytes,
            max_seq_len: cfg.max_seq_len,
            tokens_buf,
            logits_buf,
            hidden_buf,
            argmax_out,
            attn_proj,
            attn_part_o,
            attn_part_ml,
            moe_indirect_args,
            argmax_vals,
            argmax_idxs,
            recent_ring,
            sample_meta,
            sample_cands_id,
            sample_cands_val,
            checkpoints: [None, None, None],
            fixed_scratch_bytes,
            max_blocks,
            dec,
            prefill: None,
            needs_clear: true,
        })
    }

    fn alloc_workspace(&self, batch_cap: usize, max_blocks: usize) -> Result<InklingBatchScratch, String> {
        let p = &self.p;
        let b = batch_cap.max(1);
        let q_dim = p.n_head * p.head_dim;
        let kv_dim = p.n_head_kv * p.head_dim;
        let rel_dim = p.n_head * p.n_rel;
        let dyn_dim = p.n_head_kv * p.l_cache;
        let total_pairs = b * p.n_expert_used;
        let max_tiles = (total_pairs + 15) / 16 + p.n_expert;

        let x = self.device.new_buffer_private(b * p.n_embd * 4)?;
        let prelude = self.device.new_buffer_private(b * p.n_embd * 4)?;
        let blocks = self.device.new_buffer_private(max_blocks * b * p.n_embd * 4)?;
        let bank_blocks = self.device.new_buffer_private(max_blocks * b * p.n_embd * 4)?;
        let bank_out = self.device.new_buffer_private(b * p.n_embd * 4)?;
        let msgs = self.device.new_buffer_private(4 * b * p.n_embd * 4)?;
        let in_qkv = self.device.new_buffer_private(3 * b * p.n_embd * 4)?;
        let ctrl_in = self.device.new_buffer_private(3 * b * 2 * p.n_embd * 4)?;
        let ctrl_h = self.device.new_buffer_private(3 * b * p.gate_rank.max(4) * 4)?;
        let q = self.device.new_buffer_private(b * q_dim * 4)?;
        let k = self.device.new_buffer_private(b * kv_dim * 4)?;
        let v = self.device.new_buffer_private(b * kv_dim * 4)?;
        let r_vec = self.device.new_buffer_private(b * rel_dim * 4)?;
        let sinks = self.device.new_buffer_private(b * p.n_head * 4)?;
        let attn_gate = self.device.new_buffer_private(b * q_dim * 4)?;
        let attn_out = self.device.new_buffer_private(b * q_dim * 4)?;
        let k_dyn = self.device.new_buffer_private(b * dyn_dim * 4)?;
        let v_dyn = self.device.new_buffer_private(b * dyn_dim * 4)?;
        let router_logits = self.device.new_buffer_private(b * p.n_expert * 4)?;
        let top_exp = self.device.new_buffer_private(total_pairs * 4)?;
        let top_w = self.device.new_buffer_private(total_pairs * 4)?;
        let moe_act_elem_bytes = if b > 1 && self.pso.m4.is_some() { 2 } else { 4 };
        let moe_act = self.device.new_buffer_private(total_pairs * p.n_ff_exp * moe_act_elem_bytes)?;
        let moe_down_unsorted = self.device.new_buffer_private(total_pairs * p.n_embd * 4)?;

        let (moe_tiles, moe_hids, moe_n_tiles, moe_gu_sorted, half_scratch) = if b > 1 {
            let half_elems = (3 * b * p.n_embd)
                .max(total_pairs * p.n_embd)
                .max(b * q_dim);
            (
                self.device.new_buffer_private(max_tiles * 16)?,
                self.device.new_buffer_private(total_pairs * 4)?,
                self.device.new_buffer_private(16)?,
                self.device.new_buffer_private(total_pairs * 2 * p.n_ff_exp * 4)?,
                self.device.new_buffer_private(half_elems * 2)?,
            )
        } else {
            (
                self.device.new_buffer_private(16)?,
                self.device.new_buffer_private(16)?,
                self.device.new_buffer_private(16)?,
                self.device.new_buffer_private(16)?,
                self.device.new_buffer_private(16)?,
            )
        };

        let bytes = x.len()
            + prelude.len()
            + blocks.len()
            + bank_blocks.len()
            + bank_out.len()
            + msgs.len()
            + in_qkv.len()
            + ctrl_in.len()
            + ctrl_h.len()
            + q.len()
            + k.len()
            + v.len()
            + r_vec.len()
            + sinks.len()
            + attn_gate.len()
            + attn_out.len()
            + k_dyn.len()
            + v_dyn.len()
            + router_logits.len()
            + top_exp.len()
            + top_w.len()
            + moe_act.len()
            + moe_down_unsorted.len()
            + moe_tiles.len()
            + moe_hids.len()
            + moe_n_tiles.len()
            + moe_gu_sorted.len()
            + half_scratch.len();

        Ok(InklingBatchScratch {
            cap: b,
            x,
            prelude,
            blocks,
            bank_blocks,
            bank_out,
            msgs,
            in_qkv,
            ctrl_in,
            ctrl_h,
            q,
            k,
            v,
            r_vec,
            sinks,
            attn_gate,
            attn_out,
            k_dyn,
            v_dyn,
            router_logits,
            top_exp,
            top_w,
            moe_act,
            moe_down_unsorted,
            moe_tiles,
            moe_hids,
            moe_n_tiles,
            moe_gu_sorted,
            half_scratch,
            bytes,
        })
    }

    fn ensure_prefill_cap(&self, st: &mut InklingMetalState, need: usize) -> Result<(), String> {
        if need <= 1 {
            return Ok(());
        }
        if st.prefill.as_ref().is_some_and(|pf| need <= pf.cap) {
            return Ok(());
        }
        let target = need.max(64).min(PREFILL_CHUNK);
        st.prefill = Some(self.alloc_workspace(target, st.max_blocks)?);
        Ok(())
    }

    /// Drop the multi-hundred-MB prefill workspace once prompt eval finishes, leaving only the
    /// permanent ~1 MB SLC-hot decode workspace resident during token generation!
    pub fn release_prefill_scratch(&self, st: &mut InklingMetalState) {
        if st.has_large_prefill_scratch() {
            st.prefill = None;
        }
    }

    pub fn forward_single(
        &self,
        st: &mut InklingMetalState,
        logits: &mut [f32],
        token: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<Vec<f32>, String> {
        let mode = if compute_logits {
            OutputMode::CpuLogits
        } else {
            OutputMode::Hidden
        };
        let cb = self.submit_chunk_inner(st, InputTokens::HostSlot(&[token], 0), pos, mode)?;
        cb.wait_until_completed();
        if self.profile {
            let gpu_ms = cb.gpu_duration_ms();
            eprintln!(
                "[metal-prof] T=1 pos={pos} logits={compute_logits} gpu={gpu_ms:.2} ms ({:.1} tok/s)",
                1e3 / gpu_ms.max(1e-3)
            );
        }
        if compute_logits {
            unsafe {
                let src = st.logits_buf.as_slice::<f32>(self.p.vocab_unpadded);
                logits[..self.p.vocab_unpadded].copy_from_slice(src);
            }
            Ok(Vec::new())
        } else {
            Ok(unsafe { st.hidden_buf.as_slice::<f32>(self.p.n_embd).to_vec() })
        }
    }

    pub fn prefill_batch(
        &self,
        st: &mut InklingMetalState,
        logits: &mut [f32],
        tokens: &[u32],
        pos_start: usize,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.ensure_prefill_cap(st, tokens.len().min(PREFILL_CHUNK))?;
        let mut offset = 0usize;
        let mut slot = 0usize;
        let mut prev_cb: Option<(OwnedMetalCmdBuf, usize, usize, bool)> = None;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            let is_last = offset + chunk_len == tokens.len();
            let mode = if is_last {
                OutputMode::CpuLogits
            } else {
                OutputMode::Hidden
            };
            let cb = self.submit_chunk_inner(
                st,
                InputTokens::HostSlot(&tokens[offset..offset + chunk_len], slot),
                pos_start + offset,
                mode,
            )?;
            if let Some((pcb, p_len, p_pos, p_last)) = prev_cb.take() {
                pcb.wait_until_completed();
                if self.profile {
                    let gpu_ms = pcb.gpu_duration_ms();
                    eprintln!(
                        "[metal-prof] T={p_len} pos={p_pos} logits={p_last} gpu={gpu_ms:.2} ms ({:.1} tok/s)",
                        (p_len as f64) / (gpu_ms.max(1e-3) / 1e3)
                    );
                }
            }
            prev_cb = Some((cb, chunk_len, pos_start + offset, is_last));
            slot ^= 1;
            offset += chunk_len;
        }
        if let Some((pcb, p_len, p_pos, p_last)) = prev_cb {
            pcb.wait_until_completed();
            if self.profile {
                let gpu_ms = pcb.gpu_duration_ms();
                eprintln!(
                    "[metal-prof] T={p_len} pos={p_pos} logits={p_last} gpu={gpu_ms:.2} ms ({:.1} tok/s)",
                    (p_len as f64) / (gpu_ms.max(1e-3) / 1e3)
                );
            }
            unsafe {
                let src = st.logits_buf.as_slice::<f32>(self.p.vocab_unpadded);
                logits[..self.p.vocab_unpadded].copy_from_slice(src);
            }
        }
        Ok(())
    }

    pub fn seed_recent_ring(&self, st: &mut InklingMetalState, tokens: &[u32]) {
        let start = tokens.len().saturating_sub(64);
        let tail = &tokens[start..];
        let n = tail.len();
        unsafe {
            let ring = st.recent_ring.as_mut_slice::<u32>(68);
            ring[0] = n as u32;
            ring[1] = n as u32;
            ring[2] = 0;
            ring[3] = 0;
            ring[4..4 + n].copy_from_slice(tail);
        }
    }

    /// Save ShortConv history and SWA KV slices into checkpoint slot `slot` (0 or 1).
    pub fn save_checkpoint(&self, st: &mut InklingMetalState, slot: usize) -> Result<(), String> {
        debug_assert!(slot < st.checkpoints.len());
        let kv_dim = self.p.n_head_kv * self.p.head_dim;
        let swa_bytes: usize = self
            .slot_is_swa
            .iter()
            .enumerate()
            .filter(|(_, &is_swa)| is_swa)
            .map(|(s, _)| (st.slot_kv_cap[s] as usize) * kv_dim * 2)
            .sum();
        if st.checkpoints[slot].is_none() {
            let conv_hist = self.device.new_buffer_private(st.conv_hist.len())?;
            let (swa_k, swa_v) = if swa_bytes > 0 {
                (
                    Some(self.device.new_buffer_private(swa_bytes)?),
                    Some(self.device.new_buffer_private(swa_bytes)?),
                )
            } else {
                (None, None)
            };
            st.checkpoints[slot] = Some(InklingCheckpoint {
                conv_hist,
                swa_k,
                swa_v,
            });
        }
        let ckpt = st.checkpoints[slot].as_ref().unwrap();
        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        let blit = cb.blit_encoder();
        blit.copy_buffer(&st.conv_hist, 0, &ckpt.conv_hist, 0, st.conv_hist.len());
        if let (Some(ref dk), Some(ref dv)) = (&ckpt.swa_k, &ckpt.swa_v) {
            let mut dst_off = 0usize;
            for (s, &is_swa) in self.slot_is_swa.iter().enumerate() {
                if !is_swa {
                    continue;
                }
                let src_off = (st.slot_kv_off[s] as usize) * 2;
                let sz = (st.slot_kv_cap[s] as usize) * kv_dim * 2;
                blit.copy_buffer(&st.kv_k, src_off, dk, dst_off, sz);
                blit.copy_buffer(&st.kv_v, src_off, dv, dst_off, sz);
                dst_off += sz;
            }
        }
        blit.end();
        cb.commit();
        Ok(())
    }

    /// Restore ShortConv history and SWA KV slices from checkpoint slot `slot` (0 or 1).
    pub fn restore_checkpoint(&self, st: &mut InklingMetalState, slot: usize) -> Result<(), String> {
        debug_assert!(slot < st.checkpoints.len());
        st.needs_clear = false;
        let Some(ref ckpt) = st.checkpoints[slot] else {
            return Ok(());
        };
        let kv_dim = self.p.n_head_kv * self.p.head_dim;
        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        let blit = cb.blit_encoder();
        blit.copy_buffer(&ckpt.conv_hist, 0, &st.conv_hist, 0, st.conv_hist.len());
        if let (Some(ref sk), Some(ref sv)) = (&ckpt.swa_k, &ckpt.swa_v) {
            let mut src_off = 0usize;
            for (s, &is_swa) in self.slot_is_swa.iter().enumerate() {
                if !is_swa {
                    continue;
                }
                let dst_off = (st.slot_kv_off[s] as usize) * 2;
                let sz = (st.slot_kv_cap[s] as usize) * kv_dim * 2;
                blit.copy_buffer(sk, src_off, &st.kv_k, dst_off, sz);
                blit.copy_buffer(sv, src_off, &st.kv_v, dst_off, sz);
                src_off += sz;
            }
        }
        blit.end();
        cb.commit();
        Ok(())
    }

    /// Compute exact VRAM bytes needed to snapshot full live GPU state for `tok_len` cached tokens.
    pub fn snapshot_bytes_for_len(&self, st: &InklingMetalState, tok_len: usize) -> usize {
        let kv_dim = self.p.n_head_kv * self.p.head_dim;
        let kv_half: usize = self
            .slot_is_swa
            .iter()
            .enumerate()
            .map(|(s, &is_swa)| {
                let cap = st.slot_kv_cap[s] as usize;
                let n = if is_swa { cap } else { tok_len.min(cap) };
                n * kv_dim * 2
            })
            .sum();
        kv_half * 2 + st.conv_hist.len()
    }

    /// Snapshot FULL live Inkling GPU state (`[0..tok_len]` full KV + SWA KV + ShortConv history).
    pub fn save_session_snapshot(
        &self,
        st: &InklingMetalState,
        tok_len: usize,
    ) -> Result<InklingSessionSnapshot, String> {
        let kv_dim = self.p.n_head_kv * self.p.head_dim;
        let kv_half: usize = self
            .slot_is_swa
            .iter()
            .enumerate()
            .map(|(s, &is_swa)| {
                let cap = st.slot_kv_cap[s] as usize;
                let n = if is_swa { cap } else { tok_len.min(cap) };
                n * kv_dim * 2
            })
            .sum();
        let kv_k = self.device.new_buffer_private(kv_half.max(16))?;
        let kv_v = self.device.new_buffer_private(kv_half.max(16))?;
        let conv_hist = self.device.new_buffer_private(st.conv_hist.len())?;
        let total_bytes = kv_half * 2 + st.conv_hist.len();

        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        let blit = cb.blit_encoder();
        blit.copy_buffer(&st.conv_hist, 0, &conv_hist, 0, st.conv_hist.len());
        let mut dst_off = 0usize;
        for (s, &is_swa) in self.slot_is_swa.iter().enumerate() {
            let cap = st.slot_kv_cap[s] as usize;
            let n = if is_swa { cap } else { tok_len.min(cap) };
            let sz = n * kv_dim * 2;
            if sz > 0 {
                let src_off = (st.slot_kv_off[s] as usize) * 2;
                blit.copy_buffer(&st.kv_k, src_off, &kv_k, dst_off, sz);
                blit.copy_buffer(&st.kv_v, src_off, &kv_v, dst_off, sz);
                dst_off += sz;
            }
        }
        blit.end();
        cb.commit();
        cb.wait_until_completed();

        Ok(InklingSessionSnapshot {
            tok_len,
            total_bytes,
            kv_k,
            kv_v,
            conv_hist,
        })
    }

    /// Restore FULL Inkling GPU state from a previously saved `InklingSessionSnapshot`.
    pub fn restore_session_snapshot(
        &self,
        st: &mut InklingMetalState,
        snap: &InklingSessionSnapshot,
    ) -> Result<(), String> {
        st.needs_clear = false;
        let kv_dim = self.p.n_head_kv * self.p.head_dim;
        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        let blit = cb.blit_encoder();
        blit.copy_buffer(&snap.conv_hist, 0, &st.conv_hist, 0, st.conv_hist.len());
        let mut src_off = 0usize;
        for (s, &is_swa) in self.slot_is_swa.iter().enumerate() {
            let cap = st.slot_kv_cap[s] as usize;
            let n = if is_swa { cap } else { snap.tok_len.min(cap) };
            let sz = n * kv_dim * 2;
            if sz > 0 {
                let dst_off = (st.slot_kv_off[s] as usize) * 2;
                blit.copy_buffer(&snap.kv_k, src_off, &st.kv_k, dst_off, sz);
                blit.copy_buffer(&snap.kv_v, src_off, &st.kv_v, dst_off, sz);
                src_off += sz;
            }
        }
        blit.end();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    pub fn prefill_hidden_batch(
        &self,
        st: &mut InklingMetalState,
        tokens: &[u32],
        pos_start: usize,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.ensure_prefill_cap(st, tokens.len().min(PREFILL_CHUNK))?;
        let mut offset = 0usize;
        let mut slot = 0usize;
        let mut prev_cb: Option<OwnedMetalCmdBuf> = None;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            let cb = self.submit_chunk_inner(
                st,
                InputTokens::HostSlot(&tokens[offset..offset + chunk_len], slot),
                pos_start + offset,
                OutputMode::Hidden,
            )?;
            if let Some(pcb) = prev_cb.take() {
                pcb.wait_until_completed();
            }
            prev_cb = Some(cb);
            slot ^= 1;
            offset += chunk_len;
        }
        if let Some(pcb) = prev_cb {
            pcb.wait_until_completed();
        }
        Ok(())
    }

    /// Submit batched prefill with GPU-side greedy argmax into `argmax_out[out_slot & 3]`.
    pub fn submit_prefill_batch_greedy(
        &self,
        st: &mut InklingMetalState,
        tokens: &[u32],
        pos_start: usize,
        out_slot: usize,
    ) -> Result<PendingGreedy, String> {
        let sp = GpuSampleParams {
            vocab_size: self.p.vocab_unpadded as u32,
            n_blocks: 256,
            out_slot: (out_slot & 3) as u32,
            top_k: 1,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            rng_lo: 1,
            rng_hi: 0,
            _pad: 0,
        };
        self.submit_prefill_batch_sample(st, tokens, pos_start, sp)
    }

    pub fn submit_prefill_batch_sample(
        &self,
        st: &mut InklingMetalState,
        tokens: &[u32],
        pos_start: usize,
        sample: GpuSampleParams,
    ) -> Result<PendingGreedy, String> {
        if tokens.is_empty() {
            return Err("empty prefill tokens".into());
        }
        self.ensure_prefill_cap(st, tokens.len().min(PREFILL_CHUNK))?;
        let mut offset = 0usize;
        let mut slot = 0usize;
        let mut prev_cb: Option<OwnedMetalCmdBuf> = None;
        let mut last_pending = None;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            let is_last = offset + chunk_len == tokens.len();
            let mode = if is_last {
                OutputMode::GpuSample(sample)
            } else {
                OutputMode::Hidden
            };
            let cb = self.submit_chunk_inner(
                st,
                InputTokens::HostSlot(&tokens[offset..offset + chunk_len], slot),
                pos_start + offset,
                mode,
            )?;
            if let Some(pcb) = prev_cb.take() {
                pcb.wait_until_completed();
            }
            if is_last {
                last_pending = Some(PendingGreedy {
                    cb,
                    pos: pos_start + offset,
                    t_len: chunk_len,
                    out_slot: sample.out_slot as usize,
                });
            } else {
                prev_cb = Some(cb);
            }
            slot ^= 1;
            offset += chunk_len;
        }
        Ok(last_pending.unwrap())
    }

    /// Zero-bubble GPU-chained decode step: reads input token DIRECTLY from `argmax_out[in_slot & 3]`
    /// on GPU (produced by the previous in-flight command buffer!) and writes next token to `out_slot & 3`!
    pub fn submit_chained_greedy(
        &self,
        st: &mut InklingMetalState,
        in_slot: usize,
        pos: usize,
        out_slot: usize,
    ) -> Result<PendingGreedy, String> {
        let sp = GpuSampleParams {
            vocab_size: self.p.vocab_unpadded as u32,
            n_blocks: 256,
            out_slot: (out_slot & 3) as u32,
            top_k: 1,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            rng_lo: 1,
            rng_hi: 0,
            _pad: 0,
        };
        self.submit_chained_sample(st, in_slot, pos, sp)
    }

    pub fn submit_chained_sample(
        &self,
        st: &mut InklingMetalState,
        in_slot: usize,
        pos: usize,
        sample: GpuSampleParams,
    ) -> Result<PendingGreedy, String> {
        let cb = self.submit_chunk_inner(
            st,
            InputTokens::ArgmaxSlot(in_slot),
            pos,
            OutputMode::GpuSample(sample),
        )?;
        Ok(PendingGreedy {
            cb,
            pos,
            t_len: 1,
            out_slot: sample.out_slot as usize,
        })
    }

    pub fn submit_token_sample(
        &self,
        st: &mut InklingMetalState,
        token: u32,
        pos: usize,
        sample: GpuSampleParams,
    ) -> Result<PendingGreedy, String> {
        let cb = self.submit_chunk_inner(
            st,
            InputTokens::HostSlot(&[token], 0),
            pos,
            OutputMode::GpuSample(sample),
        )?;
        Ok(PendingGreedy {
            cb,
            pos,
            t_len: 1,
            out_slot: sample.out_slot as usize,
        })
    }

    /// Wait for an in-flight `PendingGreedy` GPU forward pass and read its 4-byte greedy token ID.
    pub fn finish_greedy(&self, st: &InklingMetalState, pending: PendingGreedy) -> u32 {
        pending.cb.wait_until_completed();
        if self.profile {
            let gpu_ms = pending.cb.gpu_duration_ms();
            eprintln!(
                "[metal-prof] T={} pos={} greedy_chain=true gpu={gpu_ms:.2} ms ({:.1} tok/s)",
                pending.t_len,
                pending.pos,
                (pending.t_len as f64) / (gpu_ms.max(1e-3) / 1e3)
            );
        }
        unsafe { st.argmax_out.as_slice::<u32>(4)[pending.out_slot & 3] }
    }

    fn submit_chunk_inner(
        &self,
        st: &mut InklingMetalState,
        input: InputTokens<'_>,
        pos_start: usize,
        mode: OutputMode,
    ) -> Result<OwnedMetalCmdBuf, String> {
        let t_len = match input {
            InputTokens::HostSlot(tokens, _) => tokens.len(),
            InputTokens::ArgmaxSlot(_) => 1,
        };
        if pos_start + t_len > st.max_seq_len {
            return Err(format!(
                "sequence position {} exceeds configured context length {}",
                pos_start + t_len - 1,
                st.max_seq_len
            ));
        }

        if t_len > 1 {
            self.ensure_prefill_cap(st, t_len)?;
        }

        // Write host token IDs into the selected 2-deep ping-pong slot (skipped for GPU-chained decode!)
        if let InputTokens::HostSlot(tokens, slot) = input {
            let base = (slot & 1) * PREFILL_CHUNK;
            unsafe {
                let dst = st.tokens_buf.as_mut_slice::<u32>(2 * PREFILL_CHUNK);
                dst[base..base + t_len].copy_from_slice(tokens);
            }
        }

        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        if st.needs_clear {
            let blit = cb.blit_encoder();
            blit.fill_buffer(&st.conv_hist, 0, st.conv_hist.len(), 0);
            blit.end();
            st.needs_clear = false;
        }
        let ws: &InklingBatchScratch = if t_len == 1 {
            &st.dec
        } else {
            st.prefill.as_ref().unwrap()
        };
        let enc = cb.compute_encoder();
        let p = &self.p;
        let n_embd = p.n_embd;
        let block_stride = (t_len * n_embd) as u32;

        // 1. Token Embedding + RMSNorm -> ws.x [T, n_embd]
        {
            let ep = EmbedParams {
                emb_off: self.token_embd_off,
                norm_off: self.token_embd_norm_off,
                n_embd: n_embd as u32,
                vocab_unpadded: p.vocab_unpadded as u32,
                rms_eps: p.rms_eps,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.embed_rmsnorm);
            enc.set_buffer(&self.weights_buf, 0, 0);
            match input {
                InputTokens::HostSlot(_, slot) => {
                    enc.set_buffer(&st.tokens_buf, (slot & 1) * PREFILL_CHUNK * 4, 1)
                }
                InputTokens::ArgmaxSlot(in_slot) => {
                    enc.set_buffer(&st.argmax_out, (in_slot & 3) * 4, 1)
                }
            }
            enc.set_buffer(&ws.x, 0, 2);
            enc.set_bytes(&ep, 3);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
        }

        let mut n_blocks = 0usize;

        if p.is_loop {
            // Prelude: [0..core_start)
            for il in 0..p.core_start {
                self.encode_layer(&enc, st, ws, il, il, pos_start, t_len, block_stride, &mut n_blocks, None);
            }

            // Save prelude = x, prelude_n_blocks = n_blocks
            self.encode_copy(&enc, &ws.x, 0, &ws.prelude, 0, t_len * n_embd);
            let prelude_n_blocks = n_blocks;
            let mut bank_n_blocks = 0usize;

            for pass in 0..p.n_passes {
                if pass > 0 {
                    // bank = blocks[prelude_n_blocks + 1 .. n_blocks], bank_out = x
                    bank_n_blocks = n_blocks.saturating_sub(prelude_n_blocks + 1);
                    if bank_n_blocks > 0 {
                        let src_off = (prelude_n_blocks + 1) * t_len * n_embd * 4;
                        self.encode_copy(
                            &enc,
                            &ws.blocks,
                            src_off,
                            &ws.bank_blocks,
                            0,
                            bank_n_blocks * t_len * n_embd,
                        );
                    }
                    self.encode_copy(&enc, &ws.x, 0, &ws.bank_out, 0, t_len * n_embd);
                    // Reset x = prelude, blocks = prelude_blocks
                    self.encode_copy(&enc, &ws.prelude, 0, &ws.x, 0, t_len * n_embd);
                    n_blocks = prelude_n_blocks;
                }

                for ip in p.core_start..p.core_end {
                    let slot = if pass == 0 {
                        ip
                    } else {
                        p.n_phys + (pass - 1) * (p.core_end - p.core_start) + (ip - p.core_start)
                    };
                    if pass == 0 {
                        self.encode_layer(
                            &enc,
                            st,
                            ws,
                            slot,
                            ip,
                            pos_start,
                            t_len,
                            block_stride,
                            &mut n_blocks,
                            None,
                        );
                    } else {
                        let loop_l = &self.loop_layers[ip - p.core_start];
                        // Compute 4 cross-pass messages via mix_states(bank, bank_out, msg_query)
                        let mp = MixParams {
                            queries_off: loop_l.msg_query,
                            norm0_off: 0,
                            norm1_off: 0,
                            norm2_off: 0,
                            n_blocks: bank_n_blocks as u32,
                            n_queries: 4,
                            n_embd: n_embd as u32,
                            t_len: t_len as u32,
                            block_stride,
                            block_start: 0,
                            apply_norm: 0,
                            rms_eps: p.rms_eps,
                        };
                        self.encode_mix_states(&enc, &ws.bank_blocks, &ws.bank_out, &ws.msgs, &mp);

                        self.encode_layer(
                            &enc,
                            st,
                            ws,
                            slot,
                            ip,
                            pos_start,
                            t_len,
                            block_stride,
                            &mut n_blocks,
                            Some(loop_l),
                        );
                    }
                }
            }

            // Postlude: [core_end..n_phys)
            for il in p.core_end..p.n_phys {
                self.encode_layer(&enc, st, ws, il, il, pos_start, t_len, block_stride, &mut n_blocks, None);
            }
        } else {
            for il in 0..p.n_phys {
                self.encode_layer(&enc, st, ws, il, il, pos_start, t_len, block_stride, &mut n_blocks, None);
            }
        }

        // Final output residual mix + output RMSNorm -> ws.in_qkv [T, n_embd]
        {
            let mp = MixParams {
                queries_off: self.output_res_query_off,
                norm0_off: self.output_norm_off,
                norm1_off: 0,
                norm2_off: 0,
                n_blocks: n_blocks as u32,
                n_queries: 1,
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                block_stride,
                block_start: 0,
                apply_norm: 1,
                rms_eps: p.rms_eps,
            };
            self.encode_mix_states(&enc, &ws.blocks, &ws.x, &ws.in_qkv, &mp);
        }

        let last_off_bytes = (t_len - 1) * n_embd * 4;
        match mode {
            OutputMode::CpuLogits => {
                let lmp = Q8MvParams {
                    w_off: self.output_weight_off,
                    n: p.vocab_unpadded as u32,
                    k: n_embd as u32,
                    softcap: p.final_softcap,
                    _pad: 0,
                };
                enc.set_pipeline(&self.pso.q8_0_mv);
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.in_qkv, last_off_bytes, 1);
                enc.set_buffer(&st.logits_buf, 0, 2);
                enc.set_bytes(&lmp, 3);
                let grid_x = (p.vocab_unpadded + 3) / 4;
                enc.dispatch_threadgroups(MtlSize::new(grid_x, 1, 1), MtlSize::new(32, 4, 1));
            }
            OutputMode::GpuSample(mut sp) => {
                sp.vocab_size = p.vocab_unpadded as u32;
                sp.n_blocks = 256;
                sp.out_slot &= 3;
                let pure_greedy = sp.is_pure_greedy();
                let lmp = Q8MvParams {
                    w_off: self.output_weight_off,
                    n: p.vocab_unpadded as u32,
                    k: n_embd as u32,
                    softcap: if pure_greedy { 0.0 } else { p.final_softcap },
                    _pad: 0,
                };
                enc.set_pipeline(&self.pso.q8_0_mv);
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.in_qkv, last_off_bytes, 1);
                enc.set_buffer(&st.logits_buf, 0, 2);
                enc.set_bytes(&lmp, 3);
                let grid_x = (p.vocab_unpadded + 3) / 4;
                enc.dispatch_threadgroups(MtlSize::new(grid_x, 1, 1), MtlSize::new(32, 4, 1));

                let vocab_u32 = p.vocab_unpadded as u32;
                if pure_greedy {
                    enc.set_pipeline(&self.pso.argmax_stage1);
                    enc.set_buffer(&st.logits_buf, 0, 0);
                    enc.set_buffer(&st.argmax_vals, 0, 1);
                    enc.set_buffer(&st.argmax_idxs, 0, 2);
                    enc.set_bytes(&vocab_u32, 3);
                    enc.dispatch_threadgroups(MtlSize::new(256, 1, 1), MtlSize::new(256, 1, 1));

                    enc.set_pipeline(&self.pso.argmax_stage2);
                    enc.set_buffer(&st.argmax_vals, 0, 0);
                    enc.set_buffer(&st.argmax_idxs, 0, 1);
                    enc.set_buffer(&st.argmax_out, (sp.out_slot as usize) * 4, 2);
                    enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
                } else {
                    if sp.repeat_penalty > 1.0 && sp.repeat_last_n > 0 {
                        enc.set_pipeline(&self.pso.apply_repeat_penalty);
                        enc.set_buffer(&st.logits_buf, 0, 0);
                        enc.set_buffer(&st.recent_ring, 0, 1);
                        enc.set_bytes(&sp, 2);
                        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(64, 1, 1));
                    }

                    enc.set_pipeline(&self.pso.argmax_stage1);
                    enc.set_buffer(&st.logits_buf, 0, 0);
                    enc.set_buffer(&st.argmax_vals, 0, 1);
                    enc.set_buffer(&st.argmax_idxs, 0, 2);
                    enc.set_bytes(&vocab_u32, 3);
                    enc.dispatch_threadgroups(MtlSize::new(256, 1, 1), MtlSize::new(256, 1, 1));

                    enc.set_pipeline(&self.pso.sample_prep);
                    enc.set_buffer(&st.argmax_vals, 0, 0);
                    enc.set_buffer(&st.argmax_idxs, 0, 1);
                    enc.set_buffer(&st.sample_meta, 0, 2);
                    enc.set_buffer(&st.sample_cands_id, 0, 3);
                    enc.set_buffer(&st.sample_cands_val, 0, 4);
                    enc.set_buffer(&st.argmax_out, 0, 5);
                    enc.set_buffer(&st.recent_ring, 0, 6);
                    enc.set_bytes(&sp, 7);
                    enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

                    if !sp.is_greedy() {
                        let collect_blocks = (p.vocab_unpadded + 1023) / 1024;
                        enc.set_pipeline(&self.pso.sample_collect);
                        enc.set_buffer(&st.logits_buf, 0, 0);
                        enc.set_buffer(&st.sample_meta, 0, 1);
                        enc.set_buffer(&st.sample_cands_id, 0, 2);
                        enc.set_buffer(&st.sample_cands_val, 0, 3);
                        enc.set_bytes(&sp, 4);
                        enc.dispatch_threadgroups(
                            MtlSize::new(collect_blocks, 1, 1),
                            MtlSize::new(256, 1, 1),
                        );

                        enc.set_pipeline(&self.pso.sample_draw);
                        enc.set_buffer(&st.sample_meta, 0, 0);
                        enc.set_buffer(&st.sample_cands_id, 0, 1);
                        enc.set_buffer(&st.sample_cands_val, 0, 2);
                        enc.set_buffer(&st.argmax_out, 0, 3);
                        enc.set_buffer(&st.recent_ring, 0, 4);
                        enc.set_bytes(&sp, 5);
                        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(512, 1, 1));
                    }
                }
            }
            OutputMode::Hidden => {
                self.encode_copy(&enc, &ws.in_qkv, last_off_bytes, &st.hidden_buf, 0, n_embd);
            }
        }

        enc.end();
        let owned = cb.retain_owned();
        cb.commit();
        Ok(owned)
    }

    #[inline]
    fn encode_mix_states(
        &self,
        enc: &MetalComputeEncoder<'_>,
        blocks: &MetalBuffer,
        cur: &MetalBuffer,
        out: &MetalBuffer,
        mp: &MixParams,
    ) {
        let n4 = (mp.n_embd / 4) as usize;
        if mp.t_len == 1 && n4 <= 1024 && mp.n_blocks + 1 <= 12 {
            let tg = ((n4 + 31) / 32) * 32;
            enc.set_pipeline(&self.pso.mix_states_dec_1pass);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(blocks, 0, 1);
            enc.set_buffer(cur, 0, 2);
            enc.set_buffer(out, 0, 3);
            enc.set_bytes(mp, 4);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(tg, 1, 1));
        } else {
            enc.set_pipeline(&self.pso.mix_states);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(blocks, 0, 1);
            enc.set_buffer(cur, 0, 2);
            enc.set_buffer(out, 0, 3);
            enc.set_bytes(mp, 4);
            enc.dispatch_threadgroups(MtlSize::new(mp.t_len as usize, 1, 1), MtlSize::new(256, 1, 1));
        }
    }

    #[inline]
    fn encode_f32_to_f16(
        &self,
        enc: &MetalComputeEncoder<'_>,
        src: &MetalBuffer,
        src_off: usize,
        dst: &MetalBuffer,
        dst_off: usize,
        n_f32: usize,
    ) {
        let n_f4 = (n_f32 / 4) as u32;
        enc.set_pipeline(&self.pso.f32_to_f16);
        enc.set_buffer(src, src_off, 0);
        enc.set_buffer(dst, dst_off, 1);
        enc.set_bytes(&n_f4, 2);
        let tgs = (n_f4 as usize + 255) / 256;
        enc.dispatch_threadgroups(MtlSize::new(tgs, 1, 1), MtlSize::new(256, 1, 1));
    }

    #[inline]
    fn encode_copy(
        &self,
        enc: &MetalComputeEncoder<'_>,
        src: &MetalBuffer,
        src_off: usize,
        dst: &MetalBuffer,
        dst_off: usize,
        n_f32: usize,
    ) {
        let n_f4 = (n_f32 / 4) as u32;
        enc.set_pipeline(&self.pso.copy_f32);
        enc.set_buffer(src, src_off, 0);
        enc.set_buffer(dst, dst_off, 1);
        enc.set_bytes(&n_f4, 2);
        let tgs = (n_f4 as usize + 255) / 256;
        enc.dispatch_threadgroups(MtlSize::new(tgs, 1, 1), MtlSize::new(256, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &InklingMetalState,
        ws: &InklingBatchScratch,
        slot: usize,
        phys: usize,
        pos_start: usize,
        t_len: usize,
        block_stride: u32,
        n_blocks: &mut usize,
        loop_ctx: Option<&LoopLayerOffs>,
    ) {
        let p = &self.p;
        let layer = &self.layers[phys];
        let n_embd = p.n_embd;
        let q_dim = p.n_head * p.head_dim;
        let kv_dim = p.n_head_kv * p.head_dim;
        let rel_dim = p.n_head * p.n_rel;
        let dyn_dim = p.n_head_kv * p.l_cache;
        let h_len = p.l_cache - 1;
        let slot_conv_base = (slot * st.conv_channels * h_len) as u64;
        let kv_slot_off = st.slot_kv_off[slot];
        let kv_cap = st.slot_kv_cap[slot];
        let is_decode = t_len == 1;

        // 256-byte-aligned float offsets inside st.attn_proj (used for switchless decode)
        let dec_q_off = 0usize;
        let dec_k_off = align64(q_dim);
        let dec_v_off = dec_k_off + align64(kv_dim);
        let dec_gate_off = dec_v_off + align64(kv_dim);
        let dec_rel_off = dec_gate_off + align64(q_dim);
        let dec_sink_off = dec_rel_off + align64(rel_dim);
        let dec_kdyn_off = dec_sink_off + align64(p.n_head);
        let dec_vdyn_off = dec_kdyn_off + align64(dyn_dim);

        // Note: ws.x holds inp_sa untouched until Step 8 (Wo writes into ws.in_qkv -> 0 inp_sa copy!)

        // 1. Attention residual mix + optional cross-pass loop control + input RMSNorm(s)
        let shared_qkv_inp = layer.is_swa && loop_ctx.is_none();
        if layer.attn_res_query == 0 {
            // Layer 0 (SWA, pass 0): no attn_res_query -> directly RMSNorm(x) into in_qkv[0]
            let rp = RmsNormParams {
                norm0_off: layer.attn_norm,
                norm1_off: 0,
                norm2_off: 0,
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                separate_norms: 0,
                rms_eps: p.rms_eps,
            };
            enc.set_pipeline(&self.pso.rmsnorm_multi);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.x, 0, 1);
            enc.set_buffer(&ws.in_qkv, 0, 2);
            enc.set_bytes(&rp, 3);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
        } else if let Some(loop_l) = loop_ctx {
            // Looped core pass > 0: mix -> loop_ctrl(Q,K,V) -> RMSNorm(3 streams)
            let nq = if layer.is_swa { 1u32 } else { 3u32 };
            let mp = MixParams {
                queries_off: layer.attn_res_query,
                norm0_off: 0,
                norm1_off: 0,
                norm2_off: 0,
                n_blocks: *n_blocks as u32,
                n_queries: nq,
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                block_stride,
                block_start: 0,
                apply_norm: 0,
                rms_eps: p.rms_eps,
            };
            self.encode_mix_states(enc, &ws.blocks, &ws.x, &ws.in_qkv, &mp);

            // Prep ctrl_in[0..3] (and broadcast in_qkv[0] -> [1..3] if SWA)
            let lp = LoopPrepParams {
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                cur_broadcast: u32::from(layer.is_swa),
                msg_base_idx: 0,
            };
            enc.set_pipeline(self.pso.loop_ctrl_prep.as_ref().unwrap());
            enc.set_buffer(&ws.in_qkv, 0, 0);
            enc.set_buffer(&ws.msgs, 0, 1);
            enc.set_buffer(&ws.ctrl_in, 0, 2);
            enc.set_buffer(&ws.in_qkv, 0, 3);
            enc.set_bytes(&lp, 4);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 3, 1), MtlSize::new(256, 1, 1));

            // ctrl_down: [3, T, 2*n_embd] -> [3, T, gate_rank]
            if is_decode {
                let fp = F32MvMultiParams {
                    w_off: [loop_l.ctrl_down[0], loop_l.ctrl_down[1], loop_l.ctrl_down[2]],
                    n: p.gate_rank as u32,
                    k: (2 * n_embd) as u32,
                    x_stride: (2 * n_embd) as u32,
                    y_stride: p.gate_rank as u32,
                };
                enc.set_pipeline(&self.pso.f32_mv_multi);
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.ctrl_in, 0, 1);
                enc.set_buffer(&ws.ctrl_h, 0, 2);
                enc.set_bytes(&fp, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new(p.gate_rank, 1, 3),
                    MtlSize::new(32, 16, 1),
                );
            } else {
                self.encode_f32_mm_multi(
                    enc,
                    [loop_l.ctrl_down[0], loop_l.ctrl_down[1], loop_l.ctrl_down[2]],
                    3,
                    &ws.ctrl_in,
                    &ws.ctrl_h,
                    t_len,
                    p.gate_rank,
                    2 * n_embd,
                );
            }

            // Fused gain + forget + tanh + apply -> in-place update of ws.in_qkv[0..3]
            let ap = LoopApplyParams {
                gain_off: [loop_l.ctrl_gain[0], loop_l.ctrl_gain[1], loop_l.ctrl_gain[2]],
                forget_off: [
                    loop_l.ctrl_forget[0],
                    loop_l.ctrl_forget[1],
                    loop_l.ctrl_forget[2],
                ],
                n_embd: n_embd as u32,
                rank: p.gate_rank as u32,
                t_len: t_len as u32,
                msg_base_idx: 0,
            };
            if !is_decode
                && p.gate_rank == 64
                && self
                    .pso
                    .m4
                    .as_ref()
                    .and_then(|m| m.loop_ctrl_apply_m4.as_ref())
                    .is_some()
            {
                enc.set_pipeline(
                    self.pso
                        .m4
                        .as_ref()
                        .unwrap()
                        .loop_ctrl_apply_m4
                        .as_ref()
                        .unwrap(),
                );
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.ctrl_h, 0, 1);
                enc.set_buffer(&ws.msgs, 0, 2);
                enc.set_buffer(&ws.in_qkv, 0, 3);
                enc.set_bytes(&ap, 4);
                enc.dispatch_threadgroups(
                    MtlSize::new((n_embd + 63) / 64, (t_len + 31) / 32, 3),
                    MtlSize::new(32, 4, 1),
                );
            } else {
                enc.set_pipeline(self.pso.loop_ctrl_apply.as_ref().unwrap());
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.ctrl_h, 0, 1);
                enc.set_buffer(&ws.msgs, 0, 2);
                enc.set_buffer(&ws.in_qkv, 0, 3);
                enc.set_bytes(&ap, 4);
                enc.dispatch_threadgroups(
                    MtlSize::new((n_embd + 7) / 8, t_len, 3),
                    MtlSize::new(32, 4, 1),
                );
            }

            // RMSNorm all 3 streams in-place
            let rp = RmsNormParams {
                norm0_off: if layer.is_swa { layer.attn_norm } else { layer.q_inp_norm },
                norm1_off: layer.k_inp_norm,
                norm2_off: layer.v_inp_norm,
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                separate_norms: u32::from(!layer.is_swa),
                rms_eps: p.rms_eps,
            };
            enc.set_pipeline(&self.pso.rmsnorm_multi);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.in_qkv, 0, 1);
            enc.set_buffer(&ws.in_qkv, 0, 2);
            enc.set_bytes(&rp, 3);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 3, 1), MtlSize::new(256, 1, 1));
        } else {
            // Non-looped layer > 0: FUSED mix_states + RMSNorm in ONE dispatch!
            let mp = MixParams {
                queries_off: layer.attn_res_query,
                norm0_off: if layer.is_swa { layer.attn_norm } else { layer.q_inp_norm },
                norm1_off: layer.k_inp_norm,
                norm2_off: layer.v_inp_norm,
                n_blocks: *n_blocks as u32,
                n_queries: if layer.is_swa { 1 } else { 3 },
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                block_stride,
                block_start: 0,
                apply_norm: if layer.is_swa { 1 } else { 3 },
                rms_eps: p.rms_eps,
            };
            self.encode_mix_states(enc, &ws.blocks, &ws.x, &ws.in_qkv, &mp);
        }

        // 2. Attention Projections (Q, K, V, Gate, Rel, Sink [, K_dyn, V_dyn])
        let k_inp_idx = if shared_qkv_inp { 0u32 } else { 1u32 };
        let v_inp_idx = if shared_qkv_inp { 0u32 } else { 2u32 };
        if is_decode {
            let mut segs = [SegDesc::default(); 8];
            let mut cur_r = 0u32;
            let mut push_seg = |idx: usize, w_off: u64, rows: u32, inp_idx: u32, out_off: usize| {
                segs[idx] = SegDesc {
                    w_off,
                    row_start: cur_r,
                    row_end: cur_r + rows,
                    inp_idx,
                    out_off: out_off as u32,
                };
                cur_r += rows;
            };
            push_seg(0, layer.wq, q_dim as u32, 0, dec_q_off);
            push_seg(1, layer.wk, kv_dim as u32, k_inp_idx, dec_k_off);
            push_seg(2, layer.wv, kv_dim as u32, v_inp_idx, dec_v_off);
            push_seg(3, layer.w_gate, q_dim as u32, 0, dec_gate_off);
            push_seg(4, layer.w_rel, rel_dim as u32, 0, dec_rel_off);
            push_seg(5, layer.w_sink, p.n_head as u32, 0, dec_sink_off);
            let mut n_segs = 6u32;
            if !layer.is_swa {
                push_seg(6, layer.k_conv_proj, layer.k_conv_proj_rows, k_inp_idx, dec_kdyn_off);
                push_seg(7, layer.v_conv_proj, layer.v_conv_proj_rows, v_inp_idx, dec_vdyn_off);
                n_segs = 8;
            }
            let fp = FusedAttnProjParams {
                segs,
                n_segs,
                n_embd: n_embd as u32,
                total_rows: cur_r,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.fused_attn_proj);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.in_qkv, 0, 1);
            enc.set_buffer(&st.attn_proj, 0, 2);
            enc.set_bytes(&fp, 3);
            enc.dispatch_threadgroups(
                MtlSize::new((cur_r as usize + 7) / 8, 1, 1),
                MtlSize::new(32, 4, 1),
            );
        } else if let Some(ref m4) = self.pso.m4 {
            // Double-Buffered NK=64 Fused ALL 6-8 Q/K/V/Gate/Rel/Sink[/Kdyn/Vdyn] in ONE Metal 4 dispatch!
            let n_inp_streams = if shared_qkv_inp { 1 } else { 3 };
            self.encode_f32_to_f16(enc, &ws.in_qkv, 0, &ws.half_scratch, 0, n_inp_streams * t_len * n_embd);

            let mut segs = [DenseSeg::default(); 8];
            let mut cur_r = 0u32;
            let mut total_tiles = 0u32;
            let mut push_seg = |idx: usize, w_off: u64, rows: u32, inp_idx: u32, out_idx: u32| {
                segs[idx] = DenseSeg {
                    w_off,
                    row_start: cur_r,
                    row_end: cur_r + rows,
                    inp_idx,
                    out_idx,
                };
                cur_r += rows;
                total_tiles += (rows + 31) / 32;
            };
            push_seg(0, layer.wq, q_dim as u32, 0, 0);
            push_seg(1, layer.wk, kv_dim as u32, k_inp_idx, 1);
            push_seg(2, layer.wv, kv_dim as u32, v_inp_idx, 2);
            push_seg(3, layer.w_gate, q_dim as u32, 0, 3);
            push_seg(4, layer.w_rel, rel_dim as u32, 0, 4);
            push_seg(5, layer.w_sink, p.n_head as u32, 0, 5);
            let mut n_segs = 6u32;
            if !layer.is_swa {
                push_seg(6, layer.k_conv_proj, layer.k_conv_proj_rows, k_inp_idx, 6);
                push_seg(7, layer.v_conv_proj, layer.v_conv_proj_rows, v_inp_idx, 7);
                n_segs = 8;
            }
            let fdp = FusedDenseMmParams {
                segs,
                n_segs,
                t_len: t_len as u32,
                k: n_embd as u32,
                total_tiles_n: total_tiles,
            };
            let (fd_pso, grid_x, tg_y) = if t_len >= 128 {
                (&m4.fused_dense_dh128, (t_len + 127) / 128, 4)
            } else {
                (&m4.fused_dense_dh64_2sg, (t_len + 63) / 64, 2)
            };
            enc.set_pipeline(fd_pso);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.half_scratch, 0, 1);
            enc.set_buffer(&ws.q, 0, 2);
            enc.set_buffer(&ws.k, 0, 3);
            enc.set_buffer(&ws.v, 0, 4);
            enc.set_buffer(&ws.attn_gate, 0, 5);
            enc.set_buffer(&ws.r_vec, 0, 6);
            enc.set_buffer(&ws.sinks, 0, 7);
            enc.set_buffer(&ws.k_dyn, 0, 8);
            enc.set_buffer(&ws.v_dyn, 0, 9);
            enc.set_bytes(&fdp, 10);
            enc.dispatch_threadgroups(
                MtlSize::new(grid_x, total_tiles as usize, 1),
                MtlSize::new(32, tg_y, 1),
            );
        } else {
            let k_off = (k_inp_idx as usize) * t_len * n_embd * 4;
            let v_off = (v_inp_idx as usize) * t_len * n_embd * 4;
            self.encode_q8_mm(enc, layer.wq, &ws.in_qkv, 0, &ws.q, 0, t_len, q_dim, n_embd);
            self.encode_q8_mm(enc, layer.wk, &ws.in_qkv, k_off, &ws.k, 0, t_len, kv_dim, n_embd);
            self.encode_q8_mm(enc, layer.wv, &ws.in_qkv, v_off, &ws.v, 0, t_len, kv_dim, n_embd);
            self.encode_q8_mm(enc, layer.w_gate, &ws.in_qkv, 0, &ws.attn_gate, 0, t_len, q_dim, n_embd);
            self.encode_q8_mm(enc, layer.w_rel, &ws.in_qkv, 0, &ws.r_vec, 0, t_len, rel_dim, n_embd);
            self.encode_q8_mm(enc, layer.w_sink, &ws.in_qkv, 0, &ws.sinks, 0, t_len, p.n_head, n_embd);
            if !layer.is_swa {
                self.encode_q8_mm(
                    enc,
                    layer.k_conv_proj,
                    &ws.in_qkv,
                    k_off,
                    &ws.k_dyn,
                    0,
                    t_len,
                    layer.k_conv_proj_rows as usize,
                    n_embd,
                );
                self.encode_q8_mm(
                    enc,
                    layer.v_conv_proj,
                    &ws.in_qkv,
                    v_off,
                    &ws.v_dyn,
                    0,
                    t_len,
                    layer.v_conv_proj_rows as usize,
                    n_embd,
                );
            }
        }

        // 3+4+5. ShortConv(K,V) + L2 Clip(Q,K,R) + V RMSNorm + tau + F16 KV Store
        if is_decode {
            let tau = if layer.is_swa {
                1.0f32
            } else {
                1.0f32
                    + p.log_scale_alpha
                        * (((pos_start + 1) as f32 / p.log_scale_floor).max(1.0)).ln()
            };
            let dp = DecodePostQkvParams {
                k_conv_off: layer.k_conv,
                v_conv_off: layer.v_conv,
                q_clip_off: layer.q_clip,
                rel_clip_off: layer.rel_clip,
                kv_slot_off,
                conv_hist_base: slot_conv_base,
                kv_cap,
                pos: pos_start as u32,
                n_head: p.n_head as u32,
                n_head_kv: p.n_head_kv as u32,
                head_dim: p.head_dim as u32,
                n_rel: p.n_rel as u32,
                l_cache: p.l_cache as u32,
                is_swa: u32::from(layer.is_swa),
                qk_clip: p.qk_clip,
                rel_clip: p.rel_clip,
                rms_eps: p.rms_eps,
                tau,
            };
            enc.set_pipeline(&self.pso.decode_post_qkv);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&st.attn_proj, dec_q_off * 4, 1);
            enc.set_buffer(&st.attn_proj, dec_k_off * 4, 2);
            enc.set_buffer(&st.attn_proj, dec_v_off * 4, 3);
            enc.set_buffer(&st.attn_proj, dec_rel_off * 4, 4);
            enc.set_buffer(&st.attn_proj, dec_kdyn_off * 4, 5);
            enc.set_buffer(&st.attn_proj, dec_vdyn_off * 4, 6);
            enc.set_buffer(&st.conv_hist, 0, 7);
            enc.set_buffer(&st.kv_k, 0, 8);
            enc.set_buffer(&st.kv_v, 0, 9);
            enc.set_bytes(&dp, 10);
            enc.dispatch_threadgroups(
                MtlSize::new(p.n_head + p.n_head_kv, 2, 1),
                MtlSize::new(128, 1, 1),
            );
        } else {
            // Fused 2D-parallel ShortConv(K,V) + L2 Clip(Q,K,R) + V RMSNorm + tau + KV store!
            let bpp = BatchedPostQkvParams {
                k_conv_off: layer.k_conv,
                v_conv_off: layer.v_conv,
                q_clip_off: layer.q_clip,
                rel_clip_off: layer.rel_clip,
                kv_slot_off,
                conv_hist_base: slot_conv_base,
                kv_cap,
                pos_start: pos_start as u32,
                t_len: t_len as u32,
                n_head: p.n_head as u32,
                n_head_kv: p.n_head_kv as u32,
                head_dim: p.head_dim as u32,
                n_rel: p.n_rel as u32,
                l_cache: p.l_cache as u32,
                is_swa: u32::from(layer.is_swa),
                qk_clip: p.qk_clip,
                rel_clip: p.rel_clip,
                rms_eps: p.rms_eps,
                log_scale_floor: p.log_scale_floor,
                log_scale_alpha: p.log_scale_alpha,
            };
            enc.set_pipeline(&self.pso.batched_post_qkv);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.q, 0, 1);
            enc.set_buffer(&ws.k, 0, 2);
            enc.set_buffer(&ws.v, 0, 3);
            enc.set_buffer(&ws.r_vec, 0, 4);
            enc.set_buffer(&ws.k_dyn, 0, 5);
            enc.set_buffer(&ws.v_dyn, 0, 6);
            enc.set_buffer(&st.conv_hist, 0, 7);
            enc.set_buffer(&st.kv_k, 0, 8);
            enc.set_buffer(&st.kv_v, 0, 9);
            enc.set_bytes(&bpp, 10);
            enc.dispatch_threadgroups(
                MtlSize::new(p.n_head + p.n_head_kv, t_len, 2),
                MtlSize::new(128, 1, 1),
            );

            // Update K & V conv_hist (1 tiny dispatch!)
            let uhp = UpdateHistParams {
                hist_off: slot_conv_base,
                n_ch: kv_dim as u32,
                t_len: t_len as u32,
                l_cache: p.l_cache as u32,
                k_used: 0,
            };
            enc.set_pipeline(&self.pso.update_kv_hist);
            enc.set_buffer(&ws.k, 0, 0);
            enc.set_buffer(&ws.v, 0, 1);
            enc.set_buffer(&st.conv_hist, 0, 2);
            enc.set_bytes(&uhp, 3);
            enc.dispatch_threadgroups(
                MtlSize::new((kv_dim + 127) / 128, 2, 1),
                MtlSize::new(128, 1, 1),
            );
        }

        // 6. Online FlashAttention + RelBias + Sink + Fused Sigmoid Gate
        let mut attn_in_half = false;
        if is_decode && p.n_head == 3 * p.n_head_kv {
            let start_t = if layer.is_swa && pos_start + 1 > p.n_swa {
                pos_start + 1 - p.n_swa
            } else {
                0
            };
            let n_attend = pos_start - start_t + 1;
            let desired_splits = if n_attend >= 4096 {
                ((n_attend + 127) / 128).clamp(16, 32)
            } else if n_attend >= 1024 {
                ((n_attend + 63) / 64).clamp(8, 16)
            } else {
                ((n_attend + 39) / 40).clamp(1, 8)
            };
            let chunk = (n_attend + desired_splits - 1) / desired_splits;
            let n_splits = ((n_attend + chunk - 1) / chunk) as u32;
            let gp = GqaSplitParams {
                rel_bias_off: layer.rel_bias,
                kv_slot_off,
                kv_cap,
                pos: pos_start as u32,
                n_head: p.n_head as u32,
                n_head_kv: p.n_head_kv as u32,
                head_dim: p.head_dim as u32,
                n_rel: p.n_rel as u32,
                rel_extent: layer.rel_extent,
                n_swa: p.n_swa as u32,
                is_swa: u32::from(layer.is_swa),
                n_splits,
                inv_sqrt_hd: 1.0f32 / (p.head_dim as f32).sqrt(),
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.gqa_flash_split);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&st.attn_proj, dec_q_off * 4, 1);
            enc.set_buffer(&st.attn_proj, dec_rel_off * 4, 2);
            enc.set_buffer(&st.attn_proj, dec_sink_off * 4, 3);
            enc.set_buffer(&st.kv_k, 0, 4);
            enc.set_buffer(&st.kv_v, 0, 5);
            enc.set_buffer(&st.attn_part_o, 0, 6);
            enc.set_buffer(&st.attn_part_ml, 0, 7);
            enc.set_bytes(&gp, 8);
            enc.dispatch_threadgroups(
                MtlSize::new(p.n_head_kv, n_splits as usize, 1),
                MtlSize::new(32, 4, 1),
            );

            enc.set_pipeline(&self.pso.gqa_flash_reduce);
            enc.set_buffer(&st.attn_part_o, 0, 0);
            enc.set_buffer(&st.attn_part_ml, 0, 1);
            enc.set_buffer(&st.attn_proj, dec_gate_off * 4, 2);
            enc.set_buffer(&ws.attn_out, 0, 3);
            enc.set_bytes(&n_splits, 4);
            enc.dispatch_threadgroups(MtlSize::new(p.n_head, 1, 1), MtlSize::new(32, 1, 1));
        } else if !is_decode
            && t_len >= 8
            && p.head_dim == 128
            && p.n_rel <= 16
            && self.pso.m4.is_some()
        {
            let m4 = self.pso.m4.as_ref().unwrap();
            let ap = AttnParams {
                rel_bias_off: layer.rel_bias,
                kv_slot_off,
                kv_cap,
                pos_start: pos_start as u32,
                n_head: p.n_head as u32,
                n_head_kv: p.n_head_kv as u32,
                head_dim: p.head_dim as u32,
                n_rel: p.n_rel as u32,
                rel_extent: layer.rel_extent,
                n_swa: p.n_swa as u32,
                is_swa: u32::from(layer.is_swa),
                inv_sqrt_hd: 1.0f32 / (p.head_dim as f32).sqrt(),
                t_len: t_len as u32,
                _pad: 0,
            };
            enc.set_pipeline(&m4.flash_prefill_m4);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.q, 0, 1);
            enc.set_buffer(&ws.r_vec, 0, 2);
            enc.set_buffer(&ws.sinks, 0, 3);
            enc.set_buffer(&ws.attn_gate, 0, 4);
            enc.set_buffer(&st.kv_k, 0, 5);
            enc.set_buffer(&st.kv_v, 0, 6);
            enc.set_buffer(&ws.half_scratch, 0, 7);
            enc.set_bytes(&ap, 8);
            enc.dispatch_threadgroups(
                MtlSize::new(p.n_head, (t_len + 15) / 16, 1),
                MtlSize::new(32, 4, 1),
            );
            attn_in_half = true;
        } else if !is_decode && p.n_head == 3 * p.n_head_kv {
            let ap = AttnParams {
                rel_bias_off: layer.rel_bias,
                kv_slot_off,
                kv_cap,
                pos_start: pos_start as u32,
                n_head: p.n_head as u32,
                n_head_kv: p.n_head_kv as u32,
                head_dim: p.head_dim as u32,
                n_rel: p.n_rel as u32,
                rel_extent: layer.rel_extent,
                n_swa: p.n_swa as u32,
                is_swa: u32::from(layer.is_swa),
                inv_sqrt_hd: 1.0f32 / (p.head_dim as f32).sqrt(),
                t_len: t_len as u32,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.gqa_flash_prefill);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.q, 0, 1);
            enc.set_buffer(&ws.r_vec, 0, 2);
            enc.set_buffer(&ws.sinks, 0, 3);
            enc.set_buffer(&ws.attn_gate, 0, 4);
            enc.set_buffer(&st.kv_k, 0, 5);
            enc.set_buffer(&st.kv_v, 0, 6);
            enc.set_buffer(&ws.attn_out, 0, 7);
            enc.set_bytes(&ap, 8);
            enc.dispatch_threadgroups(
                MtlSize::new(p.n_head_kv, (t_len + 3) / 4, 1),
                MtlSize::new(32, 4, 1),
            );
        } else {
            let ap = AttnParams {
                rel_bias_off: layer.rel_bias,
                kv_slot_off,
                kv_cap,
                pos_start: pos_start as u32,
                n_head: p.n_head as u32,
                n_head_kv: p.n_head_kv as u32,
                head_dim: p.head_dim as u32,
                n_rel: p.n_rel as u32,
                rel_extent: layer.rel_extent,
                n_swa: p.n_swa as u32,
                is_swa: u32::from(layer.is_swa),
                inv_sqrt_hd: 1.0f32 / (p.head_dim as f32).sqrt(),
                t_len: t_len as u32,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.flash_attn);
            enc.set_buffer(&self.weights_buf, 0, 0);
            if is_decode {
                enc.set_buffer(&st.attn_proj, dec_q_off * 4, 1);
                enc.set_buffer(&st.attn_proj, dec_rel_off * 4, 2);
                enc.set_buffer(&st.attn_proj, dec_sink_off * 4, 3);
                enc.set_buffer(&st.attn_proj, dec_gate_off * 4, 4);
            } else {
                enc.set_buffer(&ws.q, 0, 1);
                enc.set_buffer(&ws.r_vec, 0, 2);
                enc.set_buffer(&ws.sinks, 0, 3);
                enc.set_buffer(&ws.attn_gate, 0, 4);
            }
            enc.set_buffer(&st.kv_k, 0, 5);
            enc.set_buffer(&st.kv_v, 0, 6);
            enc.set_buffer(&ws.attn_out, 0, 7);
            enc.set_bytes(&ap, 8);
            enc.dispatch_threadgroups(MtlSize::new(p.n_head, t_len, 1), MtlSize::new(32, 4, 1));
        }

        // 7+8. Wo projection + attn_post_conv + Block Attention Residual Boundary:
        // Decode fuses Wo (4SG/4rows exact FP32) + post_attn_conv_res into ONE dispatch (0 in_qkv roundtrip)!
        {
            let is_boundary = phys % p.attn_res_block_size == 0;
            let attn_post_hist_off = slot_conv_base + (2 * kv_dim * h_len) as u64;
            if is_decode {
                let wdp = WoPostAttnDecodeParams {
                    w_off: layer.wo,
                    conv_w_off: layer.attn_post_conv,
                    hist_off: attn_post_hist_off,
                    n_embd: n_embd as u32,
                    q_dim: q_dim as u32,
                    l_cache: p.l_cache as u32,
                    is_block_boundary: u32::from(is_boundary),
                    block_dst_slot: *n_blocks as u32,
                    block_stride,
                };
                enc.set_pipeline(&self.pso.wo_post_attn_dec);
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.attn_out, 0, 1);
                enc.set_buffer(&ws.x, 0, 2);
                enc.set_buffer(&ws.blocks, 0, 3);
                enc.set_buffer(&st.conv_hist, 0, 4);
                enc.set_bytes(&wdp, 5);
                enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
            } else {
                if let Some(ref m4) = self.pso.m4 {
                    if !attn_in_half {
                        self.encode_f32_to_f16(enc, &ws.attn_out, 0, &ws.half_scratch, 0, t_len * q_dim);
                    }
                    let mp = Q8MmParams {
                        w_off: layer.wo,
                        t_len: t_len as u32,
                        n: n_embd as u32,
                        k: q_dim as u32,
                        _pad: 0,
                    };
                    let (wo_pso, grid_x, tg_y) = if t_len >= 128 {
                        (&m4.q8_0_mm_dh128, (t_len + 127) / 128, 4)
                    } else {
                        (&m4.q8_0_mm_dh64_2sg, (t_len + 63) / 64, 2)
                    };
                    enc.set_pipeline(wo_pso);
                    enc.set_buffer(&self.weights_buf, 0, 0);
                    enc.set_buffer(&ws.half_scratch, 0, 1);
                    enc.set_buffer(&ws.in_qkv, 0, 2);
                    enc.set_bytes(&mp, 3);
                    enc.dispatch_threadgroups(
                        MtlSize::new(grid_x, (n_embd + 31) / 32, 1),
                        MtlSize::new(32, tg_y, 1),
                    );
                } else {
                    self.encode_q8_mm(enc, layer.wo, &ws.attn_out, 0, &ws.in_qkv, 0, t_len, n_embd, q_dim);
                }

                let pap = PostAttnResParams {
                    conv_w_off: layer.attn_post_conv,
                    hist_off: attn_post_hist_off,
                    n_embd: n_embd as u32,
                    t_len: t_len as u32,
                    l_cache: p.l_cache as u32,
                    is_block_boundary: u32::from(is_boundary),
                    block_dst_slot: *n_blocks as u32,
                    block_stride,
                };
                enc.set_pipeline(&self.pso.post_attn_conv_res_2d);
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.in_qkv, 0, 1);
                enc.set_buffer(&ws.x, 0, 2);
                enc.set_buffer(&ws.blocks, 0, 3);
                enc.set_buffer(&st.conv_hist, 0, 4);
                enc.set_bytes(&pap, 5);
                enc.dispatch_threadgroups(
                    MtlSize::new((n_embd + 127) / 128, t_len, 1),
                    MtlSize::new(128, 1, 1),
                );
                let uhp = UpdateHistParams {
                    hist_off: attn_post_hist_off,
                    n_ch: n_embd as u32,
                    t_len: t_len as u32,
                    l_cache: p.l_cache as u32,
                    k_used: 0,
                };
                enc.set_pipeline(&self.pso.update_ch_hist);
                enc.set_buffer(&ws.in_qkv, 0, 0);
                enc.set_buffer(&st.conv_hist, 0, 1);
                enc.set_bytes(&uhp, 2);
                enc.dispatch_threadgroups(MtlSize::new((n_embd + 127) / 128, 1, 1), MtlSize::new(128, 1, 1));
            }
            if is_boundary {
                *n_blocks += 1;
            }
        }

        // 9. FFN input mix + optional FFN loop control + ffn_norm -> ws.in_qkv[0]
        // Note: ws.x holds ffn_inp untouched until Step 14!
        if let Some(loop_l) = loop_ctx {
            let mp = MixParams {
                queries_off: layer.ffn_res_query,
                norm0_off: 0,
                norm1_off: 0,
                norm2_off: 0,
                n_blocks: *n_blocks as u32,
                n_queries: 1,
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                block_stride,
                block_start: 0,
                apply_norm: 0,
                rms_eps: p.rms_eps,
            };
            self.encode_mix_states(enc, &ws.blocks, &ws.x, &ws.in_qkv, &mp);

            let lp = LoopPrepParams {
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                cur_broadcast: 0,
                msg_base_idx: 3,
            };
            enc.set_pipeline(self.pso.loop_ctrl_prep.as_ref().unwrap());
            enc.set_buffer(&ws.in_qkv, 0, 0);
            enc.set_buffer(&ws.msgs, 0, 1);
            enc.set_buffer(&ws.ctrl_in, 0, 2);
            enc.set_buffer(&ws.in_qkv, 0, 3);
            enc.set_bytes(&lp, 4);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));

            if is_decode {
                let fp = F32MvMultiParams {
                    w_off: [loop_l.ctrl_down[3], 0, 0],
                    n: p.gate_rank as u32,
                    k: (2 * n_embd) as u32,
                    x_stride: (2 * n_embd) as u32,
                    y_stride: p.gate_rank as u32,
                };
                enc.set_pipeline(&self.pso.f32_mv_multi);
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.ctrl_in, 0, 1);
                enc.set_buffer(&ws.ctrl_h, 0, 2);
                enc.set_bytes(&fp, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new(p.gate_rank, 1, 1),
                    MtlSize::new(32, 16, 1),
                );
            } else {
                self.encode_f32_mm_multi(
                    enc,
                    [loop_l.ctrl_down[3], 0, 0],
                    1,
                    &ws.ctrl_in,
                    &ws.ctrl_h,
                    t_len,
                    p.gate_rank,
                    2 * n_embd,
                );
            }

            let ap = LoopApplyParams {
                gain_off: [loop_l.ctrl_gain[3], 0, 0],
                forget_off: [loop_l.ctrl_forget[3], 0, 0],
                n_embd: n_embd as u32,
                rank: p.gate_rank as u32,
                t_len: t_len as u32,
                msg_base_idx: 3,
            };
            if !is_decode
                && p.gate_rank == 64
                && self
                    .pso
                    .m4
                    .as_ref()
                    .and_then(|m| m.loop_ctrl_apply_m4.as_ref())
                    .is_some()
            {
                enc.set_pipeline(
                    self.pso
                        .m4
                        .as_ref()
                        .unwrap()
                        .loop_ctrl_apply_m4
                        .as_ref()
                        .unwrap(),
                );
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.ctrl_h, 0, 1);
                enc.set_buffer(&ws.msgs, 0, 2);
                enc.set_buffer(&ws.in_qkv, 0, 3);
                enc.set_bytes(&ap, 4);
                enc.dispatch_threadgroups(
                    MtlSize::new((n_embd + 63) / 64, (t_len + 31) / 32, 1),
                    MtlSize::new(32, 4, 1),
                );
            } else {
                enc.set_pipeline(self.pso.loop_ctrl_apply.as_ref().unwrap());
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.ctrl_h, 0, 1);
                enc.set_buffer(&ws.msgs, 0, 2);
                enc.set_buffer(&ws.in_qkv, 0, 3);
                enc.set_bytes(&ap, 4);
                enc.dispatch_threadgroups(
                    MtlSize::new((n_embd + 7) / 8, t_len, 1),
                    MtlSize::new(32, 4, 1),
                );
            }

            let rp = RmsNormParams {
                norm0_off: layer.ffn_norm,
                norm1_off: 0,
                norm2_off: 0,
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                separate_norms: 0,
                rms_eps: p.rms_eps,
            };
            enc.set_pipeline(&self.pso.rmsnorm_multi);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.in_qkv, 0, 1);
            enc.set_buffer(&ws.in_qkv, 0, 2);
            enc.set_bytes(&rp, 3);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
        } else {
            let mp = MixParams {
                queries_off: layer.ffn_res_query,
                norm0_off: layer.ffn_norm,
                norm1_off: 0,
                norm2_off: 0,
                n_blocks: *n_blocks as u32,
                n_queries: 1,
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                block_stride,
                block_start: 0,
                apply_norm: 1,
                rms_eps: p.rms_eps,
            };
            self.encode_mix_states(enc, &ws.blocks, &ws.x, &ws.in_qkv, &mp);
        }

        // 10. Router (F32) + Parallel 1-SG Top-K
        if is_decode {
            let fp = F32MvMultiParams {
                w_off: [layer.ffn_gate_inp, 0, 0],
                n: p.n_expert as u32,
                k: n_embd as u32,
                x_stride: n_embd as u32,
                y_stride: p.n_expert as u32,
            };
            enc.set_pipeline(&self.pso.f32_mv_multi);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.in_qkv, 0, 1);
            enc.set_buffer(&ws.router_logits, 0, 2);
            enc.set_bytes(&fp, 3);
            enc.dispatch_threadgroups(
                MtlSize::new(p.n_expert, 1, 1),
                MtlSize::new(32, 16, 1),
            );
        } else {
            self.encode_f32_mm_multi(
                enc,
                [layer.ffn_gate_inp, 0, 0],
                1,
                &ws.in_qkv,
                &ws.router_logits,
                t_len,
                p.n_expert,
                n_embd,
            );
        }
        {
            let rtp = RouterTopkParams {
                bias_off: layer.exp_probs_b,
                n_expert: p.n_expert as u32,
                k_used: p.n_expert_used as u32,
                weights_scale: p.expert_weights_scale,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.router_topk);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.router_logits, 0, 1);
            enc.set_buffer(&ws.top_exp, 0, 2);
            enc.set_buffer(&ws.top_w, 0, 3);
            enc.set_bytes(&rtp, 4);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(32, 1, 1));
        }

        // 11+12+13+14. Sparse MoE Gate+Up -> SiTU -> Down -> Reduce + ffn_post_conv + Residual Add
        let ffn_hist_off = slot_conv_base + ((2 * kv_dim + n_embd) * h_len) as u64;
        if is_decode {
            let gup = MoeGateUpDecodeParams {
                w_off: layer.gate_up_exps,
                scale_off: layer.gate_up_scale,
                n_embd: n_embd as u32,
                n_ff: p.n_ff_exp as u32,
                situ_beta: p.situ_beta,
                situ_inv_beta: 1.0f32 / p.situ_beta,
                situ_lb: p.situ_linear_beta,
                situ_inv_lb: if p.situ_linear_beta > 0.0 {
                    1.0f32 / p.situ_linear_beta
                } else {
                    0.0
                },
            };
            enc.set_pipeline(&self.pso.moe_gate_up_situ_dec);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.in_qkv, 0, 1);
            enc.set_buffer(&ws.top_exp, 0, 2);
            enc.set_buffer(&ws.moe_act, 0, 3);
            enc.set_bytes(&gup, 4);
            enc.dispatch_threadgroups(
                MtlSize::new((p.n_ff_exp + 7) / 8, 1, p.n_expert_used),
                MtlSize::new(32, 4, 1),
            );

            // FUSED MoE Down + Expert Reduce + ffn_post_conv + Residual Add (4 rows/TG!)
            let fdp = MoeDownFusedDecodeParams {
                w_off: layer.down_exps,
                scale_off: layer.down_scale,
                conv_w_off: layer.ffn_post_conv,
                hist_off: ffn_hist_off,
                n_embd: n_embd as u32,
                n_ff: p.n_ff_exp as u32,
                k_used: p.n_expert_used as u32,
                l_cache: p.l_cache as u32,
            };
            enc.set_pipeline(&self.pso.moe_down_fused_dec);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.moe_act, 0, 1);
            enc.set_buffer(&ws.top_exp, 0, 2);
            enc.set_buffer(&ws.top_w, 0, 3);
            enc.set_buffer(&ws.x, 0, 4);
            enc.set_buffer(&st.conv_hist, 0, 5);
            enc.set_bytes(&fdp, 6);
            enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
        } else {
            // Batched token-grouped MoE with Indirect Dispatch (0 empty TGs!)
            let total_pairs = t_len * p.n_expert_used;
            if let Some(ref m4) = self.pso.m4 {
                // Metal 4 Double-Buffered NK=64 1-cT MoE (NSG=2, 8 KB DB shmem, deq32, 1 barrier/64K!):
                // Adapts tile_size dynamically across {16, 32, 64} by avg tokens/expert!
                let avg_cnt = total_pairs / p.n_expert.max(1);
                let (tile_size, moe_pso) = if avg_cnt <= 10 {
                    (16usize, &m4.moe_dh_k64_n16)
                } else if avg_cnt <= 22 {
                    (32usize, &m4.moe_dh_k64_n32)
                } else {
                    (64usize, &m4.moe_dh_k64_n64)
                };
                let grid_y_gu = ((2 * p.n_ff_exp + 31) / 32) as u32;
                let grid_y_dn = ((n_embd + 31) / 32) as u32;

                let tbp = MoeTileBuildParams {
                    t_len: t_len as u32,
                    k_used: p.n_expert_used as u32,
                    n_expert: p.n_expert as u32,
                    tile_size: tile_size as u32,
                    grid_y_gu,
                    grid_y_dn,
                };
                enc.set_pipeline(&self.pso.moe_build_tiles);
                enc.set_buffer(&ws.top_exp, 0, 0);
                enc.set_buffer(&ws.moe_tiles, 0, 1);
                enc.set_buffer(&ws.moe_hids, 0, 2);
                enc.set_buffer(&ws.moe_n_tiles, 0, 3);
                enc.set_buffer(&st.moe_indirect_args, 0, 4);
                enc.set_bytes(&tbp, 5);
                enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));

                // Gather & convert X -> sorted half in ws.half_scratch once per layer!
                let ghp = GatherHalfParams {
                    total_pairs: total_pairs as u32,
                    k: n_embd as u32,
                    k_used: p.n_expert_used as u32,
                    _pad: 0,
                };
                enc.set_pipeline(&self.pso.gather_x_to_half);
                enc.set_buffer(&ws.in_qkv, 0, 0);
                enc.set_buffer(&ws.moe_hids, 0, 1);
                enc.set_buffer(&ws.half_scratch, 0, 2);
                enc.set_bytes(&ghp, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new((n_embd / 4 + 63) / 64, total_pairs, 1),
                    MtlSize::new(64, 1, 1),
                );

                // Gate+Up -> ws.moe_gu_sorted
                let gup = MoeMmParams {
                    w_off: layer.gate_up_exps,
                    scale_off: layer.gate_up_scale,
                    n: (2 * p.n_ff_exp) as u32,
                    k: n_embd as u32,
                    k_used: p.n_expert_used as u32,
                    mode: 0,
                };
                enc.set_pipeline(moe_pso);
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.half_scratch, 0, 1);
                enc.set_buffer(&ws.moe_gu_sorted, 0, 2);
                enc.set_buffer(&ws.moe_tiles, 0, 3);
                enc.set_buffer(&ws.moe_hids, 0, 4);
                enc.set_buffer(&ws.moe_n_tiles, 0, 5);
                enc.set_buffer(&ws.top_w, 0, 6);
                enc.set_bytes(&gup, 7);
                enc.dispatch_threadgroups_indirect(&st.moe_indirect_args, 0, MtlSize::new(32, 2, 1));

                // Vectorized float4->half4 SiTU -> ws.moe_act (half)
                let sp = SituBatchedParams {
                    n_ff: p.n_ff_exp as u32,
                    beta: p.situ_beta,
                    inv_beta: 1.0f32 / p.situ_beta,
                    lb: p.situ_linear_beta,
                    inv_lb: if p.situ_linear_beta > 0.0 {
                        1.0f32 / p.situ_linear_beta
                    } else {
                        0.0
                    },
                };
                enc.set_pipeline(&self.pso.situ_to_half);
                enc.set_buffer(&ws.moe_gu_sorted, 0, 0);
                enc.set_buffer(&ws.moe_act, 0, 1); // writes half4 directly!
                enc.set_bytes(&sp, 2);
                let n_ff4 = (p.n_ff_exp + 3) / 4;
                enc.dispatch_threadgroups(
                    MtlSize::new((n_ff4 + 127) / 128, total_pairs, 1),
                    MtlSize::new(128, 1, 1),
                );

                // Down (reads half ws.moe_act directly!) -> ws.moe_down_unsorted
                let dnp = MoeMmParams {
                    w_off: layer.down_exps,
                    scale_off: layer.down_scale,
                    n: n_embd as u32,
                    k: p.n_ff_exp as u32,
                    k_used: p.n_expert_used as u32,
                    mode: 1,
                };
                enc.set_pipeline(moe_pso);
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.moe_act, 0, 1); // reads half directly!
                enc.set_buffer(&ws.moe_down_unsorted, 0, 2);
                enc.set_buffer(&ws.moe_tiles, 0, 3);
                enc.set_buffer(&ws.moe_hids, 0, 4);
                enc.set_buffer(&ws.moe_n_tiles, 0, 5);
                enc.set_buffer(&ws.top_w, 0, 6);
                enc.set_bytes(&dnp, 7);
                enc.dispatch_threadgroups_indirect(&st.moe_indirect_args, 16, MtlSize::new(32, 2, 1));
            } else {
                let grid_y_gu = ((2 * p.n_ff_exp + 63) / 64) as u32;
                let grid_y_dn = ((n_embd + 63) / 64) as u32;
                let tbp = MoeTileBuildParams {
                    t_len: t_len as u32,
                    k_used: p.n_expert_used as u32,
                    n_expert: p.n_expert as u32,
                    tile_size: 32,
                    grid_y_gu,
                    grid_y_dn,
                };
                enc.set_pipeline(&self.pso.moe_build_tiles);
                enc.set_buffer(&ws.top_exp, 0, 0);
                enc.set_buffer(&ws.moe_tiles, 0, 1);
                enc.set_buffer(&ws.moe_hids, 0, 2);
                enc.set_buffer(&ws.moe_n_tiles, 0, 3);
                enc.set_buffer(&st.moe_indirect_args, 0, 4);
                enc.set_bytes(&tbp, 5);
                enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));

                let gup = MoeMmParams {
                    w_off: layer.gate_up_exps,
                    scale_off: layer.gate_up_scale,
                    n: (2 * p.n_ff_exp) as u32,
                    k: n_embd as u32,
                    k_used: p.n_expert_used as u32,
                    mode: 0,
                };
                enc.set_pipeline(self.pso.moe_mm_q8_0.as_ref().unwrap());
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.in_qkv, 0, 1);
                enc.set_buffer(&ws.moe_gu_sorted, 0, 2);
                enc.set_buffer(&ws.moe_tiles, 0, 3);
                enc.set_buffer(&ws.moe_hids, 0, 4);
                enc.set_buffer(&ws.moe_n_tiles, 0, 5);
                enc.set_buffer(&ws.top_w, 0, 6);
                enc.set_bytes(&gup, 7);
                enc.dispatch_threadgroups_indirect(&st.moe_indirect_args, 0, MtlSize::new(32, 4, 1));

                let sp = SituBatchedParams {
                    n_ff: p.n_ff_exp as u32,
                    beta: p.situ_beta,
                    inv_beta: 1.0f32 / p.situ_beta,
                    lb: p.situ_linear_beta,
                    inv_lb: if p.situ_linear_beta > 0.0 {
                        1.0f32 / p.situ_linear_beta
                    } else {
                        0.0
                    },
                };
                enc.set_pipeline(self.pso.situ_batched.as_ref().unwrap());
                enc.set_buffer(&ws.moe_gu_sorted, 0, 0);
                enc.set_buffer(&ws.moe_act, 0, 1);
                enc.set_bytes(&sp, 2);
                enc.dispatch_threadgroups(
                    MtlSize::new((p.n_ff_exp + 127) / 128, total_pairs, 1),
                    MtlSize::new(128, 1, 1),
                );

                let dnp = MoeMmParams {
                    w_off: layer.down_exps,
                    scale_off: layer.down_scale,
                    n: n_embd as u32,
                    k: p.n_ff_exp as u32,
                    k_used: p.n_expert_used as u32,
                    mode: 1,
                };
                enc.set_pipeline(self.pso.moe_mm_q8_0.as_ref().unwrap());
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(&ws.moe_act, 0, 1);
                enc.set_buffer(&ws.moe_down_unsorted, 0, 2);
                enc.set_buffer(&ws.moe_tiles, 0, 3);
                enc.set_buffer(&ws.moe_hids, 0, 4);
                enc.set_buffer(&ws.moe_n_tiles, 0, 5);
                enc.set_buffer(&ws.top_w, 0, 6);
                enc.set_bytes(&dnp, 7);
                enc.dispatch_threadgroups_indirect(&st.moe_indirect_args, 16, MtlSize::new(32, 4, 1));
            }

            // 14. Prefill 2D-Parallel MoE Reduce + ffn_post_conv + residual add + hist update
            let pfp = PostFfnReduceParams {
                conv_w_off: layer.ffn_post_conv,
                hist_off: ffn_hist_off,
                n_embd: n_embd as u32,
                t_len: t_len as u32,
                l_cache: p.l_cache as u32,
                k_used: p.n_expert_used as u32,
            };
            enc.set_pipeline(&self.pso.post_ffn_reduce_conv_add_2d);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(&ws.moe_down_unsorted, 0, 1);
            enc.set_buffer(&ws.x, 0, 2);
            enc.set_buffer(&ws.x, 0, 3);
            enc.set_buffer(&st.conv_hist, 0, 4);
            enc.set_bytes(&pfp, 5);
            enc.dispatch_threadgroups(
                MtlSize::new((n_embd + 127) / 128, t_len, 1),
                MtlSize::new(128, 1, 1),
            );
            let uhp = UpdateHistParams {
                hist_off: ffn_hist_off,
                n_ch: n_embd as u32,
                t_len: t_len as u32,
                l_cache: p.l_cache as u32,
                k_used: p.n_expert_used as u32,
            };
            enc.set_pipeline(&self.pso.update_moe_hist);
            enc.set_buffer(&ws.moe_down_unsorted, 0, 0);
            enc.set_buffer(&st.conv_hist, 0, 1);
            enc.set_bytes(&uhp, 2);
            enc.dispatch_threadgroups(MtlSize::new((n_embd + 127) / 128, 1, 1), MtlSize::new(128, 1, 1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q8_mm(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w_off: u64,
        x_buf: &MetalBuffer,
        x_off: usize,
        y_buf: &MetalBuffer,
        y_off: usize,
        t_len: usize,
        n: usize,
        k: usize,
    ) {
        let mp = Q8MmParams {
            w_off,
            t_len: t_len as u32,
            n: n as u32,
            k: k as u32,
            _pad: 0,
        };
        enc.set_pipeline(self.pso.q8_0_mm.as_ref().unwrap());
        enc.set_buffer(&self.weights_buf, 0, 0);
        enc.set_buffer(x_buf, x_off, 1);
        enc.set_buffer(y_buf, y_off, 2);
        enc.set_bytes(&mp, 3);
        enc.dispatch_threadgroups(
            MtlSize::new((t_len + 31) / 32, (n + 63) / 64, 1),
            MtlSize::new(32, 4, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_f32_mm_multi(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w_off: [u64; 3],
        n_ctrl: usize,
        x_buf: &MetalBuffer,
        y_buf: &MetalBuffer,
        t_len: usize,
        n: usize,
        k: usize,
    ) {
        if let Some(ref m4) = self.pso.m4 {
            let mp = F32MmMultiParams {
                w_off,
                t_len: t_len as u32,
                n: n as u32,
                k: k as u32,
                x_stride: (t_len * k) as u32,
                y_stride: (t_len * n) as u32,
                _pad: 0,
            };
            enc.set_pipeline(&m4.f32_mm_tensor);
            enc.set_buffer(&self.weights_buf, 0, 0);
            enc.set_buffer(x_buf, 0, 1);
            enc.set_buffer(y_buf, 0, 2);
            enc.set_bytes(&mp, 3);
            enc.dispatch_threadgroups(
                MtlSize::new((t_len + 31) / 32, (n + 31) / 32, n_ctrl),
                MtlSize::new(32, 4, 1),
            );
        } else {
            for c in 0..n_ctrl {
                let mp = F32MmParams {
                    w_off: w_off[c],
                    t_len: t_len as u32,
                    n: n as u32,
                    k: k as u32,
                    _pad: 0,
                };
                enc.set_pipeline(self.pso.f32_mm.as_ref().unwrap());
                enc.set_buffer(&self.weights_buf, 0, 0);
                enc.set_buffer(x_buf, c * t_len * k * 4, 1);
                enc.set_buffer(y_buf, c * t_len * n * 4, 2);
                enc.set_bytes(&mp, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new((t_len + 31) / 32, (n + 31) / 32, 1),
                    MtlSize::new(32, 4, 1),
                );
            }
        }
    }
}

impl InklingMetalState {
    pub fn mark_clear(&mut self) {
        self.needs_clear = true;
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.kv_cache_bytes
    }

    pub fn scratch_bytes(&self) -> usize {
        self.fixed_scratch_bytes
            + self.dec.bytes
            + self.prefill.as_ref().map_or(0, |pf| pf.bytes)
    }

    pub fn has_large_prefill_scratch(&self) -> bool {
        self.prefill
            .as_ref()
            .is_some_and(|pf| pf.bytes >= 64 * 1024 * 1024)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{f16_to_f32, f32_to_f16};

    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((self.0 >> 33) as f32) / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        }
    }

    fn make_q8_0_matrix(rng: &mut Rng, rows: usize, k: usize, scale: f32) -> (Vec<u8>, Vec<f32>) {
        assert_eq!(k % 32, 0);
        let nb = k / 32;
        let mut bytes = Vec::with_capacity(rows * nb * 34);
        let mut deq = vec![0.0f32; rows * k];
        for r in 0..rows {
            for b in 0..nb {
                let d_f32 = f16_to_f32(f32_to_f16(rng.next_f32(scale).abs().max(0.002)));
                let d_bits = f32_to_f16(d_f32);
                bytes.extend_from_slice(&d_bits.to_le_bytes());
                for q in 0..32 {
                    let iv = (rng.next_f32(120.0).round() as i32).clamp(-127, 127) as i8;
                    bytes.push(iv as u8);
                    deq[r * k + b * 32 + q] = d_f32 * (iv as f32);
                }
            }
        }
        (bytes, deq)
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn situ(g: f32, u: f32, beta: f32, lb: f32) -> f32 {
        let act = beta * (g / beta).tanh() * sigmoid(g);
        let up = if lb > 0.0 { lb * (u / lb).tanh() } else { u };
        act * up
    }

    #[test]
    fn test_inkling_loop14_kernel_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        let queue = device.new_queue().expect("Metal queue");
        let lib3 = device.compile_library(INKLING_MSL).expect("compile inkling.metal");
        let mut rng = Rng(0xDEADBEEF12345678);

        // 1. q8_0_mv (4 rows/TG, non-multiple-of-4 N=77, K=128, softcap=30.0)
        {
            let (n, k, softcap) = (77usize, 128usize, 30.0f32);
            let (w_bytes, w_f32) = make_q8_0_matrix(&mut rng, n, k, 0.08);
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32(1.0)).collect();

            let w_buf = device.new_buffer_shared(w_bytes.len()).unwrap();
            let x_buf = device.new_buffer_shared(k * 4).unwrap();
            let y_buf = device.new_buffer_shared(n * 4).unwrap();
            unsafe {
                w_buf.as_mut_slice::<u8>(w_bytes.len()).copy_from_slice(&w_bytes);
                x_buf.as_mut_slice::<f32>(k).copy_from_slice(&x);
            }
            let pso = device.new_pipeline(&lib3, "q8_0_mv").unwrap();
            let params = Q8MvParams { w_off: 0, n: n as u32, k: k as u32, softcap, _pad: 0 };
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso);
            enc.set_buffer(&w_buf, 0, 0);
            enc.set_buffer(&x_buf, 0, 1);
            enc.set_buffer(&y_buf, 0, 2);
            enc.set_bytes(&params, 3);
            enc.dispatch_threadgroups(MtlSize::new((n + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();

            let got = unsafe { y_buf.as_slice::<f32>(n) };
            let mut max_err = 0.0f32;
            for r in 0..n {
                let dot: f32 = (0..k).map(|c| w_f32[r * k + c] * x[c]).sum();
                let exp = softcap * (dot / softcap).tanh();
                max_err = max_err.max((got[r] - exp).abs());
            }
            assert!(max_err < 1e-4, "q8_0_mv max_err={max_err}");
        }

        // 2. fused_attn_proj_q8_0 (2 rows/SG, odd segment boundaries [17, 15, 32]!)
        {
            let k = 128usize;
            let seg_rows = [17usize, 15, 32];
            let seg_inp = [0u32, 1, 2];
            let mut w_all = Vec::new();
            let mut w_refs = Vec::new();
            let mut segs = [SegDesc::default(); 8];
            let mut cur_r = 0u32;
            let mut cur_out = 0u32;
            for s in 0..3 {
                let off = w_all.len() as u64;
                let (wb, wf) = make_q8_0_matrix(&mut rng, seg_rows[s], k, 0.05);
                w_all.extend_from_slice(&wb);
                w_refs.push(wf);
                segs[s] = SegDesc {
                    w_off: off,
                    row_start: cur_r,
                    row_end: cur_r + seg_rows[s] as u32,
                    inp_idx: seg_inp[s],
                    out_off: cur_out,
                };
                cur_r += seg_rows[s] as u32;
                cur_out += align64(seg_rows[s]) as u32;
            }
            let x: Vec<f32> = (0..3 * k).map(|_| rng.next_f32(1.0)).collect();
            let w_buf = device.new_buffer_shared(w_all.len()).unwrap();
            let x_buf = device.new_buffer_shared(x.len() * 4).unwrap();
            let out_buf = device.new_buffer_shared((cur_out as usize) * 4).unwrap();
            unsafe {
                w_buf.as_mut_slice::<u8>(w_all.len()).copy_from_slice(&w_all);
                x_buf.as_mut_slice::<f32>(x.len()).copy_from_slice(&x);
            }
            let pso = device.new_pipeline(&lib3, "fused_attn_proj_q8_0").unwrap();
            let fp = FusedAttnProjParams {
                segs,
                n_segs: 3,
                n_embd: k as u32,
                total_rows: cur_r,
                _pad: 0,
            };
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso);
            enc.set_buffer(&w_buf, 0, 0);
            enc.set_buffer(&x_buf, 0, 1);
            enc.set_buffer(&out_buf, 0, 2);
            enc.set_bytes(&fp, 3);
            enc.dispatch_threadgroups(MtlSize::new((cur_r as usize + 7) / 8, 1, 1), MtlSize::new(32, 4, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();

            let got = unsafe { out_buf.as_slice::<f32>(cur_out as usize) };
            let mut max_err = 0.0f32;
            let mut max_rel = 0.0f32;
            for s in 0..3 {
                let x_seg = &x[seg_inp[s] as usize * k..(seg_inp[s] as usize + 1) * k];
                for r in 0..seg_rows[s] {
                    let dot: f32 = (0..k).map(|c| w_refs[s][r * k + c] * x_seg[c]).sum();
                    let err = (got[segs[s].out_off as usize + r] - dot).abs();
                    max_err = max_err.max(err);
                    max_rel = max_rel.max(err / dot.abs().max(1.0));
                }
            }
            assert!(max_rel < 2e-3 && max_err < 0.05, "fused_attn_proj_q8_0 max_err={max_err} max_rel={max_rel}");
        }

        // 3. wo_post_attn_conv_res_decode (4 rows/TG, non-multiple-of-4 n_embd=70, both boundary modes)
        for is_boundary in [0u32, 1u32] {
            let (n_embd, q_dim, l_cache) = (70usize, 128usize, 4usize);
            let (w_bytes, w_f32) = make_q8_0_matrix(&mut rng, n_embd, q_dim, 0.05);
            let conv_w: Vec<f32> = (0..n_embd * l_cache).map(|_| rng.next_f32(0.5)).collect();
            let conv_off = ((w_bytes.len() + 15) & !15) as u64;
            let mut all_w = vec![0u8; conv_off as usize + conv_w.len() * 4];
            all_w[..w_bytes.len()].copy_from_slice(&w_bytes);
            for (i, &v) in conv_w.iter().enumerate() {
                all_w[conv_off as usize + i * 4..conv_off as usize + (i + 1) * 4]
                    .copy_from_slice(&v.to_le_bytes());
            }
            let attn_out: Vec<f32> = (0..q_dim).map(|_| rng.next_f32(1.0)).collect();
            let x_init: Vec<f32> = (0..n_embd).map(|_| rng.next_f32(1.0)).collect();
            let hist_init: Vec<f32> = (0..n_embd * 3).map(|_| rng.next_f32(1.0)).collect();

            let w_buf = device.new_buffer_shared(all_w.len()).unwrap();
            let a_buf = device.new_buffer_shared(q_dim * 4).unwrap();
            let x_buf = device.new_buffer_shared(n_embd * 4).unwrap();
            let b_buf = device.new_buffer_shared(2 * n_embd * 4).unwrap();
            let h_buf = device.new_buffer_shared(n_embd * 3 * 4).unwrap();
            unsafe {
                w_buf.as_mut_slice::<u8>(all_w.len()).copy_from_slice(&all_w);
                a_buf.as_mut_slice::<f32>(q_dim).copy_from_slice(&attn_out);
                x_buf.as_mut_slice::<f32>(n_embd).copy_from_slice(&x_init);
                b_buf.as_mut_slice::<f32>(2 * n_embd).fill(0.0);
                h_buf.as_mut_slice::<f32>(n_embd * 3).copy_from_slice(&hist_init);
            }
            let pso = device.new_pipeline(&lib3, "wo_post_attn_conv_res_decode").unwrap();
            let wdp = WoPostAttnDecodeParams {
                w_off: 0,
                conv_w_off: conv_off,
                hist_off: 0,
                n_embd: n_embd as u32,
                q_dim: q_dim as u32,
                l_cache: l_cache as u32,
                is_block_boundary: is_boundary,
                block_dst_slot: 1,
                block_stride: n_embd as u32,
            };
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso);
            enc.set_buffer(&w_buf, 0, 0);
            enc.set_buffer(&a_buf, 0, 1);
            enc.set_buffer(&x_buf, 0, 2);
            enc.set_buffer(&b_buf, 0, 3);
            enc.set_buffer(&h_buf, 0, 4);
            enc.set_bytes(&wdp, 5);
            enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();

            let got_x = unsafe { x_buf.as_slice::<f32>(n_embd) };
            let got_b = unsafe { b_buf.as_slice::<f32>(2 * n_embd) };
            let got_h = unsafe { h_buf.as_slice::<f32>(n_embd * 3) };
            let scale = 1.0f32 / ((l_cache + 1) as f32).sqrt();
            let mut max_err = 0.0f32;
            for r in 0..n_embd {
                let x_cur: f32 = (0..q_dim).map(|c| w_f32[r * q_dim + c] * attn_out[c]).sum();
                let h0 = hist_init[r * 3];
                let h1 = hist_init[r * 3 + 1];
                let h2 = hist_init[r * 3 + 2];
                let cw = &conv_w[r * l_cache..(r + 1) * l_cache];
                let sum = x_cur * cw[3] + h0 * cw[0] + h1 * cw[1] + h2 * cw[2];
                let conv_out = (x_cur + sum) * scale;
                let exp_x = if is_boundary != 0 { conv_out } else { conv_out + x_init[r] };
                max_err = max_err.max((got_x[r] - exp_x).abs());
                if is_boundary != 0 {
                    max_err = max_err.max((got_b[n_embd + r] - x_init[r]).abs());
                }
                max_err = max_err.max((got_h[r * 3] - h1).abs());
                max_err = max_err.max((got_h[r * 3 + 1] - h2).abs());
                max_err = max_err.max((got_h[r * 3 + 2] - x_cur).abs());
            }
            assert!(max_err < 1e-4, "wo_post_attn_conv_res_decode(b={is_boundary}) max_err={max_err}");
        }

        // 4. moe_gate_up_situ_decode_q8_0 (2 pairs/SG, non-multiple-of-2 n_ff=67) + moe_down_fused_conv_add_decode (4 rows/TG, n_embd=70)
        {
            let (n_embd, n_ff, n_exp, k_used, l_cache) = (128usize, 67usize, 10usize, 8usize, 4usize);
            let (wgu_bytes, wgu_f32) = make_q8_0_matrix(&mut rng, n_exp * 2 * n_ff, n_embd, 0.05);
            let sc_gu: Vec<f32> = (0..n_exp).map(|_| rng.next_f32(0.5).abs() + 0.5).collect();
            let sc_off = ((wgu_bytes.len() + 15) & !15) as u64;
            let mut all_gu = vec![0u8; sc_off as usize + n_exp * 4];
            all_gu[..wgu_bytes.len()].copy_from_slice(&wgu_bytes);
            for (i, &v) in sc_gu.iter().enumerate() {
                all_gu[sc_off as usize + i * 4..sc_off as usize + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            let x: Vec<f32> = (0..n_embd).map(|_| rng.next_f32(1.0)).collect();
            let top_exp: Vec<u32> = vec![7, 2, 9, 0, 5, 3, 8, 1];
            let top_w: Vec<f32> = (0..k_used).map(|_| rng.next_f32(0.5).abs() + 0.1).collect();

            let w_buf = device.new_buffer_shared(all_gu.len()).unwrap();
            let x_buf = device.new_buffer_shared(n_embd * 4).unwrap();
            let te_buf = device.new_buffer_shared(k_used * 4).unwrap();
            let act_buf = device.new_buffer_shared(k_used * n_ff * 4).unwrap();
            unsafe {
                w_buf.as_mut_slice::<u8>(all_gu.len()).copy_from_slice(&all_gu);
                x_buf.as_mut_slice::<f32>(n_embd).copy_from_slice(&x);
                te_buf.as_mut_slice::<u32>(k_used).copy_from_slice(&top_exp);
            }
            let pso_gu = device.new_pipeline(&lib3, "moe_gate_up_situ_decode_q8_0").unwrap();
            let (beta, lb) = (6.0f32, 3.0f32);
            let gup = MoeGateUpDecodeParams {
                w_off: 0,
                scale_off: sc_off,
                n_embd: n_embd as u32,
                n_ff: n_ff as u32,
                situ_beta: beta,
                situ_inv_beta: 1.0 / beta,
                situ_lb: lb,
                situ_inv_lb: 1.0 / lb,
            };
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso_gu);
            enc.set_buffer(&w_buf, 0, 0);
            enc.set_buffer(&x_buf, 0, 1);
            enc.set_buffer(&te_buf, 0, 2);
            enc.set_buffer(&act_buf, 0, 3);
            enc.set_bytes(&gup, 4);
            enc.dispatch_threadgroups(MtlSize::new((n_ff + 7) / 8, 1, k_used), MtlSize::new(32, 4, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();

            let got_act = unsafe { act_buf.as_slice::<f32>(k_used * n_ff) };
            let mut max_err = 0.0f32;
            let mut max_rel = 0.0f32;
            for j in 0..k_used {
                let e = top_exp[j] as usize;
                let sc = sc_gu[e];
                for r in 0..n_ff {
                    let gr = e * 2 * n_ff + r;
                    let ur = e * 2 * n_ff + n_ff + r;
                    let g: f32 = (0..n_embd).map(|c| wgu_f32[gr * n_embd + c] * x[c]).sum();
                    let u: f32 = (0..n_embd).map(|c| wgu_f32[ur * n_embd + c] * x[c]).sum();
                    let exp = situ(g * sc, u * sc, beta, lb);
                    let err = (got_act[j * n_ff + r] - exp).abs();
                    max_err = max_err.max(err);
                    max_rel = max_rel.max(err / exp.abs().max(1.0));
                }
            }
            assert!(max_rel < 5e-3 && max_err < 0.1, "moe_gate_up_situ_decode_q8_0 max_err={max_err} max_rel={max_rel}");

            // moe_down_fused_conv_add_decode (n_ff_dn=96 multiple of 32, n_embd=70 non-multiple of 4)
            let n_ff_dn = 96usize;
            let n_embd_dn = 70usize;
            let (wd_bytes, wd_f32) = make_q8_0_matrix(&mut rng, n_exp * n_embd_dn, n_ff_dn, 0.05);
            let sc_dn: Vec<f32> = (0..n_exp).map(|_| rng.next_f32(0.5).abs() + 0.5).collect();
            let conv_w: Vec<f32> = (0..n_embd_dn * l_cache).map(|_| rng.next_f32(0.5)).collect();
            let sc_dn_off = ((wd_bytes.len() + 15) & !15) as u64;
            let cw_off = ((sc_dn_off as usize + n_exp * 4 + 15) & !15) as u64;
            let mut all_dn = vec![0u8; cw_off as usize + conv_w.len() * 4];
            all_dn[..wd_bytes.len()].copy_from_slice(&wd_bytes);
            for (i, &v) in sc_dn.iter().enumerate() {
                all_dn[sc_dn_off as usize + i * 4..sc_dn_off as usize + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            for (i, &v) in conv_w.iter().enumerate() {
                all_dn[cw_off as usize + i * 4..cw_off as usize + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            let act_in: Vec<f32> = (0..k_used * n_ff_dn).map(|_| rng.next_f32(1.0)).collect();
            let x_init: Vec<f32> = (0..n_embd_dn).map(|_| rng.next_f32(1.0)).collect();
            let hist_init: Vec<f32> = (0..n_embd_dn * 3).map(|_| rng.next_f32(1.0)).collect();

            let wd_buf = device.new_buffer_shared(all_dn.len()).unwrap();
            let act_dn_buf = device.new_buffer_shared(act_in.len() * 4).unwrap();
            let tw_buf = device.new_buffer_shared(k_used * 4).unwrap();
            let xd_buf = device.new_buffer_shared(n_embd_dn * 4).unwrap();
            let hd_buf = device.new_buffer_shared(n_embd_dn * 3 * 4).unwrap();
            unsafe {
                wd_buf.as_mut_slice::<u8>(all_dn.len()).copy_from_slice(&all_dn);
                act_dn_buf.as_mut_slice::<f32>(act_in.len()).copy_from_slice(&act_in);
                tw_buf.as_mut_slice::<f32>(k_used).copy_from_slice(&top_w);
                xd_buf.as_mut_slice::<f32>(n_embd_dn).copy_from_slice(&x_init);
                hd_buf.as_mut_slice::<f32>(n_embd_dn * 3).copy_from_slice(&hist_init);
            }
            let pso_dn = device.new_pipeline(&lib3, "moe_down_fused_conv_add_decode").unwrap();
            let fdp = MoeDownFusedDecodeParams {
                w_off: 0,
                scale_off: sc_dn_off,
                conv_w_off: cw_off,
                hist_off: 0,
                n_embd: n_embd_dn as u32,
                n_ff: n_ff_dn as u32,
                k_used: k_used as u32,
                l_cache: l_cache as u32,
            };
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso_dn);
            enc.set_buffer(&wd_buf, 0, 0);
            enc.set_buffer(&act_dn_buf, 0, 1);
            enc.set_buffer(&te_buf, 0, 2);
            enc.set_buffer(&tw_buf, 0, 3);
            enc.set_buffer(&xd_buf, 0, 4);
            enc.set_buffer(&hd_buf, 0, 5);
            enc.set_bytes(&fdp, 6);
            enc.dispatch_threadgroups(MtlSize::new((n_embd_dn + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();

            let got_xd = unsafe { xd_buf.as_slice::<f32>(n_embd_dn) };
            let got_hd = unsafe { hd_buf.as_slice::<f32>(n_embd_dn * 3) };
            let scale = 1.0f32 / ((l_cache + 1) as f32).sqrt();
            let mut max_err = 0.0f32;
            for ch in 0..n_embd_dn {
                let mut x_cur = 0.0f32;
                for j in 0..k_used {
                    let e = top_exp[j] as usize;
                    let row = e * n_embd_dn + ch;
                    let d: f32 = (0..n_ff_dn).map(|c| wd_f32[row * n_ff_dn + c] * act_in[j * n_ff_dn + c]).sum();
                    x_cur += d * (top_w[j] * sc_dn[e]);
                }
                let h0 = hist_init[ch * 3];
                let h1 = hist_init[ch * 3 + 1];
                let h2 = hist_init[ch * 3 + 2];
                let cw = &conv_w[ch * l_cache..(ch + 1) * l_cache];
                let sum = x_cur * cw[3] + h0 * cw[0] + h1 * cw[1] + h2 * cw[2];
                let exp_x = x_init[ch] + (x_cur + sum) * scale;
                max_err = max_err.max((got_xd[ch] - exp_x).abs());
                max_err = max_err.max((got_hd[ch * 3] - h1).abs());
                max_err = max_err.max((got_hd[ch * 3 + 1] - h2).abs());
                max_err = max_err.max((got_hd[ch * 3 + 2] - x_cur).abs());
            }
            assert!(max_err < 1e-4, "moe_down_fused_conv_add_decode max_err={max_err}");
        }

        // 5. Vectorized situ_to_half (non-multiple-of-4 n_ff=130)
        {
            let (n_ff, pairs, beta, lb) = (130usize, 5usize, 6.0f32, 3.0f32);
            let gu: Vec<f32> = (0..pairs * 2 * n_ff).map(|_| rng.next_f32(2.5)).collect();
            let gu_buf = device.new_buffer_shared(gu.len() * 4).unwrap();
            let out_buf = device.new_buffer_shared(pairs * n_ff * 2).unwrap();
            unsafe { gu_buf.as_mut_slice::<f32>(gu.len()).copy_from_slice(&gu); }
            let pso = device.new_pipeline(&lib3, "situ_to_half").unwrap();
            let sp = SituBatchedParams {
                n_ff: n_ff as u32,
                beta,
                inv_beta: 1.0 / beta,
                lb,
                inv_lb: 1.0 / lb,
            };
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso);
            enc.set_buffer(&gu_buf, 0, 0);
            enc.set_buffer(&out_buf, 0, 1);
            enc.set_bytes(&sp, 2);
            enc.dispatch_threadgroups(MtlSize::new(((n_ff + 3) / 4 + 127) / 128, pairs, 1), MtlSize::new(128, 1, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();
            let got = unsafe { out_buf.as_slice::<u16>(pairs * n_ff) };
            let mut max_err = 0.0f32;
            for pr in 0..pairs {
                for c in 0..n_ff {
                    let g = gu[pr * 2 * n_ff + c];
                    let u = gu[pr * 2 * n_ff + n_ff + c];
                    let exp = f16_to_f32(f32_to_f16(situ(g, u, beta, lb)));
                    max_err = max_err.max((f16_to_f32(got[pr * n_ff + c]) - exp).abs());
                }
            }
            assert!(max_err < 2e-3, "situ_to_half max_err={max_err}");
        }

        // 6. Metal 4 kernels: dh64/dh128 dense, fused_dense_dh64/128, moe_dh_k64_n{16,32,64}, flash_prefill_m4
        if device.supports_metal4() {
            let lib4 = device.compile_library_metal4(INKLING_M4_MSL).expect("compile inkling_m4.metal");

            // 6a. q8_0_mm_dh64_k64_2sg & q8_0_mm_dh128_k64 (with K=160 non-multiple-of-64 too!)
            for (name, t_len, nrb, tg_y, k) in [
                ("q8_0_mm_dh64_k64_2sg", 73usize, 64usize, 2usize, 160usize),
                ("q8_0_mm_dh128_k64", 165usize, 128usize, 4usize, 160usize),
            ] {
                let n = 99usize;
                let (wb, wf) = make_q8_0_matrix(&mut rng, n, k, 0.04);
                let x_h: Vec<u16> = (0..t_len * k).map(|_| f32_to_f16(rng.next_f32(0.8))).collect();
                let w_buf = device.new_buffer_shared(wb.len()).unwrap();
                let x_buf = device.new_buffer_shared(x_h.len() * 2).unwrap();
                let y_buf = device.new_buffer_shared(t_len * n * 4).unwrap();
                unsafe {
                    w_buf.as_mut_slice::<u8>(wb.len()).copy_from_slice(&wb);
                    x_buf.as_mut_slice::<u16>(x_h.len()).copy_from_slice(&x_h);
                }
                let pso = device.new_pipeline(&lib4, name).unwrap();
                let mp = Q8MmParams { w_off: 0, t_len: t_len as u32, n: n as u32, k: k as u32, _pad: 0 };
                let pool = AutoreleasePool::new();
                let cb = queue.command_buffer(&pool);
                let enc = cb.compute_encoder();
                enc.set_pipeline(&pso);
                enc.set_buffer(&w_buf, 0, 0);
                enc.set_buffer(&x_buf, 0, 1);
                enc.set_buffer(&y_buf, 0, 2);
                enc.set_bytes(&mp, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new((t_len + nrb - 1) / nrb, (n + 31) / 32, 1),
                    MtlSize::new(32, tg_y, 1),
                );
                enc.end();
                cb.commit();
                cb.wait_until_completed();
                let got = unsafe { y_buf.as_slice::<f32>(t_len * n) };
                let mut max_err = 0.0f32;
                for t in 0..t_len {
                    for r in 0..n {
                        let exp: f32 = (0..k)
                            .map(|c| f16_to_f32(f32_to_f16(wf[r * k + c])) * f16_to_f32(x_h[t * k + c]))
                            .sum();
                        max_err = max_err.max((got[t * n + r] - exp).abs());
                    }
                }
                assert!(max_err < 1e-3, "{name} max_err={max_err}");
            }

            // 6a2. fused_dense_dh64_k64_2sg & fused_dense_dh128_k64 (multi-segment, multi-input)
            for (name, t_len, nrb, tg_y) in [
                ("fused_dense_dh64_k64_2sg", 73usize, 64usize, 2usize),
                ("fused_dense_dh128_k64", 165usize, 128usize, 4usize),
            ] {
                let k = 160usize;
                let seg_rows = [48usize, 32, 24];
                let seg_inp = [0u32, 1, 2];
                let mut w_all = Vec::new();
                let mut w_refs = Vec::new();
                let mut segs = [DenseSeg::default(); 8];
                let mut cur_r = 0u32;
                let mut total_tiles = 0u32;
                for s in 0..3 {
                    let off = w_all.len() as u64;
                    let (wb, wf) = make_q8_0_matrix(&mut rng, seg_rows[s], k, 0.04);
                    w_all.extend_from_slice(&wb);
                    w_refs.push(wf);
                    segs[s] = DenseSeg {
                        w_off: off,
                        row_start: cur_r,
                        row_end: cur_r + seg_rows[s] as u32,
                        inp_idx: seg_inp[s],
                        out_idx: s as u32,
                    };
                    cur_r += seg_rows[s] as u32;
                    total_tiles += ((seg_rows[s] + 31) / 32) as u32;
                }
                let x_h: Vec<u16> = (0..3 * t_len * k).map(|_| f32_to_f16(rng.next_f32(0.8))).collect();
                let w_buf = device.new_buffer_shared(w_all.len()).unwrap();
                let x_buf = device.new_buffer_shared(x_h.len() * 2).unwrap();
                let o0 = device.new_buffer_shared(t_len * seg_rows[0] * 4).unwrap();
                let o1 = device.new_buffer_shared(t_len * seg_rows[1] * 4).unwrap();
                let o2 = device.new_buffer_shared(t_len * seg_rows[2] * 4).unwrap();
                let dummy = device.new_buffer_shared(16).unwrap();
                unsafe {
                    w_buf.as_mut_slice::<u8>(w_all.len()).copy_from_slice(&w_all);
                    x_buf.as_mut_slice::<u16>(x_h.len()).copy_from_slice(&x_h);
                }
                let pso = device.new_pipeline(&lib4, name).unwrap();
                let fdp = FusedDenseMmParams {
                    segs,
                    n_segs: 3,
                    t_len: t_len as u32,
                    k: k as u32,
                    total_tiles_n: total_tiles,
                };
                let pool = AutoreleasePool::new();
                let cb = queue.command_buffer(&pool);
                let enc = cb.compute_encoder();
                enc.set_pipeline(&pso);
                enc.set_buffer(&w_buf, 0, 0);
                enc.set_buffer(&x_buf, 0, 1);
                enc.set_buffer(&o0, 0, 2);
                enc.set_buffer(&o1, 0, 3);
                enc.set_buffer(&o2, 0, 4);
                enc.set_buffer(&dummy, 0, 5);
                enc.set_buffer(&dummy, 0, 6);
                enc.set_buffer(&dummy, 0, 7);
                enc.set_buffer(&dummy, 0, 8);
                enc.set_buffer(&dummy, 0, 9);
                enc.set_bytes(&fdp, 10);
                enc.dispatch_threadgroups(
                    MtlSize::new((t_len + nrb - 1) / nrb, total_tiles as usize, 1),
                    MtlSize::new(32, tg_y, 1),
                );
                enc.end();
                cb.commit();
                cb.wait_until_completed();

                let outs = [&o0, &o1, &o2];
                let mut max_err = 0.0f32;
                for s in 0..3 {
                    let got = unsafe { outs[s].as_slice::<f32>(t_len * seg_rows[s]) };
                    let x_base = seg_inp[s] as usize * t_len * k;
                    for t in 0..t_len {
                        for r in 0..seg_rows[s] {
                            let exp: f32 = (0..k)
                                .map(|c| {
                                    f16_to_f32(f32_to_f16(w_refs[s][r * k + c]))
                                        * f16_to_f32(x_h[x_base + t * k + c])
                                })
                                .sum();
                            max_err = max_err.max((got[t * seg_rows[s] + r] - exp).abs());
                        }
                    }
                }
                assert!(max_err < 1e-3, "{name} max_err={max_err}");
            }

            // 6b. moe_dh_k64_n{16,32,64}_sg2 (both mode 0 and mode 1 with ragged counts)
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct TileDesc {
                exp_id: u32,
                base_idx: u32,
                count: u32,
                _pad: u32,
            }
            for (name, nrb, counts) in [
                ("moe_dh_k64_n16_sg2", 16usize, [11usize, 16, 7]),
                ("moe_dh_k64_n32_sg2", 32usize, [19usize, 32, 23]),
                ("moe_dh_k64_n64_sg2", 64usize, [37usize, 64, 53]),
            ] {
                let (n_exp, n_out, k) = (4usize, 70usize, 160usize);
                let total: usize = counts.iter().sum();
                let (wb, wf) = make_q8_0_matrix(&mut rng, n_exp * n_out, k, 0.04);
                let scales: Vec<f32> = (0..n_exp).map(|_| rng.next_f32(0.5).abs() + 0.5).collect();
                let sc_off = ((wb.len() + 15) & !15) as u64;
                let mut all_w = vec![0u8; sc_off as usize + n_exp * 4];
                all_w[..wb.len()].copy_from_slice(&wb);
                for (i, &v) in scales.iter().enumerate() {
                    all_w[sc_off as usize + i * 4..sc_off as usize + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
                let x_h: Vec<u16> = (0..total * k).map(|_| f32_to_f16(rng.next_f32(0.8))).collect();
                let mut tiles = Vec::new();
                let mut base = 0u32;
                let exps = [3u32, 1, 2];
                for (i, &cnt) in counts.iter().enumerate() {
                    assert!(cnt <= nrb);
                    tiles.push(TileDesc { exp_id: exps[i], base_idx: base, count: cnt as u32, _pad: 0 });
                    base += cnt as u32;
                }
                let hids: Vec<u32> = (0..total as u32).rev().collect();
                let top_w: Vec<f32> = (0..total).map(|_| rng.next_f32(0.4).abs() + 0.2).collect();

                let w_buf = device.new_buffer_shared(all_w.len()).unwrap();
                let x_buf = device.new_buffer_shared(x_h.len() * 2).unwrap();
                let y_buf = device.new_buffer_shared(total * n_out * 4).unwrap();
                let t_buf = device.new_buffer_shared(tiles.len() * 16).unwrap();
                let h_buf = device.new_buffer_shared(total * 4).unwrap();
                let nt_buf = device.new_buffer_shared(16).unwrap();
                let tw_buf = device.new_buffer_shared(total * 4).unwrap();
                unsafe {
                    w_buf.as_mut_slice::<u8>(all_w.len()).copy_from_slice(&all_w);
                    x_buf.as_mut_slice::<u16>(x_h.len()).copy_from_slice(&x_h);
                    t_buf.as_mut_slice::<TileDesc>(tiles.len()).copy_from_slice(&tiles);
                    h_buf.as_mut_slice::<u32>(total).copy_from_slice(&hids);
                    nt_buf.as_mut_slice::<u32>(1)[0] = tiles.len() as u32;
                    tw_buf.as_mut_slice::<f32>(total).copy_from_slice(&top_w);
                }
                let pso = device.new_pipeline(&lib4, name).unwrap();
                for mode in [0u32, 1u32] {
                    let mp = MoeMmParams {
                        w_off: 0,
                        scale_off: sc_off,
                        n: n_out as u32,
                        k: k as u32,
                        k_used: 8,
                        mode,
                    };
                    let pool = AutoreleasePool::new();
                    let cb = queue.command_buffer(&pool);
                    let enc = cb.compute_encoder();
                    enc.set_pipeline(&pso);
                    enc.set_buffer(&w_buf, 0, 0);
                    enc.set_buffer(&x_buf, 0, 1);
                    enc.set_buffer(&y_buf, 0, 2);
                    enc.set_buffer(&t_buf, 0, 3);
                    enc.set_buffer(&h_buf, 0, 4);
                    enc.set_buffer(&nt_buf, 0, 5);
                    enc.set_buffer(&tw_buf, 0, 6);
                    enc.set_bytes(&mp, 7);
                    enc.dispatch_threadgroups(
                        MtlSize::new(tiles.len(), (n_out + 31) / 32, 1),
                        MtlSize::new(32, 2, 1),
                    );
                    enc.end();
                    cb.commit();
                    cb.wait_until_completed();

                    let got = unsafe { y_buf.as_slice::<f32>(total * n_out) };
                    let mut max_err = 0.0f32;
                    for td in &tiles {
                        let e = td.exp_id as usize;
                        for rt in 0..td.count as usize {
                            let sidx = td.base_idx as usize + rt;
                            let dst_row = if mode == 0 { sidx } else { hids[sidx] as usize };
                            let mult = if mode == 0 { scales[e] } else { scales[e] * top_w[hids[sidx] as usize] };
                            for r in 0..n_out {
                                let w_row = e * n_out + r;
                                let dot: f32 = (0..k)
                                    .map(|c| {
                                        f16_to_f32(f32_to_f16(wf[w_row * k + c]))
                                            * f16_to_f32(x_h[sidx * k + c])
                                    })
                                    .sum();
                                max_err = max_err.max((got[dst_row * n_out + r] - dot * mult).abs());
                            }
                        }
                    }
                    assert!(max_err < 1e-3, "{name}(mode={mode}) max_err={max_err}");
                }
            }

            // 6c. flash_prefill_m4 (register o_reg[4], exp2 with sinks & rel_bias, direct F16 output, SWA wrap!)
            {
                let (n_head, n_head_kv, hd, n_rel, rel_extent) = (6usize, 2usize, 128usize, 8usize, 48usize);
                let (n_swa, kv_cap, pos_start, t_len) = (32usize, 64usize, 50usize, 24usize);
                let q_dim = n_head * hd;
                let kv_dim = n_head_kv * hd;
                let rel_dim = n_head * n_rel;

                let rel_bias: Vec<f32> = (0..rel_extent * n_rel).map(|_| rng.next_f32(0.4)).collect();
                let q: Vec<f32> = (0..t_len * q_dim).map(|_| rng.next_f32(0.6)).collect();
                let r_vec: Vec<f32> = (0..t_len * rel_dim).map(|_| rng.next_f32(0.5)).collect();
                let sinks: Vec<f32> = (0..t_len * n_head).map(|_| rng.next_f32(1.5)).collect();
                let gate: Vec<f32> = (0..t_len * q_dim).map(|_| rng.next_f32(1.2)).collect();
                let kv_k_h: Vec<u16> = (0..kv_cap * kv_dim).map(|_| f32_to_f16(rng.next_f32(0.6))).collect();
                let kv_v_h: Vec<u16> = (0..kv_cap * kv_dim).map(|_| f32_to_f16(rng.next_f32(0.6))).collect();

                let rb_buf = device.new_buffer_shared(rel_bias.len() * 4).unwrap();
                let q_buf = device.new_buffer_shared(q.len() * 4).unwrap();
                let r_buf = device.new_buffer_shared(r_vec.len() * 4).unwrap();
                let s_buf = device.new_buffer_shared(sinks.len() * 4).unwrap();
                let g_buf = device.new_buffer_shared(gate.len() * 4).unwrap();
                let kk_buf = device.new_buffer_shared(kv_k_h.len() * 2).unwrap();
                let kv_buf = device.new_buffer_shared(kv_v_h.len() * 2).unwrap();
                let out_buf = device.new_buffer_shared(t_len * q_dim * 2).unwrap();
                unsafe {
                    rb_buf.as_mut_slice::<f32>(rel_bias.len()).copy_from_slice(&rel_bias);
                    q_buf.as_mut_slice::<f32>(q.len()).copy_from_slice(&q);
                    r_buf.as_mut_slice::<f32>(r_vec.len()).copy_from_slice(&r_vec);
                    s_buf.as_mut_slice::<f32>(sinks.len()).copy_from_slice(&sinks);
                    g_buf.as_mut_slice::<f32>(gate.len()).copy_from_slice(&gate);
                    kk_buf.as_mut_slice::<u16>(kv_k_h.len()).copy_from_slice(&kv_k_h);
                    kv_buf.as_mut_slice::<u16>(kv_v_h.len()).copy_from_slice(&kv_v_h);
                }
                let pso = device.new_pipeline(&lib4, "flash_prefill_m4").unwrap();
                let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
                let ap = AttnParams {
                    rel_bias_off: 0,
                    kv_slot_off: 0,
                    kv_cap: kv_cap as u32,
                    pos_start: pos_start as u32,
                    n_head: n_head as u32,
                    n_head_kv: n_head_kv as u32,
                    head_dim: hd as u32,
                    n_rel: n_rel as u32,
                    rel_extent: rel_extent as u32,
                    n_swa: n_swa as u32,
                    is_swa: 1,
                    inv_sqrt_hd,
                    t_len: t_len as u32,
                    _pad: 0,
                };
                let pool = AutoreleasePool::new();
                let cb = queue.command_buffer(&pool);
                let enc = cb.compute_encoder();
                enc.set_pipeline(&pso);
                enc.set_buffer(&rb_buf, 0, 0);
                enc.set_buffer(&q_buf, 0, 1);
                enc.set_buffer(&r_buf, 0, 2);
                enc.set_buffer(&s_buf, 0, 3);
                enc.set_buffer(&g_buf, 0, 4);
                enc.set_buffer(&kk_buf, 0, 5);
                enc.set_buffer(&kv_buf, 0, 6);
                enc.set_buffer(&out_buf, 0, 7);
                enc.set_bytes(&ap, 8);
                enc.dispatch_threadgroups(MtlSize::new(n_head, (t_len + 15) / 16, 1), MtlSize::new(32, 4, 1));
                enc.end();
                cb.commit();
                cb.wait_until_completed();

                let got = unsafe { out_buf.as_slice::<u16>(t_len * q_dim) };
                let mut max_err = 0.0f32;
                for t in 0..t_len {
                    let q_pos = pos_start + t;
                    let start_t = (q_pos + 1).saturating_sub(n_swa);
                    for h in 0..n_head {
                        let kv_h = h / (n_head / n_head_kv);
                        let mut scores = Vec::with_capacity(q_pos - start_t + 1);
                        let mut m = sinks[t * n_head + h] as f64;
                        for tk in start_t..=q_pos {
                            let sp = tk % kv_cap;
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                let qv = f16_to_f32(f32_to_f16(q[t * q_dim + h * hd + d])) as f64;
                                let kv = f16_to_f32(kv_k_h[sp * kv_dim + kv_h * hd + d]) as f64;
                                dot += qv * kv;
                            }
                            let mut s = dot * (inv_sqrt_hd as f64);
                            let dist = q_pos - tk;
                            if dist < rel_extent {
                                for d in 0..n_rel {
                                    s += (rel_bias[dist * n_rel + d] as f64)
                                        * (r_vec[t * rel_dim + h * n_rel + d] as f64);
                                }
                            }
                            if s > m { m = s; }
                            scores.push((sp, s));
                        }
                        let mut l = (sinks[t * n_head + h] as f64 - m).exp();
                        let mut acc = vec![0.0f64; hd];
                        for &(sp, s) in &scores {
                            let p = (s - m).exp();
                            l += p;
                            for d in 0..hd {
                                acc[d] += p * (f16_to_f32(kv_v_h[sp * kv_dim + kv_h * hd + d]) as f64);
                            }
                        }
                        for d in 0..hd {
                            let g = gate[t * q_dim + h * hd + d];
                            let exp = ((acc[d] / l) as f32) * sigmoid(g);
                            let got_v = f16_to_f32(got[t * q_dim + h * hd + d]);
                            max_err = max_err.max((got_v - exp).abs());
                        }
                    }
                }
                assert!(max_err < 3e-3, "flash_prefill_m4 max_err={max_err}");
            }
        }
    }
}
