//! Universal zero-dependency Apple Metal GPU inference engine for modern architectures:
//! - `lfm2moe` / `lfm2` (LiquidAI LFM2.5-8B-A1B hybrid ShortConv + GQA + MoE)
//! - `gemma4` (Google Gemma 4 26B-A4B MoE & 31B Dense, SWA + Full K=V attn, proportional RoPE)
//! - `qwen3next` (Qwen3-Coder-Next 80B-A3B hybrid Gated DeltaNet + Q-gated Full Attn + 512E MoE)
//! - `qwen35moe` (Ornith-1.5 / Qwen3.5 122B-A10B hybrid Gated DeltaNet + Q-gated Full Attn + 256E MoE)
//! - `minicpm5_moe` (OpenBMB MiniCPM5-15B-A2.5B gated GQA + 160E sigmoid MoE + shared expert)
//!
//! Features:
//! - Multi-shard zero-copy `mmap` -> `Vec<MetalBuffer>` (`newBufferWithBytesNoCopy`), handling
//!   100+ GB split GGUFs cleanly within Apple Silicon's `maxBufferLength` (80.64 GiB) limit.
//! - Native quantized GPU kernels for `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`.
//! - 100% GPU-resident single-encoder forward pass + zero-bubble GPU-chained greedy decode.

#![cfg(target_os = "macos")]
#![allow(dead_code)]

use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::metal::{
    AutoreleasePool, GpuSampleParams, MetalBuffer, MetalCmdBuf, MetalComputeEncoder, MetalDevice,
    MetalPipeline, MetalQueue, MetalResidencySet, MtlSize, OwnedMetalCmdBuf, PendingGreedy,
};
use crate::model::{Activation, KvQuant, ModelConfig, RopeStyle};
use crate::sampler::{Sampler, SamplingParams};
use std::time::Instant;

const UNIVERSAL_MSL: &str = include_str!("universal.metal");
const UNIVERSAL_M4_MSL: &str = include_str!("universal_m4.metal");
const DEFAULT_PREFILL_CHUNK_DENSE: usize = 1024;
const DEFAULT_PREFILL_CHUNK_MOE: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchKind {
    Lfm2Moe,
    Gemma4,
    Qwen3Next,
    Qwen35Moe,
    /// Dense Qwen3.5 hybrid (Gated DeltaNet + Q-gated full attention + dense SwiGLU FFN),
    /// e.g. Sophon-Realtime v2 `DuplexJev-27B` brain.
    Qwen35,
    MiniCpm5Moe,
    Qwen4Exp,
    /// Bidirectional dense Mistral 3 / NVIDIA Nemotron 3.5 Decision architecture.
    Mistral3,
}

#[derive(Clone, Copy, Debug)]
struct WT {
    shard: usize,
    off: u64,
    ty: u32,
    cols: usize,
    rows: usize,
}

impl WT {
    fn from_info(t: &TensorInfo) -> Self {
        let cols = t.dims[0];
        let rows = if t.n_dims >= 2 { t.dims[1] } else { 1 };
        Self {
            shard: t.shard_idx,
            off: t.data_offset as u64,
            ty: t.ggml_type as u32,
            cols,
            rows,
        }
    }
}

#[derive(Clone, Copy)]
enum InputTokens<'a> {
    Host(&'a [u32]),
    HostSlot(&'a [u32], usize),
    ArgmaxSlot(usize),
}

#[derive(Clone, Copy)]
enum OutputMode {
    CpuLogits,
    CpuLogitsAll,
    GpuGreedyAll,
    GpuStochasticCands(GpuSampleParams),
    GpuSample(GpuSampleParams),
    Hidden,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct USoftcapParams {
    n: u32,
    softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct URopeNormPosParams {
    head_dim: u32,
    rope_dim: u32,
    n_head: u32,
    pos_offset: u32,
    apply_q_scale: u32,
    orig_ctx: u32,
    attn_temp_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UBidirKvStoreParams {
    n_head_kv: u32,
    head_dim: u32,
    dst_offset: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UBidirAttnParams {
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    q_offset: u32,
    q_len: u32,
    total_len: u32,
    is_packed: u32,
    state_reads_q: u32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGatherRowsParams {
    n_embd: u32,
    n_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UFlashBidirM4Params {
    n_head: u32,
    n_head_kv: u32,
    q_offset: u32,
    q_len: u32,
    total_len: u32,
    is_packed: u32,
    state_reads_q: u32,
    scale: f32,
}

// ============================================================================
// C-ABI Parameter Structs (must match `universal.metal` layout byte-for-byte!)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedLookupParams {
    emb_off: u64,
    ty: u32,
    n_embd: u32,
    vocab_size: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMatVecParams {
    w_off: u64,
    ty: u32,
    n: u32,
    k: u32,
    add_res: u32,
    scale: f32,
    softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct URmsNormParams {
    w_off: u64,
    dim: u32,
    has_weight: u32,
    add_res: u32,
    eps: f32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UHeadNormParams {
    w_off: u64,
    head_dim: u32,
    head_stride: u32,
    n_head: u32,
    has_weight: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct URopeParams {
    freqs_off: u64,
    has_freqs: u32,
    head_dim: u32,
    head_stride: u32,
    rope_dim: u32,
    n_head: u32,
    pos_start: u32,
    theta: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UKvStoreParams {
    kv_layer_off: u64,
    n_head_kv: u32,
    head_dim: u32,
    kv_cap: u32,
    pos_start: u32,
    is_swa: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UAttnParams {
    kv_layer_off: u64,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    q_head_stride: u32,
    has_q_gate: u32,
    kv_cap: u32,
    pos_start: u32,
    is_swa: u32,
    n_swa: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UAttnSplitParams {
    kv_layer_off: u64,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    q_head_stride: u32,
    has_q_gate: u32,
    kv_cap: u32,
    pos: u32,
    is_swa: u32,
    n_swa: u32,
    n_splits: u32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UFlashPrefillM4Params {
    kv_layer_off: u64,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    q_head_stride: u32,
    has_q_gate: u32,
    kv_cap: u32,
    pos_start: u32,
    is_swa: u32,
    n_swa: u32,
    t_len: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UActF16Params {
    n: u32,
    act_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UShexpGateAddParams {
    w_off: u64,
    n_embd: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ULfmShortConvParams {
    conv_w_off: u64,
    state_off: u64,
    n_embd: u32,
    l_cache: u32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdnConvParams {
    conv_w_off: u64,
    state_off: u64,
    conv_dim: u32,
    d_conv: u32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdnBetaGateParams {
    dt_bias_off: u64,
    ssm_a_off: u64,
    num_k_heads: u32,
    num_v_heads: u32,
    t_len: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdnStepParams {
    ssm_norm_off: u64,
    state_off: u64,
    num_k_heads: u32,
    num_v_heads: u32,
    s_v: u32,
    t_len: u32,
    head_map_mode: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdnChunkParams {
    state_off: u64,
    num_k_heads: u32,
    num_v_heads: u32,
    t_len: u32,
    head_map_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct URouterTopkParams {
    bias_off: u64,
    has_bias: u32,
    n_expert: u32,
    k_used: u32,
    gating_func: u32,
    norm_w: u32,
    w_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMoeGateUpParams {
    gate_off: u64,
    up_off: u64,
    gate_ty: u32,
    up_ty: u32,
    k: u32,
    n_ff: u32,
    k_used: u32,
    is_fused: u32,
    act_type: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMoeDownParams {
    down_off: u64,
    scale_off: u64,
    ty: u32,
    n: u32,
    k: u32,
    k_used: u32,
    has_scale: u32,
    add_res: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UElemParams {
    n: u32,
    mode: u32,
    stride: u32,
    scalar: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UWeightScaleParams {
    scale_off: u64,
    n: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMmDhParams {
    w_off: u64,
    ty: u32,
    t_len: u32,
    n: u32,
    k: u32,
    add_res: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMoeTileBuildParams {
    t_len: u32,
    n_expert: u32,
    k_used: u32,
    n_ff_tiles: u32,
    n_embd_tiles: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMoeGatherParams {
    total: u32,
    k_used: u32,
    k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMoeReduceParams {
    t_len: u32,
    k_used: u32,
    n: u32,
    add_res: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMoeGuM4Params {
    gate_off: u64,
    up_off: u64,
    gate_ty: u32,
    up_ty: u32,
    k: u32,
    n_ff: u32,
    is_fused: u32,
    act_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMoeDownM4Params {
    down_off: u64,
    scale_off: u64,
    ty: u32,
    n: u32,
    k: u32,
    has_scale: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UDenseGuParams {
    gate_off: u64,
    up_off: u64,
    k: u32,
    n_ff: u32,
    act_type: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UQkvProjParams {
    wq_off: u64,
    wk_off: u64,
    wv_off: u64,
    q_dim: u32,
    kv_dim: u32,
    k: u32,
    has_v: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UPostQkvParams {
    q_norm_off: u64,
    k_norm_off: u64,
    freqs_off: u64,
    kv_layer_off: u64,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    q_head_stride: u32,
    rope_dim: u32,
    pos_start: u32,
    kv_cap: u32,
    flags: u32,
    theta: f32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGemma4EpilogueParams {
    post_norm2_off: u64,
    post_norm_off: u64,
    layer_scale_off: u64,
    next_attn_norm_off: u64,
    dim: u32,
    has_moe: u32,
    has_scale: u32,
    has_next_norm: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGemma4PostAttnParams {
    post_attn_off: u64,
    ffn_norm_off: u64,
    router_scale_off: u64,
    pre_ffw2_off: u64,
    dim: u32,
    has_moe: u32,
    inv_sqrt_d: f32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UHcInitParams {
    n_embd: u32,
    hc_mult: u32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UHcGroupNormParams {
    w_off: u64,
    n_embd: u32,
    hc_mult: u32,
    t_len: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UHcDownEpiParams {
    low_rank: u32,
    hc_mult: u32,
    t_len: u32,
    has_inject: u32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UHcGateMeanParams {
    n_embd: u32,
    hc_mult: u32,
    t_len: u32,
    inv_hc: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UHcCombineParams {
    n_embd: u32,
    hc_mult: u32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UPleHashParams {
    mult: [u64; 4],
    head_offsets: [u32; 16],
    head_vocab_sizes: [u32; 16],
    t_len: u32,
    ngram_size: u32,
    heads_per_ngram: u32,
    n_heads: u32,
    eos_token_id: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UPleGatherParams {
    table_off: u64,
    ty: u32,
    head_dim: u32,
    n_heads: u32,
    t_len: u32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UPleGateNormParams {
    norm_k_off: u64,
    norm_q_off: u64,
    norm_c_off: u64,
    n_embd: u32,
    hc_mult: u32,
    t_len: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UPleConvAddParams {
    conv_w_off: u64,
    conv_w_ty: u32,
    hc_dim: u32,
    kern: u32,
    dil: u32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UQsaPoolParams {
    k_norm_off: u64,
    raw_layer_off: u64,
    pool_layer_off: u64,
    idx_dim: u32,
    rope_dim: u32,
    kpool: u32,
    pos_start: u32,
    t_len: u32,
    first_block: u32,
    n_new_blocks: u32,
    theta: f32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UQsaQNormRopeParams {
    q_norm_off: u64,
    n_idx_h: u32,
    idx_dim: u32,
    rope_dim: u32,
    pos_start: u32,
    theta: f32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UQsaScoreParams {
    pool_layer_off: u64,
    n_idx_h: u32,
    idx_dim: u32,
    kpool: u32,
    pos_start: u32,
    t_len: u32,
    max_blocks: u32,
    top_blocks: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UQsaSparseAttnParams {
    kv_layer_off: u64,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    q_head_stride: u32,
    has_q_gate: u32,
    kv_cap: u32,
    pos_start: u32,
    kpool: u32,
    top_blocks: u32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UHcCombineNormParams {
    next_norm_off: u64,
    n_embd: u32,
    hc_mult: u32,
    t_len: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UHcDownFusedParams {
    w_off: u64,
    k: u32,
    low_rank: u32,
    hc_mult: u32,
    has_inject: u32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UHcUpGateMeanParams {
    w_off: u64,
    n_embd: u32,
    hc_mult: u32,
    low_rank: u32,
    inv_hc: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct URouterTopkShexpParams {
    shexp_w_off: u64,
    n_expert: u32,
    k_used: u32,
    n_embd: u32,
    norm_w: u32,
    w_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMoeGuShexpParams {
    gate_off: u64,
    up_off: u64,
    sg_off: u64,
    su_off: u64,
    k: u32,
    n_ff: u32,
    k_used: u32,
    is_fused: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMoeDownShexpParams {
    down_off: u64,
    sdown_off: u64,
    n: u32,
    k: u32,
    k_used: u32,
    add_res: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdnStepBaParams {
    ssm_norm_off: u64,
    dt_bias_off: u64,
    ssm_a_off: u64,
    state_off: u64,
    num_k_heads: u32,
    num_v_heads: u32,
    s_v: u32,
    t_len: u32,
    head_map_mode: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UMtpEhPrepParams {
    enorm_off: u64,
    hnorm_off: u64,
    n_embd: u32,
    hc_mult: u32,
    t_len: u32,
    shift_mode: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UPleConvAddSnapParams {
    conv_w_off: u64,
    snap_stride: u64,
    conv_w_ty: u32,
    hc_dim: u32,
    kern: u32,
    dil: u32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdnConvSnapParams {
    conv_w_off: u64,
    state_off: u64,
    snap_stride: u64,
    conv_dim: u32,
    d_conv: u32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdnPrefillSnapParams {
    state_off: u64,
    snap_stride: u64,
    num_k_heads: u32,
    num_v_heads: u32,
    t_len: u32,
    head_map_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdnStepBaSnapParams {
    ssm_norm_off: u64,
    dt_bias_off: u64,
    ssm_a_off: u64,
    state_off: u64,
    snap_stride: u64,
    num_k_heads: u32,
    num_v_heads: u32,
    s_v: u32,
    t_len: u32,
    head_map_mode: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct URouterMmShexpParams {
    gate_off: u64,
    shexp_off: u64,
    n_expert: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct URouterTopkFastParams {
    n_expert: u32,
    k_used: u32,
    norm_w: u32,
    w_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdn4SgBaParams {
    dt_bias_off: u64,
    ssm_a_off: u64,
    state_off: u64,
    snap_stride: u64,
    num_k_heads: u32,
    num_v_heads: u32,
    t_len: u32,
    head_map_mode: u32,
    eps: f32,
    ba_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdnQkvZBaSplitParams {
    wqkv_off: u64,
    wgate_off: u64,
    wbeta_off: u64,
    walpha_off: u64,
    qkv_dim: u32,
    z_dim: u32,
    num_v_heads: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UGdnQkvZBaParams {
    wqkv_off: u64,
    wgate_off: u64,
    wba_off: u64,
    qkv_dim: u32,
    z_dim: u32,
    ba_dim: u32,
    k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UAttnQkvKParams {
    wq_off: u64,
    wk_off: u64,
    wv_off: u64,
    wqk_off: u64,
    q_dim: u32,
    kv_dim: u32,
    qsa_dim: u32,
    k: u32,
    v_ty: u32,
    qsa_q_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UQsaSparseSplitParams {
    kv_layer_off: u64,
    n_head: u32,
    n_head_kv: u32,
    q_head_stride: u32,
    has_q_gate: u32,
    pos: u32,
    kpool: u32,
    top_blocks: u32,
    n_splits: u32,
    gqa_per_tg: u32,
    scale: f32,
}

const NUM_QUANT_SLOTS: usize = 14;

#[inline]
fn quant_slot(ty: u32) -> Option<usize> {
    match ty {
        0 => Some(0),   // f32
        1 => Some(1),   // f16
        2 => Some(2),   // q4_0
        8 => Some(3),   // q8_0
        12 => Some(4),  // q4_k
        13 => Some(5),  // q5_k
        14 => Some(6),  // q6_k
        30 => Some(7),  // bf16
        6 => Some(8),   // q5_0
        42 => Some(9),  // q2_0
        18 => Some(10), // iq3_xxs
        20 => Some(11), // iq4_nl
        22 => Some(12), // iq2_s
        23 => Some(13), // iq4_xs
        _ => None,
    }
}

const QUANT_SUFFIXES: [&str; NUM_QUANT_SLOTS] = [
    "f32", "f16", "q4_0", "q8_0", "q4_k", "q5_k", "q6_k", "bf16",
    "q5_0", "q2_0", "iq3_xxs", "iq4_nl", "iq2_s", "iq4_xs",
];

// ============================================================================
// Layer Descriptors
// ============================================================================

#[derive(Clone, Copy)]
struct HcMixWeights {
    norm: WT,
    down_inject: Option<WT>,
    down: Option<WT>,
    inject: Option<WT>,
    up: WT,
}

#[derive(Clone, Copy)]
struct PleConfig {
    table: WT,
    scale: f32,
    ngram_size: usize,
    heads_per_ngram: usize,
    n_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
    eos_token_id: u32,
    mult: [u64; 4],
    head_offsets: [u32; 16],
    head_vocab_sizes: [u32; 16],
}

#[derive(Clone, Copy)]
struct PleLayerWeights {
    key: WT,
    value: WT,
    norm_key: WT,
    norm_query: WT,
    norm_conv: WT,
    conv1d: WT,
}

#[derive(Clone, Copy)]
struct QsaWeights {
    q_proj: WT,
    k_proj: WT,
    q_norm: WT,
    k_norm: WT,
    n_idx_h: usize,
    idx_dim: usize,
    kpool: usize,
    top_k: usize,
    qsa_layer_idx: usize,
}

enum MixerKind {
    Attention {
        wq: WT,
        wk: WT,
        wv: Option<WT>, // None => Gemma 4 K==V full attention
        wo: WT,
        w_attn_gate: Option<WT>, // Separate attention gate projection (MiniCPM5: attn_out * sigmoid(gate))
        q_norm: Option<WT>,
        k_norm: Option<WT>,
        v_norm_unweighted: bool,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        rope_dim: usize,
        rope_theta: f32,
        rope_freqs: Option<WT>,
        has_q_gate: bool,
        is_swa: bool,
        n_swa: usize,
        attn_scale: f32,
        kv_layer_idx: usize,
        qsa: Option<QsaWeights>,
    },
    LfmShortConv {
        in_proj: WT,
        conv_w: WT,
        out_proj: WT,
        l_cache: usize,
        conv_layer_idx: usize,
    },
    GatedDeltaNet {
        wqkv: WT,
        wgate: WT,
        ssm_ba: Option<WT>,    // qwen3next (mode 0) or qwen4exp contiguous [beta|alpha] (mode 2)
        ssm_ba_mode: u32,      // 0 = interleaved, 1 = split beta/alpha, 2 = contiguous [beta|alpha]
        ssm_beta: Option<WT>,  // qwen35moe
        ssm_alpha: Option<WT>, // qwen35moe
        ssm_conv1d: WT,
        ssm_dt_bias: WT,
        ssm_a: WT,
        ssm_norm: WT,
        ssm_out: WT,
        num_k_heads: usize,
        num_v_heads: usize,
        s_v: usize,
        d_conv: usize,
        head_map_mode: u32,
        gdn_layer_idx: usize,
    },
}

enum FfnKind {
    Dense {
        w_gate: WT,
        w_up: WT,
        w_down: WT,
        n_ff: usize,
        act: u32, // 0=SiLU, 1=GeLU_tanh
    },
    MoeOnly {
        gate_inp: WT,
        exp_probs_b: Option<WT>,
        gate_exps: WT,
        up_exps: Option<WT>, // None => fused gate_up_exps in gate_exps
        down_exps: WT,
        down_scale: Option<WT>,
        n_expert: usize,
        k_used: usize,
        n_ff_exp: usize,
        gating_func: u32, // 0=softmax, 1=sigmoid
        act: u32,
        w_scale: f32,
    },
    /// Gemma 4 MoE: parallel dense MLP + MoE branch, each with its own pre/post norm
    Gemma4ParallelMoe {
        // Dense MLP branch (uses layer.ffn_norm)
        w_gate: WT,
        w_up: WT,
        w_down: WT,
        n_ff: usize,
        post_ffw_norm_1: WT,
        // MoE branch
        pre_ffw_norm_2: WT,
        gate_inp: WT,
        gate_inp_scale: WT,
        gate_exps: WT,
        up_exps: Option<WT>,
        down_exps: WT,
        down_scale: Option<WT>,
        post_ffw_norm_2: WT,
        n_expert: usize,
        k_used: usize,
        n_ff_exp: usize,
    },
    /// Qwen3Next / Qwen35MoE / MiniCPM5 MoE: routed MoE + shared expert (optionally sigmoid-gated)
    QwenMoeShared {
        gate_inp: WT,
        exp_probs_b: Option<WT>,
        gate_exps: WT,
        up_exps: Option<WT>,
        down_exps: WT,
        n_expert: usize,
        k_used: usize,
        n_ff_exp: usize,
        gating_func: u32, // 0=softmax, 1=sigmoid
        norm_w: bool,
        w_scale: f32,
        shexp_gate_inp: Option<WT>, // Some => Qwen scalar sigmoid gate; None => ungated (MiniCPM5)
        shexp_gate: WT,
        shexp_up: WT,
        shexp_down: WT,
        n_ff_shexp: usize,
    },
}

// CrazyQuant keeps routed experts in separate banks. The shared expert
// and the draft layer retain their normal quantization and projection path.
struct SplitExperts {
    cold_gate: WT,
    cold_up: WT,
    cold_down: WT,
    remap: WT,
}

fn split_experts(
    g: &GgufFile, layer: usize, dim: usize, ff: usize, count: usize,
) -> Result<(WT, Option<WT>, WT, SplitExperts), String> {
    let tensor = |key: &str| {
        let name = format!("blk.{layer}.{key}.weight");
        g.get_tensor(&name).ok_or_else(|| format!("missing {name}"))
    };
    let hot = tensor("ffn_gate_exps_hot")?.dims[2];
    if hot == 0 || hot >= count || dim % 256 != 0 || ff % 256 != 0 || count > 512 {
        return Err(format!("invalid split experts in layer {layer}"));
    }
    let cold = count - hot;
    let matrix = |key, ty, cols, rows, bank| -> Result<WT, String> {
        let t = tensor(key)?;
        if t.ggml_type != ty || t.n_dims != 3 || t.dims[..3] != [cols, rows, bank] {
            return Err(format!("unsupported shape or type for {}", t.name));
        }
        Ok(WT::from_info(t))
    };
    let map = tensor("exp_remap")?;
    if map.ggml_type != GgmlType::F32 || map.n_elements() != count {
        return Err(format!("invalid {}", map.name));
    }
    // Validate indices before the GPU uses them as byte offsets.
    let mut seen = vec![false; count];
    for bytes in g.tensor_bytes(map).chunks_exact(4) {
        let v = f32::from_le_bytes(bytes.try_into().unwrap());
        if v.fract() != 0.0 || v < -(cold as f32) || v >= hot as f32 {
            return Err(format!("invalid index in {}", map.name));
        }
        let index = if v < 0.0 { hot + (-v as usize) - 1 } else { v as usize };
        if std::mem::replace(&mut seen[index], true) {
            return Err(format!("duplicate index in {}", map.name));
        }
    }
    let hot_down = tensor("ffn_down_exps_hot")?.ggml_type;
    if !matches!(hot_down, GgmlType::Q4K | GgmlType::Q6K) {
        return Err(format!("unsupported hot down projection in layer {layer}"));
    }
    let bank = SplitExperts {
        cold_gate: matrix("ffn_gate_exps_cold", GgmlType::Q2K, dim, ff, cold)?,
        cold_up: matrix("ffn_up_exps_cold", GgmlType::Q2K, dim, ff, cold)?,
        cold_down: matrix("ffn_down_exps_cold", GgmlType::Q2K, ff, dim, cold)?,
        remap: WT::from_info(map),
    };
    Ok((
        matrix("ffn_gate_exps_hot", GgmlType::Q4K, dim, ff, hot)?,
        Some(matrix("ffn_up_exps_hot", GgmlType::Q4K, dim, ff, hot)?),
        matrix("ffn_down_exps_hot", hot_down, ff, dim, hot)?,
        bank,
    ))
}

#[path = "lora.rs"]
mod lora;

struct UniversalLayer {
    adapter: Option<Box<lora::Layer>>,
    split: Option<SplitExperts>,
    attn_norm: WT,
    post_attn_norm: Option<WT>,
    hc_attn: Option<HcMixWeights>,
    ple: Option<PleLayerWeights>,
    mixer: MixerKind,
    ffn_norm: WT,
    post_ffw_norm: Option<WT>,
    hc_ffn: Option<HcMixWeights>,
    ffn: FfnKind,
    layer_output_scale: Option<WT>,
}

/// Thin wrapper around an active-only compiled Metal pipeline (zero runtime branch cost in release).
struct OptPso(Option<MetalPipeline>, String);

impl OptPso {
    #[inline]
    fn get(&self) -> &MetalPipeline {
        self.0
            .as_ref()
            .unwrap_or_else(|| panic!("active Metal PSO '{}' was not compiled for this model", self.1))
    }
}

impl std::ops::Deref for OptPso {
    type Target = MetalPipeline;
    #[inline]
    fn deref(&self) -> &MetalPipeline {
        self.get()
    }
}

/// Active-only quant pipeline table (`QUANT_SUFFIXES`), compiling only quant types present in the GGUF.
struct QuantPsos([Option<MetalPipeline>; NUM_QUANT_SLOTS], &'static str);

impl std::ops::Index<usize> for QuantPsos {
    type Output = MetalPipeline;
    #[inline]
    fn index(&self, idx: usize) -> &MetalPipeline {
        self.0[idx].as_ref().unwrap_or_else(|| {
            panic!(
                "active quant Metal PSO '{}_{}' was not compiled for this model",
                self.1, QUANT_SUFFIXES[idx]
            )
        })
    }
}

/// Active-only fixed-size pipeline array (e.g. head-dim or small-T families).
struct OptPsoArr<const N: usize>([Option<MetalPipeline>; N], &'static str);

impl<const N: usize> std::ops::Index<usize> for OptPsoArr<N> {
    type Output = MetalPipeline;
    #[inline]
    fn index(&self, idx: usize) -> &MetalPipeline {
        self.0[idx].as_ref().unwrap_or_else(|| {
            panic!(
                "active indexed Metal PSO '{}[{}]' was not compiled for this model",
                self.1, idx
            )
        })
    }
}

struct PsoJob {
    is_m4: bool,
    name: String,
    needed: bool,
}

struct PsoPlan {
    jobs: Vec<PsoJob>,
}

impl PsoPlan {
    fn new() -> Self {
        Self {
            jobs: Vec::with_capacity(256),
        }
    }

    fn add(&mut self, is_m4: bool, name: impl Into<String>, needed: bool) -> usize {
        let id = self.jobs.len();
        self.jobs.push(PsoJob {
            is_m4,
            name: name.into(),
            needed,
        });
        id
    }

    fn add_quant(&mut self, is_m4: bool, prefix: &str, qmask: u16) -> [usize; NUM_QUANT_SLOTS] {
        std::array::from_fn(|i| {
            self.add(
                is_m4,
                format!("{prefix}_{}", QUANT_SUFFIXES[i]),
                (qmask & (1u16 << i)) != 0,
            )
        })
    }

    fn add_arr<const N: usize>(
        &mut self,
        is_m4: bool,
        names: [&str; N],
        mask: u8,
    ) -> [usize; N] {
        std::array::from_fn(|i| self.add(is_m4, names[i], (mask & (1u8 << i)) != 0))
    }

    /// Compile all `needed` PSOs in parallel across up to 8 worker threads using dynamic work stealing.
    /// Separates MSL3 (`is_m4 == false`) and MSL4 (`is_m4 == true`) results so an MSL4 error can
    /// fall back gracefully to Metal 3.2 without failing MSL3 init.
    fn build_parallel(
        &self,
        device: &MetalDevice,
        lib3: &crate::metal::MetalLibrary,
        lib4: Option<&crate::metal::MetalLibrary>,
    ) -> (Result<Vec<Option<MetalPipeline>>, String>, Option<Result<(), String>>, usize) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        let active: Vec<usize> = self
            .jobs
            .iter()
            .enumerate()
            .filter_map(|(i, j)| {
                if j.needed && (!j.is_m4 || lib4.is_some()) {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        let n_active = active.len();
        let slots: Vec<Mutex<Option<MetalPipeline>>> =
            (0..self.jobs.len()).map(|_| Mutex::new(None)).collect();
        let err3: Mutex<Option<String>> = Mutex::new(None);
        let err4: Mutex<Option<String>> = Mutex::new(None);
        let cursor = AtomicUsize::new(0);
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(1, 8)
            .min(n_active.max(1));

        std::thread::scope(|s| {
            for _ in 0..n_threads {
                s.spawn(|| loop {
                    let pos = cursor.fetch_add(1, Ordering::Relaxed);
                    if pos >= active.len() {
                        break;
                    }
                    let idx = active[pos];
                    let job = &self.jobs[idx];
                    let lib = if job.is_m4 { lib4.unwrap() } else { lib3 };
                    match device.new_pipeline(lib, &job.name) {
                        Ok(pso) => {
                            *slots[idx].lock().unwrap() = Some(pso);
                        }
                        Err(e) => {
                            let target = if job.is_m4 { &err4 } else { &err3 };
                            let mut g = target.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                        }
                    }
                });
            }
        });

        if let Some(e) = err3.into_inner().unwrap() {
            return (Err(e), None, n_active);
        }
        let m4_status = if lib4.is_some() {
            match err4.into_inner().unwrap() {
                Some(e) => Some(Err(e)),
                None => Some(Ok(())),
            }
        } else {
            None
        };
        let out: Vec<Option<MetalPipeline>> = slots
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        (Ok(out), m4_status, n_active)
    }
}

struct Pipelines {
    embed_lookup: OptPso,
    matvec: OptPso,
    rmsnorm: OptPso,
    rmsnorm_heads: OptPso,
    rope_neox: OptPso,
    flash_attn_f16: OptPso,
    lfm_shortconv: OptPso,
    lfm_shortconv_f16: OptPso,
    gdn_conv1d_silu: OptPso,
    gdn_beta_gate: OptPso,
    gdn_step: OptPso,
    gdn_l2norm_qk: OptPso,
    gdn_prefill_4sg: OptPso,
    gdn_out_norm: OptPso,
    gdn_out_norm_f16: OptPso,
    split_moe_tiles: OptPso,
    split_gu_q2: OptPso,
    split_down_q2: OptPso,
    split_gate_up: OptPso,
    split_down: OptPso,
    router_topk: OptPso,
    moe_gate_up_act: OptPso,
    moe_down_reduce: OptPso,
    moe_build_tiles: OptPso,
    moe_gather_x_half: OptPso,
    moe_gather_h2h: OptPso,
    moe_reduce_slots: OptPso,
    elem_op: OptPso,
    mul_sigmoid_f16: OptPso,
    mul_weight_scalar: OptPso,
    copy_f32: OptPso,
    f32_to_f16: OptPso,
    argmax_s1: OptPso,
    argmax_s2: OptPso,
    softcap_f32: OptPso,
    apply_repeat_penalty: OptPso,
    sample_prep: OptPso,
    sample_collect: OptPso,
    sample_draw: OptPso,
    // Compile-time quant-specialized high-bandwidth decode kernels (0..8 = QUANT_SUFFIXES)
    mv4sg: QuantPsos,
    mv1sg: QuantPsos,
    dense_gu: QuantPsos,
    moe_gu: QuantPsos,
    moe_down: QuantPsos,
    qkv_proj: QuantPsos,
    post_qkv_fused: OptPso,
    gemma_input_gate: OptPso,
    gemma4_ffn_epilogue: OptPso,
    gemma4_post_attn_norms: OptPso,
    fdec_split: OptPsoArr<4>,
    fdec_reduce: OptPsoArr<4>,
    mv4sg_4r_q4_0: OptPso,
    qkv_4r_q4_0: OptPso,
    dense_gu_4r_q4_0: OptPso,
    mv4sg_4r_q4_k: OptPso,
    mv4sg_4r_q8_0: OptPso,
    mv4sg_4r_q8_0_h: OptPso,
    mm_small_t_q8_0_h: OptPsoArr<7>, // T=2..=8
    qkv_4r_q8_0: OptPso,
    dense_gu_4r_q8_0: OptPso,
    dense_act_f16: OptPso,
    mv4sg_4r_f32: OptPso,
    shexp_gate_add: OptPso,
    // Qwen4Exp HC / PLE / QSA pipelines
    hc_init: OptPso,
    hc_group_rmsnorm: OptPso,
    hc_down_epilogue: OptPso,
    hc_gate_mean: OptPso,
    hc_combine: OptPso,
    ple_hash: OptPso,
    ple_gather: OptPso,
    ple_gate_and_norm: OptPso,
    ple_dilated_conv_add: OptPso,
    qsa_k_store: OptPso,
    qsa_k_pool: OptPso,
    qsa_q_norm_rope: OptPso,
    qsa_score_blocks: OptPso,
    qsa_select_top_blocks: OptPso,
    qsa_sparse_attn_f16: OptPso,
    // Loop 1 fused HC pipelines
    hc_combine_norm: OptPso,
    hc_down_fused_q4_k: OptPso,
    hc_down_fused_q6_k: OptPso,
    hc_up_gate_mean_q4_k: OptPso,
    // Loop 2 dispatch-elimination & prefill fusion pipelines
    router_topk_shexp: OptPso,
    moe_gu_shexp_q4_k: OptPso,
    moe_down_shexp_q4_k: OptPso,
    moe_down_shexp_q6_k: OptPso,
    gdn_step_ba: OptPso,
    hc_down_epilogue_f16: OptPso,
    // Loop 3 native GPU-resident MTP & recurrent-snapshot pipelines
    mtp_eh_prep: OptPso,
    ple_hash_snap: OptPso,
    ple_dilated_conv_add_snap: OptPso,
    gdn_conv1d_silu_snap: OptPso,
    gdn_prefill_4sg_snap: OptPso,
    // Loop 3 small-batch (T=2..=5) register-resident Q4_K & Q6_K GEMM pipelines (1x DRAM weight reads, F32 exact!)
    mm_small_t_q4_k: OptPsoArr<4>, // T=2,3,4,5 (1 SG/row, zero barriers)
    mm_small_t_q6_k: OptPsoArr<4>,
    mm_ks_q4_k: OptPsoArr<4>,      // T=2,3,4,5 (4 SGs K-split for small N < 1024)
    mm_ks_q6_k: OptPsoArr<4>,
    // Loop 3b fused small-T HC pipelines
    hc_down_t_q4_k: OptPsoArr<4>,
    hc_down_t_q6_k: OptPsoArr<4>,
    hc_up_gm_t_q4_k: OptPsoArr<4>,
    // Loop 4 router fusion, T=2 MoE expert dedup, 4-TG GDN-BA-snap & T=8 eh_proj pipelines
    mm_t8_q4_k: OptPso,
    router_mm_shexp_t1_f32: OptPso,
    router_mm_shexp_t2_f32: OptPso,
    router_topk_t1_fast: OptPso,
    router_topk_t2_dedup: OptPso,
    moe_gu_shexp_t2_q4_k: OptPso,
    moe_down_shexp_t2_q4_k: OptPso,
    moe_down_shexp_t2_q6_k: OptPso,
    gdn_4sg_ba_snap: OptPso,
    gdn_4sg_ba: OptPso,
    // Loop 5 fused GDN QKV+Z+BA, fused Attn Q+K+V+QSA_K, and Direct-F16 Prefill HC pipelines
    gdn_qkvzba_q4_k: OptPsoArr<5>,
    gdn_qkvzba_q6_k: OptPsoArr<5>,
    attn_qkvk: OptPsoArr<5>,
    hc_group_rmsnorm_f16: OptPso,
    hc_combine_norm_f16: OptPso,
    hc_gate_mean_f16: OptPso,
    // Loop 6 fleet-wide optimizations (QSA split-KV, small-T Q8_0, 512E fast router, Q8_0 & Q5K/Q6K+Q8 fused MoE)
    qsa_sparse_split_256: OptPso,
    mm_small_t_q8_0: OptPsoArr<4>, // T=2,3,4,5 (F32 X, zero barriers)
    mm_ks_q8_0: OptPsoArr<4>,      // T=2,3,4,5 (4 SGs K-split for small N < 1024)
    router_topk_512_fast: OptPso,
    moe_gu_shexp_q8_0: OptPso,
    moe_down_shexp_q8_0: OptPso,
    moe_gu_shexp_q5k_q8: OptPso,
    moe_down_shexp_q6k_q8: OptPso,
    moe_gu_shexp_t2_q5k_q8: OptPso,
    moe_down_shexp_t2_q6k_q8: OptPso,
    // Loop 7 speed kernels (fused Q8_0 GDN, half4 MoE, dedup T=2 QSA)
    gdn_qkvzba_split_q8_0: OptPsoArr<2>,
    gdn_qkvzba_t1_q8_q5k: OptPso,
    moe_gu_shexp_q8_0_h: OptPso,
    qsa_dedup_t2: OptPso,
    qsa_sparse_split_t2_256: OptPso,
    // Loop 8: Zero-contention histogram sampling, zero-barrier float4 Q8_0 MoE down, native GPU Q8_0 KV cache
    sample_hist: OptPso,
    sample_cutoff: OptPso,
    moe_down_shexp_q8_0_h: OptPso,
    post_qkv_fused_q8: OptPso,
    fdec_split_q8: OptPsoArr<4>, // 64, 128, 256, 512
    qsa_sparse_split_q8_256: OptPso,
    qsa_sparse_split_t2_q8_256: OptPso,
    flash_attn_q8: OptPso,
    qsa_sparse_attn_q8: OptPso,
    // Loop 10: Multi-Q-head-per-SG HD=128 Split-KV Decode (QPG=2 & 4)
    fdec_split_qpg2_128: OptPso,
    fdec_split_qpg4_128: OptPso,
    // Loop 11: Fused 2D T=2 Split-KV Reduce
    fdec_reduce_t2_256: OptPso,
    // Bidirectional / Decision model pipelines (compiled ONLY when has_bidir)
    rope_norm_pos: OptPso,
    bidir_kv_store_f16: OptPso,
    bidir_attn_f16: OptPso,
    gather_rows_f32: OptPso,
}

const MTP_MAX_K: usize = 5;

struct MtpBlock {
    eh_proj: WT,
    enorm: WT,
    hnorm: WT,
    hc_head: Option<HcMixWeights>,
    shared_head_norm: Option<WT>,
    layer: UniversalLayer,
}

struct MtpVerifySnap {
    cap_k: usize,
    conv_snap: Option<MetalBuffer>,
    ssm_snap: Option<MetalBuffer>,
    ple_conv_snap: Option<MetalBuffer>,
    ple_prev_snap: Option<MetalBuffer>,
    conv_stride_f32: u64,
    ssm_stride_f32: u64,
    ple_conv_stride_f32: u64,
}

#[derive(Clone)]
struct MtpReconcile {
    rollback_slot: Option<usize>,
    pending_h_slot: usize,
    catchup_pos: usize,
    catchup_toks: [u32; 8],
    catchup_n: usize,
}

struct M4Pipelines {
    mm_dh_32x64x32: OptPso,
    mm_dh32_2sg: QuantPsos,
    mm_dh64_2sg_db: QuantPsos,
    mm_dh16_2sg_q8_0: OptPso,
    mm_dh128_db: QuantPsos,
    moe_gu_act_m4: OptPso,
    moe_down_m4: OptPso,
    moe_down_m4_q: QuantPsos,
    moe_gu_1ct_32x32: QuantPsos,
    moe_down_db_32x32: QuantPsos,
    moe_gu_1ct_32x16: QuantPsos,
    moe_down_db_32x16: QuantPsos,
    moe_gu_1ct_32x64: QuantPsos,
    moe_down_db_32x64: QuantPsos,
    moe_gu_1ct_k64_32x16: QuantPsos,
    moe_down_k64_32x16: QuantPsos,
    moe_gu_1ct_k64_32x32: QuantPsos,
    moe_down_k64_32x32: QuantPsos,
    moe_gu_1ct_k64_32x64: QuantPsos,
    moe_down_k64_32x64: QuantPsos,
    moe_gu_1ct_k64_32x128: QuantPsos,
    moe_down_k64_32x128: QuantPsos,
    flash_prefill_m4: OptPso,
    flash_prefill_m4_hd: OptPsoArr<4>,    // 64, 128, 256, 512 (F16 KV)
    flash_prefill_m4_q8_hd: OptPsoArr<4>, // 64, 128, 256, 512 (Q8_0 KV)
    gdn_chunk_wy_m4: OptPso,
    gdn_chunk_scan_m4: OptPso,
    flash_bidir_m4_128: OptPso,
}

#[derive(Clone, Copy)]
struct KvLayerMeta {
    n_head_kv: usize,
    head_dim: usize,
    is_swa: bool,
    n_swa: usize,
}

// Gemma 4 E-series per-layer embeddings and shared attention sources.
struct GemmaInputs {
    table: WT,
    projection: WT,
    norm: WT,
    blocks: Vec<GemmaInputBlock>,
}

struct GemmaInputBlock {
    gate: WT,
    projection: WT,
    norm: WT,
    scale: Option<WT>,
    source: Option<usize>,
}

pub struct UniversalMetalEngine {
    gemma_inputs: Option<GemmaInputs>,
    pub device: MetalDevice,
    queue: MetalQueue,
    pso: Pipelines,
    m4: Option<M4Pipelines>,
    weight_bufs: Vec<MetalBuffer>,
    _residency: Option<MetalResidencySet>,
    pub arch: ArchKind,
    pub kv_quant: KvQuant,
    n_embd: usize,
    vocab_size: usize,
    rms_eps: f32,
    embd_scale: f32,
    final_softcap: f32,
    token_embd: WT,
    output_norm: WT,
    output_weight: WT,
    layers: Vec<UniversalLayer>,
    kv_meta: Vec<KvLayerMeta>,
    // State layout metrics
    n_lfm_conv_layers: usize,
    lfm_l_cache: usize,
    n_gdn_layers: usize,
    gdn_conv_dim: usize,
    gdn_d_conv: usize,
    gdn_d_inner: usize,
    gdn_num_v_heads: usize,
    gdn_s_v: usize,
    // Max scratch dimensions per token
    max_q_proj_dim: usize,
    max_kv_dim: usize,
    max_attn_out_dim: usize,
    max_dense_ffn: usize,
    max_moe_k_ff: usize,
    max_n_expert: usize,
    max_k_used: usize,
    has_gemma4_aux: bool,
    has_qwen_shexp: bool,
    has_sep_attn_gate: bool,
    // Qwen4Exp Hyper-Connections / PLE / QSA config
    hc_mult: usize,
    hc_low_rank: usize,
    hc_head: Option<HcMixWeights>,
    ple_cfg: Option<PleConfig>,
    n_qsa_layers: usize,
    qsa_idx_dim: usize,
    qsa_n_idx_h: usize,
    qsa_kpool: usize,
    qsa_top_blocks: usize,
    mtp: Option<MtpBlock>,
    mtp_k_default: usize,
    pub(super) greedy_k: Option<usize>,
    fused_shexp_max_t: usize,
    prefill_chunk: usize,
    profile: u8,
    // Bidirectional / Decision model config (unused by causal architectures)
    is_causal: bool,
    bidir_inv_freqs: Option<MetalBuffer>,
    bidir_attn_temp_scale: f32,
    bidir_orig_ctx: usize,
}

struct BidirScratch {
    seq_cap: usize,
    readout_cap: usize,
    x_all: MetalBuffer,
    k_all: MetalBuffer,
    v_all: MetalBuffer,
    tok_ids: MetalBuffer,
    pos_ids: MetalBuffer,
    seg_ids: MetalBuffer,
    readout_idx: MetalBuffer,
    readout_x: MetalBuffer,
    readout_norm: MetalBuffer,
    readout_logits: MetalBuffer,
}

pub struct UniversalMetalState {
    pub(crate) image_rows: Option<(usize, MetalBuffer)>,
    max_seq_len: usize,
    batch_cap: usize,
    needs_clear: bool,
    // KV cache (F16)
    k_cache: MetalBuffer,
    v_cache: MetalBuffer,
    kv_layer_offs: Vec<u64>,
    kv_layer_caps: Vec<usize>,
    kv_total_bytes: usize,
    // Recurrent state
    conv_state: Option<MetalBuffer>,
    ssm_state: Option<MetalBuffer>,
    ple_prev_buf: Option<MetalBuffer>,
    ple_conv_state: Option<MetalBuffer>,
    qsa_k_raw_cache: Option<MetalBuffer>,
    qsa_k_pool_cache: Option<MetalBuffer>,
    recurrent_bytes: usize,
    // Per-batch scratch (resized dynamically up to PREFILL_CHUNK)
    x: MetalBuffer,
    xb: MetalBuffer,
    xb2: MetalBuffer,
    gemma_rows: Option<(MetalBuffer, MetalBuffer)>,
    aux_x: Option<MetalBuffer>,
    xb_router: Option<MetalBuffer>,
    xb_moe: Option<MetalBuffer>,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    attn_gate_buf: Option<MetalBuffer>,
    attn_out: MetalBuffer,
    attn_part_o: MetalBuffer,
    attn_part_ml: MetalBuffer,
    hb: Option<MetalBuffer>,
    hb2: Option<MetalBuffer>,
    moe_h: Option<MetalBuffer>,
    router_logits: Option<MetalBuffer>,
    exp_ids: Option<MetalBuffer>,
    exp_ws: Option<MetalBuffer>,
    moe_t2_plan: Option<MetalBuffer>,
    // Qwen4Exp HC / PLE / QSA dynamic scratch
    res_hc: Option<MetalBuffer>,
    hc_xn: Option<MetalBuffer>,
    hc_lo_inj: Option<MetalBuffer>,
    hc_lo: Option<MetalBuffer>,
    hc_inject: Option<MetalBuffer>,
    hc_gate: Option<MetalBuffer>,
    ple_row_ids: Option<MetalBuffer>,
    ple_emb: Option<MetalBuffer>,
    ple_key: Option<MetalBuffer>,
    ple_val: Option<MetalBuffer>,
    ple_gated: Option<MetalBuffer>,
    ple_normed: Option<MetalBuffer>,
    qsa_k_raw_buf: Option<MetalBuffer>,
    qsa_q_buf: Option<MetalBuffer>,
    qsa_scores: Option<MetalBuffer>,
    qsa_top_blocks: Option<MetalBuffer>,
    qsa_t2_plan: Option<MetalBuffer>,
    // Metal 4 batched prefill scratch
    x_half: MetalBuffer,
    moe_x_half: Option<MetalBuffer>,
    moe_g_buf: Option<MetalBuffer>,
    moe_u_buf: Option<MetalBuffer>,
    moe_act_half: Option<MetalBuffer>,
    moe_y_slots: Option<MetalBuffer>,
    moe_tiles: Option<MetalBuffer>,
    moe_hids: Option<MetalBuffer>,
    moe_n_tiles: Option<MetalBuffer>,
    moe_ind_gu: Option<MetalBuffer>,
    moe_ind_down: Option<MetalBuffer>,
    shexp_gate: Option<MetalBuffer>,
    sc_bcx: Option<MetalBuffer>,
    gdn_qkv: Option<MetalBuffer>,
    gdn_qkv_silu: Option<MetalBuffer>,
    gdn_z: Option<MetalBuffer>,
    gdn_out: Option<MetalBuffer>,
    gdn_ba: Option<MetalBuffer>,
    gdn_beta: Option<MetalBuffer>,
    gdn_gate: Option<MetalBuffer>,
    gdn_qk_half: Option<MetalBuffer>,
    gdn_w_half: Option<MetalBuffer>,
    gdn_u_half: Option<MetalBuffer>,
    gdn_pqk_half: Option<MetalBuffer>,
    // Shared host/device I/O buffers
    tokens_buf: MetalBuffer,
    logits_buf: MetalBuffer,
    hidden_buf: MetalBuffer,
    argmax_vals: MetalBuffer,
    argmax_idxs: MetalBuffer,
    argmax_out: MetalBuffer,
    // GPU-side stochastic sampling buffers
    recent_ring: MetalBuffer,      // [68] u32 shared: [0]=head, [1]=len, [4..68]=ring
    sample_meta: MetalBuffer,      // [4] u32 private
    sample_hist: MetalBuffer,      // [128] u32 shared (zero-init, self-zeroed by u_sample_cutoff)
    sample_cands_id: MetalBuffer,  // [1024] u32 private
    sample_cands_val: MetalBuffer, // [1024] f32 private
    // Lazily allocated batched speculative logits ([8, vocab] f32), GPU greedy argmax ([8] u32), & compact stochastic cands
    spec_logits_buf: Option<MetalBuffer>,
    spec_argmax_out: Option<MetalBuffer>,
    spec_meta: Option<MetalBuffer>,      // [8 * 4] u32 shared
    spec_cands_id: Option<MetalBuffer>,  // [8 * 1024] u32 shared
    spec_cands_val: Option<MetalBuffer>, // [8 * 1024] f32 shared
    // Loop 3 native GPU-resident MTP state & scratch
    mtp_pending_h: Option<MetalBuffer>,     // [hc_dim] f32 private
    mtp_eh_in: Option<MetalBuffer>,         // [cap * hc_mult * 2 * n_embd] f32 private
    mtp_verify_h: Option<MetalBuffer>,      // [8 * hc_dim] f32 private
    mtp_draft_toks: Option<MetalBuffer>,      // [8] u32 shared
    mtp_catchup_toks: Option<MetalBuffer>,    // [8] u32 shared
    mtp_verify_argmax: Option<MetalBuffer>,   // [8] u32 shared
    mtp_draft_meta: Option<MetalBuffer>,      // [8 * 4] u32 shared (stochastic MTP q_draft)
    mtp_draft_cands_id: Option<MetalBuffer>,  // [8 * 1024] u32 shared
    mtp_draft_cands_val: Option<MetalBuffer>, // [8 * 1024] f32 shared
    mtp_snap: Option<MtpVerifySnap>,
    mtp_reconcile: Option<MtpReconcile>,
    // 3-slot GPU prefix checkpoints (slot 0 = system+tools, slot 1 = pre-assistant turn, slot 2 = document)
    checkpoints: [Option<UniversalCheckpoint>; 3],
    bidir_scratch: Option<BidirScratch>,
    scratch_total_bytes: usize,
}

struct UniversalCheckpoint {
    conv_state: Option<MetalBuffer>,
    ssm_state: Option<MetalBuffer>,
    ple_prev_buf: Option<MetalBuffer>,
    ple_conv_state: Option<MetalBuffer>,
    mtp_pending_h: Option<MetalBuffer>,
    swa_k: Option<MetalBuffer>,
    swa_v: Option<MetalBuffer>,
}

/// Complete GPU-resident snapshot of an active session (`[0..tok_len]` full-attn KV + SWA KV +
/// QSA raw/pool caches + recurrent states) for O(1) GPU-blit multi-session LRU prefix caching!
pub struct UniversalSessionSnapshot {
    pub tok_len: usize,
    pub total_bytes: usize,
    kv_k: Option<MetalBuffer>,
    kv_v: Option<MetalBuffer>,
    qsa_raw: Option<MetalBuffer>,
    qsa_pool: Option<MetalBuffer>,
    conv_state: Option<MetalBuffer>,
    ssm_state: Option<MetalBuffer>,
    ple_prev_buf: Option<MetalBuffer>,
    ple_conv_state: Option<MetalBuffer>,
    mtp_pending_h: Option<MetalBuffer>,
}

impl UniversalMetalState {
    pub fn mark_clear(&mut self) {
        self.needs_clear = true;
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.kv_total_bytes + self.recurrent_bytes
    }

    /// True when a large prefill workspace (`cap > 8`, >= 64 MB) is currently allocated
    /// and should be shrunk back to SLC-hot `cap = 8` decode scratch once prefill completes.
    pub fn has_large_prefill_scratch(&self) -> bool {
        self.batch_cap > 16 && self.scratch_total_bytes >= 64 * 1024 * 1024
    }

    pub fn scratch_bytes(&self) -> usize {
        self.scratch_total_bytes
    }
}

impl UniversalMetalEngine {
    // The 34-layer Gemma 3 text tower shares Gemma 4's dense GeGLU and
    // four RMS norms, but has different value, attention and RoPE scaling.
    pub fn supports_gemma3(g: &GgufFile) -> bool {
        g.architecture() == "gemma3"
            && g.meta_usize("gemma3.block_count") == Some(34)
            && g.meta_usize("gemma3.embedding_length") == Some(2560)
            && g.meta_usize("gemma3.attention.key_length") == Some(256)
            && g.meta_str("gemma3.rope.scaling.type").unwrap_or("linear") == "linear"
    }

    pub fn supports_mistral3_decision(g: &GgufFile) -> bool {
        g.architecture() == "mistral3"
            && (g.meta_bool("mistral3.attention.causal") == Some(false)
                || g.meta_str("mistral3.decision.type").is_some())
    }

    pub fn supports_arch(arch: &str) -> bool {
        matches!(
            arch,
            "lfm2moe"
                | "lfm2"
                | "gemma4"
                | "qwen3next"
                | "qwen35moe"
                | "qwen35"
                | "minicpm5_moe"
                | "qwen4exp"
        )
    }

    pub fn is_recurrent_arch(&self) -> bool {
        self.has_recurrent_state() || self.kv_meta.iter().any(|m| m.is_swa)
    }

    /// True ONLY when the architecture mutates non-KV recurrent state (ShortConv / GDN / SSM / PLE).
    /// Pure KV transformers (including SWA models like Gemma-4) return `false` and can rewind safely!
    pub fn has_recurrent_state(&self) -> bool {
        matches!(
            self.arch,
            ArchKind::Lfm2Moe
                | ArchKind::Qwen3Next
                | ArchKind::Qwen35Moe
                | ArchKind::Qwen35
                | ArchKind::Qwen4Exp
        )
    }

    /// Exact number of KV positions a pure-KV transformer can safely rewind without clobbering any
    /// required key in SWA circular ring buffers (0 for recurrent architectures, `usize::MAX` for pure full-KV).
    pub fn swa_rewind_margin(&self, max_seq_len: usize) -> usize {
        if self.has_recurrent_state() {
            return 0;
        }
        let chunk_headroom = self.prefill_chunk.min(max_seq_len);
        let mut margin = usize::MAX;
        for m in &self.kv_meta {
            if m.is_swa && m.n_swa > 0 {
                let cap = (m.n_swa + chunk_headroom).min(max_seq_len);
                margin = margin.min(cap.saturating_sub(m.n_swa));
            }
        }
        margin
    }

    pub fn new(
        gguf: &GgufFile,
        ctx_override: Option<usize>,
        kv_quant: KvQuant,
    ) -> Result<(Self, ModelConfig), String> {
        let arch_str = gguf.architecture().to_string();
        let gemma3 = Self::supports_gemma3(gguf);
        let mistral3_decision = Self::supports_mistral3_decision(gguf);
        let arch = match arch_str.as_str() {
            "gemma3" if gemma3 => ArchKind::Gemma4,
            "mistral3" if mistral3_decision => ArchKind::Mistral3,
            "lfm2moe" | "lfm2" => ArchKind::Lfm2Moe,
            "gemma4" => ArchKind::Gemma4,
            "qwen3next" => ArchKind::Qwen3Next,
            "qwen35moe" => ArchKind::Qwen35Moe,
            "qwen35" => ArchKind::Qwen35,
            "minicpm5_moe" => ArchKind::MiniCpm5Moe,
            "qwen4exp" => ArchKind::Qwen4Exp,
            other => return Err(format!("universal metal does not support arch '{other}'")),
        };
        let is_causal = gguf
            .meta_bool(&format!("{arch_str}.attention.causal"))
            .unwrap_or(true);

        let meta_u = |suffix: &str| -> Option<usize> {
            gguf.meta_usize(&format!("{arch_str}.{suffix}"))
        };
        let meta_f = |suffix: &str| -> Option<f32> {
            gguf.meta_f32(&format!("{arch_str}.{suffix}"))
        };
        let req_t = |name: &str| -> Result<WT, String> {
            let info = gguf
                .get_tensor(name)
                .ok_or_else(|| format!("missing required tensor '{name}'"))?;
            check_supported_quant(info)?;
            Ok(WT::from_info(info))
        };
        let opt_t = |name: &str| -> Result<Option<WT>, String> {
            match gguf.get_tensor(name) {
                Some(info) => {
                    check_supported_quant(info)?;
                    Ok(Some(WT::from_info(info)))
                }
                None => Ok(None),
            }
        };

        let raw_name = gguf.meta_str("general.name").unwrap_or(&arch_str);
        let name = if raw_name == "Hf" || raw_name.len() == 40 {
            gguf.meta_str("general.base_model.0.name")
                .unwrap_or(raw_name)
                .to_string()
        } else {
            raw_name.to_string()
        };

        let token_embd = req_t("token_embd.weight")?;
        let vocab_size = token_embd.rows;
        let n_embd = meta_u("embedding_length").unwrap_or(token_embd.cols);
        let block_count_all = meta_u("block_count")
            .ok_or_else(|| format!("missing '{arch_str}.block_count'"))?;
        let nextn = meta_u("nextn_predict_layers").unwrap_or(0);
        let n_layer = block_count_all.saturating_sub(nextn);

        let n_head = meta_u("attention.head_count")
            .ok_or_else(|| format!("missing '{arch_str}.attention.head_count'"))?;
        let head_count_kv_arr = gguf.meta_i32_array(&format!("{arch_str}.attention.head_count_kv"));
        let default_n_head_kv = meta_u("attention.head_count_kv").unwrap_or(n_head);
        let head_dim_full = meta_u("attention.key_length").unwrap_or(n_embd / n_head);
        let head_dim_swa = meta_u("attention.key_length_swa").unwrap_or(head_dim_full);
        let ffn_dim = meta_u("feed_forward_length")
            .or_else(|| meta_u("expert_feed_forward_length"))
            .unwrap_or(n_embd * 4);
        let train_ctx_len = meta_u("context_length").unwrap_or(32768);
        let default_ctx = if !is_causal {
            train_ctx_len.min(131072)
        } else {
            train_ctx_len.min(16384)
        };
        let max_seq_len = ctx_override
            .unwrap_or(default_ctx)
            .clamp(32, train_ctx_len.max(32));

        let rms_eps = meta_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_theta = meta_f("rope.freq_base").unwrap_or(10_000.0);
        let rope_theta_swa = meta_f("rope.freq_base_swa").unwrap_or(rope_theta);
        let rope_dim_full = meta_u("rope.dimension_count")
            .unwrap_or(head_dim_full)
            .min(head_dim_full);
        let rope_dim_swa = meta_u("rope.dimension_count_swa")
            .unwrap_or(head_dim_swa)
            .min(head_dim_swa);
        let final_softcap = meta_f("final_logit_softcapping").unwrap_or(0.0);
        let embd_scale = match arch {
            ArchKind::Gemma4 => (n_embd as f32).sqrt(),
            _ => 1.0,
        };

        let hc_mult = if arch == ArchKind::Qwen4Exp {
            meta_u("hyper_connection.count").unwrap_or(4)
        } else {
            1
        };
        let hc_low_rank = if arch == ArchKind::Qwen4Exp {
            meta_u("hyper_connection.low_rank").unwrap_or(256)
        } else {
            0
        };

        let (output_norm, hc_head) = match arch {
            ArchKind::Lfm2Moe => (
                opt_t("token_embd_norm.weight")?
                    .or(opt_t("output_norm.weight")?)
                    .ok_or("missing token_embd_norm.weight / output_norm.weight")?,
                None,
            ),
            ArchKind::Qwen4Exp => {
                let norm = req_t("output_hc_norm.weight")?;
                let down = req_t("output_hc_down.weight")?;
                let up = req_t("output_hc_up.weight")?;
                (
                    norm,
                    Some(HcMixWeights {
                        norm,
                        down_inject: None,
                        down: Some(down),
                        inject: None,
                        up,
                    }),
                )
            }
            _ => (req_t("output_norm.weight")?, None),
        };
        let output_weight = opt_t("output.weight")?.unwrap_or(token_embd);

        // Qwen4Exp PLE (Engram / Per-Layer N-gram Hash Embedding) global config
        let ple_layers_vec = gguf
            .meta_u64_array(&format!("{arch_str}.ple.layers"))
            .unwrap_or_default();
        let ple_cfg = if arch == ArchKind::Qwen4Exp && !ple_layers_vec.is_empty() {
            let ngram_size = meta_u("ple.ngram_size").unwrap_or(3);
            let heads_per_ngram = meta_u("ple.heads_per_ngram").unwrap_or(8);
            let n_heads = (ngram_size - 1) * heads_per_ngram;
            let head_dim = meta_u("embedding_length_per_layer_input").unwrap_or(128);
            let conv_kernel = meta_u("ple.conv_kernel").unwrap_or(4);
            let eos_token_id = meta_u("ple.eos_token_id").unwrap_or(248044) as u32;
            let mult_v = gguf
                .meta_u64_array(&format!("{arch_str}.ple.layer_multipliers"))
                .ok_or("missing ple.layer_multipliers")?;
            let off_v = gguf
                .meta_u64_array(&format!("{arch_str}.ple.head_offsets"))
                .ok_or("missing ple.head_offsets")?;
            let vsz_v = gguf
                .meta_u64_array(&format!("{arch_str}.ple.head_vocab_sizes"))
                .ok_or("missing ple.head_vocab_sizes")?;
            let mut mult = [0u64; 4];
            for (i, &m) in mult_v.iter().take(4).enumerate() {
                mult[i] = m;
            }
            let mut head_offsets = [0u32; 16];
            let mut head_vocab_sizes = [1u32; 16];
            for i in 0..n_heads.min(16) {
                head_offsets[i] = off_v[i] as u32;
                head_vocab_sizes[i] = vsz_v[i] as u32;
            }
            let tbl_info = gguf
                .get_tensor("per_layer_token_embd.weight")
                .ok_or("missing per_layer_token_embd.weight")?;
            check_supported_ple_quant(tbl_info)?;
            let table = WT::from_info(tbl_info);
            let scale = if let Some(si) = gguf.get_tensor("per_layer_token_embd.scale") {
                let raw = gguf.tensor_bytes(si);
                if raw.len() >= 4 {
                    f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
                } else {
                    1.0
                }
            } else {
                1.0
            };
            Some(PleConfig {
                table,
                scale,
                ngram_size,
                heads_per_ngram,
                n_heads,
                head_dim,
                conv_kernel,
                eos_token_id,
                mult,
                head_offsets,
                head_vocab_sizes,
            })
        } else {
            None
        };

        // Qwen4Exp QSA Indexer hyperparams
        let qsa_n_idx_h = if arch == ArchKind::Qwen4Exp {
            meta_u("attention.indexer.head_count").unwrap_or(4)
        } else {
            0
        };
        let qsa_idx_dim = if arch == ArchKind::Qwen4Exp {
            meta_u("attention.indexer.key_length").unwrap_or(128)
        } else {
            0
        };
        let qsa_top_k = if arch == ArchKind::Qwen4Exp {
            meta_u("attention.indexer.top_k").unwrap_or(2048)
        } else {
            0
        };
        let compress_ratios = gguf.meta_u64_array(&format!("{arch_str}.attention.compress_ratios"));
        let qsa_kpool = compress_ratios
            .as_ref()
            .and_then(|v| v.iter().copied().find(|&r| r > 0))
            .map(|r| r as usize)
            .unwrap_or(0);
        let qsa_top_blocks = if qsa_kpool > 0 { qsa_top_k / qsa_kpool } else { 0 };
        let mut n_qsa_layers = 0usize;

        // Architecture-specific hyperparams
        let n_expert = meta_u("expert_count").unwrap_or(0);
        let k_used = meta_u("expert_used_count").unwrap_or(0);
        let n_ff_exp = meta_u("expert_feed_forward_length").unwrap_or(ffn_dim);
        let leading_dense = meta_u("leading_dense_block_count").unwrap_or(0);
        let lfm_gating_raw = meta_u("expert_gating_func").unwrap_or(if arch == ArchKind::MiniCpm5Moe { 2 } else { 1 }); // 1=softmax, 2=sigmoid
        let lfm_gating_func = if lfm_gating_raw == 2 { 1u32 } else { 0u32 };
        let exp_weights_norm = gguf
            .meta_bool(&format!("{arch_str}.expert_weights_norm"))
            .unwrap_or(true);
        let n_expert_shared = meta_u("expert_shared_count").unwrap_or(0);
        let lfm_l_cache = meta_u("shortconv.l_cache").unwrap_or(3);
        let exp_weights_scale = meta_f("expert_weights_scale").unwrap_or(1.0);
        let n_swa = meta_u("attention.sliding_window").unwrap_or(0);
        let swa_pattern = gguf.meta_bool_array(&format!("{arch_str}.attention.sliding_window_pattern"));
        // The local Gemma 3 family uses five sliding layers then one global.
        // Only global layers use linear RoPE scaling. Feed that divisor through
        // the existing per-frequency buffer, leaving local positions unchanged.
        let mut top_rope_freqs = opt_t("rope_freqs.weight")?;
        let mut rope_divisors = None;
        if gemma3 && top_rope_freqs.is_none() {
            let factor = meta_f("rope.scaling.factor").unwrap_or(1.0);
            if !factor.is_finite() || factor <= 0.0 || rope_dim_full != 256 {
                return Err("invalid Gemma 3 rotary configuration".into());
            }
            if factor != 1.0 {
                rope_divisors = Some(vec![factor; rope_dim_full / 2]);
                top_rope_freqs = Some(WT {
                    shard: gguf.shard_count(), off: 0, ty: GgmlType::F32 as u32,
                    cols: rope_dim_full / 2, rows: 1,
                });
            }
        }
        let mut q3_projections: Vec<&TensorInfo> = Vec::new();

        // GDN hyperparams
        let gdn_d_conv = meta_u("ssm.conv_kernel").unwrap_or(4);
        let gdn_s_v = meta_u("ssm.state_size").unwrap_or(128);
        let gdn_num_k_heads = meta_u("ssm.group_count").unwrap_or(16);
        let gdn_num_v_heads = meta_u("ssm.time_step_rank").unwrap_or(32);
        let gdn_d_inner = meta_u("ssm.inner_size").unwrap_or(gdn_num_v_heads * gdn_s_v);
        let gdn_conv_dim = 2 * gdn_num_k_heads * gdn_s_v + gdn_num_v_heads * gdn_s_v;
        let full_attn_interval = meta_u("full_attention_interval").unwrap_or(4);
        let recr_arr = gguf.meta_bool_array(&format!("{arch_str}.attention.recurrent_layers"));

        let mut layers = Vec::with_capacity(n_layer);
        let mut kv_meta = Vec::new();
        let mut n_lfm_conv_layers = 0usize;
        let mut n_gdn_layers = 0usize;

        let mut max_q_proj_dim = n_head * head_dim_full;
        let mut max_kv_dim = default_n_head_kv * head_dim_full;
        let mut max_attn_out_dim = n_head * head_dim_full;
        let mut max_dense_ffn = 0usize;
        let mut max_moe_k_ff = 0usize;
        let mut max_n_expert = n_expert;
        let mut max_k_used = k_used;
        let mut has_gemma4_aux = false;
        let mut has_qwen_shexp = false;
        let mut has_sep_attn_gate = false;

        for il in 0..n_layer {
            let mut split = None;
            let (attn_norm, post_attn_norm, hc_attn, ple) = if arch == ArchKind::Qwen4Exp {
                let norm = req_t(&format!("blk.{il}.hc_attn_norm.weight"))?;
                let down_inject = opt_t(&format!("blk.{il}.hc_attn_down_inject.weight"))?;
                let (down, inject) = if down_inject.is_some() {
                    (None, None)
                } else {
                    (
                        Some(req_t(&format!("blk.{il}.hc_attn_down.weight"))?),
                        Some(req_t(&format!("blk.{il}.hc_attn_inject.weight"))?),
                    )
                };
                let up = req_t(&format!("blk.{il}.hc_attn_up.weight"))?;
                let hc_a = HcMixWeights {
                    norm,
                    down_inject,
                    down,
                    inject,
                    up,
                };
                let ple_w = if ple_layers_vec.iter().any(|&l| l as usize == il) {
                    Some(PleLayerWeights {
                        key: req_t(&format!("blk.{il}.ple_key.weight"))?,
                        value: req_t(&format!("blk.{il}.ple_value.weight"))?,
                        norm_key: req_t(&format!("blk.{il}.ple_norm_key.weight"))?,
                        norm_query: req_t(&format!("blk.{il}.ple_norm_query.weight"))?,
                        norm_conv: req_t(&format!("blk.{il}.ple_norm_conv.weight"))?,
                        conv1d: req_t(&format!("blk.{il}.ple_conv1d.weight"))?,
                    })
                } else {
                    None
                };
                (norm, None, Some(hc_a), ple_w)
            } else {
                (
                    req_t(&format!("blk.{il}.attn_norm.weight"))?,
                    opt_t(&format!("blk.{il}.post_attention_norm.weight"))?,
                    None,
                    None,
                )
            };

            let mixer = match arch {
                ArchKind::Lfm2Moe => {
                    let kv_h = head_count_kv_arr
                        .as_ref()
                        .and_then(|a| a.get(il).copied())
                        .map(|v| v.max(0) as usize)
                        .unwrap_or(default_n_head_kv);
                    if kv_h == 0 {
                        let conv_idx = n_lfm_conv_layers;
                        n_lfm_conv_layers += 1;
                        MixerKind::LfmShortConv {
                            in_proj: req_t(&format!("blk.{il}.shortconv.in_proj.weight"))?,
                            conv_w: req_t(&format!("blk.{il}.shortconv.conv.weight"))?,
                            out_proj: req_t(&format!("blk.{il}.shortconv.out_proj.weight"))?,
                            l_cache: lfm_l_cache,
                            conv_layer_idx: conv_idx,
                        }
                    } else {
                        let kv_idx = kv_meta.len();
                        let is_swa = n_swa > 0;
                        kv_meta.push(KvLayerMeta {
                            n_head_kv: kv_h,
                            head_dim: head_dim_full,
                            is_swa,
                            n_swa,
                        });
                        max_q_proj_dim = max_q_proj_dim.max(n_head * head_dim_full);
                        max_kv_dim = max_kv_dim.max(kv_h * head_dim_full);
                        max_attn_out_dim = max_attn_out_dim.max(n_head * head_dim_full);
                        MixerKind::Attention {
                            wq: req_t(&format!("blk.{il}.attn_q.weight"))?,
                            wk: req_t(&format!("blk.{il}.attn_k.weight"))?,
                            wv: Some(req_t(&format!("blk.{il}.attn_v.weight"))?),
                            wo: req_t(&format!("blk.{il}.attn_output.weight"))?,
                            w_attn_gate: None,
                            q_norm: opt_t(&format!("blk.{il}.attn_q_norm.weight"))?,
                            k_norm: opt_t(&format!("blk.{il}.attn_k_norm.weight"))?,
                            v_norm_unweighted: false,
                            n_head,
                            n_head_kv: kv_h,
                            head_dim: head_dim_full,
                            rope_dim: rope_dim_full,
                            rope_theta,
                            rope_freqs: None,
                            has_q_gate: false,
                            is_swa,
                            n_swa,
                            attn_scale: 1.0 / (head_dim_full as f32).sqrt(),
                            kv_layer_idx: kv_idx,
                            qsa: None,
                        }
                    }
                }
                ArchKind::Gemma4 => {
                    let is_swa = swa_pattern
                        .as_ref()
                        .and_then(|a| a.get(il).copied())
                        .unwrap_or(gemma3 && n_swa > 0 && (il + 1) % 6 != 0);
                    let hd = if is_swa { head_dim_swa } else { head_dim_full };
                    let r_dim = if is_swa { rope_dim_swa } else { rope_dim_full };
                    let theta = if is_swa { rope_theta_swa } else { rope_theta };
                    let kv_h = head_count_kv_arr
                        .as_ref()
                        .and_then(|a| a.get(il).copied())
                        .map(|v| v.max(1) as usize)
                        .unwrap_or(default_n_head_kv);
                    let rope_freqs = if is_swa {
                        None
                    } else {
                        opt_t(&format!("blk.{il}.rope_freqs.weight"))?.or(top_rope_freqs)
                    };
                    let kv_idx = kv_meta.len();
                    kv_meta.push(KvLayerMeta {
                        n_head_kv: kv_h,
                        head_dim: hd,
                        is_swa,
                        n_swa,
                    });
                    max_q_proj_dim = max_q_proj_dim.max(n_head * hd);
                    max_kv_dim = max_kv_dim.max(kv_h * hd);
                    max_attn_out_dim = max_attn_out_dim.max(n_head * hd);
                    MixerKind::Attention {
                        wq: req_t(&format!("blk.{il}.attn_q.weight"))?,
                        wk: req_t(&format!("blk.{il}.attn_k.weight"))?,
                        wv: opt_t(&format!("blk.{il}.attn_v.weight"))?,
                        wo: req_t(&format!("blk.{il}.attn_output.weight"))?,
                        w_attn_gate: None,
                        q_norm: Some(req_t(&format!("blk.{il}.attn_q_norm.weight"))?),
                        k_norm: Some(req_t(&format!("blk.{il}.attn_k_norm.weight"))?),
                        v_norm_unweighted: !gemma3,
                        n_head,
                        n_head_kv: kv_h,
                        head_dim: hd,
                        rope_dim: r_dim,
                        rope_theta: theta,
                        rope_freqs,
                        has_q_gate: false,
                        is_swa,
                        n_swa,
                        attn_scale: if gemma3 { (hd as f32).sqrt().recip() } else { 1.0 },
                        kv_layer_idx: kv_idx,
                        qsa: None,
                    }
                }
                ArchKind::Qwen3Next | ArchKind::Qwen35Moe | ArchKind::Qwen35 | ArchKind::Qwen4Exp => {
                    let is_recr = recr_arr
                        .as_ref()
                        .and_then(|a| a.get(il).copied())
                        .unwrap_or((il + 1) % full_attn_interval != 0);
                    if is_recr {
                        let gdn_idx = n_gdn_layers;
                        n_gdn_layers += 1;
                        let (wqkv, wgate) = if let Some(merged) = opt_t(&format!("blk.{il}.attn_qkv_gate.weight"))? {
                            let rb = GgmlType::from_u32(merged.ty).row_bytes(merged.cols) as u64;
                            let mut qkv = merged;
                            qkv.rows = gdn_conv_dim;
                            let mut gate = merged;
                            gate.off = merged.off + (gdn_conv_dim as u64) * rb;
                            gate.rows = gdn_d_inner;
                            (qkv, gate)
                        } else {
                            (
                                req_t(&format!("blk.{il}.attn_qkv.weight"))?,
                                req_t(&format!("blk.{il}.attn_gate.weight"))?,
                            )
                        };
                        let (ssm_ba, ssm_ba_mode, ssm_beta, ssm_alpha) = if let Some(merged_ba) =
                            opt_t(&format!("blk.{il}.ssm_beta_alpha.weight"))?
                        {
                            (Some(merged_ba), 2u32, None, None)
                        } else {
                            let ba = opt_t(&format!("blk.{il}.ssm_ba.weight"))?;
                            let beta = opt_t(&format!("blk.{il}.ssm_beta.weight"))?;
                            let alpha = opt_t(&format!("blk.{il}.ssm_alpha.weight"))?;
                            if ba.is_none() && (beta.is_none() || alpha.is_none()) {
                                return Err(format!("blk.{il}: missing ssm_ba or ssm_beta+ssm_alpha"));
                            }
                            let mode = if ba.is_some() { 0u32 } else { 1u32 };
                            (ba, mode, beta, alpha)
                        };
                        let head_map_mode = match arch {
                            ArchKind::Qwen3Next => 0u32,
                            // Dense qwen35 shares the qwen35moe converter's V-head reorder -> modulo map
                            // (verified on Sophon DuplexJev-27B: grouped mode 0 produces garbage).
                            ArchKind::Qwen35Moe | ArchKind::Qwen35 => 1u32,
                            ArchKind::Qwen4Exp => 1u32 | 0x100u32, // modulo + sigmoid(z) gate!
                            _ => 1u32,
                        };
                        MixerKind::GatedDeltaNet {
                            wqkv,
                            wgate,
                            ssm_ba,
                            ssm_ba_mode,
                            ssm_beta,
                            ssm_alpha,
                            ssm_conv1d: req_t(&format!("blk.{il}.ssm_conv1d.weight"))?,
                            ssm_dt_bias: req_t(&format!("blk.{il}.ssm_dt.bias"))?,
                            ssm_a: req_t(&format!("blk.{il}.ssm_a"))?,
                            ssm_norm: req_t(&format!("blk.{il}.ssm_norm.weight"))?,
                            ssm_out: req_t(&format!("blk.{il}.ssm_out.weight"))?,
                            num_k_heads: gdn_num_k_heads,
                            num_v_heads: gdn_num_v_heads,
                            s_v: gdn_s_v,
                            d_conv: gdn_d_conv,
                            head_map_mode,
                            gdn_layer_idx: gdn_idx,
                        }
                    } else {
                        let kv_h = default_n_head_kv;
                        let kv_idx = kv_meta.len();
                        kv_meta.push(KvLayerMeta {
                            n_head_kv: kv_h,
                            head_dim: head_dim_full,
                            is_swa: false,
                            n_swa: 0,
                        });
                        max_q_proj_dim = max_q_proj_dim.max(2 * n_head * head_dim_full);
                        max_kv_dim = max_kv_dim.max(kv_h * head_dim_full);
                        max_attn_out_dim = max_attn_out_dim.max(n_head * head_dim_full);
                        let qsa = if arch == ArchKind::Qwen4Exp && qsa_kpool > 0 {
                            let ratio = compress_ratios
                                .as_ref()
                                .and_then(|v| v.get(il).copied())
                                .unwrap_or(0) as usize;
                            if ratio > 0 {
                                let qi = n_qsa_layers;
                                n_qsa_layers += 1;
                                Some(QsaWeights {
                                    q_proj: req_t(&format!("blk.{il}.indexer.q_proj.weight"))?,
                                    k_proj: req_t(&format!("blk.{il}.indexer.k_proj.weight"))?,
                                    q_norm: req_t(&format!("blk.{il}.indexer.q_norm.weight"))?,
                                    k_norm: req_t(&format!("blk.{il}.indexer.k_norm.weight"))?,
                                    n_idx_h: qsa_n_idx_h,
                                    idx_dim: qsa_idx_dim,
                                    kpool: ratio,
                                    top_k: qsa_top_k,
                                    qsa_layer_idx: qi,
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        MixerKind::Attention {
                            wq: req_t(&format!("blk.{il}.attn_q.weight"))?,
                            wk: req_t(&format!("blk.{il}.attn_k.weight"))?,
                            wv: Some(req_t(&format!("blk.{il}.attn_v.weight"))?),
                            wo: req_t(&format!("blk.{il}.attn_output.weight"))?,
                            w_attn_gate: None,
                            q_norm: opt_t(&format!("blk.{il}.attn_q_norm.weight"))?,
                            k_norm: opt_t(&format!("blk.{il}.attn_k_norm.weight"))?,
                            v_norm_unweighted: false,
                            n_head,
                            n_head_kv: kv_h,
                            head_dim: head_dim_full,
                            rope_dim: rope_dim_full,
                            rope_theta,
                            rope_freqs: None,
                            has_q_gate: true,
                            is_swa: false,
                            n_swa: 0,
                            attn_scale: 1.0 / (head_dim_full as f32).sqrt(),
                            kv_layer_idx: kv_idx,
                            qsa,
                        }
                    }
                }
                ArchKind::MiniCpm5Moe => {
                    let kv_h = head_count_kv_arr
                        .as_ref()
                        .and_then(|a| a.get(il).copied())
                        .map(|v| v.max(1) as usize)
                        .unwrap_or(default_n_head_kv);
                    let kv_idx = kv_meta.len();
                    kv_meta.push(KvLayerMeta {
                        n_head_kv: kv_h,
                        head_dim: head_dim_full,
                        is_swa: false,
                        n_swa: 0,
                    });
                    max_q_proj_dim = max_q_proj_dim.max(n_head * head_dim_full);
                    max_kv_dim = max_kv_dim.max(kv_h * head_dim_full);
                    max_attn_out_dim = max_attn_out_dim.max(n_head * head_dim_full);
                    let w_attn_gate = opt_t(&format!("blk.{il}.attn_gate.weight"))?;
                    if w_attn_gate.is_some() {
                        has_sep_attn_gate = true;
                    }
                    MixerKind::Attention {
                        wq: req_t(&format!("blk.{il}.attn_q.weight"))?,
                        wk: req_t(&format!("blk.{il}.attn_k.weight"))?,
                        wv: Some(req_t(&format!("blk.{il}.attn_v.weight"))?),
                        wo: req_t(&format!("blk.{il}.attn_output.weight"))?,
                        w_attn_gate,
                        q_norm: opt_t(&format!("blk.{il}.attn_q_norm.weight"))?,
                        k_norm: opt_t(&format!("blk.{il}.attn_k_norm.weight"))?,
                        v_norm_unweighted: false,
                        n_head,
                        n_head_kv: kv_h,
                        head_dim: head_dim_full,
                        rope_dim: rope_dim_full,
                        rope_theta,
                        rope_freqs: None,
                        has_q_gate: false,
                        is_swa: false,
                        n_swa: 0,
                        attn_scale: 1.0 / (head_dim_full as f32).sqrt(),
                        kv_layer_idx: kv_idx,
                        qsa: None,
                    }
                }
                ArchKind::Mistral3 => {
                    let kv_h = default_n_head_kv;
                    let kv_idx = if is_causal {
                        let idx = kv_meta.len();
                        kv_meta.push(KvLayerMeta {
                            n_head_kv: kv_h,
                            head_dim: head_dim_full,
                            is_swa: false,
                            n_swa: 0,
                        });
                        idx
                    } else {
                        0
                    };
                    max_q_proj_dim = max_q_proj_dim.max(n_head * head_dim_full);
                    max_kv_dim = max_kv_dim.max(kv_h * head_dim_full);
                    max_attn_out_dim = max_attn_out_dim.max(n_head * head_dim_full);
                    MixerKind::Attention {
                        wq: req_t(&format!("blk.{il}.attn_q.weight"))?,
                        wk: req_t(&format!("blk.{il}.attn_k.weight"))?,
                        wv: Some(req_t(&format!("blk.{il}.attn_v.weight"))?),
                        wo: req_t(&format!("blk.{il}.attn_output.weight"))?,
                        w_attn_gate: None,
                        q_norm: None,
                        k_norm: None,
                        v_norm_unweighted: false,
                        n_head,
                        n_head_kv: kv_h,
                        head_dim: head_dim_full,
                        rope_dim: rope_dim_full,
                        rope_theta,
                        rope_freqs: None,
                        has_q_gate: false,
                        is_swa: false,
                        n_swa: 0,
                        attn_scale: 1.0 / (head_dim_full as f32).sqrt(),
                        kv_layer_idx: kv_idx,
                        qsa: None,
                    }
                }
            };

            let (ffn_norm, post_ffw_norm, hc_ffn, ffn) = match arch {
                ArchKind::Lfm2Moe => {
                    let ffn_norm = req_t(&format!("blk.{il}.ffn_norm.weight"))?;
                    let ffn = if n_expert == 0 || il < leading_dense {
                        let wg = req_t(&format!("blk.{il}.ffn_gate.weight"))?;
                        let wu = req_t(&format!("blk.{il}.ffn_up.weight"))?;
                        let wd = req_t(&format!("blk.{il}.ffn_down.weight"))?;
                        let n_ff = wg.rows;
                        max_dense_ffn = max_dense_ffn.max(n_ff);
                        FfnKind::Dense {
                            w_gate: wg,
                            w_up: wu,
                            w_down: wd,
                            n_ff,
                            act: 0, // SiLU
                        }
                    } else {
                        let gate_inp = req_t(&format!("blk.{il}.ffn_gate_inp.weight"))?;
                        let exp_probs_b = opt_t(&format!("blk.{il}.exp_probs_b.bias"))?
                            .or(opt_t(&format!("blk.{il}.ffn_exp_probs_b.bias"))?);
                        let (gate_exps, up_exps) =
                            if let Some(gu) = opt_t(&format!("blk.{il}.ffn_gate_up_exps.weight"))? {
                                (gu, None)
                            } else {
                                (
                                    req_t(&format!("blk.{il}.ffn_gate_exps.weight"))?,
                                    Some(req_t(&format!("blk.{il}.ffn_up_exps.weight"))?),
                                )
                            };
                        let down_exps = req_t(&format!("blk.{il}.ffn_down_exps.weight"))?;
                        max_moe_k_ff = max_moe_k_ff.max(k_used * n_ff_exp);
                        max_n_expert = max_n_expert.max(n_expert);
                        max_k_used = max_k_used.max(k_used);
                        FfnKind::MoeOnly {
                            gate_inp,
                            exp_probs_b,
                            gate_exps,
                            up_exps,
                            down_exps,
                            down_scale: None,
                            n_expert,
                            k_used,
                            n_ff_exp,
                            gating_func: lfm_gating_func,
                            act: 0,
                            w_scale: exp_weights_scale,
                        }
                    };
                    (ffn_norm, None, None, ffn)
                }
                ArchKind::Gemma4 => {
                    let ffn_norm = req_t(&format!("blk.{il}.ffn_norm.weight"))?;
                    let post_ffw_norm = Some(req_t(&format!("blk.{il}.post_ffw_norm.weight"))?);
                    let wg = req_t(&format!("blk.{il}.ffn_gate.weight"))?;
                    let wu = req_t(&format!("blk.{il}.ffn_up.weight"))?;
                    let wd = req_t(&format!("blk.{il}.ffn_down.weight"))?;
                    let n_ff = wg.rows;
                    max_dense_ffn = max_dense_ffn.max(n_ff);

                    let ffn = if let Some(gate_inp) = opt_t(&format!("blk.{il}.ffn_gate_inp.weight"))? {
                        has_gemma4_aux = true;
                        let gate_inp_scale = req_t(&format!("blk.{il}.ffn_gate_inp.scale"))?;
                        let post_ffw_norm_1 = req_t(&format!("blk.{il}.post_ffw_norm_1.weight"))?;
                        let pre_ffw_norm_2 = req_t(&format!("blk.{il}.pre_ffw_norm_2.weight"))?;
                        let post_ffw_norm_2 = req_t(&format!("blk.{il}.post_ffw_norm_2.weight"))?;
                        let (gate_exps, up_exps) =
                            if let Some(gu) = opt_t(&format!("blk.{il}.ffn_gate_up_exps.weight"))? {
                                (gu, None)
                            } else {
                                (
                                    req_t(&format!("blk.{il}.ffn_gate_exps.weight"))?,
                                    Some(req_t(&format!("blk.{il}.ffn_up_exps.weight"))?),
                                )
                            };
                        let down_exps = req_t(&format!("blk.{il}.ffn_down_exps.weight"))?;
                        let down_scale = opt_t(&format!("blk.{il}.ffn_down_exps.scale"))?;
                        max_moe_k_ff = max_moe_k_ff.max(k_used * n_ff_exp);
                        max_n_expert = max_n_expert.max(n_expert);
                        max_k_used = max_k_used.max(k_used);
                        FfnKind::Gemma4ParallelMoe {
                            w_gate: wg,
                            w_up: wu,
                            w_down: wd,
                            n_ff,
                            post_ffw_norm_1,
                            pre_ffw_norm_2,
                            gate_inp,
                            gate_inp_scale,
                            gate_exps,
                            up_exps,
                            down_exps,
                            down_scale,
                            post_ffw_norm_2,
                            n_expert,
                            k_used,
                            n_ff_exp,
                        }
                    } else {
                        FfnKind::Dense {
                            w_gate: wg,
                            w_up: wu,
                            w_down: wd,
                            n_ff,
                            act: 1, // GeLU_tanh
                        }
                    };
                    (ffn_norm, post_ffw_norm, None, ffn)
                }
                ArchKind::Qwen35 => {
                    // Dense Qwen3.5: `post_attention_norm` is the pre-FFN RMSNorm, then SwiGLU.
                    let ffn_norm = req_t(&format!("blk.{il}.post_attention_norm.weight"))?;
                    let wg = req_t(&format!("blk.{il}.ffn_gate.weight"))?;
                    // Some UD mixes use Q3_K on just the up projection. Bind
                    // only these tensors as losslessly widened Q6_K buffers.
                    let up_name = format!("blk.{il}.ffn_up.weight");
                    let wu = match gguf.get_tensor(&up_name) {
                        Some(t) if t.ggml_type == GgmlType::Q3K => {
                            if t.n_dims != 2 || t.dims[0] != n_embd || t.dims[1] != wg.rows
                                || n_embd % 256 != 0
                            {
                                return Err(format!("invalid Q3_K projection {up_name}"));
                            }
                            let shard = gguf.shard_count() + q3_projections.len();
                            q3_projections.push(t);
                            WT { shard, off: 0, ty: GgmlType::Q6K as u32, ..WT::from_info(t) }
                        }
                        _ => req_t(&up_name)?,
                    };
                    let wd = req_t(&format!("blk.{il}.ffn_down.weight"))?;
                    let n_ff = wg.rows;
                    max_dense_ffn = max_dense_ffn.max(n_ff);
                    let ffn = FfnKind::Dense {
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                        n_ff,
                        act: 0, // SiLU
                    };
                    (ffn_norm, None, None, ffn)
                }
                ArchKind::Mistral3 => {
                    let ffn_norm = req_t(&format!("blk.{il}.ffn_norm.weight"))?;
                    let wg = req_t(&format!("blk.{il}.ffn_gate.weight"))?;
                    let wu = req_t(&format!("blk.{il}.ffn_up.weight"))?;
                    let wd = req_t(&format!("blk.{il}.ffn_down.weight"))?;
                    let n_ff = wg.rows;
                    max_dense_ffn = max_dense_ffn.max(n_ff);
                    let ffn = FfnKind::Dense {
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                        n_ff,
                        act: 0, // SiLU
                    };
                    (ffn_norm, None, None, ffn)
                }
                ArchKind::Qwen3Next | ArchKind::Qwen35Moe | ArchKind::Qwen4Exp => {
                    let (ffn_norm, hc_f) = if arch == ArchKind::Qwen4Exp {
                        let norm = req_t(&format!("blk.{il}.hc_ffn_norm.weight"))?;
                        let down_inject = opt_t(&format!("blk.{il}.hc_ffn_down_inject.weight"))?;
                        let (down, inject) = if down_inject.is_some() {
                            (None, None)
                        } else {
                            (
                                Some(req_t(&format!("blk.{il}.hc_ffn_down.weight"))?),
                                Some(req_t(&format!("blk.{il}.hc_ffn_inject.weight"))?),
                            )
                        };
                        let up = req_t(&format!("blk.{il}.hc_ffn_up.weight"))?;
                        (
                            norm,
                            Some(HcMixWeights {
                                norm,
                                down_inject,
                                down,
                                inject,
                                up,
                            }),
                        )
                    } else {
                        // Qwen3Next / Qwen35MoE use `post_attention_norm` as the pre-FFN RMSNorm!
                        (req_t(&format!("blk.{il}.post_attention_norm.weight"))?, None)
                    };
                    let gate_inp = req_t(&format!("blk.{il}.ffn_gate_inp.weight"))?;
                    let (gate_exps, up_exps, down_exps) = if arch == ArchKind::Qwen4Exp
                        && gguf.get_tensor(&format!("blk.{il}.exp_remap.weight")).is_some()
                    {
                        let (gate, up, down, bank) = split_experts(gguf, il, n_embd, n_ff_exp, n_expert)?;
                        split = Some(bank);
                        (gate, up, down)
                    } else {
                        let (gate, up) = match opt_t(&format!("blk.{il}.ffn_gate_up_exps.weight"))? {
                            Some(gu) => (gu, None),
                            None => (
                                req_t(&format!("blk.{il}.ffn_gate_exps.weight"))?,
                                Some(req_t(&format!("blk.{il}.ffn_up_exps.weight"))?),
                            ),
                        };
                        (gate, up, req_t(&format!("blk.{il}.ffn_down_exps.weight"))?)
                    };
                    let shexp_gate_inp = req_t(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
                    let shexp_gate = req_t(&format!("blk.{il}.ffn_gate_shexp.weight"))?;
                    let shexp_up = req_t(&format!("blk.{il}.ffn_up_shexp.weight"))?;
                    let shexp_down = req_t(&format!("blk.{il}.ffn_down_shexp.weight"))?;
                    let shexp_ff = shexp_gate.rows;
                    max_dense_ffn = max_dense_ffn.max(shexp_ff);
                    max_moe_k_ff = max_moe_k_ff.max(k_used * n_ff_exp);
                    max_n_expert = max_n_expert.max(n_expert);
                    max_k_used = max_k_used.max(k_used);
                    has_qwen_shexp = true;
                    has_gemma4_aux = true; // reuse aux_x for shared expert output
                    let ffn = FfnKind::QwenMoeShared {
                        gate_inp,
                        exp_probs_b: None,
                        gate_exps,
                        up_exps,
                        down_exps,
                        n_expert,
                        k_used,
                        n_ff_exp,
                        gating_func: 0,
                        norm_w: true,
                        w_scale: exp_weights_scale,
                        shexp_gate_inp: Some(shexp_gate_inp),
                        shexp_gate,
                        shexp_up,
                        shexp_down,
                        n_ff_shexp: shexp_ff,
                    };
                    (ffn_norm, None, hc_f, ffn)
                }
                ArchKind::MiniCpm5Moe => {
                    let ffn_norm = req_t(&format!("blk.{il}.ffn_norm.weight"))?;
                    let ffn = if n_expert == 0 || il < leading_dense {
                        let wg = req_t(&format!("blk.{il}.ffn_gate.weight"))?;
                        let wu = req_t(&format!("blk.{il}.ffn_up.weight"))?;
                        let wd = req_t(&format!("blk.{il}.ffn_down.weight"))?;
                        let n_ff = wg.rows;
                        max_dense_ffn = max_dense_ffn.max(n_ff);
                        FfnKind::Dense {
                            w_gate: wg,
                            w_up: wu,
                            w_down: wd,
                            n_ff,
                            act: 0, // SiLU
                        }
                    } else {
                        let gate_inp = req_t(&format!("blk.{il}.ffn_gate_inp.weight"))?;
                        let exp_probs_b = opt_t(&format!("blk.{il}.exp_probs_b.bias"))?
                            .or(opt_t(&format!("blk.{il}.ffn_exp_probs_b.bias"))?);
                        let (gate_exps, up_exps) =
                            if let Some(gu) = opt_t(&format!("blk.{il}.ffn_gate_up_exps.weight"))? {
                                (gu, None)
                            } else {
                                (
                                    req_t(&format!("blk.{il}.ffn_gate_exps.weight"))?,
                                    Some(req_t(&format!("blk.{il}.ffn_up_exps.weight"))?),
                                )
                            };
                        let down_exps = req_t(&format!("blk.{il}.ffn_down_exps.weight"))?;
                        max_moe_k_ff = max_moe_k_ff.max(k_used * n_ff_exp);
                        max_n_expert = max_n_expert.max(n_expert);
                        max_k_used = max_k_used.max(k_used);
                        if n_expert_shared > 0 {
                            let shexp_gate = req_t(&format!("blk.{il}.ffn_gate_shexp.weight"))?;
                            let shexp_up = req_t(&format!("blk.{il}.ffn_up_shexp.weight"))?;
                            let shexp_down = req_t(&format!("blk.{il}.ffn_down_shexp.weight"))?;
                            let shexp_ff = shexp_gate.rows;
                            max_dense_ffn = max_dense_ffn.max(shexp_ff);
                            FfnKind::QwenMoeShared {
                                gate_inp,
                                exp_probs_b,
                                gate_exps,
                                up_exps,
                                down_exps,
                                n_expert,
                                k_used,
                                n_ff_exp,
                                gating_func: lfm_gating_func,
                                norm_w: exp_weights_norm,
                                w_scale: exp_weights_scale,
                                shexp_gate_inp: None,
                                shexp_gate,
                                shexp_up,
                                shexp_down,
                                n_ff_shexp: shexp_ff,
                            }
                        } else {
                            FfnKind::MoeOnly {
                                gate_inp,
                                exp_probs_b,
                                gate_exps,
                                up_exps,
                                down_exps,
                                down_scale: None,
                                n_expert,
                                k_used,
                                n_ff_exp,
                                gating_func: lfm_gating_func,
                                act: 0,
                                w_scale: exp_weights_scale,
                            }
                        }
                    };
                    (ffn_norm, None, None, ffn)
                }
            };

            let layer_output_scale = opt_t(&format!("blk.{il}.layer_output_scale.weight"))?;
            layers.push(UniversalLayer {
                adapter: None,
                split,
                attn_norm,
                post_attn_norm: if arch == ArchKind::Gemma4 { post_attn_norm } else { None },
                hc_attn,
                ple,
                mixer,
                ffn_norm,
                post_ffw_norm,
                hc_ffn,
                ffn,
                layer_output_scale,
            });
        }

        let gemma_inputs = if arch == ArchKind::Gemma4 && gguf.get_tensor("per_layer_model_proj.weight").is_some() {
            let d = meta_u("embedding_length_per_layer_input").unwrap_or(0);
            let shared = meta_u("attention.shared_kv_layers").unwrap_or(0);
            if d != 256 || n_embd < d || shared >= n_layer || kv_meta.len() != n_layer {
                return Err("unsupported Gemma per-layer embedding layout".into());
            }
            let checked = |name: &str, cols, rows| -> Result<WT, String> {
                let w = req_t(name)?;
                if (w.cols, w.rows) != (cols, rows) || (rows == 1 && w.ty != 0) {
                    return Err(format!("bad Gemma input tensor {name}"));
                }
                Ok(w)
            };
            let mut blocks = Vec::with_capacity(n_layer);
            let first = n_layer - shared;
            for (i, layer) in layers.iter_mut().enumerate() {
                let source = if i < first { None } else {
                    let m = &kv_meta[i];
                    Some((0..first).rev().find(|&j| {
                        let k = &kv_meta[j];
                        k.is_swa == m.is_swa && k.head_dim == m.head_dim && k.n_head_kv == m.n_head_kv
                    }).ok_or("missing shared Gemma KV source")?)
                };
                blocks.push(GemmaInputBlock {
                    gate: checked(&format!("blk.{i}.inp_gate.weight"), n_embd, d)?,
                    projection: checked(&format!("blk.{i}.proj.weight"), d, n_embd)?,
                    norm: checked(&format!("blk.{i}.post_norm.weight"), n_embd, 1)?,
                    scale: layer.layer_output_scale.take(),
                    source,
                });
            }
            Some(GemmaInputs {
                projection: checked("per_layer_model_proj.weight", n_embd, n_layer*d)?,
                norm: checked("per_layer_proj_norm.weight", d, 1)?,
                table: checked("per_layer_token_embd.weight", n_layer*d, vocab_size)?,
                blocks,
            })
        } else { None };

        // Load optional MTP (Multi-Token Prediction) draft layer (`blk.{n_layer}`) for Qwen4Exp & Qwen35Moe!
        // Supports both inline `nextn_predict_layers >= 1` and auto-loaded sibling `mtp-*.gguf` sidecars.
        let has_mtp_tensors = gguf
            .get_tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight"))
            .is_some();
        let mtp = if matches!(arch, ArchKind::Qwen4Exp | ArchKind::Qwen35Moe)
            && (nextn >= 1 || has_mtp_tensors)
            && std::env::var("NANOLLAMA_NO_MTP").is_err()
        {
            let il = n_layer;
            if let Some(eh_proj) = opt_t(&format!("blk.{il}.nextn.eh_proj.weight"))? {
                let enorm = req_t(&format!("blk.{il}.nextn.enorm.weight"))?;
                let hnorm = req_t(&format!("blk.{il}.nextn.hnorm.weight"))?;
                let (mtp_hc_head, shared_head_norm, attn_norm, hc_attn, ffn_norm, hc_ffn) =
                    if arch == ArchKind::Qwen4Exp {
                        let hc_head_norm = req_t(&format!("blk.{il}.nextn.hc_head_norm.weight"))?;
                        let hc_head_down = req_t(&format!("blk.{il}.nextn.hc_head_down.weight"))?;
                        let hc_head_up = req_t(&format!("blk.{il}.nextn.hc_head_up.weight"))?;
                        let mtp_hc_head = Some(HcMixWeights {
                            norm: hc_head_norm,
                            down_inject: None,
                            down: Some(hc_head_down),
                            inject: None,
                            up: hc_head_up,
                        });

                        let ha_norm = req_t(&format!("blk.{il}.hc_attn_norm.weight"))?;
                        let ha_di = opt_t(&format!("blk.{il}.hc_attn_down_inject.weight"))?;
                        let (ha_d, ha_i) = if ha_di.is_some() {
                            (None, None)
                        } else {
                            (
                                Some(req_t(&format!("blk.{il}.hc_attn_down.weight"))?),
                                Some(req_t(&format!("blk.{il}.hc_attn_inject.weight"))?),
                            )
                        };
                        let ha_u = req_t(&format!("blk.{il}.hc_attn_up.weight"))?;
                        let hc_attn = Some(HcMixWeights {
                            norm: ha_norm,
                            down_inject: ha_di,
                            down: ha_d,
                            inject: ha_i,
                            up: ha_u,
                        });

                        let hf_norm = req_t(&format!("blk.{il}.hc_ffn_norm.weight"))?;
                        let hf_di = opt_t(&format!("blk.{il}.hc_ffn_down_inject.weight"))?;
                        let (hf_d, hf_i) = if hf_di.is_some() {
                            (None, None)
                        } else {
                            (
                                Some(req_t(&format!("blk.{il}.hc_ffn_down.weight"))?),
                                Some(req_t(&format!("blk.{il}.hc_ffn_inject.weight"))?),
                            )
                        };
                        let hf_u = req_t(&format!("blk.{il}.hc_ffn_up.weight"))?;
                        let hc_ffn = Some(HcMixWeights {
                            norm: hf_norm,
                            down_inject: hf_di,
                            down: hf_d,
                            inject: hf_i,
                            up: hf_u,
                        });
                        (mtp_hc_head, None, ha_norm, hc_attn, hf_norm, hc_ffn)
                    } else {
                        let shn = req_t(&format!("blk.{il}.nextn.shared_head_norm.weight"))?;
                        let an = req_t(&format!("blk.{il}.attn_norm.weight"))?;
                        let fnm = req_t(&format!("blk.{il}.post_attention_norm.weight"))?;
                        (None, Some(shn), an, None, fnm, None)
                    };

                let kv_h = default_n_head_kv;
                let kv_idx = kv_meta.len();
                kv_meta.push(KvLayerMeta {
                    n_head_kv: kv_h,
                    head_dim: head_dim_full,
                    is_swa: false,
                    n_swa: 0,
                });
                let wq = req_t(&format!("blk.{il}.attn_q.weight"))?;
                let has_q_gate = wq.rows == 2 * n_head * head_dim_full;
                max_q_proj_dim = max_q_proj_dim.max(wq.rows);
                max_kv_dim = max_kv_dim.max(kv_h * head_dim_full);
                max_attn_out_dim = max_attn_out_dim.max(n_head * head_dim_full);
                let qsa = if arch == ArchKind::Qwen4Exp && qsa_kpool > 0 {
                    let ratio = compress_ratios
                        .as_ref()
                        .and_then(|v| v.get(il).copied())
                        .unwrap_or(qsa_kpool as u64) as usize;
                    if ratio > 0 {
                        let qi = n_qsa_layers;
                        n_qsa_layers += 1;
                        Some(QsaWeights {
                            q_proj: req_t(&format!("blk.{il}.indexer.q_proj.weight"))?,
                            k_proj: req_t(&format!("blk.{il}.indexer.k_proj.weight"))?,
                            q_norm: req_t(&format!("blk.{il}.indexer.q_norm.weight"))?,
                            k_norm: req_t(&format!("blk.{il}.indexer.k_norm.weight"))?,
                            n_idx_h: qsa_n_idx_h,
                            idx_dim: qsa_idx_dim,
                            kpool: ratio,
                            top_k: qsa_top_k,
                            qsa_layer_idx: qi,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };
                let mixer = MixerKind::Attention {
                    wq,
                    wk: req_t(&format!("blk.{il}.attn_k.weight"))?,
                    wv: Some(req_t(&format!("blk.{il}.attn_v.weight"))?),
                    wo: req_t(&format!("blk.{il}.attn_output.weight"))?,
                    w_attn_gate: None,
                    q_norm: opt_t(&format!("blk.{il}.attn_q_norm.weight"))?,
                    k_norm: opt_t(&format!("blk.{il}.attn_k_norm.weight"))?,
                    v_norm_unweighted: false,
                    n_head,
                    n_head_kv: kv_h,
                    head_dim: head_dim_full,
                    rope_dim: rope_dim_full,
                    rope_theta,
                    rope_freqs: None,
                    has_q_gate,
                    is_swa: false,
                    n_swa: 0,
                    attn_scale: 1.0 / (head_dim_full as f32).sqrt(),
                    kv_layer_idx: kv_idx,
                    qsa,
                };

                let gate_inp = req_t(&format!("blk.{il}.ffn_gate_inp.weight"))?;
                let (gate_exps, up_exps) =
                    if let Some(gu) = opt_t(&format!("blk.{il}.ffn_gate_up_exps.weight"))? {
                        (gu, None)
                    } else {
                        (
                            req_t(&format!("blk.{il}.ffn_gate_exps.weight"))?,
                            Some(req_t(&format!("blk.{il}.ffn_up_exps.weight"))?),
                        )
                    };
                let down_exps = req_t(&format!("blk.{il}.ffn_down_exps.weight"))?;
                let shexp_gate_inp = req_t(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
                let shexp_gate = req_t(&format!("blk.{il}.ffn_gate_shexp.weight"))?;
                let shexp_up = req_t(&format!("blk.{il}.ffn_up_shexp.weight"))?;
                let shexp_down = req_t(&format!("blk.{il}.ffn_down_shexp.weight"))?;
                let shexp_ff = shexp_gate.rows;
                let ffn = FfnKind::QwenMoeShared {
                    gate_inp,
                    exp_probs_b: None,
                    gate_exps,
                    up_exps,
                    down_exps,
                    n_expert,
                    k_used,
                    n_ff_exp,
                    gating_func: 0,
                    norm_w: true,
                    w_scale: exp_weights_scale,
                    shexp_gate_inp: Some(shexp_gate_inp),
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                    n_ff_shexp: shexp_ff,
                };
                Some(MtpBlock {
                    eh_proj,
                    enorm,
                    hnorm,
                    hc_head: mtp_hc_head,
                    shared_head_norm,
                    layer: UniversalLayer {
                        adapter: None,
                        split: None,
                        attn_norm,
                        post_attn_norm: None,
                        hc_attn,
                        ple: None,
                        mixer,
                        ffn_norm,
                        post_ffw_norm: None,
                        hc_ffn,
                        ffn,
                        layer_output_scale: None,
                    },
                })
            } else {
                None
            }
        } else {
            None
        };
        let mtp_k_default = std::env::var("NANOLLAMA_MTP_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, MTP_MAX_K);
        let fused_shexp_max_t = std::env::var("NANOLLAMA_FUSED_SHEXP_MAX_T")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(5);

        // Compute exact active quant/feature capability masks before shader init so we compile ONLY
        // pipelines reachable by this model (skipping ~80-90% of unused PSOs!) and compile them in parallel!
        let eff_kv_quant = if kv_quant == KvQuant::Q8_0
            && kv_meta.iter().all(|m| m.head_dim % 32 == 0)
        {
            KvQuant::Q8_0
        } else {
            KvQuant::F16
        };
        let is_q8_kv = eff_kv_quant == KvQuant::Q8_0;

        let mut linear_qmask = 0u16;
        if !q3_projections.is_empty() {
            linear_qmask |= 1 << quant_slot(GgmlType::Q6K as u32).unwrap();
        }
        let mut has_unspec_q = false;
        for (tname, t) in &gguf.tensors {
            if tname == "token_embd.weight"
                || tname == "per_layer_token_embd.weight"
                || tname.ends_with("_exps.weight")
            {
                continue;
            }
            if let Some(slot) = quant_slot(t.ggml_type as u32) {
                linear_qmask |= 1u16 << slot;
            } else {
                has_unspec_q = true;
            }
        }
        if let Some(slot) = quant_slot(output_weight.ty) {
            linear_qmask |= 1u16 << slot;
        } else {
            has_unspec_q = true;
        }
        let mut moe_gu_qmask = 0u16;
        let mut moe_down_qmask = 0u16;
        let mut dense_gu_qmask = 0u16;
        let mut qkv_qmask = 0u16;
        let mut moe_has_unspec_q = false;
        let mut has_layer_out_scale = gemma_inputs.is_some();
        let mark_q = |w: WT, dst: &mut u16, unspec: &mut bool| {
            if let Some(slot) = quant_slot(w.ty) {
                *dst |= 1u16 << slot;
            } else {
                *unspec = true;
            }
        };
        for l in layers.iter().chain(mtp.iter().map(|m| &m.layer)) {
            if l.layer_output_scale.is_some() {
                has_layer_out_scale = true;
            }
            match &l.mixer {
                MixerKind::Attention { wq, wk, wv, .. } => {
                    mark_q(*wq, &mut qkv_qmask, &mut has_unspec_q);
                    mark_q(*wk, &mut qkv_qmask, &mut has_unspec_q);
                    if let Some(wv) = wv {
                        mark_q(*wv, &mut qkv_qmask, &mut has_unspec_q);
                    }
                }
                MixerKind::GatedDeltaNet { wqkv, wgate, .. } => {
                    mark_q(*wqkv, &mut qkv_qmask, &mut has_unspec_q);
                    mark_q(*wgate, &mut qkv_qmask, &mut has_unspec_q);
                }
                MixerKind::LfmShortConv { .. } => {}
            }
            match &l.ffn {
                FfnKind::Dense { w_gate, w_up, .. } => {
                    mark_q(*w_gate, &mut dense_gu_qmask, &mut has_unspec_q);
                    mark_q(*w_up, &mut dense_gu_qmask, &mut has_unspec_q);
                }
                FfnKind::MoeOnly {
                    gate_exps,
                    up_exps,
                    down_exps,
                    ..
                } => {
                    mark_q(*gate_exps, &mut moe_gu_qmask, &mut moe_has_unspec_q);
                    if let Some(u) = up_exps {
                        mark_q(*u, &mut moe_gu_qmask, &mut moe_has_unspec_q);
                    }
                    mark_q(*down_exps, &mut moe_down_qmask, &mut moe_has_unspec_q);
                }
                FfnKind::Gemma4ParallelMoe {
                    w_gate,
                    w_up,
                    gate_exps,
                    up_exps,
                    down_exps,
                    ..
                } => {
                    mark_q(*w_gate, &mut dense_gu_qmask, &mut has_unspec_q);
                    mark_q(*w_up, &mut dense_gu_qmask, &mut has_unspec_q);
                    mark_q(*gate_exps, &mut moe_gu_qmask, &mut moe_has_unspec_q);
                    if let Some(u) = up_exps {
                        mark_q(*u, &mut moe_gu_qmask, &mut moe_has_unspec_q);
                    }
                    mark_q(*down_exps, &mut moe_down_qmask, &mut moe_has_unspec_q);
                }
                FfnKind::QwenMoeShared {
                    gate_exps,
                    up_exps,
                    down_exps,
                    shexp_gate,
                    shexp_up,
                    ..
                } => {
                    mark_q(*gate_exps, &mut moe_gu_qmask, &mut moe_has_unspec_q);
                    if let Some(u) = up_exps {
                        mark_q(*u, &mut moe_gu_qmask, &mut moe_has_unspec_q);
                    }
                    mark_q(*down_exps, &mut moe_down_qmask, &mut moe_has_unspec_q);
                    mark_q(*shexp_gate, &mut dense_gu_qmask, &mut has_unspec_q);
                    mark_q(*shexp_up, &mut dense_gu_qmask, &mut has_unspec_q);
                }
            }
        }

        let mut hd_mask = 0u8;
        let mut has_hd_other = false;
        for m in &kv_meta {
            match m.head_dim {
                64 => hd_mask |= 1 << 0,
                128 => hd_mask |= 1 << 1,
                256 => hd_mask |= 1 << 2,
                512 => hd_mask |= 1 << 3,
                _ => has_hd_other = true,
            }
        }
        let has_attn = !kv_meta.is_empty();
        let has_bidir = !is_causal;
        let has_lfm = n_lfm_conv_layers > 0;
        let has_gdn = n_gdn_layers > 0;
        let has_qsa = n_qsa_layers > 0;
        let has_hc = hc_mult > 1;
        let has_ple = ple_cfg.is_some();
        let has_gemma4 = arch == ArchKind::Gemma4;
        let has_moe = max_n_expert > 0;
        let has_shexp = has_qwen_shexp
            || layers
                .iter()
                .chain(mtp.iter().map(|m| &m.layer))
                .any(|l| matches!(l.ffn, FfnKind::QwenMoeShared { .. }));
        let has_mtp = mtp.is_some();
        let all_qmask = linear_qmask | moe_gu_qmask | moe_down_qmask | dense_gu_qmask | qkv_qmask;
        let has_f32 = (all_qmask & (1 << 0)) != 0;
        let has_q4_0 = (all_qmask & (1 << 2)) != 0;
        let has_q8_0 = (all_qmask & (1 << 3)) != 0;
        let has_q4_k = (all_qmask & (1 << 4)) != 0;
        let has_q5_k = (all_qmask & (1 << 5)) != 0;
        let has_q6_k = (all_qmask & (1 << 6)) != 0;
        let qkv_has_q4_k = (qkv_qmask & (1 << 4)) != 0;

        // Initialize Metal device, compile MSL 3 & MSL 4 libraries + wrap weight shards/residency CONCURRENTLY!
        let t_init = Instant::now();
        let device = MetalDevice::system_default()?;
        let queue = device.new_queue()?;
        let try_m4 = device.supports_metal4() && std::env::var("NANOLLAMA_NO_M4").is_err();
        let n_shards = gguf.shard_count();

        let (lib3_res, lib4_res, shards_res) = std::thread::scope(|s| {
            let h3 = s.spawn(|| device.compile_library(UNIVERSAL_MSL));
            let h4 = s.spawn(|| {
                if try_m4 {
                    Some(device.compile_library_metal4(UNIVERSAL_M4_MSL))
                } else {
                    None
                }
            });
            let shards = (|| -> Result<(Vec<MetalBuffer>, Option<MetalResidencySet>), String> {
                let mut weight_bufs = Vec::with_capacity(n_shards);
                for si in 0..n_shards {
                    let data = gguf.shard_data(si);
                    let buf = unsafe { device.new_buffer_no_copy(data.as_ptr(), data.len())? };
                    weight_bufs.push(buf);
                }
                if let Some(factors) = &rope_divisors {
                    weight_bufs.push(device.new_buffer_from_slice(factors)?);
                }
                for t in &q3_projections {
                    let src = gguf.tensor_bytes(t);
                    let len = (src.len() / 110).checked_mul(210).ok_or("Q3_K size overflow")?;
                    let buf = device.new_buffer_shared(len)?;
                    // Newly allocated, not yet submitted to Metal.
                    let dst = unsafe { buf.as_mut_slice::<u8>(len) };
                    widen_q3_k(src, dst)?;
                    weight_bufs.push(buf);
                }
                let weight_refs: Vec<&MetalBuffer> = weight_bufs.iter().collect();
                let residency = device.new_residency_set(&weight_refs);
                Ok((weight_bufs, residency))
            })();
            let r3 = h3
                .join()
                .unwrap_or_else(|_| Err("MSL3 compile thread panicked".into()));
            let r4 = h4
                .join()
                .unwrap_or_else(|_| Some(Err("MSL4 compile thread panicked".into())));
            (r3, r4, shards)
        });
        let lib = lib3_res?;
        let (weight_bufs, residency) = shards_res?;
        if let Some(ref rset) = residency {
            queue.add_residency_set(rset);
        }
        let lib4 = match lib4_res {
            Some(Ok(l4)) => Some(l4),
            Some(Err(e)) => {
                eprintln!("[universal-m4] compile skipped ({e}), using Metal 3.2");
                None
            }
            None => None,
        };

        // Plan ONLY active/reachable PSOs for this model and compile them in parallel across 8 threads!
        let mut plan = PsoPlan::new();
        let id_embed_lookup = plan.add(false, "u_embed_lookup", true);
        let id_matvec = plan.add(false, "u_matvec", true);
        let id_rmsnorm = plan.add(false, "u_rmsnorm", true);
        let id_rmsnorm_heads = plan.add(false, "u_rmsnorm_heads", has_attn);
        let id_rope_neox = plan.add(false, "u_rope_neox", has_attn);
        let id_flash_attn_f16 = plan.add(false, "u_flash_attn_f16", has_attn && !is_q8_kv);
        let id_lfm_shortconv = plan.add(false, "u_lfm_shortconv", has_lfm);
        let id_lfm_shortconv_f16 = plan.add(false, "u_lfm_shortconv_f16", has_lfm);
        let id_gdn_conv1d_silu = plan.add(false, "u_gdn_conv1d_silu", has_gdn);
        let id_gdn_beta_gate = plan.add(false, "u_gdn_beta_gate", has_gdn);
        let id_gdn_step = plan.add(false, "u_gdn_step", has_gdn);
        let id_gdn_l2norm_qk = plan.add(false, "u_gdn_l2norm_qk", has_gdn);
        let id_gdn_prefill_4sg = plan.add(false, "u_gdn_prefill_4sg", has_gdn);
        let id_gdn_out_norm = plan.add(false, "u_gdn_out_norm", has_gdn);
        let id_gdn_out_norm_f16 = plan.add(false, "u_gdn_out_norm_f16", has_gdn);
        let has_split = layers.iter().any(|l| l.split.is_some());
        let id_split_gate_up = plan.add(false, "split_gate_up", has_split);
        let id_split_down = plan.add(false, "split_down", has_split);
        let id_router_topk = plan.add(false, "u_router_topk", has_moe);
        let id_moe_gate_up_act = plan.add(false, "u_moe_gate_up_act", has_moe);
        let id_moe_down_reduce = plan.add(false, "u_moe_down_reduce", has_moe);
        let id_moe_build_tiles = plan.add(false, "u_moe_build_tiles", has_moe);
        let id_moe_gather_x_half = plan.add(false, "u_moe_gather_x_half", has_moe);
        let id_moe_gather_h2h = plan.add(false, "u_moe_gather_h2h", has_moe);
        let id_moe_reduce_slots = plan.add(false, "u_moe_reduce_slots", has_moe);
        let id_elem_op = plan.add(false, "u_elem_op", true);
        let id_mul_sigmoid_f16 = plan.add(false, "u_mul_sigmoid_f16", has_sep_attn_gate);
        let id_mul_weight_scalar = plan.add(false, "u_mul_weight_scalar", has_layer_out_scale);
        let id_copy_f32 = plan.add(false, "u_copy_f32", true);
        let id_f32_to_f16 = plan.add(false, "u_f32_to_f16", true);
        let id_rope_norm_pos = plan.add(false, "u_rope_norm_pos", has_bidir);
        let id_bidir_kv_store_f16 = plan.add(false, "u_bidir_kv_store_f16", has_bidir);
        let id_bidir_attn_f16 = plan.add(false, "u_bidir_attn_f16", has_bidir);
        let id_gather_rows_f32 = plan.add(false, "u_gather_rows_f32", has_bidir);
        let id_argmax_s1 = plan.add(false, "u_argmax_s1", true);
        let id_argmax_s2 = plan.add(false, "u_argmax_s2", true);
        let id_softcap_f32 = plan.add(false, "u_softcap_f32", final_softcap > 0.0);
        let id_apply_repeat_penalty = plan.add(false, "u_apply_repeat_penalty", true);
        let id_sample_prep = plan.add(false, "u_sample_prep", true);
        let id_sample_collect = plan.add(false, "u_sample_collect", true);
        let id_sample_draw = plan.add(false, "u_sample_draw", true);
        let id_mv4sg = plan.add_quant(false, "u_mv4sg", linear_qmask);
        let id_mv1sg = plan.add_quant(false, "u_mv1sg", linear_qmask);
        let id_dense_gu = plan.add_quant(false, "u_dense_gu", dense_gu_qmask);
        let id_moe_gu = plan.add_quant(false, "u_moe_gu", moe_gu_qmask);
        let id_moe_down = plan.add_quant(false, "u_moe_down", moe_down_qmask);
        let id_qkv_proj = plan.add_quant(false, "u_qkv", qkv_qmask);
        let id_post_qkv_fused = plan.add(false, "u_post_qkv_fused", has_attn && !is_q8_kv);
        let id_gemma_input_gate = plan.add(false, "u_gemma_input_gate", gemma_inputs.is_some());
        let id_gemma4_ffn_epilogue = plan.add(false, "u_gemma4_ffn_epilogue", has_gemma4);
        let id_gemma4_post_attn_norms = plan.add(false, "u_gemma4_post_attn_norms", has_gemma4);
        let id_fdec_split = plan.add_arr(
            false,
            ["u_fdec_split_64", "u_fdec_split_128", "u_fdec_split_256", "u_fdec_split_512"],
            if !is_q8_kv { hd_mask } else { 0 },
        );
        let id_fdec_reduce = plan.add_arr(
            false,
            ["u_fdec_reduce_64", "u_fdec_reduce_128", "u_fdec_reduce_256", "u_fdec_reduce_512"],
            hd_mask,
        );
        let id_mv4sg_4r_q4_0 = plan.add(false, "u_mv4sg_4r_q4_0", has_q4_0);
        let id_qkv_4r_q4_0 = plan.add(false, "u_qkv_4r_q4_0", has_q4_0);
        let id_dense_gu_4r_q4_0 = plan.add(false, "u_dense_gu_4r_q4_0", has_q4_0);
        let id_mv4sg_4r_q4_k = plan.add(false, "u_mv4sg_4r_q4_k", has_q4_k);
        let id_mv4sg_4r_q8_0 = plan.add(false, "u_mv4sg_4r_q8_0", has_q8_0);
        let id_mv4sg_4r_q8_0_h = plan.add(false, "u_mv4sg_4r_q8_0_h", has_q8_0);
        let id_mm_small_t_q8_0_h = plan.add_arr(
            false,
            [
                "u_mm_t2_q8_0_h", "u_mm_t3_q8_0_h", "u_mm_t4_q8_0_h", "u_mm_t5_q8_0_h",
                "u_mm_t6_q8_0_h", "u_mm_t7_q8_0_h", "u_mm_t8_q8_0_h",
            ],
            if has_q8_0 { 0x7F } else { 0 },
        );
        let id_qkv_4r_q8_0 = plan.add(false, "u_qkv_4r_q8_0", has_q8_0);
        let id_dense_gu_4r_q8_0 = plan.add(false, "u_dense_gu_4r_q8_0", has_q8_0);
        let id_dense_act_f16 = plan.add(false, "u_dense_act_f16", true);
        let id_mv4sg_4r_f32 = plan.add(false, "u_mv4sg_4r_f32", has_f32);
        let id_shexp_gate_add = plan.add(false, "u_shexp_gate_add", has_shexp);
        let id_hc_init = plan.add(false, "u_hc_init", has_hc);
        let id_hc_group_rmsnorm = plan.add(false, "u_hc_group_rmsnorm", has_hc);
        let id_hc_down_epilogue = plan.add(false, "u_hc_down_epilogue", has_hc);
        let id_hc_gate_mean = plan.add(false, "u_hc_gate_mean", has_hc);
        let id_hc_combine = plan.add(false, "u_hc_combine", has_hc);
        let id_ple_hash = plan.add(false, "u_ple_hash", has_ple);
        let id_ple_gather = plan.add(false, "u_ple_gather", has_ple);
        let id_ple_gate_and_norm = plan.add(false, "u_ple_gate_and_norm", has_ple);
        let id_ple_dilated_conv_add = plan.add(false, "u_ple_dilated_conv_add", has_ple);
        let id_qsa_k_store = plan.add(false, "u_qsa_k_store", has_qsa);
        let id_qsa_k_pool = plan.add(false, "u_qsa_k_pool", has_qsa);
        let id_qsa_q_norm_rope = plan.add(false, "u_qsa_q_norm_rope", has_qsa);
        let id_qsa_score_blocks = plan.add(false, "u_qsa_score_blocks", has_qsa);
        let id_qsa_select_top_blocks = plan.add(false, "u_qsa_select_top_blocks", has_qsa);
        let id_qsa_sparse_attn_f16 = plan.add(false, "u_qsa_sparse_attn_f16", has_qsa && !is_q8_kv);
        let id_hc_combine_norm = plan.add(false, "u_hc_combine_norm", has_hc);
        let id_hc_down_fused_q4_k = plan.add(false, "u_hc_down_fused_q4_k", has_hc && has_q4_k);
        let id_hc_down_fused_q6_k = plan.add(false, "u_hc_down_fused_q6_k", has_hc && has_q6_k);
        let id_hc_up_gate_mean_q4_k = plan.add(false, "u_hc_up_gate_mean_q4_k", has_hc && has_q4_k);
        let id_router_topk_shexp = plan.add(false, "u_router_topk_shexp", has_shexp);
        let id_moe_gu_shexp_q4_k = plan.add(false, "u_moe_gu_shexp_q4_k", has_shexp && has_q4_k);
        let id_moe_down_shexp_q4_k = plan.add(false, "u_moe_down_shexp_q4_k", has_shexp && has_q4_k);
        let id_moe_down_shexp_q6_k = plan.add(false, "u_moe_down_shexp_q6_k", has_shexp && has_q6_k);
        let id_gdn_step_ba = plan.add(false, "u_gdn_step_ba", has_gdn);
        let id_hc_down_epilogue_f16 = plan.add(false, "u_hc_down_epilogue_f16", has_hc);
        let id_mtp_eh_prep = plan.add(false, "u_mtp_eh_prep", has_mtp);
        let id_ple_hash_snap = plan.add(false, "u_ple_hash_snap", has_ple && has_mtp);
        let id_ple_dilated_conv_add_snap = plan.add(false, "u_ple_dilated_conv_add_snap", has_ple && has_mtp);
        let id_gdn_conv1d_silu_snap = plan.add(false, "u_gdn_conv1d_silu_snap", has_gdn && (has_mtp || arch == ArchKind::Qwen35));
        let id_gdn_prefill_4sg_snap = plan.add(false, "u_gdn_prefill_4sg_snap", has_gdn && (has_mtp || arch == ArchKind::Qwen35));
        let id_mm_small_t_q4_k = plan.add_arr(
            false,
            ["u_mm_t2_q4_k", "u_mm_t3_q4_k", "u_mm_t4_q4_k", "u_mm_t5_q4_k"],
            if has_q4_k { 0xF } else { 0 },
        );
        let id_mm_small_t_q6_k = plan.add_arr(
            false,
            ["u_mm_t2_q6_k", "u_mm_t3_q6_k", "u_mm_t4_q6_k", "u_mm_t5_q6_k"],
            if has_q6_k { 0xF } else { 0 },
        );
        let id_mm_ks_q4_k = plan.add_arr(
            false,
            ["u_mm_ks_t2_q4_k", "u_mm_ks_t3_q4_k", "u_mm_ks_t4_q4_k", "u_mm_ks_t5_q4_k"],
            if has_q4_k { 0xF } else { 0 },
        );
        let id_mm_ks_q6_k = plan.add_arr(
            false,
            ["u_mm_ks_t2_q6_k", "u_mm_ks_t3_q6_k", "u_mm_ks_t4_q6_k", "u_mm_ks_t5_q6_k"],
            if has_q6_k { 0xF } else { 0 },
        );
        let id_hc_down_t_q4_k = plan.add_arr(
            false,
            ["u_hc_down_t2_q4_k", "u_hc_down_t3_q4_k", "u_hc_down_t4_q4_k", "u_hc_down_t5_q4_k"],
            if has_hc && has_q4_k { 0xF } else { 0 },
        );
        let id_hc_down_t_q6_k = plan.add_arr(
            false,
            ["u_hc_down_t2_q6_k", "u_hc_down_t3_q6_k", "u_hc_down_t4_q6_k", "u_hc_down_t5_q6_k"],
            if has_hc && has_q6_k { 0xF } else { 0 },
        );
        let id_hc_up_gm_t_q4_k = plan.add_arr(
            false,
            ["u_hc_up_gm_t2_q4_k", "u_hc_up_gm_t3_q4_k", "u_hc_up_gm_t4_q4_k", "u_hc_up_gm_t5_q4_k"],
            if has_hc && has_q4_k { 0xF } else { 0 },
        );
        let id_mm_t8_q4_k = plan.add(false, "u_mm_t8_q4_k", has_q4_k);
        let id_router_mm_shexp_t1_f32 = plan.add(false, "u_router_mm_shexp_t1_f32", has_shexp);
        let id_router_mm_shexp_t2_f32 = plan.add(false, "u_router_mm_shexp_t2_f32", has_shexp);
        let id_router_topk_t1_fast = plan.add(false, "u_router_topk_t1_fast", has_moe);
        let id_router_topk_t2_dedup = plan.add(false, "u_router_topk_t2_dedup", has_shexp);
        let id_moe_gu_shexp_t2_q4_k = plan.add(false, "u_moe_gu_shexp_t2_q4_k", has_shexp && has_q4_k);
        let id_moe_down_shexp_t2_q4_k = plan.add(false, "u_moe_down_shexp_t2_q4_k", has_shexp && has_q4_k);
        let id_moe_down_shexp_t2_q6_k = plan.add(false, "u_moe_down_shexp_t2_q6_k", has_shexp && has_q6_k);
        let id_gdn_4sg_ba_snap = plan.add(false, "u_gdn_4sg_ba_snap", has_gdn && (has_mtp || arch == ArchKind::Qwen35));
        let id_gdn_4sg_ba = plan.add(false, "u_gdn_4sg_ba", has_gdn);
        let id_gdn_qkvzba_q4_k = plan.add_arr(
            false,
            [
                "u_gdn_qkvzba_t1_q4_k", "u_gdn_qkvzba_t2_q4_k", "u_gdn_qkvzba_t3_q4_k",
                "u_gdn_qkvzba_t4_q4_k", "u_gdn_qkvzba_t5_q4_k",
            ],
            if has_gdn && has_q4_k { 0x1F } else { 0 },
        );
        let id_gdn_qkvzba_q6_k = plan.add_arr(
            false,
            [
                "u_gdn_qkvzba_t1_q6_k", "u_gdn_qkvzba_t2_q6_k", "u_gdn_qkvzba_t3_q6_k",
                "u_gdn_qkvzba_t4_q6_k", "u_gdn_qkvzba_t5_q6_k",
            ],
            if has_gdn && has_q6_k { 0x1F } else { 0 },
        );
        let id_attn_qkvk = plan.add_arr(
            false,
            ["u_attn_qkvk_t1", "u_attn_qkvk_t2", "u_attn_qkvk_t3", "u_attn_qkvk_t4", "u_attn_qkvk_t5"],
            if qkv_has_q4_k { 0x1F } else { 0 },
        );
        let id_hc_group_rmsnorm_f16 = plan.add(false, "u_hc_group_rmsnorm_f16", has_hc);
        let id_hc_combine_norm_f16 = plan.add(false, "u_hc_combine_norm_f16", has_hc);
        let id_hc_gate_mean_f16 = plan.add(false, "u_hc_gate_mean_f16", has_hc);
        let id_qsa_sparse_split_256 = plan.add(false, "u_qsa_sparse_split_256", has_qsa && !is_q8_kv);
        let id_mm_small_t_q8_0 = plan.add_arr(
            false,
            ["u_mm_t2_q8_0", "u_mm_t3_q8_0", "u_mm_t4_q8_0", "u_mm_t5_q8_0"],
            if has_q8_0 { 0xF } else { 0 },
        );
        let id_mm_ks_q8_0 = plan.add_arr(
            false,
            ["u_mm_ks_t2_q8_0", "u_mm_ks_t3_q8_0", "u_mm_ks_t4_q8_0", "u_mm_ks_t5_q8_0"],
            if has_q8_0 { 0xF } else { 0 },
        );
        let id_router_topk_512_fast = plan.add(false, "u_router_topk_512_fast", has_moe);
        let id_moe_gu_shexp_q8_0 = plan.add(false, "u_moe_gu_shexp_q8_0", has_shexp && has_q8_0);
        let id_moe_down_shexp_q8_0 = plan.add(false, "u_moe_down_shexp_q8_0", has_shexp && has_q8_0);
        let id_moe_gu_shexp_q5k_q8 = plan.add(false, "u_moe_gu_shexp_q5k_q8", has_shexp && has_q5_k && has_q8_0);
        let id_moe_down_shexp_q6k_q8 = plan.add(false, "u_moe_down_shexp_q6k_q8", has_shexp && has_q6_k && has_q8_0);
        let id_moe_gu_shexp_t2_q5k_q8 = plan.add(false, "u_moe_gu_shexp_t2_q5k_q8", has_shexp && has_q5_k && has_q8_0);
        let id_moe_down_shexp_t2_q6k_q8 = plan.add(false, "u_moe_down_shexp_t2_q6k_q8", has_shexp && has_q6_k && has_q8_0);
        let id_gdn_qkvzba_split_q8_0 = plan.add_arr(
            false,
            ["u_gdn_qkvzba_split_t1_q8_0", "u_gdn_qkvzba_split_t2_q8_0"],
            if has_gdn && has_q8_0 { 0x3 } else { 0 },
        );
        let id_gdn_qkvzba_t1_q8_q5k = plan.add(false, "u_gdn_qkvzba_t1_q8_q5k", has_gdn && has_q8_0 && has_q5_k);
        let id_moe_gu_shexp_q8_0_h = plan.add(false, "u_moe_gu_shexp_q8_0_h", has_shexp && has_q8_0);
        let id_qsa_dedup_t2 = plan.add(false, "u_qsa_dedup_t2", has_qsa);
        let id_qsa_sparse_split_t2_256 = plan.add(false, "u_qsa_sparse_split_t2_256", has_qsa && !is_q8_kv);
        let id_sample_hist = plan.add(false, "u_sample_hist", true);
        let id_sample_cutoff = plan.add(false, "u_sample_cutoff", true);
        let id_moe_down_shexp_q8_0_h = plan.add(false, "u_moe_down_shexp_q8_0_h", has_shexp && has_q8_0);
        let id_post_qkv_fused_q8 = plan.add(false, "u_post_qkv_fused_q8", has_attn && is_q8_kv);
        let id_fdec_split_q8 = plan.add_arr(
            false,
            ["u_fdec_split_q8_64", "u_fdec_split_q8_128", "u_fdec_split_q8_256", "u_fdec_split_q8_512"],
            if is_q8_kv { hd_mask } else { 0 },
        );
        let id_qsa_sparse_split_q8_256 = plan.add(false, "u_qsa_sparse_split_q8_256", has_qsa && is_q8_kv);
        let id_qsa_sparse_split_t2_q8_256 = plan.add(false, "u_qsa_sparse_split_t2_q8_256", has_qsa && is_q8_kv);
        let id_flash_attn_q8 = plan.add(false, "u_flash_attn_q8", has_attn && is_q8_kv);
        let id_qsa_sparse_attn_q8 = plan.add(false, "u_qsa_sparse_attn_q8", has_qsa && is_q8_kv);
        let id_fdec_split_qpg2_128 = plan.add(false, "u_fdec_split_qpg2_128", !is_q8_kv && (hd_mask & 2) != 0);
        let id_fdec_split_qpg4_128 = plan.add(false, "u_fdec_split_qpg4_128", !is_q8_kv && (hd_mask & 2) != 0);
        let id_fdec_reduce_t2_256 = plan.add(false, "u_fdec_reduce_t2_256", has_qsa);

        // Metal 4 TensorOp PSOs (active-only: skipped completely for unused quant types, non-MoE, non-GDN, unused HDs!)
        let m4_on = lib4.is_some();
        let id_split_moe_tiles = plan.add(false, "split_moe_tiles", has_split && m4_on);
        let id_split_gu_q2 = plan.add(true, "u_moe_gu_1ct_k64_32x32_q2_k", has_split && m4_on);
        let id_split_down_q2 = plan.add(true, "u_moe_down_k64_32x32_q2_k", has_split && m4_on);
        let m4_all_q = if m4_on { linear_qmask } else { 0 };
        let m4_moe_gu_q = if m4_on { moe_gu_qmask } else { 0 };
        let m4_moe_dn_q = if m4_on { moe_down_qmask } else { 0 };
        let has_swa = kv_meta.iter().any(|m| m.is_swa);
        let prefill_chunk = std::env::var("NANOLLAMA_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(256, 4096))
            .unwrap_or(if max_n_expert > 0 && !has_swa {
                DEFAULT_PREFILL_CHUNK_MOE
            } else {
                DEFAULT_PREFILL_CHUNK_DENSE
            });
        let mut moe_any_k64 = false;
        let mut moe_any_non_k64 = false;
        let mut moe_any_mixed_gu = false;
        let mut moe_max_avg_cnt = 0usize;
        for l in layers.iter().chain(mtp.iter().map(|m| &m.layer)) {
            let info = match &l.ffn {
                FfnKind::MoeOnly { gate_exps, up_exps, n_expert, k_used, n_ff_exp, .. }
                | FfnKind::Gemma4ParallelMoe { gate_exps, up_exps, n_expert, k_used, n_ff_exp, .. }
                | FfnKind::QwenMoeShared { gate_exps, up_exps, n_expert, k_used, n_ff_exp, .. } => {
                    if up_exps.is_some_and(|u| u.ty != gate_exps.ty) {
                        moe_any_mixed_gu = true;
                    }
                    Some((*n_expert, *k_used, *n_ff_exp))
                }
                FfnKind::Dense { .. } => None,
            };
            if let Some((ne, ku, nff)) = info {
                if n_embd % 64 == 0 && nff % 64 == 0 {
                    moe_any_k64 = true;
                } else {
                    moe_any_non_k64 = true;
                }
                moe_max_avg_cnt = moe_max_avg_cnt.max((prefill_chunk * ku) / ne.max(1));
            }
        }
        let moe_need_fallback = moe_has_unspec_q || moe_any_mixed_gu;
        let m4_moe_gu_nk32_q = if moe_any_non_k64 { m4_moe_gu_q } else { 0 };
        let m4_moe_dn_nk32_q = if moe_any_non_k64 { m4_moe_dn_q } else { 0 };
        let m4_moe_gu_k64_q = if moe_any_k64 { m4_moe_gu_q } else { 0 };
        let m4_moe_dn_k64_q = if moe_any_k64 { m4_moe_dn_q } else { 0 };
        let m4_moe_gu_128_q = if moe_any_k64 && moe_max_avg_cnt >= 96 { m4_moe_gu_q } else { 0 };
        let m4_moe_dn_128_q = if moe_any_k64 && moe_max_avg_cnt >= 96 { m4_moe_dn_q } else { 0 };

        let id_m4_mm_dh_32x64x32 = plan.add(true, "u_mm_dh_32x64x32", m4_on && has_unspec_q);
        let id_m4_mm_dh32_2sg = plan.add_quant(true, "u_mm_dh32_2sg", m4_all_q);
        let id_m4_mm_dh64_2sg_db = plan.add_quant(true, "u_mm_dh64_2sg_db", m4_all_q);
        let id_m4_mm_dh16_2sg_q8_0 = plan.add(true, "u_mm_dh16_2sg_q8_0", m4_on && has_q8_0);
        let id_m4_mm_dh128_db = plan.add_quant(true, "u_mm_dh128", m4_all_q);
        let id_m4_moe_gu_act_m4 = plan.add(true, "u_moe_gu_act_m4", m4_on && has_moe && moe_need_fallback);
        let id_m4_moe_down_m4 = plan.add(true, "u_moe_down_m4", m4_on && has_moe && moe_has_unspec_q);
        let id_m4_moe_down_m4_q = plan.add_quant(true, "u_moe_down_m4", if moe_need_fallback { m4_moe_dn_q } else { 0 });
        let id_m4_moe_gu_1ct_32x32 = plan.add_quant(true, "u_moe_gu_1ct_32x32", m4_moe_gu_nk32_q);
        let id_m4_moe_down_db_32x32 = plan.add_quant(true, "u_moe_down_db_32x32", m4_moe_dn_nk32_q);
        let id_m4_moe_gu_1ct_32x16 = plan.add_quant(true, "u_moe_gu_1ct_32x16", m4_moe_gu_nk32_q);
        let id_m4_moe_down_db_32x16 = plan.add_quant(true, "u_moe_down_db_32x16", m4_moe_dn_nk32_q);
        let id_m4_moe_gu_1ct_32x64 = plan.add_quant(true, "u_moe_gu_1ct_32x64", m4_moe_gu_nk32_q);
        let id_m4_moe_down_db_32x64 = plan.add_quant(true, "u_moe_down_db_32x64", m4_moe_dn_nk32_q);
        let id_m4_moe_gu_1ct_k64_32x16 = plan.add_quant(true, "u_moe_gu_1ct_k64_32x16", m4_moe_gu_k64_q);
        let id_m4_moe_down_k64_32x16 = plan.add_quant(true, "u_moe_down_k64_32x16", m4_moe_dn_k64_q);
        let id_m4_moe_gu_1ct_k64_32x32 = plan.add_quant(true, "u_moe_gu_1ct_k64_32x32", m4_moe_gu_k64_q);
        let id_m4_moe_down_k64_32x32 = plan.add_quant(true, "u_moe_down_k64_32x32", m4_moe_dn_k64_q);
        let id_m4_moe_gu_1ct_k64_32x64 = plan.add_quant(true, "u_moe_gu_1ct_k64_32x64", m4_moe_gu_k64_q);
        let id_m4_moe_down_k64_32x64 = plan.add_quant(true, "u_moe_down_k64_32x64", m4_moe_dn_k64_q);
        let id_m4_moe_gu_1ct_k64_32x128 = plan.add_quant(true, "u_moe_gu_1ct_k64_32x128", m4_moe_gu_128_q);
        let id_m4_moe_down_k64_32x128 = plan.add_quant(true, "u_moe_down_k64_32x128", m4_moe_dn_128_q);
        let id_m4_flash_prefill = plan.add(true, "u_flash_prefill_m4", m4_on && has_hd_other);
        let id_m4_flash_hd = plan.add_arr(
            true,
            [
                "u_flash_prefill_m4_64", "u_flash_prefill_m4_128",
                "u_flash_prefill_m4_256", "u_flash_prefill_m4_512",
            ],
            if m4_on && !is_q8_kv { hd_mask } else { 0 },
        );
        let id_m4_flash_q8_hd = plan.add_arr(
            true,
            [
                "u_flash_prefill_m4_q8_64", "u_flash_prefill_m4_q8_128",
                "u_flash_prefill_m4_q8_256", "u_flash_prefill_m4_q8_512",
            ],
            if m4_on && is_q8_kv { hd_mask } else { 0 },
        );
        let id_m4_gdn_wy = plan.add(true, "u_gdn_chunk_wy_m4", m4_on && has_gdn);
        let id_m4_gdn_scan = plan.add(true, "u_gdn_chunk_scan_m4", m4_on && has_gdn);
        let id_m4_flash_bidir_128 = plan.add(
            true,
            "u_flash_bidir_m4_128",
            m4_on && has_bidir && head_dim_full == 128,
        );

        let (built_res, m4_status, n_active_psos) = plan.build_parallel(&device, &lib, lib4.as_ref());
        let mut built = built_res?;
        let take_one = |built: &mut [Option<MetalPipeline>], id: usize| -> OptPso {
            OptPso(built[id].take(), plan.jobs[id].name.clone())
        };
        let take_q = |built: &mut [Option<MetalPipeline>], ids: [usize; NUM_QUANT_SLOTS], label: &'static str| -> QuantPsos {
            QuantPsos(std::array::from_fn(|i| built[ids[i]].take()), label)
        };
        fn take_arr<const N: usize>(
            built: &mut [Option<MetalPipeline>],
            ids: [usize; N],
            label: &'static str,
        ) -> OptPsoArr<N> {
            OptPsoArr(std::array::from_fn(|i| built[ids[i]].take()), label)
        }

        let pso = Pipelines {
            embed_lookup: take_one(&mut built, id_embed_lookup),
            matvec: take_one(&mut built, id_matvec),
            rmsnorm: take_one(&mut built, id_rmsnorm),
            rmsnorm_heads: take_one(&mut built, id_rmsnorm_heads),
            rope_neox: take_one(&mut built, id_rope_neox),
            flash_attn_f16: take_one(&mut built, id_flash_attn_f16),
            lfm_shortconv: take_one(&mut built, id_lfm_shortconv),
            lfm_shortconv_f16: take_one(&mut built, id_lfm_shortconv_f16),
            gdn_conv1d_silu: take_one(&mut built, id_gdn_conv1d_silu),
            gdn_beta_gate: take_one(&mut built, id_gdn_beta_gate),
            gdn_step: take_one(&mut built, id_gdn_step),
            gdn_l2norm_qk: take_one(&mut built, id_gdn_l2norm_qk),
            gdn_prefill_4sg: take_one(&mut built, id_gdn_prefill_4sg),
            gdn_out_norm: take_one(&mut built, id_gdn_out_norm),
            gdn_out_norm_f16: take_one(&mut built, id_gdn_out_norm_f16),
            split_moe_tiles: take_one(&mut built, id_split_moe_tiles),
            split_gu_q2: take_one(&mut built, id_split_gu_q2),
            split_down_q2: take_one(&mut built, id_split_down_q2),
            split_gate_up: take_one(&mut built, id_split_gate_up),
            split_down: take_one(&mut built, id_split_down),
            router_topk: take_one(&mut built, id_router_topk),
            moe_gate_up_act: take_one(&mut built, id_moe_gate_up_act),
            moe_down_reduce: take_one(&mut built, id_moe_down_reduce),
            moe_build_tiles: take_one(&mut built, id_moe_build_tiles),
            moe_gather_x_half: take_one(&mut built, id_moe_gather_x_half),
            moe_gather_h2h: take_one(&mut built, id_moe_gather_h2h),
            moe_reduce_slots: take_one(&mut built, id_moe_reduce_slots),
            elem_op: take_one(&mut built, id_elem_op),
            mul_sigmoid_f16: take_one(&mut built, id_mul_sigmoid_f16),
            mul_weight_scalar: take_one(&mut built, id_mul_weight_scalar),
            copy_f32: take_one(&mut built, id_copy_f32),
            f32_to_f16: take_one(&mut built, id_f32_to_f16),
            argmax_s1: take_one(&mut built, id_argmax_s1),
            argmax_s2: take_one(&mut built, id_argmax_s2),
            softcap_f32: take_one(&mut built, id_softcap_f32),
            apply_repeat_penalty: take_one(&mut built, id_apply_repeat_penalty),
            sample_prep: take_one(&mut built, id_sample_prep),
            sample_collect: take_one(&mut built, id_sample_collect),
            sample_draw: take_one(&mut built, id_sample_draw),
            mv4sg: take_q(&mut built, id_mv4sg, "id_mv4sg"),
            mv1sg: take_q(&mut built, id_mv1sg, "id_mv1sg"),
            dense_gu: take_q(&mut built, id_dense_gu, "id_dense_gu"),
            moe_gu: take_q(&mut built, id_moe_gu, "id_moe_gu"),
            moe_down: take_q(&mut built, id_moe_down, "id_moe_down"),
            qkv_proj: take_q(&mut built, id_qkv_proj, "id_qkv_proj"),
            post_qkv_fused: take_one(&mut built, id_post_qkv_fused),
            gemma_input_gate: take_one(&mut built, id_gemma_input_gate),
            gemma4_ffn_epilogue: take_one(&mut built, id_gemma4_ffn_epilogue),
            gemma4_post_attn_norms: take_one(&mut built, id_gemma4_post_attn_norms),
            fdec_split: take_arr(&mut built, id_fdec_split, "id_fdec_split"),
            fdec_reduce: take_arr(&mut built, id_fdec_reduce, "id_fdec_reduce"),
            mv4sg_4r_q4_0: take_one(&mut built, id_mv4sg_4r_q4_0),
            qkv_4r_q4_0: take_one(&mut built, id_qkv_4r_q4_0),
            dense_gu_4r_q4_0: take_one(&mut built, id_dense_gu_4r_q4_0),
            mv4sg_4r_q4_k: take_one(&mut built, id_mv4sg_4r_q4_k),
            mv4sg_4r_q8_0: take_one(&mut built, id_mv4sg_4r_q8_0),
            mv4sg_4r_q8_0_h: take_one(&mut built, id_mv4sg_4r_q8_0_h),
            mm_small_t_q8_0_h: take_arr(&mut built, id_mm_small_t_q8_0_h, "id_mm_small_t_q8_0_h"),
            qkv_4r_q8_0: take_one(&mut built, id_qkv_4r_q8_0),
            dense_gu_4r_q8_0: take_one(&mut built, id_dense_gu_4r_q8_0),
            dense_act_f16: take_one(&mut built, id_dense_act_f16),
            mv4sg_4r_f32: take_one(&mut built, id_mv4sg_4r_f32),
            shexp_gate_add: take_one(&mut built, id_shexp_gate_add),
            hc_init: take_one(&mut built, id_hc_init),
            hc_group_rmsnorm: take_one(&mut built, id_hc_group_rmsnorm),
            hc_down_epilogue: take_one(&mut built, id_hc_down_epilogue),
            hc_gate_mean: take_one(&mut built, id_hc_gate_mean),
            hc_combine: take_one(&mut built, id_hc_combine),
            ple_hash: take_one(&mut built, id_ple_hash),
            ple_gather: take_one(&mut built, id_ple_gather),
            ple_gate_and_norm: take_one(&mut built, id_ple_gate_and_norm),
            ple_dilated_conv_add: take_one(&mut built, id_ple_dilated_conv_add),
            qsa_k_store: take_one(&mut built, id_qsa_k_store),
            qsa_k_pool: take_one(&mut built, id_qsa_k_pool),
            qsa_q_norm_rope: take_one(&mut built, id_qsa_q_norm_rope),
            qsa_score_blocks: take_one(&mut built, id_qsa_score_blocks),
            qsa_select_top_blocks: take_one(&mut built, id_qsa_select_top_blocks),
            qsa_sparse_attn_f16: take_one(&mut built, id_qsa_sparse_attn_f16),
            hc_combine_norm: take_one(&mut built, id_hc_combine_norm),
            hc_down_fused_q4_k: take_one(&mut built, id_hc_down_fused_q4_k),
            hc_down_fused_q6_k: take_one(&mut built, id_hc_down_fused_q6_k),
            hc_up_gate_mean_q4_k: take_one(&mut built, id_hc_up_gate_mean_q4_k),
            router_topk_shexp: take_one(&mut built, id_router_topk_shexp),
            moe_gu_shexp_q4_k: take_one(&mut built, id_moe_gu_shexp_q4_k),
            moe_down_shexp_q4_k: take_one(&mut built, id_moe_down_shexp_q4_k),
            moe_down_shexp_q6_k: take_one(&mut built, id_moe_down_shexp_q6_k),
            gdn_step_ba: take_one(&mut built, id_gdn_step_ba),
            hc_down_epilogue_f16: take_one(&mut built, id_hc_down_epilogue_f16),
            mtp_eh_prep: take_one(&mut built, id_mtp_eh_prep),
            ple_hash_snap: take_one(&mut built, id_ple_hash_snap),
            ple_dilated_conv_add_snap: take_one(&mut built, id_ple_dilated_conv_add_snap),
            gdn_conv1d_silu_snap: take_one(&mut built, id_gdn_conv1d_silu_snap),
            gdn_prefill_4sg_snap: take_one(&mut built, id_gdn_prefill_4sg_snap),
            mm_small_t_q4_k: take_arr(&mut built, id_mm_small_t_q4_k, "id_mm_small_t_q4_k"),
            mm_small_t_q6_k: take_arr(&mut built, id_mm_small_t_q6_k, "id_mm_small_t_q6_k"),
            mm_ks_q4_k: take_arr(&mut built, id_mm_ks_q4_k, "id_mm_ks_q4_k"),
            mm_ks_q6_k: take_arr(&mut built, id_mm_ks_q6_k, "id_mm_ks_q6_k"),
            hc_down_t_q4_k: take_arr(&mut built, id_hc_down_t_q4_k, "id_hc_down_t_q4_k"),
            hc_down_t_q6_k: take_arr(&mut built, id_hc_down_t_q6_k, "id_hc_down_t_q6_k"),
            hc_up_gm_t_q4_k: take_arr(&mut built, id_hc_up_gm_t_q4_k, "id_hc_up_gm_t_q4_k"),
            mm_t8_q4_k: take_one(&mut built, id_mm_t8_q4_k),
            router_mm_shexp_t1_f32: take_one(&mut built, id_router_mm_shexp_t1_f32),
            router_mm_shexp_t2_f32: take_one(&mut built, id_router_mm_shexp_t2_f32),
            router_topk_t1_fast: take_one(&mut built, id_router_topk_t1_fast),
            router_topk_t2_dedup: take_one(&mut built, id_router_topk_t2_dedup),
            moe_gu_shexp_t2_q4_k: take_one(&mut built, id_moe_gu_shexp_t2_q4_k),
            moe_down_shexp_t2_q4_k: take_one(&mut built, id_moe_down_shexp_t2_q4_k),
            moe_down_shexp_t2_q6_k: take_one(&mut built, id_moe_down_shexp_t2_q6_k),
            gdn_4sg_ba_snap: take_one(&mut built, id_gdn_4sg_ba_snap),
            gdn_4sg_ba: take_one(&mut built, id_gdn_4sg_ba),
            gdn_qkvzba_q4_k: take_arr(&mut built, id_gdn_qkvzba_q4_k, "id_gdn_qkvzba_q4_k"),
            gdn_qkvzba_q6_k: take_arr(&mut built, id_gdn_qkvzba_q6_k, "id_gdn_qkvzba_q6_k"),
            attn_qkvk: take_arr(&mut built, id_attn_qkvk, "id_attn_qkvk"),
            hc_group_rmsnorm_f16: take_one(&mut built, id_hc_group_rmsnorm_f16),
            hc_combine_norm_f16: take_one(&mut built, id_hc_combine_norm_f16),
            hc_gate_mean_f16: take_one(&mut built, id_hc_gate_mean_f16),
            qsa_sparse_split_256: take_one(&mut built, id_qsa_sparse_split_256),
            mm_small_t_q8_0: take_arr(&mut built, id_mm_small_t_q8_0, "id_mm_small_t_q8_0"),
            mm_ks_q8_0: take_arr(&mut built, id_mm_ks_q8_0, "id_mm_ks_q8_0"),
            router_topk_512_fast: take_one(&mut built, id_router_topk_512_fast),
            moe_gu_shexp_q8_0: take_one(&mut built, id_moe_gu_shexp_q8_0),
            moe_down_shexp_q8_0: take_one(&mut built, id_moe_down_shexp_q8_0),
            moe_gu_shexp_q5k_q8: take_one(&mut built, id_moe_gu_shexp_q5k_q8),
            moe_down_shexp_q6k_q8: take_one(&mut built, id_moe_down_shexp_q6k_q8),
            moe_gu_shexp_t2_q5k_q8: take_one(&mut built, id_moe_gu_shexp_t2_q5k_q8),
            moe_down_shexp_t2_q6k_q8: take_one(&mut built, id_moe_down_shexp_t2_q6k_q8),
            gdn_qkvzba_split_q8_0: take_arr(&mut built, id_gdn_qkvzba_split_q8_0, "id_gdn_qkvzba_split_q8_0"),
            gdn_qkvzba_t1_q8_q5k: take_one(&mut built, id_gdn_qkvzba_t1_q8_q5k),
            moe_gu_shexp_q8_0_h: take_one(&mut built, id_moe_gu_shexp_q8_0_h),
            qsa_dedup_t2: take_one(&mut built, id_qsa_dedup_t2),
            qsa_sparse_split_t2_256: take_one(&mut built, id_qsa_sparse_split_t2_256),
            sample_hist: take_one(&mut built, id_sample_hist),
            sample_cutoff: take_one(&mut built, id_sample_cutoff),
            moe_down_shexp_q8_0_h: take_one(&mut built, id_moe_down_shexp_q8_0_h),
            post_qkv_fused_q8: take_one(&mut built, id_post_qkv_fused_q8),
            fdec_split_q8: take_arr(&mut built, id_fdec_split_q8, "id_fdec_split_q8"),
            qsa_sparse_split_q8_256: take_one(&mut built, id_qsa_sparse_split_q8_256),
            qsa_sparse_split_t2_q8_256: take_one(&mut built, id_qsa_sparse_split_t2_q8_256),
            flash_attn_q8: take_one(&mut built, id_flash_attn_q8),
            qsa_sparse_attn_q8: take_one(&mut built, id_qsa_sparse_attn_q8),
            fdec_split_qpg2_128: take_one(&mut built, id_fdec_split_qpg2_128),
            fdec_split_qpg4_128: take_one(&mut built, id_fdec_split_qpg4_128),
            fdec_reduce_t2_256: take_one(&mut built, id_fdec_reduce_t2_256),
            rope_norm_pos: take_one(&mut built, id_rope_norm_pos),
            bidir_kv_store_f16: take_one(&mut built, id_bidir_kv_store_f16),
            bidir_attn_f16: take_one(&mut built, id_bidir_attn_f16),
            gather_rows_f32: take_one(&mut built, id_gather_rows_f32),
        };

        let m4 = match m4_status {
            Some(Ok(())) => Some(M4Pipelines {
                mm_dh_32x64x32: take_one(&mut built, id_m4_mm_dh_32x64x32),
                mm_dh32_2sg: take_q(&mut built, id_m4_mm_dh32_2sg, "id_m4_mm_dh32_2sg"),
                mm_dh64_2sg_db: take_q(&mut built, id_m4_mm_dh64_2sg_db, "id_m4_mm_dh64_2sg_db"),
                mm_dh16_2sg_q8_0: take_one(&mut built, id_m4_mm_dh16_2sg_q8_0),
                mm_dh128_db: take_q(&mut built, id_m4_mm_dh128_db, "id_m4_mm_dh128_db"),
                moe_gu_act_m4: take_one(&mut built, id_m4_moe_gu_act_m4),
                moe_down_m4: take_one(&mut built, id_m4_moe_down_m4),
                moe_down_m4_q: take_q(&mut built, id_m4_moe_down_m4_q, "id_m4_moe_down_m4_q"),
                moe_gu_1ct_32x32: take_q(&mut built, id_m4_moe_gu_1ct_32x32, "id_m4_moe_gu_1ct_32x32"),
                moe_down_db_32x32: take_q(&mut built, id_m4_moe_down_db_32x32, "id_m4_moe_down_db_32x32"),
                moe_gu_1ct_32x16: take_q(&mut built, id_m4_moe_gu_1ct_32x16, "id_m4_moe_gu_1ct_32x16"),
                moe_down_db_32x16: take_q(&mut built, id_m4_moe_down_db_32x16, "id_m4_moe_down_db_32x16"),
                moe_gu_1ct_32x64: take_q(&mut built, id_m4_moe_gu_1ct_32x64, "id_m4_moe_gu_1ct_32x64"),
                moe_down_db_32x64: take_q(&mut built, id_m4_moe_down_db_32x64, "id_m4_moe_down_db_32x64"),
                moe_gu_1ct_k64_32x16: take_q(&mut built, id_m4_moe_gu_1ct_k64_32x16, "id_m4_moe_gu_1ct_k64_32x16"),
                moe_down_k64_32x16: take_q(&mut built, id_m4_moe_down_k64_32x16, "id_m4_moe_down_k64_32x16"),
                moe_gu_1ct_k64_32x32: take_q(&mut built, id_m4_moe_gu_1ct_k64_32x32, "id_m4_moe_gu_1ct_k64_32x32"),
                moe_down_k64_32x32: take_q(&mut built, id_m4_moe_down_k64_32x32, "id_m4_moe_down_k64_32x32"),
                moe_gu_1ct_k64_32x64: take_q(&mut built, id_m4_moe_gu_1ct_k64_32x64, "id_m4_moe_gu_1ct_k64_32x64"),
                moe_down_k64_32x64: take_q(&mut built, id_m4_moe_down_k64_32x64, "id_m4_moe_down_k64_32x64"),
                moe_gu_1ct_k64_32x128: take_q(&mut built, id_m4_moe_gu_1ct_k64_32x128, "id_m4_moe_gu_1ct_k64_32x128"),
                moe_down_k64_32x128: take_q(&mut built, id_m4_moe_down_k64_32x128, "id_m4_moe_down_k64_32x128"),
                flash_prefill_m4: take_one(&mut built, id_m4_flash_prefill),
                flash_prefill_m4_hd: take_arr(&mut built, id_m4_flash_hd, "id_m4_flash_hd"),
                flash_prefill_m4_q8_hd: take_arr(&mut built, id_m4_flash_q8_hd, "id_m4_flash_q8_hd"),
                gdn_chunk_wy_m4: take_one(&mut built, id_m4_gdn_wy),
                gdn_chunk_scan_m4: take_one(&mut built, id_m4_gdn_scan),
                flash_bidir_m4_128: take_one(&mut built, id_m4_flash_bidir_128),
            }),
            Some(Err(e)) => {
                eprintln!("[universal-m4] pipeline failed ({e}), using Metal 3.2");
                None
            }
            None => None,
        };

        let profile: u8 = std::env::var("NANOLLAMA_PROFILE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        // Detailed profiling replays ordinary unsplit expert tensors.
        let profile = if has_split { profile.min(1) } else { profile };
        if profile > 0 {
            eprintln!(
                "[universal-metal] init {} ({} layers, {} shards, {:.2} GB, {} active PSOs) on {} in {:.1} ms",
                arch_str,
                n_layer,
                n_shards,
                gguf.total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                n_active_psos,
                device.name,
                t_init.elapsed().as_secs_f64() * 1e3,
            );
        }
        let bidir_attn_temp_scale = meta_f("attention.temperature_scale").unwrap_or(0.0);
        let bidir_orig_ctx = meta_u("rope.scaling.original_context_length").unwrap_or(train_ctx_len);
        let bidir_inv_freqs = if has_bidir {
            let half_r = rope_dim_full / 2;
            let inv_f: Vec<f32> = if gguf.meta_str(&format!("{arch_str}.rope.scaling.type")) == Some("yarn") {
                let factor = meta_f("rope.scaling.factor").unwrap_or(1.0) as f64;
                let beta_fast = meta_f("rope.scaling.yarn_beta_fast").unwrap_or(32.0) as f64;
                let beta_slow = meta_f("rope.scaling.yarn_beta_slow").unwrap_or(1.0) as f64;
                crate::decision::compute_yarn_inv_freqs(
                    rope_dim_full,
                    rope_theta as f64,
                    factor,
                    bidir_orig_ctx,
                    beta_fast,
                    beta_slow,
                )
            } else {
                (0..half_r)
                    .map(|i| (1.0f64 / (rope_theta as f64).powf((2 * i) as f64 / rope_dim_full as f64)) as f32)
                    .collect()
            };
            Some(device.new_buffer_from_slice(&inv_f)?)
        } else {
            None
        };

        let cfg = ModelConfig {
            arch: arch_str,
            name,
            vocab_size,
            n_embd,
            n_layer,
            n_head,
            n_head_kv: default_n_head_kv,
            head_dim: head_dim_full,
            ffn_dim,
            max_seq_len,
            train_ctx_len,
            rms_eps,
            rope_theta,
            rope_dim: rope_dim_full,
            rope_style: if arch == ArchKind::Mistral3 {
                RopeStyle::Norm
            } else {
                RopeStyle::Neox
            },
            activation: if arch == ArchKind::Gemma4 {
                Activation::GeLU
            } else {
                Activation::SiLU
            },
            embd_scale,
            attn_softcap: None,
            final_softcap: if final_softcap > 0.0 {
                Some(final_softcap)
            } else {
                None
            },
            kv_quant: eff_kv_quant,
        };

        let engine = Self {
            device,
            queue,
            pso,
            m4,
            weight_bufs,
            _residency: residency,
            arch,
            kv_quant: eff_kv_quant,
            n_embd,
            vocab_size,
            rms_eps,
            embd_scale,
            final_softcap,
            token_embd,
            output_norm,
            output_weight,
            layers,
            kv_meta,
            n_lfm_conv_layers,
            lfm_l_cache,
            n_gdn_layers,
            gdn_conv_dim,
            gdn_d_conv,
            gdn_d_inner,
            gdn_num_v_heads,
            gdn_s_v,
            max_q_proj_dim,
            max_kv_dim,
            max_attn_out_dim,
            max_dense_ffn,
            max_moe_k_ff,
            max_n_expert,
            max_k_used,
            gemma_inputs,
            has_gemma4_aux,
            has_qwen_shexp,
            has_sep_attn_gate,
            hc_mult,
            hc_low_rank,
            hc_head,
            ple_cfg,
            n_qsa_layers,
            qsa_idx_dim,
            qsa_n_idx_h,
            qsa_kpool,
            qsa_top_blocks,
            mtp,
            mtp_k_default,
            greedy_k: None,
            fused_shexp_max_t,
            prefill_chunk,
            profile,
            is_causal,
            bidir_inv_freqs,
            bidir_attn_temp_scale,
            bidir_orig_ctx,
        };

        Ok((engine, cfg))
    }

    pub fn new_state(&self, cfg: &ModelConfig) -> Result<UniversalMetalState, String> {
        let max_seq_len = cfg.max_seq_len;
        let is_q8_kv = self.kv_quant == KvQuant::Q8_0;
        let mut kv_layer_offs = Vec::with_capacity(self.kv_meta.len());
        let mut kv_layer_caps = Vec::with_capacity(self.kv_meta.len());
        let mut kv_units = 0u64; // elements (F16) or block_q8_0 blocks (Q8_0)
        let chunk_headroom = self.prefill_chunk.min(max_seq_len);
        for m in &self.kv_meta {
            kv_layer_offs.push(kv_units);
            // Add prefill_chunk headroom to SWA ring buffer so batched prefill never clobbers unread keys!
            let cap = if m.is_swa && m.n_swa > 0 {
                (m.n_swa + chunk_headroom).min(max_seq_len)
            } else {
                max_seq_len
            };
            kv_layer_caps.push(cap);
            let elems = (cap as u64) * (m.n_head_kv as u64) * (m.head_dim as u64);
            kv_units += if is_q8_kv { elems / 32 } else { elems };
        }
        let kv_unit_bytes = if is_q8_kv { 34usize } else { 2usize };
        let kv_bytes_each = (kv_units as usize).max(8) * kv_unit_bytes;
        let k_cache = self.device.new_buffer_private(kv_bytes_each)?;
        let v_cache = self.device.new_buffer_private(kv_bytes_each)?;
        let kv_total_bytes = kv_bytes_each * 2;

        // Recurrent state buffers (ShortConv or GDN)
        let mut recurrent_bytes = 0usize;
        let conv_state = if self.n_lfm_conv_layers > 0 {
            let bytes = self.n_lfm_conv_layers * (self.lfm_l_cache - 1) * self.n_embd * 4;
            recurrent_bytes += bytes;
            Some(self.device.new_buffer_private(bytes)?)
        } else if self.n_gdn_layers > 0 {
            let bytes = self.n_gdn_layers * (self.gdn_d_conv - 1) * self.gdn_conv_dim * 4;
            recurrent_bytes += bytes;
            Some(self.device.new_buffer_private(bytes)?)
        } else {
            None
        };
        let ssm_state = if self.n_gdn_layers > 0 {
            let bytes = self.n_gdn_layers * self.gdn_num_v_heads * self.gdn_s_v * self.gdn_s_v * 4;
            recurrent_bytes += bytes;
            Some(self.device.new_buffer_private(bytes)?)
        } else {
            None
        };
        let (ple_prev_buf, ple_conv_state) = if let Some(ref pcfg) = self.ple_cfg {
            let hist = (pcfg.conv_kernel.saturating_sub(1)) * pcfg.ngram_size;
            let hc_dim = self.hc_mult * self.n_embd;
            let c_bytes = (hist * hc_dim * 4).max(16);
            recurrent_bytes += 16 + c_bytes;
            (
                Some(self.device.new_buffer_private(16)?),
                Some(self.device.new_buffer_private(c_bytes)?),
            )
        } else {
            (None, None)
        };
        let (qsa_k_raw_cache, qsa_k_pool_cache) = if self.n_qsa_layers > 0 && self.qsa_kpool > 0 {
            let raw_bytes = self.n_qsa_layers * max_seq_len * self.qsa_idx_dim * 2;
            let max_blocks = (max_seq_len / self.qsa_kpool).max(1);
            let pool_bytes = self.n_qsa_layers * max_blocks * self.qsa_idx_dim * 2;
            recurrent_bytes += raw_bytes + pool_bytes;
            (
                Some(self.device.new_buffer_private(raw_bytes.max(16))?),
                Some(self.device.new_buffer_private(pool_bytes.max(16))?),
            )
        } else {
            (None, None)
        };

        let mtp_pending_h = if self.mtp.is_some() {
            let bytes = self.hc_mult * self.n_embd * 4;
            recurrent_bytes += bytes;
            Some(self.device.new_buffer_private(bytes)?)
        } else {
            None
        };

        let init_cap = 1usize;
        // 2 ping-pong slots of `self.prefill_chunk` tokens for zero-bubble async chunked prefill
        let tokens_buf = self.device.new_buffer_shared(2 * self.prefill_chunk * 4)?;
        let logits_buf = self.device.new_buffer_shared(self.vocab_size * 4)?;
        let hidden_buf = self.device.new_buffer_shared(self.n_embd * 4)?;
        let argmax_blocks = (self.vocab_size + 1023) / 1024;
        let argmax_vals = self.device.new_buffer_private(16 * argmax_blocks * 4)?;
        let argmax_idxs = self.device.new_buffer_private(16 * argmax_blocks * 4)?;
        let argmax_out = self.device.new_buffer_shared(4 * 4)?;
        let recent_ring = self.device.new_buffer_shared(68 * 4)?;
        unsafe {
            recent_ring.as_mut_slice::<u32>(68).fill(0);
        }
        let sample_meta = self.device.new_buffer_private(4 * 4)?;
        let sample_hist = self.device.new_buffer_shared(16 * 128 * 4)?;
        unsafe {
            sample_hist.as_mut_slice::<u32>(16 * 128).fill(0);
        }
        let sample_cands_id = self.device.new_buffer_private(1024 * 4)?;
        let sample_cands_val = self.device.new_buffer_private(1024 * 4)?;

        let mut st = UniversalMetalState {
            image_rows: None,
            max_seq_len,
            batch_cap: 0,
            needs_clear: true,
            k_cache,
            v_cache,
            kv_layer_offs,
            kv_layer_caps,
            kv_total_bytes,
            conv_state,
            ssm_state,
            ple_prev_buf,
            ple_conv_state,
            qsa_k_raw_cache,
            qsa_k_pool_cache,
            recurrent_bytes,
            x: self.device.new_buffer_private(16)?,
            xb: self.device.new_buffer_private(16)?,
            xb2: self.device.new_buffer_private(16)?,
            gemma_rows: None,
            aux_x: None,
            xb_router: None,
            xb_moe: None,
            q_buf: self.device.new_buffer_private(16)?,
            k_buf: self.device.new_buffer_private(16)?,
            v_buf: self.device.new_buffer_private(16)?,
            attn_gate_buf: None,
            attn_out: self.device.new_buffer_private(16)?,
            attn_part_o: self.device.new_buffer_private(2 * self.max_attn_out_dim * 32 * 4)?,
            attn_part_ml: self.device.new_buffer_private(2 * 128 * 32 * 2 * 4)?,
            hb: None,
            hb2: None,
            moe_h: None,
            router_logits: None,
            exp_ids: None,
            exp_ws: None,
            moe_t2_plan: if self.max_moe_k_ff > 0 {
                Some(self.device.new_buffer_private(512)?)
            } else {
                None
            },
            res_hc: None,
            hc_xn: None,
            hc_lo_inj: None,
            hc_lo: None,
            hc_inject: None,
            hc_gate: None,
            ple_row_ids: None,
            ple_emb: None,
            ple_key: None,
            ple_val: None,
            ple_gated: None,
            ple_normed: None,
            qsa_k_raw_buf: None,
            qsa_q_buf: None,
            qsa_scores: None,
            qsa_top_blocks: None,
            qsa_t2_plan: if self.n_qsa_layers > 0 {
                Some(self.device.new_buffer_private(1040)?)
            } else {
                None
            },
            x_half: self.device.new_buffer_private(16)?,
            moe_x_half: None,
            moe_g_buf: None,
            moe_u_buf: None,
            moe_act_half: None,
            moe_y_slots: None,
            moe_tiles: None,
            moe_hids: None,
            moe_n_tiles: None,
            moe_ind_gu: None,
            moe_ind_down: None,
            shexp_gate: None,
            sc_bcx: None,
            gdn_qkv: None,
            gdn_qkv_silu: None,
            gdn_z: None,
            gdn_out: None,
            gdn_ba: None,
            gdn_beta: None,
            gdn_gate: None,
            gdn_qk_half: None,
            gdn_w_half: None,
            gdn_u_half: None,
            gdn_pqk_half: None,
            tokens_buf,
            logits_buf,
            hidden_buf,
            argmax_vals,
            argmax_idxs,
            argmax_out,
            recent_ring,
            sample_meta,
            sample_hist,
            sample_cands_id,
            sample_cands_val,
            spec_logits_buf: None,
            spec_argmax_out: None,
            spec_meta: None,
            spec_cands_id: None,
            spec_cands_val: None,
            mtp_pending_h,
            mtp_eh_in: None,
            mtp_verify_h: if self.mtp.is_some() {
                Some(self.device.new_buffer_private(8 * self.hc_mult * self.n_embd * 4)?)
            } else {
                None
            },
            mtp_draft_toks: if self.mtp.is_some() {
                Some(self.device.new_buffer_shared(8 * 4)?)
            } else {
                None
            },
            mtp_catchup_toks: if self.mtp.is_some() {
                Some(self.device.new_buffer_shared(8 * 4)?)
            } else {
                None
            },
            mtp_verify_argmax: if self.mtp.is_some() {
                Some(self.device.new_buffer_shared(8 * 4)?)
            } else {
                None
            },
            mtp_draft_meta: None,
            mtp_draft_cands_id: None,
            mtp_draft_cands_val: None,
            mtp_snap: None,
            mtp_reconcile: None,
            checkpoints: [None, None, None],
            bidir_scratch: None,
            scratch_total_bytes: 0,
        };
        self.ensure_batch_cap(&mut st, init_cap)?;
        Ok(st)
    }

    fn ensure_batch_cap(&self, st: &mut UniversalMetalState, need: usize) -> Result<(), String> {
        if need <= st.batch_cap {
            return Ok(());
        }
        let cap = need.next_power_of_two().min(self.prefill_chunk);
        let mut tot = st.tokens_buf.len()
            + st.logits_buf.len()
            + st.hidden_buf.len()
            + st.argmax_vals.len()
            + st.argmax_idxs.len()
            + st.argmax_out.len();

        let alloc = |bytes: usize, tot: &mut usize| -> Result<MetalBuffer, String> {
            let b = bytes.max(16);
            *tot += b;
            self.device.new_buffer_private(b)
        };

        if let Some(g) = &self.gemma_inputs {
            let bytes = cap * g.table.cols * 4;
            st.gemma_rows = Some((alloc(bytes, &mut tot)?, alloc(bytes, &mut tot)?));
        }
        st.x = alloc(cap * self.n_embd * 4, &mut tot)?;
        st.xb = alloc(cap * self.n_embd * 4, &mut tot)?;
        st.xb2 = alloc(cap * self.n_embd * 4, &mut tot)?;
        st.aux_x = if self.has_gemma4_aux {
            Some(alloc(cap * self.n_embd * 4, &mut tot)?)
        } else {
            None
        };
        if self.has_gemma4_aux {
            st.xb_router = Some(alloc(cap * self.n_embd * 4, &mut tot)?);
            st.xb_moe = Some(alloc(cap * self.n_embd * 4, &mut tot)?);
        } else {
            st.xb_router = None;
            st.xb_moe = None;
        }
        st.q_buf = alloc(cap * self.max_q_proj_dim * 4, &mut tot)?;
        st.k_buf = alloc(cap * self.max_kv_dim * 4, &mut tot)?;
        st.v_buf = alloc(cap * self.max_kv_dim * 4, &mut tot)?;
        st.attn_gate_buf = if self.has_sep_attn_gate {
            Some(alloc(cap * self.max_attn_out_dim * 4, &mut tot)?)
        } else {
            None
        };
        st.attn_out = alloc(cap * self.max_attn_out_dim * 4, &mut tot)?;
        let hc_dim = self.hc_mult * self.n_embd;
        let max_mm_k = self
            .n_embd
            .max(self.max_attn_out_dim)
            .max(self.max_dense_ffn)
            .max(self.gdn_d_inner)
            .max(if self.mtp.is_some() { 2 * hc_dim } else { hc_dim });
        st.x_half = alloc(cap * max_mm_k * 2, &mut tot)?;
        if self.mtp.is_some() {
            st.mtp_eh_in = Some(alloc(cap * hc_dim * 2 * 4, &mut tot)?);
        }
        if self.hc_mult > 1 {
            st.res_hc = Some(alloc(cap * hc_dim * 4, &mut tot)?);
            st.hc_xn = Some(alloc(cap * hc_dim * 4, &mut tot)?);
            st.hc_lo_inj = Some(alloc(cap * (self.hc_low_rank + self.hc_mult) * 4, &mut tot)?);
            st.hc_lo = Some(alloc(cap * self.hc_low_rank * 4, &mut tot)?);
            st.hc_inject = Some(alloc(cap * self.hc_mult * 4, &mut tot)?);
            st.hc_gate = Some(alloc(cap * hc_dim * 4, &mut tot)?);
        }
        if let Some(ref pcfg) = self.ple_cfg {
            let ple_dim = pcfg.n_heads * pcfg.head_dim;
            st.ple_row_ids = Some(alloc(cap * pcfg.n_heads * 4, &mut tot)?);
            st.ple_emb = Some(alloc(cap * ple_dim * 4, &mut tot)?);
            st.ple_key = Some(alloc(cap * hc_dim * 4, &mut tot)?);
            st.ple_val = Some(alloc(cap * self.n_embd * 4, &mut tot)?);
            st.ple_gated = Some(alloc(cap * hc_dim * 4, &mut tot)?);
            st.ple_normed = Some(alloc(cap * hc_dim * 4, &mut tot)?);
        }
        if self.n_qsa_layers > 0 && self.qsa_kpool > 0 {
            let max_blocks = (st.max_seq_len / self.qsa_kpool).max(1);
            st.qsa_k_raw_buf = Some(alloc(cap * self.qsa_idx_dim * 4, &mut tot)?);
            st.qsa_q_buf = Some(alloc(cap * self.qsa_n_idx_h * self.qsa_idx_dim * 4, &mut tot)?);
            st.qsa_scores = Some(alloc(cap * max_blocks * 4, &mut tot)?);
            st.qsa_top_blocks = Some(alloc(cap * self.qsa_top_blocks.max(1) * 4, &mut tot)?);
        }

        if self.max_dense_ffn > 0 {
            st.hb = Some(alloc(cap * self.max_dense_ffn * 4, &mut tot)?);
            st.hb2 = Some(alloc(cap * self.max_dense_ffn * 4, &mut tot)?);
        }
        if self.max_moe_k_ff > 0 {
            st.moe_h = Some(alloc(cap * self.max_moe_k_ff * 4, &mut tot)?);
            st.router_logits = Some(alloc(cap * self.max_n_expert * 4, &mut tot)?);
            st.exp_ids = Some(alloc(cap * self.max_k_used * 4, &mut tot)?);
            st.exp_ws = Some(alloc(cap * self.max_k_used * 4, &mut tot)?);
            if self.m4.is_some() && cap > 1 {
                let total_slots = cap * self.max_k_used;
                let max_tiles = self.max_n_expert + (total_slots / 16) + 16;
                st.moe_x_half = Some(alloc(total_slots * self.n_embd * 2, &mut tot)?);
                st.moe_g_buf = Some(alloc(cap * self.max_moe_k_ff * 4, &mut tot)?);
                st.moe_u_buf = Some(alloc(cap * self.max_moe_k_ff * 4, &mut tot)?);
                st.moe_act_half = Some(alloc(cap * self.max_moe_k_ff * 2, &mut tot)?);
                st.moe_y_slots = Some(alloc(total_slots * self.n_embd * 2, &mut tot)?);
                st.moe_tiles = Some(alloc(max_tiles * 16, &mut tot)?);
                st.moe_hids = Some(alloc(total_slots * 4, &mut tot)?);
                st.moe_n_tiles = Some(alloc(16, &mut tot)?);
                st.moe_ind_gu = Some(alloc(16, &mut tot)?);
                st.moe_ind_down = Some(alloc(16, &mut tot)?);
            }
        }
        if self.has_qwen_shexp {
            st.shexp_gate = Some(alloc(cap * 4, &mut tot)?);
        }
        if self.n_lfm_conv_layers > 0 {
            st.sc_bcx = Some(alloc(cap * 3 * self.n_embd * 4, &mut tot)?);
        }
        if self.n_gdn_layers > 0 {
            st.gdn_qkv = Some(alloc(cap * self.gdn_conv_dim * 4, &mut tot)?);
            st.gdn_qkv_silu = Some(alloc(cap * self.gdn_conv_dim * 4, &mut tot)?);
            st.gdn_z = Some(alloc(cap * self.gdn_d_inner * 4, &mut tot)?);
            st.gdn_out = Some(alloc(cap * self.gdn_d_inner * 4, &mut tot)?);
            st.gdn_ba = Some(alloc(cap * 2 * self.gdn_num_v_heads * 4, &mut tot)?);
            st.gdn_beta = Some(alloc(cap * self.gdn_num_v_heads * 4, &mut tot)?);
            st.gdn_gate = Some(alloc(cap * self.gdn_num_v_heads * 4, &mut tot)?);
            st.gdn_qk_half = Some(alloc(cap * self.gdn_conv_dim * 2, &mut tot)?);
            if self.m4.is_some() && cap > 1 {
                let n_chunks = (cap + 31) / 32;
                st.gdn_w_half = Some(alloc(cap * self.gdn_d_inner * 2, &mut tot)?);
                st.gdn_u_half = Some(alloc(cap * self.gdn_d_inner * 2, &mut tot)?);
                st.gdn_pqk_half = Some(alloc(n_chunks * self.gdn_num_v_heads * 32 * 32 * 2, &mut tot)?);
            }
        }

        st.batch_cap = cap;
        st.scratch_total_bytes = tot;
        Ok(())
    }

    /// Shrink a large (`cap > 8`, >= 64 MB) prefill workspace back to a tiny SLC-hot `cap = 8`
    /// decode workspace so large MoE models never hold 1–2 GB of dead private prefill buffers
    /// during decode. Caller MUST guarantee zero GPU command buffers referencing `st` are in flight!
    pub fn release_prefill_scratch(&self, st: &mut UniversalMetalState) -> Result<(), String> {
        if !st.has_large_prefill_scratch() {
            return Ok(());
        }
        let target_cap = if self.supports_zero_cost_spec_verify() { 16 } else { 8 };
        st.batch_cap = 0;
        self.ensure_batch_cap(st, target_cap)
    }

    pub fn forward_single(
        &self,
        st: &mut UniversalMetalState,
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
        let cb = self.submit_chunk_inner(st, InputTokens::Host(&[token]), pos, mode)?;
        cb.wait_until_completed();
        if self.profile > 0 {
            let gpu_ms = cb.gpu_duration_ms();
            eprintln!(
                "[universal-prof] T=1 pos={pos} gpu={gpu_ms:.2} ms ({:.1} tok/s)",
                1e3 / gpu_ms.max(1e-3)
            );
        }
        if compute_logits {
            unsafe {
                let src = st.logits_buf.as_slice::<f32>(self.vocab_size);
                logits[..self.vocab_size].copy_from_slice(src);
            }
            Ok(Vec::new())
        } else {
            let mut h = vec![0.0f32; self.n_embd];
            unsafe {
                h.copy_from_slice(st.hidden_buf.as_slice::<f32>(self.n_embd));
            }
            Ok(h)
        }
    }

    pub fn prefill_batch(
        &self,
        st: &mut UniversalMetalState,
        logits: &mut [f32],
        tokens: &[u32],
        pos_start: usize,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("empty prefill tokens".into());
        }
        // Pre-allocate batch scratch UP FRONT so no private buffer reallocates while an async chunk is in flight!
        let max_chunk = tokens.len().min(self.prefill_chunk);
        self.ensure_batch_cap(st, max_chunk)?;

        let mut offset = 0usize;
        let mut slot = 0usize;
        let mut in_flight: [Option<OwnedMetalCmdBuf>; 2] = [None, None];
        let mut last_cb: Option<OwnedMetalCmdBuf> = None;
        while offset < tokens.len() {
            if let Some(old_cb) = in_flight[slot].take() {
                old_cb.wait_until_completed();
            }
            let chunk_len = (tokens.len() - offset).min(self.prefill_chunk);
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
            if is_last {
                last_cb = Some(cb);
            } else {
                in_flight[slot] = Some(cb);
                slot ^= 1;
            }
            offset += chunk_len;
        }
        if let Some(cb) = last_cb {
            cb.wait_until_completed();
            if self.profile > 0 {
                let gpu_ms = cb.gpu_duration_ms();
                eprintln!(
                    "[universal-prof] prefill_batch total={} gpu_last={gpu_ms:.2} ms",
                    tokens.len(),
                );
            }
        }
        unsafe {
            let src = st.logits_buf.as_slice::<f32>(self.vocab_size);
            logits[..self.vocab_size].copy_from_slice(src);
        }
        let _ = self.release_prefill_scratch(st);
        Ok(())
    }

    /// Seed the GPU-resident recent token ring buffer (`recent_ring[68]`) for on-GPU repeat penalty.
    /// Must only be called when no GPU command buffer reading `recent_ring` is in flight!
    pub fn seed_recent_ring(&self, st: &mut UniversalMetalState, tokens: &[u32]) {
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

    /// True if speculative verification rollback requires 0 bytes / 0 ms AND T=4..7 Metal 4 GEMM
    /// costs ~1x single-token decode bandwidth (Dense Gemma 4 31B; MoE models activate too many
    /// unique experts across T=5..7 tokens to beat single-token decode!).
    #[inline]
    pub fn supports_zero_cost_spec_verify(&self) -> bool {
        self.arch == ArchKind::Gemma4 && self.max_n_expert == 0
    }

    #[inline]
    fn kv_unit_bytes(&self) -> usize {
        if self.kv_quant == KvQuant::Q8_0 { 34 } else { 2 }
    }

    #[inline]
    fn kv_tok_bytes(&self, m: &KvLayerMeta) -> usize {
        if self.kv_quant == KvQuant::Q8_0 {
            m.n_head_kv * (m.head_dim / 32) * 34
        } else {
            m.n_head_kv * m.head_dim * 2
        }
    }

    /// Save recurrent states (`conv_state`, `ssm_state`) and SWA KV slices into checkpoint slot `slot` (system, turn, or document).
    /// Linear full-attention KV layers require ZERO bytes copied!
    pub fn save_checkpoint(&self, st: &mut UniversalMetalState, slot: usize) -> Result<(), String> {
        debug_assert!(slot < st.checkpoints.len());
        if let Some(rec) = st.mtp_reconcile.take() {
            self.flush_mtp_reconcile_sync(st, rec)?;
        }
        let unit_b = self.kv_unit_bytes();
        let swa_bytes: usize = self
            .kv_meta
            .iter()
            .enumerate()
            .filter(|(_, m)| m.is_swa)
            .map(|(l, m)| st.kv_layer_caps[l] * self.kv_tok_bytes(m))
            .sum();
        if st.conv_state.is_none()
            && st.ssm_state.is_none()
            && st.ple_prev_buf.is_none()
            && st.ple_conv_state.is_none()
            && st.mtp_pending_h.is_none()
            && swa_bytes == 0
        {
            return Ok(());
        }
        if st.checkpoints[slot].is_none() {
            let conv_state = match st.conv_state {
                Some(ref b) => Some(self.device.new_buffer_private(b.len())?),
                None => None,
            };
            let ssm_state = match st.ssm_state {
                Some(ref b) => Some(self.device.new_buffer_private(b.len())?),
                None => None,
            };
            let ple_prev_buf = match st.ple_prev_buf {
                Some(ref b) => Some(self.device.new_buffer_private(b.len())?),
                None => None,
            };
            let ple_conv_state = match st.ple_conv_state {
                Some(ref b) => Some(self.device.new_buffer_private(b.len())?),
                None => None,
            };
            let mtp_pending_h = match st.mtp_pending_h {
                Some(ref b) => Some(self.device.new_buffer_private(b.len())?),
                None => None,
            };
            let (swa_k, swa_v) = if swa_bytes > 0 {
                (
                    Some(self.device.new_buffer_private(swa_bytes)?),
                    Some(self.device.new_buffer_private(swa_bytes)?),
                )
            } else {
                (None, None)
            };
            st.checkpoints[slot] = Some(UniversalCheckpoint {
                conv_state,
                ssm_state,
                ple_prev_buf,
                ple_conv_state,
                mtp_pending_h,
                swa_k,
                swa_v,
            });
        }
        let ckpt = st.checkpoints[slot].as_ref().unwrap();
        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        let blit = cb.blit_encoder();
        if let (Some(ref src), Some(ref dst)) = (&st.conv_state, &ckpt.conv_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&st.ssm_state, &ckpt.ssm_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&st.ple_prev_buf, &ckpt.ple_prev_buf) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&st.ple_conv_state, &ckpt.ple_conv_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&st.mtp_pending_h, &ckpt.mtp_pending_h) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref dk), Some(ref dv)) = (&ckpt.swa_k, &ckpt.swa_v) {
            let mut dst_off = 0usize;
            for (l, m) in self.kv_meta.iter().enumerate() {
                if !m.is_swa {
                    continue;
                }
                let src_off = (st.kv_layer_offs[l] as usize) * unit_b;
                let sz = st.kv_layer_caps[l] * self.kv_tok_bytes(m);
                blit.copy_buffer(&st.k_cache, src_off, dk, dst_off, sz);
                blit.copy_buffer(&st.v_cache, src_off, dv, dst_off, sz);
                dst_off += sz;
            }
        }
        blit.end();
        cb.commit();
        Ok(())
    }

    /// Restore recurrent states and SWA KV slices from checkpoint slot `slot` (system, turn, or document).
    pub fn restore_checkpoint(&self, st: &mut UniversalMetalState, slot: usize) -> Result<(), String> {
        debug_assert!(slot < st.checkpoints.len());
        st.needs_clear = false;
        st.mtp_reconcile = None;
        let Some(ref ckpt) = st.checkpoints[slot] else {
            return Ok(());
        };
        let unit_b = self.kv_unit_bytes();
        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        let blit = cb.blit_encoder();
        if let (Some(ref src), Some(ref dst)) = (&ckpt.conv_state, &st.conv_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&ckpt.ssm_state, &st.ssm_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&ckpt.ple_prev_buf, &st.ple_prev_buf) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&ckpt.ple_conv_state, &st.ple_conv_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&ckpt.mtp_pending_h, &st.mtp_pending_h) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref sk), Some(ref sv)) = (&ckpt.swa_k, &ckpt.swa_v) {
            let mut src_off = 0usize;
            for (l, m) in self.kv_meta.iter().enumerate() {
                if !m.is_swa {
                    continue;
                }
                let dst_off = (st.kv_layer_offs[l] as usize) * unit_b;
                let sz = st.kv_layer_caps[l] * self.kv_tok_bytes(m);
                blit.copy_buffer(sk, src_off, &st.k_cache, dst_off, sz);
                blit.copy_buffer(sv, src_off, &st.v_cache, dst_off, sz);
                src_off += sz;
            }
        }
        blit.end();
        cb.commit();
        Ok(())
    }

    /// Compute exact VRAM bytes needed to snapshot full live GPU state for `tok_len` cached tokens.
    pub fn snapshot_bytes_for_len(&self, st: &UniversalMetalState, tok_len: usize) -> usize {
        let kv_half: usize = self
            .kv_meta
            .iter()
            .enumerate()
            .map(|(l, m)| {
                let n = if m.is_swa {
                    st.kv_layer_caps[l]
                } else {
                    tok_len.min(st.kv_layer_caps[l])
                };
                n * self.kv_tok_bytes(m)
            })
            .sum();
        let qsa_raw = if self.n_qsa_layers > 0 && self.qsa_kpool > 0 {
            self.n_qsa_layers * tok_len.min(st.max_seq_len) * self.qsa_idx_dim * 2
        } else {
            0
        };
        let qsa_pool = if self.n_qsa_layers > 0 && self.qsa_kpool > 0 {
            let n_blks = tok_len.min(st.max_seq_len) / self.qsa_kpool;
            self.n_qsa_layers * n_blks * self.qsa_idx_dim * 2
        } else {
            0
        };
        let rec = st.conv_state.as_ref().map_or(0, |b| b.len())
            + st.ssm_state.as_ref().map_or(0, |b| b.len())
            + st.ple_prev_buf.as_ref().map_or(0, |b| b.len())
            + st.ple_conv_state.as_ref().map_or(0, |b| b.len())
            + st.mtp_pending_h.as_ref().map_or(0, |b| b.len());
        kv_half * 2 + qsa_raw + qsa_pool + rec
    }

    /// Snapshot FULL live GPU state (`[0..tok_len]` KV + QSA + recurrent + SWA) for multi-session LRU caching!
    pub fn save_session_snapshot(
        &self,
        st: &mut UniversalMetalState,
        tok_len: usize,
    ) -> Result<UniversalSessionSnapshot, String> {
        if let Some(rec) = st.mtp_reconcile.take() {
            self.flush_mtp_reconcile_sync(st, rec)?;
        }
        let unit_b = self.kv_unit_bytes();
        let kv_half: usize = self
            .kv_meta
            .iter()
            .enumerate()
            .map(|(l, m)| {
                let n = if m.is_swa {
                    st.kv_layer_caps[l]
                } else {
                    tok_len.min(st.kv_layer_caps[l])
                };
                n * self.kv_tok_bytes(m)
            })
            .sum();
        let (kv_k, kv_v) = if kv_half > 0 {
            (
                Some(self.device.new_buffer_private(kv_half)?),
                Some(self.device.new_buffer_private(kv_half)?),
            )
        } else {
            (None, None)
        };
        let n_tok_qsa = tok_len.min(st.max_seq_len);
        let qsa_raw_bytes = if self.n_qsa_layers > 0 && self.qsa_kpool > 0 {
            self.n_qsa_layers * n_tok_qsa * self.qsa_idx_dim * 2
        } else {
            0
        };
        let qsa_n_blks = if self.n_qsa_layers > 0 && self.qsa_kpool > 0 {
            n_tok_qsa / self.qsa_kpool
        } else {
            0
        };
        let qsa_pool_bytes = self.n_qsa_layers * qsa_n_blks * self.qsa_idx_dim * 2;
        let qsa_raw = if qsa_raw_bytes > 0 {
            Some(self.device.new_buffer_private(qsa_raw_bytes)?)
        } else {
            None
        };
        let qsa_pool = if qsa_pool_bytes > 0 {
            Some(self.device.new_buffer_private(qsa_pool_bytes)?)
        } else {
            None
        };
        let conv_state = match st.conv_state {
            Some(ref b) => Some(self.device.new_buffer_private(b.len())?),
            None => None,
        };
        let ssm_state = match st.ssm_state {
            Some(ref b) => Some(self.device.new_buffer_private(b.len())?),
            None => None,
        };
        let ple_prev_buf = match st.ple_prev_buf {
            Some(ref b) => Some(self.device.new_buffer_private(b.len())?),
            None => None,
        };
        let ple_conv_state = match st.ple_conv_state {
            Some(ref b) => Some(self.device.new_buffer_private(b.len())?),
            None => None,
        };
        let mtp_pending_h = match st.mtp_pending_h {
            Some(ref b) => Some(self.device.new_buffer_private(b.len())?),
            None => None,
        };
        let total_bytes = kv_half * 2
            + qsa_raw_bytes
            + qsa_pool_bytes
            + conv_state.as_ref().map_or(0, |b| b.len())
            + ssm_state.as_ref().map_or(0, |b| b.len())
            + ple_prev_buf.as_ref().map_or(0, |b| b.len())
            + ple_conv_state.as_ref().map_or(0, |b| b.len())
            + mtp_pending_h.as_ref().map_or(0, |b| b.len());

        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        let blit = cb.blit_encoder();
        if let (Some(ref dk), Some(ref dv)) = (&kv_k, &kv_v) {
            let mut dst_off = 0usize;
            for (l, m) in self.kv_meta.iter().enumerate() {
                let n = if m.is_swa {
                    st.kv_layer_caps[l]
                } else {
                    tok_len.min(st.kv_layer_caps[l])
                };
                let sz = n * self.kv_tok_bytes(m);
                if sz > 0 {
                    let src_off = (st.kv_layer_offs[l] as usize) * unit_b;
                    blit.copy_buffer(&st.k_cache, src_off, dk, dst_off, sz);
                    blit.copy_buffer(&st.v_cache, src_off, dv, dst_off, sz);
                    dst_off += sz;
                }
            }
        }
        if let (Some(ref src), Some(ref dst)) = (&st.qsa_k_raw_cache, &qsa_raw) {
            let layer_src_stride = st.max_seq_len * self.qsa_idx_dim * 2;
            let sz = n_tok_qsa * self.qsa_idx_dim * 2;
            for qi in 0..self.n_qsa_layers {
                blit.copy_buffer(src, qi * layer_src_stride, dst, qi * sz, sz);
            }
        }
        if let (Some(ref src), Some(ref dst)) = (&st.qsa_k_pool_cache, &qsa_pool) {
            let max_blocks = (st.max_seq_len / self.qsa_kpool).max(1);
            let layer_src_stride = max_blocks * self.qsa_idx_dim * 2;
            let sz = qsa_n_blks * self.qsa_idx_dim * 2;
            for qi in 0..self.n_qsa_layers {
                blit.copy_buffer(src, qi * layer_src_stride, dst, qi * sz, sz);
            }
        }
        if let (Some(ref src), Some(ref dst)) = (&st.conv_state, &conv_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&st.ssm_state, &ssm_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&st.ple_prev_buf, &ple_prev_buf) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&st.ple_conv_state, &ple_conv_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&st.mtp_pending_h, &mtp_pending_h) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        blit.end();
        cb.commit();
        cb.wait_until_completed();

        Ok(UniversalSessionSnapshot {
            tok_len,
            total_bytes,
            kv_k,
            kv_v,
            qsa_raw,
            qsa_pool,
            conv_state,
            ssm_state,
            ple_prev_buf,
            ple_conv_state,
            mtp_pending_h,
        })
    }

    /// Restore FULL GPU state from a previously saved `UniversalSessionSnapshot` in ONE GPU blit!
    pub fn restore_session_snapshot(
        &self,
        st: &mut UniversalMetalState,
        snap: &UniversalSessionSnapshot,
    ) -> Result<(), String> {
        st.needs_clear = false;
        st.mtp_reconcile = None;
        let unit_b = self.kv_unit_bytes();
        let n_tok_qsa = snap.tok_len.min(st.max_seq_len);
        let qsa_n_blks = if self.n_qsa_layers > 0 && self.qsa_kpool > 0 {
            n_tok_qsa / self.qsa_kpool
        } else {
            0
        };

        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        let blit = cb.blit_encoder();
        if let (Some(ref sk), Some(ref sv)) = (&snap.kv_k, &snap.kv_v) {
            let mut src_off = 0usize;
            for (l, m) in self.kv_meta.iter().enumerate() {
                let n = if m.is_swa {
                    st.kv_layer_caps[l]
                } else {
                    snap.tok_len.min(st.kv_layer_caps[l])
                };
                let sz = n * self.kv_tok_bytes(m);
                if sz > 0 {
                    let dst_off = (st.kv_layer_offs[l] as usize) * unit_b;
                    blit.copy_buffer(sk, src_off, &st.k_cache, dst_off, sz);
                    blit.copy_buffer(sv, src_off, &st.v_cache, dst_off, sz);
                    src_off += sz;
                }
            }
        }
        if let (Some(ref src), Some(ref dst)) = (&snap.qsa_raw, &st.qsa_k_raw_cache) {
            let layer_dst_stride = st.max_seq_len * self.qsa_idx_dim * 2;
            let sz = n_tok_qsa * self.qsa_idx_dim * 2;
            for qi in 0..self.n_qsa_layers {
                blit.copy_buffer(src, qi * sz, dst, qi * layer_dst_stride, sz);
            }
        }
        if let (Some(ref src), Some(ref dst)) = (&snap.qsa_pool, &st.qsa_k_pool_cache) {
            let max_blocks = (st.max_seq_len / self.qsa_kpool).max(1);
            let layer_dst_stride = max_blocks * self.qsa_idx_dim * 2;
            let sz = qsa_n_blks * self.qsa_idx_dim * 2;
            for qi in 0..self.n_qsa_layers {
                blit.copy_buffer(src, qi * sz, dst, qi * layer_dst_stride, sz);
            }
        }
        if let (Some(ref src), Some(ref dst)) = (&snap.conv_state, &st.conv_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&snap.ssm_state, &st.ssm_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&snap.ple_prev_buf, &st.ple_prev_buf) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&snap.ple_conv_state, &st.ple_conv_state) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        if let (Some(ref src), Some(ref dst)) = (&snap.mtp_pending_h, &st.mtp_pending_h) {
            blit.copy_buffer(src, 0, dst, 0, src.len());
        }
        blit.end();
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// Chunked prefill without lm_head (used to reach a checkpoint boundary cleanly).
    pub fn prefill_hidden_batch(
        &self,
        st: &mut UniversalMetalState,
        tokens: &[u32],
        pos_start: usize,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        let max_chunk = tokens.len().min(self.prefill_chunk);
        self.ensure_batch_cap(st, max_chunk)?;

        let mut offset = 0usize;
        let mut slot = 0usize;
        let mut in_flight: [Option<OwnedMetalCmdBuf>; 2] = [None, None];
        let mut last_cb: Option<OwnedMetalCmdBuf> = None;
        while offset < tokens.len() {
            if let Some(old_cb) = in_flight[slot].take() {
                old_cb.wait_until_completed();
            }
            let chunk_len = (tokens.len() - offset).min(self.prefill_chunk);
            let is_last = offset + chunk_len == tokens.len();
            let cb = self.submit_chunk_inner(
                st,
                InputTokens::HostSlot(&tokens[offset..offset + chunk_len], slot),
                pos_start + offset,
                OutputMode::Hidden,
            )?;
            if is_last {
                last_cb = Some(cb);
            } else {
                in_flight[slot] = Some(cb);
                slot ^= 1;
            }
            offset += chunk_len;
        }
        if let Some(cb) = last_cb {
            cb.wait_until_completed();
        }
        let _ = self.release_prefill_scratch(st);
        Ok(())
    }

    fn ensure_bidir_scratch(
        &self,
        st: &mut UniversalMetalState,
        seq_need: usize,
        readout_need: usize,
    ) -> Result<(), String> {
        let need_alloc = match &st.bidir_scratch {
            Some(bs) => seq_need > bs.seq_cap || readout_need > bs.readout_cap,
            None => true,
        };
        if !need_alloc {
            return Ok(());
        }
        let seq_cap = seq_need.max(64).next_power_of_two();
        let readout_cap = readout_need.max(8).next_power_of_two();
        let x_all = self.device.new_buffer_private((seq_cap * self.n_embd * 4).max(16))?;
        let k_all = self.device.new_buffer_private((seq_cap * self.max_kv_dim * 2).max(16))?;
        let v_all = self.device.new_buffer_private((seq_cap * self.max_kv_dim * 2).max(16))?;
        let tok_ids = self.device.new_buffer_shared((seq_cap * 4).max(16))?;
        let pos_ids = self.device.new_buffer_shared((seq_cap * 4).max(16))?;
        let seg_ids = self.device.new_buffer_shared((seq_cap * 4).max(16))?;
        let readout_idx = self.device.new_buffer_shared((readout_cap * 4).max(16))?;
        let readout_x = self.device.new_buffer_private((readout_cap * self.n_embd * 4).max(16))?;
        let readout_norm = self.device.new_buffer_private((readout_cap * self.n_embd * 4).max(16))?;
        let readout_logits = self
            .device
            .new_buffer_shared((readout_cap * self.vocab_size * 4).max(16))?;
        st.bidir_scratch = Some(BidirScratch {
            seq_cap,
            readout_cap,
            x_all,
            k_all,
            v_all,
            tok_ids,
            pos_ids,
            seg_ids,
            readout_idx,
            readout_x,
            readout_norm,
            readout_logits,
        });
        Ok(())
    }

    /// Single-pass bidirectional / packed Metal forward pass for Decision models.
    /// Projects ONLY the readout rows (`marks[i] - 1`) through `output_norm` + `lm_head`
    /// and returns raw (untempered) logits for each question's `candidate_ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decision(
        &self,
        st: &mut UniversalMetalState,
        input_ids: &[u32],
        pos_ids: &[u32],
        seg_ids: &[u32],
        marks: &[usize],
        is_packed: bool,
        state_reads_questions: bool,
        candidate_ids: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>, String> {
        let total_len = input_ids.len();
        let n_marks = marks.len();
        if total_len == 0 || n_marks == 0 || pos_ids.len() != total_len || seg_ids.len() != total_len {
            return Err("invalid decision forward inputs".into());
        }
        if candidate_ids.len() != n_marks {
            return Err("candidate_ids length mismatch".into());
        }
        let inv_freqs = self
            .bidir_inv_freqs
            .as_ref()
            .ok_or("model was not initialized for bidirectional decision inference")?;
        let chunk_cap = total_len.min(self.prefill_chunk);
        self.ensure_batch_cap(st, chunk_cap)?;
        self.ensure_bidir_scratch(st, total_len, n_marks)?;
        let bs = st.bidir_scratch.as_ref().unwrap();

        unsafe {
            bs.tok_ids.as_mut_slice::<u32>(total_len).copy_from_slice(input_ids);
            bs.pos_ids.as_mut_slice::<u32>(total_len).copy_from_slice(pos_ids);
            bs.seg_ids.as_mut_slice::<u32>(total_len).copy_from_slice(seg_ids);
            let ridx = bs.readout_idx.as_mut_slice::<u32>(n_marks);
            for (i, &m) in marks.iter().enumerate() {
                if m == 0 || m > total_len {
                    return Err(format!("invalid readout mark {m} for sequence length {total_len}"));
                }
                ridx[i] = (m - 1) as u32;
            }
        }

        let n_embd = self.n_embd;
        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        let enc_val = cb.compute_encoder();
        let enc = &enc_val;

        // 1. Token embeddings -> bs.x_all[0..total_len]
        let ep = EmbedLookupParams {
            emb_off: self.token_embd.off,
            ty: self.token_embd.ty,
            n_embd: n_embd as u32,
            vocab_size: self.vocab_size as u32,
            scale: self.embd_scale,
        };
        enc.set_pipeline(&self.pso.embed_lookup);
        enc.set_buffer(&self.weight_bufs[self.token_embd.shard], 0, 0);
        enc.set_buffer(&bs.tok_ids, 0, 1);
        enc.set_buffer(&bs.x_all, 0, 2);
        enc.set_bytes(&ep, 3);
        enc.dispatch_threadgroups(MtlSize::new(total_len, 1, 1), MtlSize::new(256, 1, 1));

        let hb = st.hb.as_ref().ok_or("missing dense FFN scratch hb")?;
        let hb2 = st.hb2.as_ref().ok_or("missing dense FFN scratch hb2")?;

        // 2. Layers (fully bidirectional / packed across all total_len tokens)
        for layer in &self.layers {
            let (wq, wk, wv, wo, n_head, n_head_kv, head_dim, rope_dim, attn_scale) = match &layer.mixer {
                MixerKind::Attention {
                    wq,
                    wk,
                    wv,
                    wo,
                    n_head,
                    n_head_kv,
                    head_dim,
                    rope_dim,
                    attn_scale,
                    ..
                } => (*wq, *wk, wv.ok_or("missing wv")?, *wo, *n_head, *n_head_kv, *head_dim, *rope_dim, *attn_scale),
                _ => return Err("decision forward requires dense Attention layers".into()),
            };
            let (w_gate, w_up, w_down, n_ff, act) = match &layer.ffn {
                FfnKind::Dense {
                    w_gate,
                    w_up,
                    w_down,
                    n_ff,
                    act,
                } => (*w_gate, *w_up, *w_down, *n_ff, *act),
                _ => return Err("decision forward requires Dense FFN layers".into()),
            };
            let q_dim = n_head * head_dim;
            let kv_dim = n_head_kv * head_dim;
            let can_m4_mm = self.m4.is_some() && n_embd % 32 == 0;
            let can_m4_attn = self
                .m4
                .as_ref()
                .is_some_and(|m4| head_dim == 128 && m4.flash_bidir_m4_128.0.is_some());

            if total_len <= chunk_cap {
                // Fast single-chunk path: share RMSNorm + F32->F16 across Q, K, V
                self.encode_rmsnorm(enc, Some(layer.attn_norm), &bs.x_all, &st.xb, n_embd, total_len, false, 1.0);
                if can_m4_mm && total_len >= 4 && q_dim >= 16 && kv_dim >= 16 {
                    self.encode_f32_to_f16(enc, &st.xb, &st.x_half, total_len * n_embd);
                    self.encode_mm_half_yoff(enc, wq, &st.x_half, &st.q_buf, 0, q_dim, n_embd, total_len, false);
                    self.encode_mm_half_yoff(enc, wk, &st.x_half, &st.k_buf, 0, kv_dim, n_embd, total_len, false);
                    self.encode_mm_half_yoff(enc, wv, &st.x_half, &st.v_buf, 0, kv_dim, n_embd, total_len, false);
                } else {
                    self.encode_linear(enc, st, wq, &st.xb, &st.q_buf, q_dim, n_embd, total_len, false);
                    self.encode_linear(enc, st, wk, &st.xb, &st.k_buf, kv_dim, n_embd, total_len, false);
                    self.encode_linear(enc, st, wv, &st.xb, &st.v_buf, kv_dim, n_embd, total_len, false);
                }
                self.encode_rope_norm_pos(enc, &st.q_buf, &bs.pos_ids, inv_freqs, n_head, head_dim, rope_dim, 0, total_len, true);
                self.encode_rope_norm_pos(enc, &st.k_buf, &bs.pos_ids, inv_freqs, n_head_kv, head_dim, rope_dim, 0, total_len, false);
                self.encode_bidir_kv_store(enc, &st.k_buf, &st.v_buf, &bs.k_all, &bs.v_all, n_head_kv, head_dim, 0, total_len);
                if can_m4_attn && total_len >= 4 {
                    self.encode_flash_bidir_m4(enc, &st.q_buf, &bs.k_all, &bs.v_all, &bs.seg_ids, &st.x_half, n_head, n_head_kv, 0, total_len, total_len, is_packed, state_reads_questions, attn_scale);
                    self.encode_mm_half_yoff(enc, wo, &st.x_half, &bs.x_all, 0, n_embd, q_dim, total_len, true);
                } else {
                    self.encode_bidir_attn_f16(enc, &st.q_buf, &bs.k_all, &bs.v_all, &bs.seg_ids, &st.attn_out, n_head, n_head_kv, head_dim, 0, total_len, total_len, is_packed, state_reads_questions, attn_scale);
                    self.encode_linear(enc, st, wo, &st.attn_out, &bs.x_all, n_embd, q_dim, total_len, true);
                }
                // FFN
                self.encode_rmsnorm(enc, Some(layer.ffn_norm), &bs.x_all, &st.xb, n_embd, total_len, false, 1.0);
                self.encode_bidir_ffn_chunk(enc, st, w_gate, w_up, w_down, n_ff, act, hb, hb2, &bs.x_all, 0, total_len, can_m4_mm);
            } else {
                // Multi-chunk long-context path (handles up to 128K with bounded scratch!)
                let mut c0 = 0usize;
                while c0 < total_len {
                    let clen = (total_len - c0).min(chunk_cap);
                    let x_off = c0 * n_embd * 4;
                    self.encode_rmsnorm_in_off(enc, Some(layer.attn_norm), &bs.x_all, x_off, &st.xb, n_embd, clen, false, 1.0);
                    if can_m4_mm && clen >= 4 && kv_dim >= 16 {
                        self.encode_f32_to_f16(enc, &st.xb, &st.x_half, clen * n_embd);
                        self.encode_mm_half_yoff(enc, wk, &st.x_half, &st.k_buf, 0, kv_dim, n_embd, clen, false);
                        self.encode_mm_half_yoff(enc, wv, &st.x_half, &st.v_buf, 0, kv_dim, n_embd, clen, false);
                    } else {
                        self.encode_linear(enc, st, wk, &st.xb, &st.k_buf, kv_dim, n_embd, clen, false);
                        self.encode_linear(enc, st, wv, &st.xb, &st.v_buf, kv_dim, n_embd, clen, false);
                    }
                    self.encode_rope_norm_pos(enc, &st.k_buf, &bs.pos_ids, inv_freqs, n_head_kv, head_dim, rope_dim, c0, clen, false);
                    self.encode_bidir_kv_store(enc, &st.k_buf, &st.v_buf, &bs.k_all, &bs.v_all, n_head_kv, head_dim, c0, clen);
                    c0 += clen;
                }
                c0 = 0;
                while c0 < total_len {
                    let clen = (total_len - c0).min(chunk_cap);
                    let x_off = c0 * n_embd * 4;
                    self.encode_rmsnorm_in_off(enc, Some(layer.attn_norm), &bs.x_all, x_off, &st.xb, n_embd, clen, false, 1.0);
                    self.encode_linear(enc, st, wq, &st.xb, &st.q_buf, q_dim, n_embd, clen, false);
                    self.encode_rope_norm_pos(enc, &st.q_buf, &bs.pos_ids, inv_freqs, n_head, head_dim, rope_dim, c0, clen, true);
                    if can_m4_attn && clen >= 4 {
                        self.encode_flash_bidir_m4(enc, &st.q_buf, &bs.k_all, &bs.v_all, &bs.seg_ids, &st.x_half, n_head, n_head_kv, c0, clen, total_len, is_packed, state_reads_questions, attn_scale);
                        self.encode_mm_half_yoff(enc, wo, &st.x_half, &bs.x_all, x_off, n_embd, q_dim, clen, true);
                    } else {
                        self.encode_bidir_attn_f16(enc, &st.q_buf, &bs.k_all, &bs.v_all, &bs.seg_ids, &st.attn_out, n_head, n_head_kv, head_dim, c0, clen, total_len, is_packed, state_reads_questions, attn_scale);
                        self.encode_matvec_off(enc, wo, &st.attn_out, 0, &bs.x_all, x_off, n_embd, q_dim, clen, true, 1.0, 0.0);
                    }
                    self.encode_rmsnorm_in_off(enc, Some(layer.ffn_norm), &bs.x_all, x_off, &st.xb, n_embd, clen, false, 1.0);
                    self.encode_bidir_ffn_chunk(enc, st, w_gate, w_up, w_down, n_ff, act, hb, hb2, &bs.x_all, x_off, clen, can_m4_mm);
                    c0 += clen;
                }
            }
        }

        // 3. Gather ONLY the M readout rows -> output_norm -> lm_head
        let gp = UGatherRowsParams {
            n_embd: n_embd as u32,
            n_rows: n_marks as u32,
        };
        enc.set_pipeline(&self.pso.gather_rows_f32);
        enc.set_buffer(&bs.x_all, 0, 0);
        enc.set_buffer(&bs.readout_idx, 0, 1);
        enc.set_buffer(&bs.readout_x, 0, 2);
        enc.set_bytes(&gp, 3);
        enc.dispatch_threadgroups(MtlSize::new(n_marks, 1, 1), MtlSize::new(256, 1, 1));

        self.encode_rmsnorm(enc, Some(self.output_norm), &bs.readout_x, &bs.readout_norm, n_embd, n_marks, false, 1.0);
        if n_marks <= chunk_cap {
            self.encode_linear(enc, st, self.output_weight, &bs.readout_norm, &bs.readout_logits, self.vocab_size, n_embd, n_marks, false);
        } else {
            self.encode_matvec(enc, self.output_weight, &bs.readout_norm, &bs.readout_logits, self.vocab_size, n_embd, n_marks, false);
        }

        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let mut results = Vec::with_capacity(n_marks);
        unsafe {
            let all_logits = bs.readout_logits.as_slice::<f32>(n_marks * self.vocab_size);
            for (qi, cands) in candidate_ids.iter().enumerate() {
                let row = &all_logits[qi * self.vocab_size..(qi + 1) * self.vocab_size];
                let mut scores = Vec::with_capacity(cands.len());
                for &cid in cands {
                    scores.push(*row.get(cid as usize).unwrap_or(&f32::NEG_INFINITY));
                }
                results.push(scores);
            }
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rope_norm_pos(
        &self,
        enc: &MetalComputeEncoder<'_>,
        buf: &MetalBuffer,
        pos_ids: &MetalBuffer,
        inv_freqs: &MetalBuffer,
        n_head: usize,
        head_dim: usize,
        rope_dim: usize,
        pos_offset: usize,
        t_len: usize,
        apply_q_scale: bool,
    ) {
        let p = URopeNormPosParams {
            head_dim: head_dim as u32,
            rope_dim: rope_dim as u32,
            n_head: n_head as u32,
            pos_offset: pos_offset as u32,
            apply_q_scale: u32::from(apply_q_scale),
            orig_ctx: self.bidir_orig_ctx as u32,
            attn_temp_scale: self.bidir_attn_temp_scale,
            _pad: 0,
        };
        enc.set_pipeline(&self.pso.rope_norm_pos);
        enc.set_buffer(buf, 0, 0);
        enc.set_buffer(pos_ids, 0, 1);
        enc.set_buffer(inv_freqs, 0, 2);
        enc.set_bytes(&p, 3);
        enc.dispatch_threadgroups(MtlSize::new(n_head, t_len, 1), MtlSize::new(128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bidir_kv_store(
        &self,
        enc: &MetalComputeEncoder<'_>,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_all: &MetalBuffer,
        v_all: &MetalBuffer,
        n_head_kv: usize,
        head_dim: usize,
        dst_offset: usize,
        t_len: usize,
    ) {
        let p = UBidirKvStoreParams {
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            dst_offset: dst_offset as u32,
            _pad: 0,
        };
        enc.set_pipeline(&self.pso.bidir_kv_store_f16);
        enc.set_buffer(k_in, 0, 0);
        enc.set_buffer(v_in, 0, 1);
        enc.set_buffer(k_all, 0, 2);
        enc.set_buffer(v_all, 0, 3);
        enc.set_bytes(&p, 4);
        enc.dispatch_threadgroups(MtlSize::new(n_head_kv, t_len, 1), MtlSize::new(128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_flash_bidir_m4(
        &self,
        enc: &MetalComputeEncoder<'_>,
        q_buf: &MetalBuffer,
        k_all: &MetalBuffer,
        v_all: &MetalBuffer,
        seg_ids: &MetalBuffer,
        out_half: &MetalBuffer,
        n_head: usize,
        n_head_kv: usize,
        q_offset: usize,
        q_len: usize,
        total_len: usize,
        is_packed: bool,
        state_reads_q: bool,
        scale: f32,
    ) {
        let p = UFlashBidirM4Params {
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            q_offset: q_offset as u32,
            q_len: q_len as u32,
            total_len: total_len as u32,
            is_packed: u32::from(is_packed),
            state_reads_q: u32::from(state_reads_q),
            scale,
        };
        enc.set_pipeline(&self.m4.as_ref().unwrap().flash_bidir_m4_128);
        enc.set_buffer(q_buf, 0, 0);
        enc.set_buffer(k_all, 0, 1);
        enc.set_buffer(v_all, 0, 2);
        enc.set_buffer(seg_ids, 0, 3);
        enc.set_buffer(out_half, 0, 4);
        enc.set_bytes(&p, 5);
        enc.dispatch_threadgroups(
            MtlSize::new(n_head, (q_len + 15) / 16, 1),
            MtlSize::new(32, 4, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bidir_attn_f16(
        &self,
        enc: &MetalComputeEncoder<'_>,
        q_buf: &MetalBuffer,
        k_all: &MetalBuffer,
        v_all: &MetalBuffer,
        seg_ids: &MetalBuffer,
        out_f32: &MetalBuffer,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        q_offset: usize,
        q_len: usize,
        total_len: usize,
        is_packed: bool,
        state_reads_q: bool,
        scale: f32,
    ) {
        let p = UBidirAttnParams {
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            q_offset: q_offset as u32,
            q_len: q_len as u32,
            total_len: total_len as u32,
            is_packed: u32::from(is_packed),
            state_reads_q: u32::from(state_reads_q),
            scale,
            _pad: 0,
        };
        enc.set_pipeline(&self.pso.bidir_attn_f16);
        enc.set_buffer(q_buf, 0, 0);
        enc.set_buffer(k_all, 0, 1);
        enc.set_buffer(v_all, 0, 2);
        enc.set_buffer(seg_ids, 0, 3);
        enc.set_buffer(out_f32, 0, 4);
        enc.set_bytes(&p, 5);
        enc.dispatch_threadgroups(MtlSize::new(n_head, q_len, 1), MtlSize::new(32, 4, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bidir_ffn_chunk(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        w_gate: WT,
        w_up: WT,
        w_down: WT,
        n_ff: usize,
        act: u32,
        hb: &MetalBuffer,
        hb2: &MetalBuffer,
        x_all: &MetalBuffer,
        x_off: usize,
        t_len: usize,
        can_m4_mm: bool,
    ) {
        let n_embd = self.n_embd;
        if can_m4_mm && t_len >= 4 && n_ff >= 16 {
            self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
            self.encode_mm_half_yoff(enc, w_gate, &st.x_half, hb, 0, n_ff, n_embd, t_len, false);
            self.encode_mm_half_yoff(enc, w_up, &st.x_half, hb2, 0, n_ff, n_embd, t_len, false);
            if n_ff % 32 == 0 {
                let n_el = t_len * n_ff;
                let ap = UActF16Params {
                    n: n_el as u32,
                    act_type: act,
                };
                enc.set_pipeline(&self.pso.dense_act_f16);
                enc.set_buffer(hb, 0, 0);
                enc.set_buffer(hb2, 0, 1);
                enc.set_buffer(&st.x_half, 0, 2);
                enc.set_bytes(&ap, 3);
                let n4 = (n_el + 3) / 4;
                enc.dispatch_threadgroups(MtlSize::new((n4 + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
                self.encode_mm_half_yoff(enc, w_down, &st.x_half, x_all, x_off, n_embd, n_ff, t_len, true);
            } else {
                self.encode_elem_op(enc, hb, hb2, t_len * n_ff, act, 1, 0.0);
                self.encode_matvec_off(enc, w_down, hb, 0, x_all, x_off, n_embd, n_ff, t_len, true, 1.0, 0.0);
            }
        } else {
            self.encode_linear(enc, st, w_gate, &st.xb, hb, n_ff, n_embd, t_len, false);
            self.encode_linear(enc, st, w_up, &st.xb, hb2, n_ff, n_embd, t_len, false);
            self.encode_elem_op(enc, hb, hb2, t_len * n_ff, act, 1, 0.0);
            self.encode_matvec_off(enc, w_down, hb, 0, x_all, x_off, n_embd, n_ff, t_len, true, 1.0, 0.0);
        }
    }

    /// Whether this engine has a loaded GPU-resident MTP (Multi-Token Prediction) draft block.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Default number of draft tokens per MTP speculative round (`NANOLLAMA_MTP_K`, default 1).
    pub fn mtp_k_default(&self) -> usize {
        self.mtp_k_default
    }

    /// Adjust deferred MTP rollback/catch-up when generation stops on `draft[stop_idx]` (`n_used = stop_idx + 1`).
    pub fn adjust_mtp_reconcile_for_stop(&self, st: &mut UniversalMetalState, n_used: usize, k_draft: usize) {
        if let Some(ref mut rec) = st.mtp_reconcile {
            rec.rollback_slot = if n_used < k_draft { Some(n_used) } else { None };
            rec.pending_h_slot = n_used;
            rec.catchup_n = n_used.min(rec.catchup_n);
        }
    }

    fn ensure_mtp_snap(&self, st: &mut UniversalMetalState, need_k: usize) -> Result<(), String> {
        let cap_k = need_k.clamp(1, MTP_MAX_K);
        if st.mtp_snap.as_ref().is_some_and(|s| s.cap_k >= cap_k) {
            return Ok(());
        }
        let conv_snap = match st.conv_state {
            Some(ref b) => Some(self.device.new_buffer_private(cap_k * b.len())?),
            None => None,
        };
        let ssm_snap = match st.ssm_state {
            Some(ref b) => Some(self.device.new_buffer_private(cap_k * b.len())?),
            None => None,
        };
        let ple_conv_snap = match st.ple_conv_state {
            Some(ref b) => Some(self.device.new_buffer_private(cap_k * b.len())?),
            None => None,
        };
        let ple_prev_snap = if st.ple_prev_buf.is_some() {
            Some(self.device.new_buffer_private((cap_k * 8).max(16))?)
        } else {
            None
        };
        let conv_stride_f32 = st.conv_state.as_ref().map_or(0, |b| (b.len() / 4) as u64);
        let ssm_stride_f32 = st.ssm_state.as_ref().map_or(0, |b| (b.len() / 4) as u64);
        let ple_conv_stride_f32 = st.ple_conv_state.as_ref().map_or(0, |b| (b.len() / 4) as u64);
        st.mtp_snap = Some(MtpVerifySnap {
            cap_k,
            conv_snap,
            ssm_snap,
            ple_conv_snap,
            ple_prev_snap,
            conv_stride_f32,
            ssm_stride_f32,
            ple_conv_stride_f32,
        });
        Ok(())
    }

    fn encode_mtp_reconcile_blit(
        &self,
        cb: &MetalCmdBuf<'_>,
        st: &UniversalMetalState,
        rec: &MtpReconcile,
    ) {
        let hc_bytes = self.hc_mult * self.n_embd * 4;
        let blit = cb.blit_encoder();
        if let (Some(slot), Some(ref snap)) = (rec.rollback_slot, &st.mtp_snap) {
            if let (Some(ref src), Some(ref dst)) = (&snap.conv_snap, &st.conv_state) {
                blit.copy_buffer(src, slot * dst.len(), dst, 0, dst.len());
            }
            if let (Some(ref src), Some(ref dst)) = (&snap.ssm_snap, &st.ssm_state) {
                blit.copy_buffer(src, slot * dst.len(), dst, 0, dst.len());
            }
            if let (Some(ref src), Some(ref dst)) = (&snap.ple_conv_snap, &st.ple_conv_state) {
                blit.copy_buffer(src, slot * dst.len(), dst, 0, dst.len());
            }
            if let (Some(ref src), Some(ref dst)) = (&snap.ple_prev_snap, &st.ple_prev_buf) {
                blit.copy_buffer(src, slot * 8, dst, 0, 8);
            }
        }
        if let (Some(ref vh), Some(ref ph)) = (&st.mtp_verify_h, &st.mtp_pending_h) {
            blit.copy_buffer(vh, rec.pending_h_slot * hc_bytes, ph, 0, hc_bytes);
        }
        blit.end();
    }

    fn encode_mtp_reconcile_catchup(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        rec: &MtpReconcile,
    ) {
        if rec.catchup_n == 0 {
            return;
        }
        let Some(ref mtp) = self.mtp else {
            return;
        };
        let t_len = rec.catchup_n;
        let ep = EmbedLookupParams {
            emb_off: self.token_embd.off,
            ty: self.token_embd.ty,
            n_embd: self.n_embd as u32,
            vocab_size: self.vocab_size as u32,
            scale: self.embd_scale,
        };
        enc.set_pipeline(&self.pso.embed_lookup);
        enc.set_buffer(&self.weight_bufs[self.token_embd.shard], 0, 0);
        enc.set_buffer(st.mtp_catchup_toks.as_ref().unwrap(), 0, 1);
        enc.set_buffer(&st.xb2, 0, 2);
        enc.set_bytes(&ep, 3);
        enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));

        let mp = UMtpEhPrepParams {
            enorm_off: mtp.enorm.off,
            hnorm_off: mtp.hnorm.off,
            n_embd: self.n_embd as u32,
            hc_mult: self.hc_mult as u32,
            t_len: t_len as u32,
            shift_mode: 0,
            eps: self.rms_eps,
            _pad: 0,
        };
        let eh_in = st.mtp_eh_in.as_ref().unwrap();
        let vh = st.mtp_verify_h.as_ref().unwrap();
        enc.set_pipeline(&self.pso.mtp_eh_prep);
        enc.set_buffer(&self.weight_bufs[mtp.enorm.shard], 0, 0);
        enc.set_buffer(&self.weight_bufs[mtp.hnorm.shard], 0, 1);
        enc.set_buffer(&st.xb2, 0, 2);
        enc.set_buffer(vh, 0, 3);
        enc.set_buffer(vh, 0, 4);
        enc.set_buffer(eh_in, 0, 5);
        enc.set_bytes(&mp, 6);
        enc.dispatch_threadgroups(MtlSize::new(self.hc_mult, t_len, 1), MtlSize::new(256, 1, 1));

        let h_buf = st.res_hc.as_ref().unwrap_or(&st.x);
        self.encode_linear(
            enc,
            st,
            mtp.eh_proj,
            eh_in,
            h_buf,
            self.n_embd,
            2 * self.n_embd,
            t_len * self.hc_mult,
            false,
        );
        let _ = self.encode_layer(enc, st, &mtp.layer, rec.catchup_pos, t_len, false, None, t_len, None);
    }

    fn flush_mtp_reconcile_sync(
        &self,
        st: &mut UniversalMetalState,
        rec: MtpReconcile,
    ) -> Result<(), String> {
        if rec.catchup_n > 0 {
            self.ensure_batch_cap(st, rec.catchup_n)?;
            unsafe {
                let dst = st
                    .mtp_catchup_toks
                    .as_ref()
                    .unwrap()
                    .as_mut_slice::<u32>(rec.catchup_n);
                dst.copy_from_slice(&rec.catchup_toks[..rec.catchup_n]);
            }
        }
        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        self.encode_mtp_reconcile_blit(&cb, st, &rec);
        if rec.catchup_n > 0 {
            let enc = cb.compute_encoder();
            self.encode_mtp_reconcile_catchup(&enc, st, &rec);
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed();
        Ok(())
    }

    /// Run a complete GPU-resident MTP speculative round in ONE single Metal command buffer:
    ///   1. Apply any deferred rollback/catch-up from the previous round (0 extra sync!)
    ///   2. Draft `k_draft` tokens on `blk.40` (GPU-chained, 0 CPU sync between steps!)
    ///   3. Verify `[cur_tok, d_0, ..., d_{K-1}]` on trunk `blk.0..39` with per-step recurrent snapshots
    ///   4. Exact lossless greedy (GPU argmax!) or stochastic (`Sampler::verify_draft`) verification!
    /// Returns `(accepted_draft_tokens, bonus_token)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_draft_and_verify(
        &self,
        st: &mut UniversalMetalState,
        cur_tok: u32,
        pos_start: usize,
        k_draft: usize,
        sampler: &mut Sampler,
        recent_tokens: &mut Vec<u32>,
        params: &SamplingParams,
    ) -> Result<(Vec<u32>, u32), String> {
        let Some(ref mtp) = self.mtp else {
            return Err("MTP block not loaded".into());
        };
        let k_draft = k_draft.clamp(1, MTP_MAX_K);
        let t_verify = k_draft + 1;
        if pos_start + t_verify > st.max_seq_len {
            return Err(format!(
                "MTP verify pos {} exceeds context length {}",
                pos_start + t_verify - 1,
                st.max_seq_len
            ));
        }

        let rec = st.mtp_reconcile.take();
        let fuse_catchup_draft0 = rec.as_ref().is_some_and(|r| {
            r.catchup_n > 0
                && r.catchup_n <= 4
                && r.catchup_pos + r.catchup_n == pos_start
                && r.pending_h_slot == r.catchup_n
        });
        let need_cap = t_verify.max(rec.as_ref().map_or(0, |r| {
            if fuse_catchup_draft0 { r.catchup_n + 1 } else { r.catchup_n }
        }));
        self.ensure_batch_cap(st, need_cap)?;
        self.ensure_mtp_snap(st, k_draft)?;
        if st.spec_logits_buf.is_none() {
            st.spec_logits_buf = Some(self.device.new_buffer_shared(8 * self.vocab_size * 4)?);
        }

        // Write cur_tok -> mtp_draft_toks[0] and catchup (+ fused draft0) tokens if any
        unsafe {
            st.mtp_draft_toks.as_ref().unwrap().as_mut_slice::<u32>(8)[0] = cur_tok;
            if let Some(ref r) = rec {
                if r.catchup_n > 0 {
                    let n_wr = if fuse_catchup_draft0 { r.catchup_n + 1 } else { r.catchup_n };
                    let dst = st
                        .mtp_catchup_toks
                        .as_ref()
                        .unwrap()
                        .as_mut_slice::<u32>(n_wr);
                    dst[..r.catchup_n].copy_from_slice(&r.catchup_toks[..r.catchup_n]);
                    if fuse_catchup_draft0 {
                        dst[r.catchup_n] = cur_tok;
                    }
                }
            }
        }

        let pure_greedy = params.temperature <= 1e-5
            && (params.repeat_penalty - 1.0).abs() < 1e-6
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        let use_gpu_cands = !pure_greedy
            && params.temperature > 1e-5
            && params.top_k != 1
            && (params.repeat_penalty - 1.0).abs() < 1e-6
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        if use_gpu_cands && st.spec_meta.is_none() {
            st.spec_meta = Some(self.device.new_buffer_shared(8 * 4 * 4)?);
            st.spec_cands_id = Some(self.device.new_buffer_shared(8 * 1024 * 4)?);
            st.spec_cands_val = Some(self.device.new_buffer_shared(8 * 1024 * 4)?);
        }
        if use_gpu_cands && st.mtp_draft_meta.is_none() {
            st.mtp_draft_meta = Some(self.device.new_buffer_shared(8 * 4 * 4)?);
            st.mtp_draft_cands_id = Some(self.device.new_buffer_shared(8 * 1024 * 4)?);
            st.mtp_draft_cands_val = Some(self.device.new_buffer_shared(8 * 1024 * 4)?);
        }
        let hc_dim = self.hc_mult * self.n_embd;
        let vocab_u32 = self.vocab_size as u32;
        let n_blocks = ((self.vocab_size + 1023) / 1024) as u32;

        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);

        // Phase A: deferred rollback blit + pending_h update from previous round
        // (When fusing catch-up + Draft Step 0 with no rollback, skip the blit encoder completely!)
        if let Some(ref r) = rec {
            if !fuse_catchup_draft0 || r.rollback_slot.is_some() {
                self.encode_mtp_reconcile_blit(&cb, st, r);
            }
        }

        let enc = cb.compute_encoder();

        // Phase A2: deferred blk.40 catch-up (skipped when fused into Draft Step 0 below!)
        if !fuse_catchup_draft0 {
            if let Some(ref r) = rec {
                self.encode_mtp_reconcile_catchup(&enc, st, r);
            }
        }

        let draft_toks = st.mtp_draft_toks.as_ref().unwrap();
        let pending_h = st.mtp_pending_h.as_ref().unwrap();
        let eh_in = st.mtp_eh_in.as_ref().unwrap();
        let h_buf = st.res_hc.as_ref().unwrap_or(&st.x);
        let mtp_head_norm = mtp.hc_head.map(|h| h.norm);
        let ep = EmbedLookupParams {
            emb_off: self.token_embd.off,
            ty: self.token_embd.ty,
            n_embd: self.n_embd as u32,
            vocab_size: self.vocab_size as u32,
            scale: self.embd_scale,
        };

        // Phase B: K GPU-chained MTP draft steps (0 CPU sync!)
        for step in 0..k_draft {
            let did_head_norm = if step == 0 && fuse_catchup_draft0 {
                // Fused MTP Catch-Up + Draft Step 0 in ONE T = n_acc + 1 pass (reads MTP weights ONCE!)
                let r = rec.as_ref().unwrap();
                let t_fused = r.catchup_n + 1;
                let vh = st.mtp_verify_h.as_ref().unwrap();

                enc.set_pipeline(&self.pso.embed_lookup);
                enc.set_buffer(&self.weight_bufs[self.token_embd.shard], 0, 0);
                enc.set_buffer(st.mtp_catchup_toks.as_ref().unwrap(), 0, 1);
                enc.set_buffer(&st.xb2, 0, 2);
                enc.set_bytes(&ep, 3);
                enc.dispatch_threadgroups(MtlSize::new(t_fused, 1, 1), MtlSize::new(256, 1, 1));

                let mp = UMtpEhPrepParams {
                    enorm_off: mtp.enorm.off,
                    hnorm_off: mtp.hnorm.off,
                    n_embd: self.n_embd as u32,
                    hc_mult: self.hc_mult as u32,
                    t_len: t_fused as u32,
                    shift_mode: 0,
                    eps: self.rms_eps,
                    _pad: 0,
                };
                enc.set_pipeline(&self.pso.mtp_eh_prep);
                enc.set_buffer(&self.weight_bufs[mtp.enorm.shard], 0, 0);
                enc.set_buffer(&self.weight_bufs[mtp.hnorm.shard], 0, 1);
                enc.set_buffer(&st.xb2, 0, 2);
                enc.set_buffer(vh, 0, 3);
                enc.set_buffer(vh, 0, 4);
                enc.set_buffer(eh_in, 0, 5);
                enc.set_bytes(&mp, 6);
                enc.dispatch_threadgroups(MtlSize::new(self.hc_mult, t_fused, 1), MtlSize::new(256, 1, 1));

                self.encode_linear(
                    &enc,
                    st,
                    mtp.eh_proj,
                    eh_in,
                    h_buf,
                    self.n_embd,
                    2 * self.n_embd,
                    t_fused * self.hc_mult,
                    false,
                );
                let dh = self.encode_layer(
                    &enc,
                    st,
                    &mtp.layer,
                    r.catchup_pos,
                    t_fused,
                    false,
                    mtp_head_norm,
                    t_fused,
                    None,
                );
                // Extract only the final row (pos_start) into slot 0 for head norm (T=1) and optional step >= 1!
                let last_off_bytes = (t_fused - 1) * hc_dim * 4;
                if dh {
                    let hc_xn = st.hc_xn.as_ref().unwrap();
                    self.encode_copy_off(&enc, hc_xn, last_off_bytes, hc_xn, 0, hc_dim);
                }
                if k_draft > 1 || !dh {
                    self.encode_copy_off(&enc, h_buf, last_off_bytes, h_buf, 0, hc_dim);
                }
                dh
            } else {
                enc.set_pipeline(&self.pso.embed_lookup);
                enc.set_buffer(&self.weight_bufs[self.token_embd.shard], 0, 0);
                enc.set_buffer(draft_toks, step * 4, 1);
                enc.set_buffer(&st.xb2, 0, 2);
                enc.set_bytes(&ep, 3);
                enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

                let h_src = if step == 0 { pending_h } else { h_buf };
                let mp = UMtpEhPrepParams {
                    enorm_off: mtp.enorm.off,
                    hnorm_off: mtp.hnorm.off,
                    n_embd: self.n_embd as u32,
                    hc_mult: self.hc_mult as u32,
                    t_len: 1,
                    shift_mode: 0,
                    eps: self.rms_eps,
                    _pad: 0,
                };
                enc.set_pipeline(&self.pso.mtp_eh_prep);
                enc.set_buffer(&self.weight_bufs[mtp.enorm.shard], 0, 0);
                enc.set_buffer(&self.weight_bufs[mtp.hnorm.shard], 0, 1);
                enc.set_buffer(&st.xb2, 0, 2);
                enc.set_buffer(h_src, 0, 3);
                enc.set_buffer(h_src, 0, 4);
                enc.set_buffer(eh_in, 0, 5);
                enc.set_bytes(&mp, 6);
                enc.dispatch_threadgroups(MtlSize::new(self.hc_mult, 1, 1), MtlSize::new(256, 1, 1));

                self.encode_linear(
                    &enc,
                    st,
                    mtp.eh_proj,
                    eh_in,
                    h_buf,
                    self.n_embd,
                    2 * self.n_embd,
                    self.hc_mult,
                    false,
                );
                self.encode_layer(
                    &enc,
                    st,
                    &mtp.layer,
                    pos_start + step,
                    1,
                    false,
                    mtp_head_norm,
                    1,
                    None,
                )
            };
            if let Some(hc_h) = mtp.hc_head {
                self.encode_hc_mix(&enc, st, hc_h, 1, false, did_head_norm);
            } else {
                self.encode_rmsnorm(
                    &enc,
                    mtp.shared_head_norm,
                    h_buf,
                    &st.xb,
                    self.n_embd,
                    1,
                    false,
                    1.0,
                );
            }
            // Only the proposal uses a prefix of the vocabulary. Phase C
            // scores every token, including omitted pieces and stop tokens.
            let draft_vocab = if self.greedy_k.is_some() && params.temperature <= 1e-5 {
                self.vocab_size.min(32_768)
            } else {
                self.vocab_size
            };
            self.encode_matvec_off_h(
                &enc,
                self.output_weight,
                &st.xb,
                0,
                &st.logits_buf,
                0,
                draft_vocab,
                self.n_embd,
                1,
                false,
                1.0,
                0.0,
            );
            let slot_u32 = (step + 1) as u32;
            if use_gpu_cands {
                // Loop 9: GPU-chained lossless stochastic MTP draft sampling (`d ~ q_draft`)!
                // Runs our zero-contention histogram sampler into `mtp_draft_*` and writes `draft_toks[step+1]`
                // directly on GPU without touching `recent_ring` (0 CPU sync between Phase B and Phase C!).
                if self.final_softcap > 0.0 {
                    let scp = USoftcapParams {
                        n: vocab_u32,
                        softcap: self.final_softcap,
                    };
                    enc.set_pipeline(&self.pso.softcap_f32);
                    enc.set_buffer(&st.logits_buf, 0, 0);
                    enc.set_bytes(&scp, 1);
                    enc.dispatch_threadgroups(
                        MtlSize::new((self.vocab_size + 255) / 256, 1, 1),
                        MtlSize::new(256, 1, 1),
                    );
                }
                let d_meta = st.mtp_draft_meta.as_ref().unwrap();
                let d_cid = st.mtp_draft_cands_id.as_ref().unwrap();
                let d_cval = st.mtp_draft_cands_val.as_ref().unwrap();
                let meta_off = step * 4 * 4;
                let cand_off = step * 1024 * 4;
                let draft_seed = sampler.next_gpu_seed();
                let sp = GpuSampleParams {
                    vocab_size: vocab_u32,
                    n_blocks,
                    out_slot: slot_u32,
                    top_k: params.top_k as u32,
                    temperature: params.temperature,
                    top_p: params.top_p,
                    min_p: params.min_p,
                    repeat_penalty: 1.0,
                    repeat_last_n: 0,
                    rng_lo: draft_seed as u32,
                    rng_hi: (draft_seed >> 32) as u32,
                    _pad: 1, // bit 0: write unmasked out_tok[out_slot], do NOT mutate recent_ring!
                };
                enc.set_pipeline(&self.pso.argmax_s1);
                enc.set_buffer(&st.logits_buf, 0, 0);
                enc.set_buffer(&st.argmax_vals, 0, 1);
                enc.set_buffer(&st.argmax_idxs, 0, 2);
                enc.set_bytes(&vocab_u32, 3);
                enc.dispatch_threadgroups(MtlSize::new(n_blocks as usize, 1, 1), MtlSize::new(256, 1, 1));

                enc.set_pipeline(&self.pso.sample_prep);
                enc.set_buffer(&st.argmax_vals, 0, 0);
                enc.set_buffer(&st.argmax_idxs, 0, 1);
                enc.set_buffer(d_meta, meta_off, 2);
                enc.set_buffer(d_cid, cand_off, 3);
                enc.set_buffer(d_cval, cand_off, 4);
                enc.set_buffer(draft_toks, 0, 5);
                enc.set_buffer(&st.recent_ring, 0, 6);
                enc.set_bytes(&sp, 7);
                enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

                enc.set_pipeline(&self.pso.sample_hist);
                enc.set_buffer(&st.logits_buf, 0, 0);
                enc.set_buffer(d_meta, meta_off, 1);
                enc.set_buffer(&st.sample_hist, 0, 2);
                enc.set_bytes(&sp, 3);
                enc.dispatch_threadgroups(MtlSize::new(n_blocks as usize, 1, 1), MtlSize::new(256, 1, 1));

                enc.set_pipeline(&self.pso.sample_cutoff);
                enc.set_buffer(d_meta, meta_off, 0);
                enc.set_buffer(&st.sample_hist, 0, 1);
                enc.set_bytes(&sp, 2);
                enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));

                enc.set_pipeline(&self.pso.sample_collect);
                enc.set_buffer(&st.logits_buf, 0, 0);
                enc.set_buffer(d_meta, meta_off, 1);
                enc.set_buffer(d_cid, cand_off, 2);
                enc.set_buffer(d_cval, cand_off, 3);
                enc.set_bytes(&sp, 4);
                enc.dispatch_threadgroups(MtlSize::new(n_blocks as usize, 1, 1), MtlSize::new(256, 1, 1));

                enc.set_pipeline(&self.pso.sample_draw);
                enc.set_buffer(d_meta, meta_off, 0);
                enc.set_buffer(d_cid, cand_off, 1);
                enc.set_buffer(d_cval, cand_off, 2);
                enc.set_buffer(draft_toks, 0, 3);
                enc.set_buffer(&st.recent_ring, 0, 4);
                enc.set_bytes(&sp, 5);
                enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(512, 1, 1));
            } else {
                let vocab_u32 = draft_vocab as u32;
                let n_blocks = vocab_u32.div_ceil(1024);
                enc.set_pipeline(&self.pso.argmax_s1);
                enc.set_buffer(&st.logits_buf, 0, 0);
                enc.set_buffer(&st.argmax_vals, 0, 1);
                enc.set_buffer(&st.argmax_idxs, 0, 2);
                enc.set_bytes(&vocab_u32, 3);
                enc.dispatch_threadgroups(MtlSize::new(n_blocks as usize, 1, 1), MtlSize::new(256, 1, 1));

                enc.set_pipeline(&self.pso.argmax_s2);
                enc.set_buffer(&st.argmax_vals, 0, 0);
                enc.set_buffer(&st.argmax_idxs, 0, 1);
                enc.set_buffer(draft_toks, 0, 2);
                enc.set_bytes(&n_blocks, 3);
                enc.set_bytes(&slot_u32, 4);
                enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
            }
        }

        // Phase C: Trunk Verify on [cur_tok, d_0, ..., d_{K-1}] (T = K + 1) with recurrent snapshots!
        let snap = st.mtp_snap.as_ref().unwrap();
        enc.set_pipeline(&self.pso.embed_lookup);
        enc.set_buffer(&self.weight_bufs[self.token_embd.shard], 0, 0);
        enc.set_buffer(draft_toks, 0, 1);
        enc.set_buffer(&st.x, 0, 2);
        enc.set_bytes(&ep, 3);
        enc.dispatch_threadgroups(MtlSize::new(t_verify, 1, 1), MtlSize::new(256, 1, 1));

        if self.hc_mult > 1 {
            let hp = UHcInitParams {
                n_embd: self.n_embd as u32,
                hc_mult: self.hc_mult as u32,
                t_len: t_verify as u32,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.hc_init);
            enc.set_buffer(&st.x, 0, 0);
            enc.set_buffer(st.res_hc.as_ref().unwrap(), 0, 1);
            enc.set_bytes(&hp, 2);
            enc.dispatch_threadgroups(MtlSize::new(t_verify, 1, 1), MtlSize::new(256, 1, 1));
        }
        if let Some(ref pcfg) = self.ple_cfg {
            let hp = UPleHashParams {
                mult: pcfg.mult,
                head_offsets: pcfg.head_offsets,
                head_vocab_sizes: pcfg.head_vocab_sizes,
                t_len: t_verify as u32,
                ngram_size: pcfg.ngram_size as u32,
                heads_per_ngram: pcfg.heads_per_ngram as u32,
                n_heads: pcfg.n_heads as u32,
                eos_token_id: pcfg.eos_token_id,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.ple_hash_snap);
            enc.set_buffer(draft_toks, 0, 0);
            enc.set_buffer(st.ple_prev_buf.as_ref().unwrap(), 0, 1);
            enc.set_buffer(st.ple_row_ids.as_ref().unwrap(), 0, 2);
            enc.set_bytes(&hp, 3);
            enc.set_buffer(snap.ple_prev_snap.as_ref().unwrap(), 0, 4);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

            let gp = UPleGatherParams {
                table_off: pcfg.table.off,
                ty: pcfg.table.ty,
                head_dim: pcfg.head_dim as u32,
                n_heads: pcfg.n_heads as u32,
                t_len: t_verify as u32,
                scale: pcfg.scale,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.ple_gather);
            enc.set_buffer(&self.weight_bufs[pcfg.table.shard], 0, 0);
            enc.set_buffer(st.ple_row_ids.as_ref().unwrap(), 0, 1);
            enc.set_buffer(st.ple_emb.as_ref().unwrap(), 0, 2);
            enc.set_bytes(&gp, 3);
            enc.dispatch_threadgroups(MtlSize::new(pcfg.n_heads, t_verify, 1), MtlSize::new(128, 1, 1));
        }

        let mut prev_did_norm = false;
        let n_layers = self.layers.len();
        for (li, layer) in self.layers.iter().enumerate() {
            let next_norm = if li + 1 < n_layers {
                if self.layers[li + 1].ple.is_some() {
                    None
                } else {
                    Some(self.layers[li + 1].attn_norm)
                }
            } else {
                Some(self.output_norm)
            };
            prev_did_norm =
                self.encode_layer(&enc, st, layer, pos_start, t_verify, prev_did_norm, next_norm, t_verify, Some(snap));
        }

        // Stash all T verify hidden rows into mtp_verify_h[0..t_verify] before next round!
        let verify_h = st.mtp_verify_h.as_ref().unwrap();
        self.encode_copy_off(&enc, h_buf, 0, verify_h, 0, t_verify * hc_dim);

        if let Some(hc_h) = self.hc_head {
            self.encode_hc_mix(&enc, st, hc_h, t_verify, false, prev_did_norm);
        } else if !prev_did_norm {
            self.encode_rmsnorm(
                &enc,
                Some(self.output_norm),
                &st.x,
                &st.xb,
                self.n_embd,
                t_verify,
                false,
                1.0,
            );
        }

        let spec_buf = st.spec_logits_buf.as_ref().unwrap();
        if !self.encode_small_t_quant(
            &enc,
            self.output_weight,
            &st.xb,
            spec_buf,
            self.vocab_size,
            self.n_embd,
            t_verify,
            false,
        ) {
            if t_verify >= 4 && self.m4.is_some() && self.n_embd % 32 == 0 {
                self.encode_f32_to_f16(&enc, &st.xb, &st.x_half, t_verify * self.n_embd);
                self.encode_mm_half(
                    &enc,
                    self.output_weight,
                    &st.x_half,
                    spec_buf,
                    self.vocab_size,
                    self.n_embd,
                    t_verify,
                    false,
                );
            } else {
                for t in 0..t_verify {
                    self.encode_matvec_off_h(
                        &enc,
                        self.output_weight,
                        &st.xb,
                        t * self.n_embd * 4,
                        spec_buf,
                        t * self.vocab_size * 4,
                        self.vocab_size,
                        self.n_embd,
                        1,
                        false,
                        1.0,
                        0.0,
                    );
                }
            }
        }

        if pure_greedy {
            let verify_am = st.mtp_verify_argmax.as_ref().unwrap();
            self.encode_verify_argmax(&enc, st, spec_buf, verify_am, t_verify);
        } else if use_gpu_cands {
            if self.final_softcap > 0.0 {
                let total = t_verify * self.vocab_size;
                let scp = USoftcapParams {
                    n: total as u32,
                    softcap: self.final_softcap,
                };
                enc.set_pipeline(&self.pso.softcap_f32);
                enc.set_buffer(spec_buf, 0, 0);
                enc.set_bytes(&scp, 1);
                enc.dispatch_threadgroups(
                    MtlSize::new((total + 255) / 256, 1, 1),
                    MtlSize::new(256, 1, 1),
                );
            }
            let sp = GpuSampleParams {
                vocab_size: vocab_u32,
                n_blocks,
                out_slot: 0,
                top_k: params.top_k as u32,
                temperature: params.temperature,
                top_p: params.top_p,
                min_p: params.min_p,
                repeat_penalty: 1.0,
                repeat_last_n: 0,
                rng_lo: 1,
                rng_hi: 0,
                _pad: 0,
            };
            self.encode_verify_candidates(&enc, st, spec_buf, sp, t_verify);
        }

        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let mut draft: Vec<u32> = unsafe {
            st.mtp_draft_toks.as_ref().unwrap().as_slice::<u32>(t_verify)[1..t_verify].to_vec()
        };
        let (n_acc, bonus_tok) = if pure_greedy {
            let am = unsafe {
                st.mtp_verify_argmax.as_ref().unwrap().as_slice::<u32>(t_verify)
            };
            let mut acc = 0usize;
            while acc < k_draft && am[acc] == draft[acc] {
                recent_tokens.push(draft[acc]);
                acc += 1;
            }
            (acc, am[acc])
        } else if use_gpu_cands {
            let d_meta = unsafe { st.mtp_draft_meta.as_ref().unwrap().as_slice::<u32>(k_draft * 4) };
            let d_cids = unsafe { st.mtp_draft_cands_id.as_ref().unwrap().as_slice::<u32>(k_draft * 1024) };
            let d_cvals = unsafe { st.mtp_draft_cands_val.as_ref().unwrap().as_slice::<f32>(k_draft * 1024) };
            let meta = unsafe { st.spec_meta.as_ref().unwrap().as_slice::<u32>(t_verify * 4) };
            let cids = unsafe { st.spec_cands_id.as_ref().unwrap().as_slice::<u32>(t_verify * 1024) };
            let cvals = unsafe { st.spec_cands_val.as_ref().unwrap().as_slice::<f32>(t_verify * 1024) };
            let logits_batch =
                unsafe { spec_buf.as_mut_slice::<f32>(t_verify * self.vocab_size) };
            sampler.verify_draft_stochastic_from_gpu_cands(
                d_meta,
                d_cids,
                d_cvals,
                meta,
                cids,
                cvals,
                logits_batch,
                self.vocab_size,
                &draft,
                recent_tokens,
                params,
            )
        } else {
            let logits_batch =
                unsafe { spec_buf.as_mut_slice::<f32>(t_verify * self.vocab_size) };
            sampler.verify_draft(logits_batch, self.vocab_size, &draft, recent_tokens, params)
        };

        if self.profile > 0 {
            let gpu_ms = cb.gpu_duration_ms();
            eprintln!(
                "[universal-prof] mtp K={k_draft} pos={pos_start} acc={n_acc}/{k_draft} (+1={}) gpu={gpu_ms:.2} ms ({:.1} tok/s)",
                n_acc + 1,
                ((n_acc + 1) as f64) / (gpu_ms.max(1e-3) / 1e3)
            );
            if self.profile >= 4 && k_draft == 1 && (pos_start == 32 || pos_start == 33) {
                self.profile_mtp_t2_breakdown(st, pos_start);
            }
        }

        let mut catchup_toks = [0u32; 8];
        for (i, &dt) in draft[..n_acc].iter().enumerate() {
            catchup_toks[i] = dt;
        }
        st.mtp_reconcile = Some(MtpReconcile {
            rollback_slot: if n_acc < k_draft { Some(n_acc) } else { None },
            pending_h_slot: n_acc,
            catchup_pos: pos_start + 1,
            catchup_toks,
            catchup_n: n_acc,
        });

        draft.truncate(n_acc);
        Ok((draft, bonus_tok))
    }

    /// Verify [current token, draft...] with the full target head. Dense KV-only
    /// models can rewind by position. Qwen35 also needs a recurrent snapshot.
    pub fn verify_speculative_batch(
        &self,
        st: &mut UniversalMetalState,
        tokens: &[u32],
        pos_start: usize,
        sampler: &mut Sampler,
        draft: &[u32],
        recent_tokens: &mut Vec<u32>,
        params: &SamplingParams,
    ) -> Result<(usize, u32), String> {
        let recurrent = self.arch == ArchKind::Qwen35;
        if draft.is_empty()
            || tokens.len() != draft.len() + 1
            || draft.len() > self.lookup_limit()
        {
            return Err("unsupported prompt lookup batch".into());
        }
        if recurrent {
            // Reserve once. A previous rejected batch may still reference
            // the snapshots until the next command buffer restores them.
            self.ensure_mtp_snap(st, MTP_MAX_K)?;
        }
        let (accepted, bonus) = self.verify_lookup_inner(
            st, tokens, pos_start, sampler, draft, recent_tokens, params,
        )?;
        if recurrent && accepted < draft.len() {
            // Slot zero is the state after consuming the current token.
            st.mtp_reconcile = Some(MtpReconcile {
                rollback_slot: Some(accepted),
                pending_h_slot: 0,
                catchup_pos: 0,
                catchup_toks: [0; 8],
                catchup_n: 0,
            });
        }
        Ok((accepted, bonus))
    }

    // Q4_K single-token decode is cheap relative to GDN state snapshots.
    // Only batch strong matches on this path.
    pub fn prefer_long_matches(&self) -> bool {
        self.arch == ArchKind::Qwen35 && self.token_embd.ty == 12
    }

    pub fn lookup_limit(&self) -> usize {
        if self.supports_zero_cost_spec_verify() {
            15
        } else if self.arch == ArchKind::Qwen35
            && self.mtp.is_none()
            && self.max_n_expert == 0
            && self.layers.iter().all(|l| {
                matches!(
                    l.mixer,
                    MixerKind::GatedDeltaNet { s_v: 128, d_conv: 4, .. }
                        | MixerKind::Attention { .. }
                )
            })
        {
            MTP_MAX_K
        } else {
            0
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_lookup_inner(
        &self,
        st: &mut UniversalMetalState,
        tokens: &[u32],
        pos_start: usize,
        sampler: &mut Sampler,
        draft: &[u32],
        recent_tokens: &mut Vec<u32>,
        params: &SamplingParams,
    ) -> Result<(usize, u32), String> {
        debug_assert_eq!(tokens.len(), draft.len() + 1);
        debug_assert!(tokens.len() <= 16);
        let need_logits = 16 * self.vocab_size * 4;
        if st.spec_logits_buf.as_ref().is_none_or(|b| b.len() < need_logits) {
            st.spec_logits_buf = Some(self.device.new_buffer_shared(need_logits)?);
        }
        let pure_greedy = params.temperature <= 1e-5
            && (params.repeat_penalty - 1.0).abs() < 1e-6
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        let use_gpu_cands = !pure_greedy
            && params.temperature > 1e-5
            && params.top_k != 1
            && (params.repeat_penalty - 1.0).abs() < 1e-6
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        if use_gpu_cands && st.spec_meta.as_ref().is_none_or(|b| b.len() < 16 * 4 * 4) {
            st.spec_meta = Some(self.device.new_buffer_shared(16 * 4 * 4)?);
            st.spec_cands_id = Some(self.device.new_buffer_shared(16 * 1024 * 4)?);
            st.spec_cands_val = Some(self.device.new_buffer_shared(16 * 1024 * 4)?);
        }
        if pure_greedy && st.spec_argmax_out.as_ref().is_none_or(|b| b.len() < 16 * 4) {
            st.spec_argmax_out = Some(self.device.new_buffer_shared(16 * 4)?);
        }
        let mode = if pure_greedy {
            OutputMode::GpuGreedyAll
        } else if use_gpu_cands {
            let sp = GpuSampleParams {
                vocab_size: self.vocab_size as u32,
                n_blocks: ((self.vocab_size + 1023) / 1024) as u32,
                out_slot: 0,
                top_k: params.top_k as u32,
                temperature: params.temperature,
                top_p: params.top_p,
                min_p: params.min_p,
                repeat_penalty: 1.0,
                repeat_last_n: 0,
                rng_lo: 1,
                rng_hi: 0,
                _pad: 0,
            };
            OutputMode::GpuStochasticCands(sp)
        } else {
            OutputMode::CpuLogitsAll
        };
        let cb = self.submit_chunk_inner(st, InputTokens::Host(tokens), pos_start, mode)?;
        cb.wait_until_completed();
        if self.profile > 0 {
            let gpu_ms = cb.gpu_duration_ms();
            eprintln!(
                "[universal-prof] spec_verify T={} pos={} gpu={gpu_ms:.2} ms",
                tokens.len(),
                pos_start
            );
        }
        if pure_greedy {
            let am = unsafe {
                st.spec_argmax_out
                    .as_ref()
                    .unwrap()
                    .as_slice::<u32>(tokens.len())
            };
            let mut acc = 0usize;
            while acc < draft.len() && am[acc] == draft[acc] {
                recent_tokens.push(draft[acc]);
                acc += 1;
            }
            return Ok((acc, am[acc]));
        }
        let spec_buf = st.spec_logits_buf.as_ref().unwrap();
        let logits_batch =
            unsafe { spec_buf.as_mut_slice::<f32>(tokens.len() * self.vocab_size) };
        if use_gpu_cands {
            let meta = unsafe { st.spec_meta.as_ref().unwrap().as_slice::<u32>(tokens.len() * 4) };
            let cids = unsafe {
                st.spec_cands_id
                    .as_ref()
                    .unwrap()
                    .as_slice::<u32>(tokens.len() * 1024)
            };
            let cvals = unsafe {
                st.spec_cands_val
                    .as_ref()
                    .unwrap()
                    .as_slice::<f32>(tokens.len() * 1024)
            };
            return Ok(sampler.verify_draft_from_gpu_cands(
                meta,
                cids,
                cvals,
                logits_batch,
                self.vocab_size,
                draft,
                recent_tokens,
                params,
            ));
        }
        Ok(sampler.verify_draft(logits_batch, self.vocab_size, draft, recent_tokens, params))
    }

    pub fn submit_prefill_batch_greedy(
        &self,
        st: &mut UniversalMetalState,
        tokens: &[u32],
        pos_start: usize,
        out_slot: usize,
    ) -> Result<PendingGreedy, String> {
        let sp = GpuSampleParams {
            vocab_size: self.vocab_size as u32,
            n_blocks: ((self.vocab_size + 1023) / 1024) as u32,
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
        st: &mut UniversalMetalState,
        tokens: &[u32],
        pos_start: usize,
        sample: GpuSampleParams,
    ) -> Result<PendingGreedy, String> {
        if tokens.is_empty() {
            return Err("empty prefill tokens".into());
        }
        let max_chunk = tokens.len().min(self.prefill_chunk);
        self.ensure_batch_cap(st, max_chunk)?;

        let mut offset = 0usize;
        let mut slot = 0usize;
        let mut in_flight: [Option<OwnedMetalCmdBuf>; 2] = [None, None];
        let mut last_pending = None;
        while offset < tokens.len() {
            if let Some(old_cb) = in_flight[slot].take() {
                old_cb.wait_until_completed();
            }
            let chunk_len = (tokens.len() - offset).min(self.prefill_chunk);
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
            if is_last {
                last_pending = Some(PendingGreedy {
                    cb,
                    pos: pos_start + offset,
                    t_len: chunk_len,
                    out_slot: sample.out_slot as usize,
                });
            } else {
                in_flight[slot] = Some(cb);
                slot ^= 1;
            }
            offset += chunk_len;
        }
        Ok(last_pending.unwrap())
    }

    pub fn submit_chained_greedy(
        &self,
        st: &mut UniversalMetalState,
        in_slot: usize,
        pos: usize,
        out_slot: usize,
    ) -> Result<PendingGreedy, String> {
        let sp = GpuSampleParams {
            vocab_size: self.vocab_size as u32,
            n_blocks: ((self.vocab_size + 1023) / 1024) as u32,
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
        st: &mut UniversalMetalState,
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

    /// Submit a single host token with on-GPU sampling (used right after speculative verify to resume 2-deep chaining!).
    pub fn submit_token_sample(
        &self,
        st: &mut UniversalMetalState,
        token: u32,
        pos: usize,
        sample: GpuSampleParams,
    ) -> Result<PendingGreedy, String> {
        let cb = self.submit_chunk_inner(
            st,
            InputTokens::Host(&[token]),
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

    pub fn finish_greedy(&self, st: &UniversalMetalState, pending: PendingGreedy) -> u32 {
        pending.cb.wait_until_completed();
        if self.profile > 0 {
            let gpu_ms = pending.cb.gpu_duration_ms();
            eprintln!(
                "[universal-prof] T={} pos={} greedy_chain=true gpu={gpu_ms:.2} ms ({:.1} tok/s)",
                pending.t_len,
                pending.pos,
                (pending.t_len as f64) / (gpu_ms.max(1e-3) / 1e3)
            );
        }
        unsafe { st.argmax_out.as_slice::<u32>(4)[pending.out_slot & 3] }
    }

    // Verification rows are independent. Dispatch them along grid.y to avoid
    // serializing a pair of reductions or five candidate passes per token.
    fn encode_verify_argmax(
        &self, enc: &MetalComputeEncoder<'_>, st: &UniversalMetalState,
        spec_buf: &MetalBuffer, am_out: &MetalBuffer, t_len: usize,
    ) {
        let vocab_u32 = self.vocab_size as u32;
        let n_blocks = ((self.vocab_size + 1023) / 1024) as u32;
        let slot_u32 = 0u32;
        enc.set_pipeline(&self.pso.argmax_s1);
        enc.set_buffer(spec_buf, 0, 0);
        enc.set_buffer(&st.argmax_vals, 0, 1);
        enc.set_buffer(&st.argmax_idxs, 0, 2);
        enc.set_bytes(&vocab_u32, 3);
        enc.dispatch_threadgroups(
            MtlSize::new(n_blocks as usize, t_len, 1),
            MtlSize::new(256, 1, 1),
        );

        enc.set_pipeline(&self.pso.argmax_s2);
        enc.set_buffer(&st.argmax_vals, 0, 0);
        enc.set_buffer(&st.argmax_idxs, 0, 1);
        enc.set_buffer(am_out, 0, 2);
        enc.set_bytes(&n_blocks, 3);
        enc.set_bytes(&slot_u32, 4);
        enc.dispatch_threadgroups(MtlSize::new(1, t_len, 1), MtlSize::new(256, 1, 1));
    }

    fn encode_verify_candidates(
        &self, enc: &MetalComputeEncoder<'_>, st: &UniversalMetalState,
        spec_buf: &MetalBuffer, mut sp: GpuSampleParams, t_len: usize,
    ) {
        let s_meta = st.spec_meta.as_ref().unwrap();
        let s_cid = st.spec_cands_id.as_ref().unwrap();
        let s_cval = st.spec_cands_val.as_ref().unwrap();
        let vocab_u32 = self.vocab_size as u32;
        let n_blocks = ((self.vocab_size + 1023) / 1024) as u32;
        sp._pad |= 2; // multi-row cands mode: do not touch out_tok/recent_ring in u_sample_prep

        enc.set_pipeline(&self.pso.argmax_s1);
        enc.set_buffer(spec_buf, 0, 0);
        enc.set_buffer(&st.argmax_vals, 0, 1);
        enc.set_buffer(&st.argmax_idxs, 0, 2);
        enc.set_bytes(&vocab_u32, 3);
        enc.dispatch_threadgroups(
            MtlSize::new(n_blocks as usize, t_len, 1),
            MtlSize::new(256, 1, 1),
        );

        enc.set_pipeline(&self.pso.sample_prep);
        enc.set_buffer(&st.argmax_vals, 0, 0);
        enc.set_buffer(&st.argmax_idxs, 0, 1);
        enc.set_buffer(s_meta, 0, 2);
        enc.set_buffer(s_cid, 0, 3);
        enc.set_buffer(s_cval, 0, 4);
        enc.set_buffer(&st.argmax_out, 0, 5);
        enc.set_buffer(&st.recent_ring, 0, 6);
        enc.set_bytes(&sp, 7);
        enc.dispatch_threadgroups(MtlSize::new(1, t_len, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&self.pso.sample_hist);
        enc.set_buffer(spec_buf, 0, 0);
        enc.set_buffer(s_meta, 0, 1);
        enc.set_buffer(&st.sample_hist, 0, 2);
        enc.set_bytes(&sp, 3);
        enc.dispatch_threadgroups(
            MtlSize::new(n_blocks as usize, t_len, 1),
            MtlSize::new(256, 1, 1),
        );

        enc.set_pipeline(&self.pso.sample_cutoff);
        enc.set_buffer(s_meta, 0, 0);
        enc.set_buffer(&st.sample_hist, 0, 1);
        enc.set_bytes(&sp, 2);
        enc.dispatch_threadgroups(MtlSize::new(1, t_len, 1), MtlSize::new(128, 1, 1));

        enc.set_pipeline(&self.pso.sample_collect);
        enc.set_buffer(spec_buf, 0, 0);
        enc.set_buffer(s_meta, 0, 1);
        enc.set_buffer(s_cid, 0, 2);
        enc.set_buffer(s_cval, 0, 3);
        enc.set_bytes(&sp, 4);
        enc.dispatch_threadgroups(
            MtlSize::new(n_blocks as usize, t_len, 1),
            MtlSize::new(256, 1, 1),
        );
    }

    fn submit_chunk_inner(
        &self,
        st: &mut UniversalMetalState,
        input: InputTokens<'_>,
        pos_start: usize,
        mode: OutputMode,
    ) -> Result<OwnedMetalCmdBuf, String> {
        let (t_len, host_tok_byte_off) = match input {
            InputTokens::Host(tokens) => (tokens.len(), 0usize),
            InputTokens::HostSlot(tokens, slot) => (tokens.len(), (slot & 1) * self.prefill_chunk * 4),
            InputTokens::ArgmaxSlot(_) => (1, 0usize),
        };
        if pos_start + t_len > st.max_seq_len {
            return Err(format!(
                "sequence position {} exceeds configured context length {}",
                pos_start + t_len - 1,
                st.max_seq_len
            ));
        }

        let pending_rec = if st.needs_clear {
            st.mtp_reconcile = None;
            None
        } else {
            st.mtp_reconcile.take()
        };
        let need_cap = t_len.max(pending_rec.as_ref().map_or(0, |r| r.catchup_n));
        self.ensure_batch_cap(st, need_cap)?;

        if let Some(ref r) = pending_rec {
            if r.catchup_n > 0 {
                unsafe {
                    let dst = st
                        .mtp_catchup_toks
                        .as_ref()
                        .unwrap()
                        .as_mut_slice::<u32>(r.catchup_n);
                    dst.copy_from_slice(&r.catchup_toks[..r.catchup_n]);
                }
            }
        }
        match input {
            InputTokens::Host(tokens) => unsafe {
                let dst = st.tokens_buf.as_mut_slice::<u32>(t_len);
                dst.copy_from_slice(tokens);
            },
            InputTokens::HostSlot(tokens, slot) => unsafe {
                let base = (slot & 1) * self.prefill_chunk;
                let dst = st.tokens_buf.as_mut_slice::<u32>(2 * self.prefill_chunk);
                dst[base..base + t_len].copy_from_slice(tokens);
            },
            InputTokens::ArgmaxSlot(_) => {}
        }

        if self.profile >= 2 && t_len == 1 && (pos_start == 18 || pos_start == 300) {
            self.profile_decode_breakdown(st, pos_start);
        }

        let pool = AutoreleasePool::new();
        let cb = self.queue.command_buffer(&pool);
        if st.needs_clear {
            if st.conv_state.is_some()
                || st.ssm_state.is_some()
                || st.ple_prev_buf.is_some()
                || st.ple_conv_state.is_some()
                || st.mtp_pending_h.is_some()
            {
                let blit = cb.blit_encoder();
                if let Some(ref c) = st.conv_state {
                    blit.fill_buffer(c, 0, c.len(), 0);
                }
                if let Some(ref s) = st.ssm_state {
                    blit.fill_buffer(s, 0, s.len(), 0);
                }
                if let Some(ref p) = st.ple_prev_buf {
                    blit.fill_buffer(p, 0, p.len(), 0xFF);
                }
                if let Some(ref pc) = st.ple_conv_state {
                    blit.fill_buffer(pc, 0, pc.len(), 0);
                }
                if let Some(ref mh) = st.mtp_pending_h {
                    blit.fill_buffer(mh, 0, mh.len(), 0);
                }
                blit.end();
            }
            st.needs_clear = false;
        } else if let Some(ref r) = pending_rec {
            self.encode_mtp_reconcile_blit(&cb, st, r);
        }

        let enc = cb.compute_encoder();
        if let Some(ref r) = pending_rec {
            self.encode_mtp_reconcile_catchup(&enc, st, r);
        }

        // 1. Token Embedding Lookup -> st.x [T, n_embd]
        {
            let ep = EmbedLookupParams {
                emb_off: self.token_embd.off,
                ty: self.token_embd.ty,
                n_embd: self.n_embd as u32,
                vocab_size: self.vocab_size as u32,
                scale: self.embd_scale,
            };
            enc.set_pipeline(&self.pso.embed_lookup);
            enc.set_buffer(&self.weight_bufs[self.token_embd.shard], 0, 0);
            match input {
                InputTokens::Host(_) | InputTokens::HostSlot(_, _) => {
                    enc.set_buffer(&st.tokens_buf, host_tok_byte_off, 1)
                }
                InputTokens::ArgmaxSlot(slot) => enc.set_buffer(&st.argmax_out, (slot & 3) * 4, 1),
            }
            enc.set_buffer(&st.x, 0, 2);
            enc.set_bytes(&ep, 3);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
        }

        // Projected rows already have LM scale. Overwrite only the intersection
        // with this chunk, preserving positions and ordinary token embeddings.
        let enc = if let Some((start, image)) = &st.image_rows {
            let stride = self.n_embd * 4;
            let lo = (*start).max(pos_start);
            let hi = (start + image.len() / stride).min(pos_start + t_len);
            if lo < hi {
                enc.end();
                let blit = cb.blit_encoder();
                blit.copy_buffer(image, (lo - start) * stride, &st.x, (lo - pos_start) * stride, (hi - lo) * stride);
                blit.end();
                cb.compute_encoder()
            } else { enc }
        } else { enc };

        if let Some(g) = &self.gemma_inputs {
            let (table, project) = st.gemma_rows.as_ref().unwrap();
            let ep = EmbedLookupParams {
                emb_off: g.table.off, ty: g.table.ty, n_embd: g.table.cols as u32,
                vocab_size: self.vocab_size as u32, scale: 16.0 * std::f32::consts::FRAC_1_SQRT_2,
            };
            enc.set_pipeline(&self.pso.embed_lookup);
            enc.set_buffer(&self.weight_bufs[g.table.shard], 0, 0);
            match input {
                InputTokens::Host(_) | InputTokens::HostSlot(_, _) =>
                    enc.set_buffer(&st.tokens_buf, host_tok_byte_off, 1),
                InputTokens::ArgmaxSlot(slot) => enc.set_buffer(&st.argmax_out, (slot & 3) * 4, 1),
            }
            enc.set_buffer(table, 0, 2);
            enc.set_bytes(&ep, 3);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
            self.encode_linear(&enc, st, g.projection, &st.x, project, g.table.cols, self.n_embd, t_len, false);
        }

        // 1b. Qwen4Exp Hyper-Connection init (broadcast x -> res_hc [T, hc, n_embd]) + PLE hash & gather
        if self.hc_mult > 1 {
            let hp = UHcInitParams {
                n_embd: self.n_embd as u32,
                hc_mult: self.hc_mult as u32,
                t_len: t_len as u32,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.hc_init);
            enc.set_buffer(&st.x, 0, 0);
            enc.set_buffer(st.res_hc.as_ref().unwrap(), 0, 1);
            enc.set_bytes(&hp, 2);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
        }
        if let Some(ref pcfg) = self.ple_cfg {
            let hp = UPleHashParams {
                mult: pcfg.mult,
                head_offsets: pcfg.head_offsets,
                head_vocab_sizes: pcfg.head_vocab_sizes,
                t_len: t_len as u32,
                ngram_size: pcfg.ngram_size as u32,
                heads_per_ngram: pcfg.heads_per_ngram as u32,
                n_heads: pcfg.n_heads as u32,
                eos_token_id: pcfg.eos_token_id,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.ple_hash);
            match input {
                InputTokens::Host(_) | InputTokens::HostSlot(_, _) => {
                    enc.set_buffer(&st.tokens_buf, host_tok_byte_off, 0)
                }
                InputTokens::ArgmaxSlot(slot) => enc.set_buffer(&st.argmax_out, (slot & 3) * 4, 0),
            }
            enc.set_buffer(st.ple_prev_buf.as_ref().unwrap(), 0, 1);
            enc.set_buffer(st.ple_row_ids.as_ref().unwrap(), 0, 2);
            enc.set_bytes(&hp, 3);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

            let gp = UPleGatherParams {
                table_off: pcfg.table.off,
                ty: pcfg.table.ty,
                head_dim: pcfg.head_dim as u32,
                n_heads: pcfg.n_heads as u32,
                t_len: t_len as u32,
                scale: pcfg.scale,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.ple_gather);
            enc.set_buffer(&self.weight_bufs[pcfg.table.shard], 0, 0);
            enc.set_buffer(st.ple_row_ids.as_ref().unwrap(), 0, 1);
            enc.set_buffer(st.ple_emb.as_ref().unwrap(), 0, 2);
            enc.set_bytes(&gp, 3);
            enc.dispatch_threadgroups(MtlSize::new(pcfg.n_heads, t_len, 1), MtlSize::new(128, 1, 1));
        }

        // The mixer must write KV/recurrent state for every token. Only the
        // final layer's position-wise FFN can drop rows. Keep a four-row
        // tail to stay on the same batched Metal 4 path as the full prompt.
        let head_rows = if t_len >= 64 && self.m4.is_some() && self.gemma_inputs.is_none()
            && self.mtp.is_none() && self.hc_head.is_none()
            && matches!(mode, OutputMode::CpuLogits | OutputMode::GpuSample(_))
        {
            4
        } else {
            t_len
        };

        // 2. Layers
        let mut prev_did_norm = false;
        let n_layers = self.layers.len();
        let verify_snap = if self.arch == ArchKind::Qwen35
            && matches!(mode, OutputMode::CpuLogitsAll | OutputMode::GpuGreedyAll | OutputMode::GpuStochasticCands(_))
        {
            st.mtp_snap.as_ref()
        } else {
            None
        };
        for (li, layer) in self.layers.iter().enumerate() {
            let next_norm = if li + 1 < n_layers {
                if self.layers[li + 1].ple.is_some() {
                    None
                } else {
                    Some(self.layers[li + 1].attn_norm)
                }
            } else {
                Some(self.output_norm)
            };
            if let Some(g) = &self.gemma_inputs {
                let block = &g.blocks[li];
                self.encode_layer(&enc, st, layer, pos_start, t_len, false, None, t_len, verify_snap);
                self.encode_linear(&enc, st, block.gate, &st.x, &st.xb, 256, self.n_embd, t_len, false);
                let (table, project) = st.gemma_rows.as_ref().unwrap();
                let args = [li as u32, g.table.cols as u32, (self.rms_eps * self.n_embd as f32).to_bits()];
                enc.set_pipeline(&self.pso.gemma_input_gate);
                enc.set_buffer(&st.xb, 0, 0);
                enc.set_buffer(table, 0, 1);
                enc.set_buffer(project, 0, 2);
                enc.set_buffer(&self.weight_bufs[g.norm.shard], g.norm.off as usize, 3);
                enc.set_bytes(&args, 4);
                enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
                self.encode_linear(&enc, st, block.projection, &st.xb, &st.xb2, self.n_embd, 256, t_len, false);
                self.encode_rmsnorm(&enc, Some(block.norm), &st.xb2, &st.x, self.n_embd, t_len, true, 1.0);
                if let Some(sc) = block.scale {
                    let n = t_len * self.n_embd;
                    let sp = UWeightScaleParams { scale_off: sc.off, n: n as u32, _pad: 0 };
                    enc.set_pipeline(&self.pso.mul_weight_scalar);
                    enc.set_buffer(&self.weight_bufs[sc.shard], 0, 0);
                    enc.set_buffer(&st.x, 0, 1);
                    enc.set_bytes(&sp, 2);
                    enc.dispatch_threadgroups(MtlSize::new(n.div_ceil(256), 1, 1), MtlSize::new(256, 1, 1));
                }
                continue;
            }
            prev_did_norm = self.encode_layer(&enc, st, layer, pos_start, t_len, prev_did_norm, next_norm, if li + 1 == n_layers { head_rows } else { t_len }, verify_snap);
        }

        // 3. Final RMSNorm / HC head mix -> st.xb [T, n_embd]
        if let Some(hc_h) = self.hc_head {
            self.encode_hc_mix(&enc, st, hc_h, t_len, false, prev_did_norm);
        } else if !prev_did_norm {
            self.encode_rmsnorm(
                &enc,
                Some(self.output_norm),
                &st.x,
                &st.xb,
                self.n_embd,
                head_rows,
                false,
                1.0,
            );
        }

        let last_off_bytes = (head_rows - 1) * self.n_embd * 4;
        match mode {
            OutputMode::CpuLogits => {
                self.encode_matvec_off_h(
                    &enc,
                    self.output_weight,
                    &st.xb,
                    last_off_bytes,
                    &st.logits_buf,
                    0,
                    self.vocab_size,
                    self.n_embd,
                    1,
                    false,
                    1.0,
                    self.final_softcap,
                );
            }
            OutputMode::CpuLogitsAll
            | OutputMode::GpuGreedyAll
            | OutputMode::GpuStochasticCands(_) => {
                let is_gpu_greedy = matches!(mode, OutputMode::GpuGreedyAll);
                let spec_buf = st.spec_logits_buf.as_ref().unwrap();
                let did_batched = self.encode_small_t_quant(
                    &enc,
                    self.output_weight,
                    &st.xb,
                    spec_buf,
                    self.vocab_size,
                    self.n_embd,
                    t_len,
                    false,
                ) || if t_len >= 2 && self.m4.is_some() && self.n_embd % 32 == 0 {
                    self.encode_f32_to_f16(&enc, &st.xb, &st.x_half, t_len * self.n_embd);
                    self.encode_mm_half(
                        &enc,
                        self.output_weight,
                        &st.x_half,
                        spec_buf,
                        self.vocab_size,
                        self.n_embd,
                        t_len,
                        false,
                    );
                    true
                } else {
                    false
                };
                if did_batched {
                    if !is_gpu_greedy && self.final_softcap > 0.0 {
                        let total = t_len * self.vocab_size;
                        let sp = USoftcapParams {
                            n: total as u32,
                            softcap: self.final_softcap,
                        };
                        enc.set_pipeline(&self.pso.softcap_f32);
                        enc.set_buffer(spec_buf, 0, 0);
                        enc.set_bytes(&sp, 1);
                        enc.dispatch_threadgroups(
                            MtlSize::new((total + 255) / 256, 1, 1),
                            MtlSize::new(256, 1, 1),
                        );
                    }
                } else {
                    let sc = if is_gpu_greedy { 0.0 } else { self.final_softcap };
                    for t in 0..t_len {
                        self.encode_matvec_off_h(
                            &enc,
                            self.output_weight,
                            &st.xb,
                            t * self.n_embd * 4,
                            spec_buf,
                            t * self.vocab_size * 4,
                            self.vocab_size,
                            self.n_embd,
                            1,
                            false,
                            1.0,
                            sc,
                        );
                    }
                }
                if is_gpu_greedy {
                    // Loop 12: 2D-batched argmax (grid.y = t_len): collapses 2*T serial dispatches down to 2!
                    let am_out = st.spec_argmax_out.as_ref().unwrap();
                    self.encode_verify_argmax(&enc, st, spec_buf, am_out, t_len);
                } else if let OutputMode::GpuStochasticCands(sp) = mode {
                    self.encode_verify_candidates(&enc, st, spec_buf, sp, t_len);
                }
            }
            OutputMode::GpuSample(mut sp) => {
                let n_blocks = ((self.vocab_size + 1023) / 1024) as u32;
                sp.vocab_size = self.vocab_size as u32;
                sp.n_blocks = n_blocks;
                sp.out_slot &= 3;
                let pure_greedy = sp.is_pure_greedy();
                let softcap = if pure_greedy { 0.0 } else { self.final_softcap };
                self.encode_matvec_off_h(
                    &enc,
                    self.output_weight,
                    &st.xb,
                    last_off_bytes,
                    &st.logits_buf,
                    0,
                    self.vocab_size,
                    self.n_embd,
                    1,
                    false,
                    1.0,
                    softcap,
                );
                if pure_greedy {
                    let vocab_u32 = self.vocab_size as u32;
                    let slot_u32 = sp.out_slot;

                    enc.set_pipeline(&self.pso.argmax_s1);
                    enc.set_buffer(&st.logits_buf, 0, 0);
                    enc.set_buffer(&st.argmax_vals, 0, 1);
                    enc.set_buffer(&st.argmax_idxs, 0, 2);
                    enc.set_bytes(&vocab_u32, 3);
                    enc.dispatch_threadgroups(
                        MtlSize::new(n_blocks as usize, 1, 1),
                        MtlSize::new(256, 1, 1),
                    );

                    enc.set_pipeline(&self.pso.argmax_s2);
                    enc.set_buffer(&st.argmax_vals, 0, 0);
                    enc.set_buffer(&st.argmax_idxs, 0, 1);
                    enc.set_buffer(&st.argmax_out, 0, 2);
                    enc.set_bytes(&n_blocks, 3);
                    enc.set_bytes(&slot_u32, 4);
                    enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
                } else {
                    let vocab_u32 = self.vocab_size as u32;
                    if sp.repeat_penalty > 1.0 && sp.repeat_last_n > 0 {
                        enc.set_pipeline(&self.pso.apply_repeat_penalty);
                        enc.set_buffer(&st.logits_buf, 0, 0);
                        enc.set_buffer(&st.recent_ring, 0, 1);
                        enc.set_bytes(&sp, 2);
                        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(64, 1, 1));
                    }

                    enc.set_pipeline(&self.pso.argmax_s1);
                    enc.set_buffer(&st.logits_buf, 0, 0);
                    enc.set_buffer(&st.argmax_vals, 0, 1);
                    enc.set_buffer(&st.argmax_idxs, 0, 2);
                    enc.set_bytes(&vocab_u32, 3);
                    enc.dispatch_threadgroups(
                        MtlSize::new(n_blocks as usize, 1, 1),
                        MtlSize::new(256, 1, 1),
                    );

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
                        enc.set_pipeline(&self.pso.sample_hist);
                        enc.set_buffer(&st.logits_buf, 0, 0);
                        enc.set_buffer(&st.sample_meta, 0, 1);
                        enc.set_buffer(&st.sample_hist, 0, 2);
                        enc.set_bytes(&sp, 3);
                        enc.dispatch_threadgroups(
                            MtlSize::new(n_blocks as usize, 1, 1),
                            MtlSize::new(256, 1, 1),
                        );

                        enc.set_pipeline(&self.pso.sample_cutoff);
                        enc.set_buffer(&st.sample_meta, 0, 0);
                        enc.set_buffer(&st.sample_hist, 0, 1);
                        enc.set_bytes(&sp, 2);
                        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));

                        enc.set_pipeline(&self.pso.sample_collect);
                        enc.set_buffer(&st.logits_buf, 0, 0);
                        enc.set_buffer(&st.sample_meta, 0, 1);
                        enc.set_buffer(&st.sample_cands_id, 0, 2);
                        enc.set_buffer(&st.sample_cands_val, 0, 3);
                        enc.set_bytes(&sp, 4);
                        enc.dispatch_threadgroups(
                            MtlSize::new(n_blocks as usize, 1, 1),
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
                self.encode_copy_off(&enc, &st.xb, last_off_bytes, &st.hidden_buf, 0, self.n_embd);
            }
        }

        // 4. Optional MTP catch-up: populate MTP KV & QSA for [pos_start .. pos_start + t_len)
        //    and stash trunk's last hidden row into st.mtp_pending_h (100% GPU-resident!).
        if let Some(ref mtp) = self.mtp {
            let hc_dim = self.hc_mult * self.n_embd;
            let ep = EmbedLookupParams {
                emb_off: self.token_embd.off,
                ty: self.token_embd.ty,
                n_embd: self.n_embd as u32,
                vocab_size: self.vocab_size as u32,
                scale: self.embd_scale,
            };
            enc.set_pipeline(&self.pso.embed_lookup);
            enc.set_buffer(&self.weight_bufs[self.token_embd.shard], 0, 0);
            match input {
                InputTokens::Host(_) | InputTokens::HostSlot(_, _) => {
                    enc.set_buffer(&st.tokens_buf, host_tok_byte_off, 1)
                }
                InputTokens::ArgmaxSlot(slot) => enc.set_buffer(&st.argmax_out, (slot & 3) * 4, 1),
            }
            enc.set_buffer(&st.xb2, 0, 2);
            enc.set_bytes(&ep, 3);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));

            let h_buf = st.res_hc.as_ref().unwrap_or(&st.x);
            let pending_h = st.mtp_pending_h.as_ref().unwrap();
            let eh_in = st.mtp_eh_in.as_ref().unwrap();
            let mp = UMtpEhPrepParams {
                enorm_off: mtp.enorm.off,
                hnorm_off: mtp.hnorm.off,
                n_embd: self.n_embd as u32,
                hc_mult: self.hc_mult as u32,
                t_len: t_len as u32,
                shift_mode: 1,
                eps: self.rms_eps,
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.mtp_eh_prep);
            enc.set_buffer(&self.weight_bufs[mtp.enorm.shard], 0, 0);
            enc.set_buffer(&self.weight_bufs[mtp.hnorm.shard], 0, 1);
            enc.set_buffer(&st.xb2, 0, 2);
            enc.set_buffer(pending_h, 0, 3);
            enc.set_buffer(h_buf, 0, 4);
            enc.set_buffer(eh_in, 0, 5);
            enc.set_bytes(&mp, 6);
            enc.dispatch_threadgroups(MtlSize::new(self.hc_mult, t_len, 1), MtlSize::new(256, 1, 1));

            // Save h_{pos_start + t_len - 1} into mtp_pending_h BEFORE eh_proj overwrites h_buf!
            self.encode_copy_off(&enc, h_buf, (t_len - 1) * hc_dim * 4, pending_h, 0, hc_dim);

            self.encode_linear(
                &enc,
                st,
                mtp.eh_proj,
                eh_in,
                h_buf,
                self.n_embd,
                2 * self.n_embd,
                t_len * self.hc_mult,
                false,
            );
            let _ = self.encode_layer(&enc, st, &mtp.layer, pos_start, t_len, false, None, t_len, None);
        }

        enc.end();
        let owned = cb.retain_owned();
        cb.commit();
        if self.profile >= 3 && t_len >= 64 && pos_start == 0 {
            owned.wait_until_completed();
            self.profile_prefill_breakdown(st, t_len);
        }
        Ok(owned)
    }

    fn profile_decode_breakdown(&self, st: &UniversalMetalState, pos: usize) {
        let mut ms_mixer_proj = 0.0f64;
        let mut ms_mixer_attn = 0.0f64;
        let mut ms_router = 0.0f64;
        let mut ms_moe_gu = 0.0f64;
        let mut ms_moe_down = 0.0f64;
        let mut ms_dense_ffn = 0.0f64;
        let mut ms_norms = 0.0f64;
        let mut ms_hc = 0.0f64;
        let mut ms_lm_head = 0.0f64;
        let n_embd = self.n_embd;

        macro_rules! time_gpu {
            ($acc:expr, $body:expr) => {{
                let pool = AutoreleasePool::new();
                let cb = self.queue.command_buffer(&pool);
                let enc = cb.compute_encoder();
                $body(&enc);
                enc.end();
                cb.commit();
                cb.wait_until_completed();
                $acc += cb.gpu_duration_ms();
            }};
        }

        for (li, layer) in self.layers.iter().enumerate() {
            if let Some(hc_a) = layer.hc_attn {
                let skip_a = li > 0 && layer.ple.is_none();
                time_gpu!(ms_hc, |enc: &MetalComputeEncoder<'_>| {
                    self.encode_hc_mix(enc, st, hc_a, 1, true, skip_a);
                    if let Some(hc_f) = layer.hc_ffn {
                        self.encode_hc_combine_norm(enc, st, &st.xb2, hc_f.norm, 1);
                    } else {
                        self.encode_hc_combine(enc, st, &st.xb2, 1);
                    }
                });
            } else {
                time_gpu!(ms_norms, |enc: &MetalComputeEncoder<'_>| {
                    self.encode_rmsnorm(enc, Some(layer.attn_norm), &st.x, &st.xb, n_embd, 1, false, 1.0);
                });
            }
            if let Some(hc_f) = layer.hc_ffn {
                let next_n = if li + 1 < self.layers.len() {
                    if self.layers[li + 1].ple.is_some() { None } else { Some(self.layers[li + 1].attn_norm) }
                } else {
                    Some(self.output_norm)
                };
                time_gpu!(ms_hc, |enc: &MetalComputeEncoder<'_>| {
                    self.encode_hc_mix(enc, st, hc_f, 1, true, true);
                    if let Some(nn) = next_n {
                        self.encode_hc_combine_norm(enc, st, &st.xb2, nn, 1);
                    } else {
                        self.encode_hc_combine(enc, st, &st.xb2, 1);
                    }
                });
            }
            match &layer.mixer {
                MixerKind::Attention {
                    wq, wk, wv, wo, w_attn_gate,
                    n_head, n_head_kv, head_dim,
                    has_q_gate, is_swa, n_swa, attn_scale, kv_layer_idx, ..
                } => {
                    let qs = if *has_q_gate { head_dim * 2 } else { *head_dim };
                    let kv_dim = n_head_kv * head_dim;
                    time_gpu!(ms_mixer_proj, |enc: &MetalComputeEncoder<'_>| {
                        if wq.ty == wk.ty && wv.is_none_or(|v| v.ty == wq.ty) && (n_head * qs) % 2 == 0 && kv_dim % 2 == 0 && quant_slot(wq.ty).is_some() {
                            let qslot = quant_slot(wq.ty).unwrap();
                            let (wv_shard, wv_off, has_v) = match wv { Some(v) => (v.shard, v.off, 1u32), None => (wk.shard, wk.off, 0u32) };
                            let total_rows = n_head * qs + kv_dim + if has_v != 0 { kv_dim } else { 0 };
                            let qp = UQkvProjParams { wq_off: wq.off, wk_off: wk.off, wv_off, q_dim: (n_head * qs) as u32, kv_dim: kv_dim as u32, k: n_embd as u32, has_v };
                            if (wq.ty == 8 || wq.ty == 2) && (n_head * qs) % 4 == 0 && kv_dim % 4 == 0 && n_embd >= 512 {
                                enc.set_pipeline(if wq.ty == 8 { &self.pso.qkv_4r_q8_0 } else { &self.pso.qkv_4r_q4_0 });
                                enc.set_buffer(&self.weight_bufs[wq.shard], 0, 0); enc.set_buffer(&self.weight_bufs[wk.shard], 0, 1); enc.set_buffer(&self.weight_bufs[wv_shard], 0, 2);
                                enc.set_buffer(&st.xb, 0, 3); enc.set_buffer(&st.q_buf, 0, 4); enc.set_buffer(&st.k_buf, 0, 5); enc.set_buffer(&st.v_buf, 0, 6); enc.set_bytes(&qp, 7);
                                enc.dispatch_threadgroups(MtlSize::new(total_rows / 4, 1, 1), MtlSize::new(32, 4, 1));
                            } else {
                                enc.set_pipeline(&self.pso.qkv_proj[qslot]);
                                enc.set_buffer(&self.weight_bufs[wq.shard], 0, 0); enc.set_buffer(&self.weight_bufs[wk.shard], 0, 1); enc.set_buffer(&self.weight_bufs[wv_shard], 0, 2);
                                enc.set_buffer(&st.xb, 0, 3); enc.set_buffer(&st.q_buf, 0, 4); enc.set_buffer(&st.k_buf, 0, 5); enc.set_buffer(&st.v_buf, 0, 6); enc.set_bytes(&qp, 7);
                                enc.dispatch_threadgroups(MtlSize::new((total_rows + 1) / 2, 1, 1), MtlSize::new(32, 4, 1));
                            }
                        } else {
                            self.encode_matvec(enc, *wq, &st.xb, &st.q_buf, n_head * qs, n_embd, 1, false);
                            self.encode_matvec(enc, *wk, &st.xb, &st.k_buf, kv_dim, n_embd, 1, false);
                            if let Some(wv_t) = wv { self.encode_matvec(enc, *wv_t, &st.xb, &st.v_buf, kv_dim, n_embd, 1, false); }
                        }
                        if let Some(wg) = w_attn_gate {
                            self.encode_matvec(enc, *wg, &st.xb, st.attn_gate_buf.as_ref().unwrap(), n_head * head_dim, n_embd, 1, false);
                        }
                        self.encode_matvec_h(enc, *wo, &st.attn_out, &st.xb2, n_embd, n_head * head_dim, 1, false);
                    });
                    time_gpu!(ms_mixer_attn, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_flash_decode_gqa(
                            enc, st, *kv_layer_idx, *n_head, *n_head_kv, *head_dim, qs,
                            *has_q_gate, *is_swa, *n_swa, *attn_scale, pos,
                        );
                    });
                }
                MixerKind::LfmShortConv { in_proj, out_proj, .. } => {
                    time_gpu!(ms_mixer_proj, |enc: &MetalComputeEncoder<'_>| {
                        let sc_bcx = st.sc_bcx.as_ref().unwrap();
                        self.encode_matvec(enc, *in_proj, &st.xb, sc_bcx, 3 * n_embd, n_embd, 1, false);
                        self.encode_matvec(enc, *out_proj, &st.xb2, &st.xb2, n_embd, n_embd, 1, false);
                    });
                }
                MixerKind::GatedDeltaNet {
                    wqkv, wgate, ssm_ba, ssm_ba_mode, ssm_conv1d, ssm_dt_bias, ssm_a, ssm_norm, ssm_out,
                    num_k_heads, num_v_heads, s_v, d_conv, head_map_mode, gdn_layer_idx, ..
                } => {
                    let conv_dim = 2 * num_k_heads * s_v + num_v_heads * s_v;
                    let d_inner = num_v_heads * s_v;
                    time_gpu!(ms_mixer_proj, |enc: &MetalComputeEncoder<'_>| {
                        if wqkv.ty == wgate.ty && conv_dim % 2 == 0 && d_inner % 2 == 0 && quant_slot(wqkv.ty).is_some() {
                            let qslot = quant_slot(wqkv.ty).unwrap();
                            let qp = UQkvProjParams {
                                wq_off: wqkv.off, wk_off: wgate.off, wv_off: wgate.off,
                                q_dim: conv_dim as u32, kv_dim: d_inner as u32, k: n_embd as u32, has_v: 0,
                            };
                            enc.set_pipeline(&self.pso.qkv_proj[qslot]);
                            enc.set_buffer(&self.weight_bufs[wqkv.shard], 0, 0);
                            enc.set_buffer(&self.weight_bufs[wgate.shard], 0, 1);
                            enc.set_buffer(&self.weight_bufs[wgate.shard], 0, 2);
                            enc.set_buffer(&st.xb, 0, 3);
                            enc.set_buffer(st.gdn_qkv.as_ref().unwrap(), 0, 4);
                            enc.set_buffer(st.gdn_z.as_ref().unwrap(), 0, 5);
                            enc.set_buffer(st.gdn_z.as_ref().unwrap(), 0, 6);
                            enc.set_bytes(&qp, 7);
                            enc.dispatch_threadgroups(MtlSize::new((conv_dim + d_inner) / 2, 1, 1), MtlSize::new(32, 4, 1));
                        } else {
                            self.encode_matvec(enc, *wqkv, &st.xb, st.gdn_qkv.as_ref().unwrap(), conv_dim, n_embd, 1, false);
                            self.encode_matvec(enc, *wgate, &st.xb, st.gdn_z.as_ref().unwrap(), d_inner, n_embd, 1, false);
                        }
                        if let Some(ba_w) = ssm_ba {
                            self.encode_matvec(enc, *ba_w, &st.xb, st.gdn_ba.as_ref().unwrap(), 2 * num_v_heads, n_embd, 1, false);
                        }
                        self.encode_matvec_h(enc, *ssm_out, st.gdn_out.as_ref().unwrap(), &st.xb2, n_embd, d_inner, 1, false);
                    });
                    time_gpu!(ms_mixer_attn, |enc: &MetalComputeEncoder<'_>| {
                        let cp = UGdnConvParams {
                            conv_w_off: ssm_conv1d.off,
                            state_off: (*gdn_layer_idx * (*d_conv - 1) * conv_dim) as u64,
                            conv_dim: conv_dim as u32, d_conv: *d_conv as u32, t_len: 1, _pad: 0,
                        };
                        enc.set_pipeline(&self.pso.gdn_conv1d_silu);
                        enc.set_buffer(&self.weight_bufs[ssm_conv1d.shard], 0, 0);
                        enc.set_buffer(st.gdn_qkv.as_ref().unwrap(), 0, 1);
                        enc.set_buffer(st.conv_state.as_ref().unwrap(), 0, 2);
                        enc.set_buffer(st.gdn_qkv_silu.as_ref().unwrap(), 0, 3);
                        enc.set_bytes(&cp, 4);
                        enc.dispatch_threadgroups(MtlSize::new((conv_dim + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
                        if *ssm_ba_mode == 2 {
                            let sbp = UGdnStepBaParams {
                                ssm_norm_off: ssm_norm.off, dt_bias_off: ssm_dt_bias.off, ssm_a_off: ssm_a.off,
                                state_off: (*gdn_layer_idx * *num_v_heads * *s_v * *s_v) as u64,
                                num_k_heads: *num_k_heads as u32, num_v_heads: *num_v_heads as u32,
                                s_v: *s_v as u32, t_len: 1, head_map_mode: *head_map_mode, eps: self.rms_eps,
                            };
                            enc.set_pipeline(&self.pso.gdn_step_ba);
                            enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                            enc.set_buffer(&self.weight_bufs[ssm_dt_bias.shard], 0, 1);
                            enc.set_buffer(&self.weight_bufs[ssm_a.shard], 0, 2);
                            enc.set_buffer(st.gdn_qkv_silu.as_ref().unwrap(), 0, 3);
                            enc.set_buffer(st.gdn_ba.as_ref().unwrap(), 0, 4);
                            enc.set_buffer(st.gdn_z.as_ref().unwrap(), 0, 5);
                            enc.set_buffer(st.ssm_state.as_ref().unwrap(), 0, 6);
                            enc.set_buffer(st.gdn_out.as_ref().unwrap(), 0, 7);
                            enc.set_bytes(&sbp, 8);
                            enc.dispatch_threadgroups(MtlSize::new(*num_v_heads, 1, 1), MtlSize::new(*s_v * 2, 1, 1));
                        }
                    });
                }
            }
            match &layer.ffn {
                FfnKind::Dense { w_gate, w_up, w_down, n_ff, act } => {
                    time_gpu!(ms_dense_ffn, |enc: &MetalComputeEncoder<'_>| {
                        let hb = st.hb.as_ref().unwrap();
                        self.encode_dense_gu(enc, *w_gate, *w_up, &st.xb, hb, n_embd, *n_ff, *act, 1);
                        self.encode_matvec(enc, *w_down, hb, &st.xb2, n_embd, *n_ff, 1, false);
                    });
                }
                FfnKind::MoeOnly { gate_inp, exp_probs_b, gate_exps, up_exps, down_exps, down_scale, n_expert, k_used, n_ff_exp, gating_func, act, w_scale } => {
                    let r_logits = st.router_logits.as_ref().unwrap();
                    let exp_ids = st.exp_ids.as_ref().unwrap();
                    let exp_ws = st.exp_ws.as_ref().unwrap();
                    let moe_h = st.moe_h.as_ref().unwrap();
                    time_gpu!(ms_router, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_matvec(enc, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, 1, false);
                        self.encode_router_topk(enc, *exp_probs_b, r_logits, exp_ids, exp_ws, *n_expert, *k_used, *gating_func, true, *w_scale, 1);
                    });
                    time_gpu!(ms_moe_gu, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_moe_gate_up(enc, *gate_exps, *up_exps, &st.xb, exp_ids, moe_h, n_embd, *n_ff_exp, *k_used, *act, 1);
                    });
                    time_gpu!(ms_moe_down, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_moe_down(enc, *down_exps, *down_scale, moe_h, exp_ids, exp_ws, &st.xb2, n_embd, *n_ff_exp, *k_used, false, 1);
                    });
                }
                FfnKind::Gemma4ParallelMoe { w_gate, w_up, w_down, n_ff, gate_inp, gate_exps, up_exps, down_exps, down_scale, n_expert, k_used, n_ff_exp, .. } => {
                    let hb = st.hb.as_ref().unwrap();
                    let r_logits = st.router_logits.as_ref().unwrap();
                    let exp_ids = st.exp_ids.as_ref().unwrap();
                    let exp_ws = st.exp_ws.as_ref().unwrap();
                    let moe_h = st.moe_h.as_ref().unwrap();
                    time_gpu!(ms_dense_ffn, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_dense_gu(enc, *w_gate, *w_up, &st.xb, hb, n_embd, *n_ff, 1, 1);
                        self.encode_matvec(enc, *w_down, hb, &st.xb2, n_embd, *n_ff, 1, false);
                    });
                    time_gpu!(ms_router, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_matvec(enc, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, 1, false);
                        self.encode_router_topk(enc, None, r_logits, exp_ids, exp_ws, *n_expert, *k_used, 0, true, 1.0, 1);
                    });
                    time_gpu!(ms_moe_gu, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_moe_gate_up(enc, *gate_exps, *up_exps, &st.xb, exp_ids, moe_h, n_embd, *n_ff_exp, *k_used, 1, 1);
                    });
                    time_gpu!(ms_moe_down, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_moe_down(enc, *down_exps, *down_scale, moe_h, exp_ids, exp_ws, &st.xb2, n_embd, *n_ff_exp, *k_used, false, 1);
                    });
                }
                FfnKind::QwenMoeShared { gate_inp, exp_probs_b, gate_exps, up_exps, down_exps, n_expert, k_used, n_ff_exp, gating_func, norm_w, w_scale, shexp_gate_inp, shexp_gate, shexp_up, shexp_down, n_ff_shexp } => {
                    let hb = st.hb.as_ref().unwrap();
                    let r_logits = st.router_logits.as_ref().unwrap();
                    let exp_ids = st.exp_ids.as_ref().unwrap();
                    let exp_ws = st.exp_ws.as_ref().unwrap();
                    let moe_h = st.moe_h.as_ref().unwrap();
                    let use_fused_shexp = shexp_gate_inp.is_some_and(|w| w.ty == 0)
                        && exp_probs_b.is_none()
                        && *gating_func == 0
                        && *n_expert <= 256
                        && *n_ff_exp == *n_ff_shexp
                        && gate_exps.ty == 12
                        && up_exps.is_none_or(|u| u.ty == 12)
                        && shexp_gate.ty == 12
                        && shexp_up.ty == 12
                        && down_exps.ty == shexp_down.ty
                        && (down_exps.ty == 12 || down_exps.ty == 14);
                    if use_fused_shexp {
                        let sg_w = shexp_gate_inp.unwrap();
                        let sg_buf = st.shexp_gate.as_ref().unwrap();
                        time_gpu!(ms_router, |enc: &MetalComputeEncoder<'_>| {
                            let rmp = URouterMmShexpParams {
                                gate_off: gate_inp.off, shexp_off: sg_w.off,
                                n_expert: *n_expert as u32, k: n_embd as u32,
                            };
                            enc.set_pipeline(&self.pso.router_mm_shexp_t1_f32);
                            enc.set_buffer(&self.weight_bufs[gate_inp.shard], 0, 0);
                            enc.set_buffer(&self.weight_bufs[sg_w.shard], 0, 1);
                            enc.set_buffer(&st.xb, 0, 2);
                            enc.set_buffer(r_logits, 0, 3);
                            enc.set_buffer(sg_buf, 0, 4);
                            enc.set_bytes(&rmp, 5);
                            enc.dispatch_threadgroups(MtlSize::new((*n_expert + 3) / 4 + 1, 1, 1), MtlSize::new(32, 4, 1));
                            let rfp = URouterTopkFastParams {
                                n_expert: *n_expert as u32, k_used: *k_used as u32,
                                norm_w: u32::from(*norm_w), w_scale: *w_scale,
                            };
                            enc.set_pipeline(&self.pso.router_topk_t1_fast);
                            enc.set_buffer(r_logits, 0, 0);
                            enc.set_buffer(exp_ids, 0, 1);
                            enc.set_buffer(exp_ws, 0, 2);
                            enc.set_bytes(&rfp, 3);
                            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
                        });
                        time_gpu!(ms_moe_gu, |enc: &MetalComputeEncoder<'_>| {
                            let (up_shard, up_off, is_fused) = match up_exps {
                                Some(u) => (u.shard, u.off, 0u32),
                                None => (gate_exps.shard, gate_exps.off, 1u32),
                            };
                            let gp = UMoeGuShexpParams {
                                gate_off: gate_exps.off, up_off, sg_off: shexp_gate.off, su_off: shexp_up.off,
                                k: n_embd as u32, n_ff: *n_ff_exp as u32, k_used: *k_used as u32, is_fused,
                            };
                            enc.set_pipeline(&self.pso.moe_gu_shexp_q4_k);
                            enc.set_buffer(&self.weight_bufs[gate_exps.shard], 0, 0);
                            enc.set_buffer(&self.weight_bufs[up_shard], 0, 1);
                            enc.set_buffer(&self.weight_bufs[shexp_gate.shard], 0, 2);
                            enc.set_buffer(&self.weight_bufs[shexp_up.shard], 0, 3);
                            enc.set_buffer(&st.xb, 0, 4);
                            enc.set_buffer(exp_ids, 0, 5);
                            enc.set_buffer(moe_h, 0, 6);
                            enc.set_buffer(hb, 0, 7);
                            enc.set_bytes(&gp, 8);
                            enc.dispatch_threadgroups(MtlSize::new((*n_ff_exp + 3) / 4, *k_used + 1, 1), MtlSize::new(32, 4, 1));
                        });
                        time_gpu!(ms_moe_down, |enc: &MetalComputeEncoder<'_>| {
                            let dp = UMoeDownShexpParams {
                                down_off: down_exps.off, sdown_off: shexp_down.off,
                                n: n_embd as u32, k: *n_ff_exp as u32, k_used: *k_used as u32, add_res: 0,
                            };
                            let pso_md = if down_exps.ty == 12 {
                                &self.pso.moe_down_shexp_q4_k
                            } else {
                                &self.pso.moe_down_shexp_q6_k
                            };
                            enc.set_pipeline(pso_md);
                            enc.set_buffer(&self.weight_bufs[down_exps.shard], 0, 0);
                            enc.set_buffer(&self.weight_bufs[shexp_down.shard], 0, 1);
                            enc.set_buffer(moe_h, 0, 2);
                            enc.set_buffer(hb, 0, 3);
                            enc.set_buffer(exp_ids, 0, 4);
                            enc.set_buffer(exp_ws, 0, 5);
                            enc.set_buffer(sg_buf, 0, 6);
                            enc.set_buffer(&st.xb2, 0, 7);
                            enc.set_bytes(&dp, 8);
                            enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
                        });
                    } else {
                        time_gpu!(ms_router, |enc: &MetalComputeEncoder<'_>| {
                            self.encode_matvec(enc, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, 1, false);
                            self.encode_router_topk(enc, None, r_logits, exp_ids, exp_ws, *n_expert, *k_used, 0, true, *w_scale, 1);
                        });
                        time_gpu!(ms_moe_gu, |enc: &MetalComputeEncoder<'_>| {
                            self.encode_moe_gate_up(enc, *gate_exps, *up_exps, &st.xb, exp_ids, moe_h, n_embd, *n_ff_exp, *k_used, 0, 1);
                        });
                        time_gpu!(ms_moe_down, |enc: &MetalComputeEncoder<'_>| {
                            self.encode_moe_down(enc, *down_exps, None, moe_h, exp_ids, exp_ws, &st.xb2, n_embd, *n_ff_exp, *k_used, false, 1);
                        });
                        time_gpu!(ms_dense_ffn, |enc: &MetalComputeEncoder<'_>| {
                            self.encode_dense_gu(enc, *shexp_gate, *shexp_up, &st.xb, hb, n_embd, *n_ff_shexp, 0, 1);
                            self.encode_matvec(enc, *shexp_down, hb, &st.xb2, n_embd, *n_ff_shexp, 1, false);
                        });
                    }
                }
            }
        }
        if let Some(hc_h) = self.hc_head {
            time_gpu!(ms_hc, |enc: &MetalComputeEncoder<'_>| {
                self.encode_hc_mix(enc, st, hc_h, 1, false, true);
            });
        }
        time_gpu!(ms_lm_head, |enc: &MetalComputeEncoder<'_>| {
            self.encode_matvec_h(enc, self.output_weight, &st.xb, &st.logits_buf, self.vocab_size, n_embd, 1, false);
        });
        let tot = ms_norms + ms_hc + ms_mixer_proj + ms_mixer_attn + ms_dense_ffn + ms_router + ms_moe_gu + ms_moe_down + ms_lm_head;
        eprintln!(
            "[prof-breakdown pos={pos}] tot={tot:.2}ms | norms={ms_norms:.2} hc={ms_hc:.2} qkv_wo={ms_mixer_proj:.2} attn_ops={ms_mixer_attn:.2} dense_ffn={ms_dense_ffn:.2} router={ms_router:.2} moe_gu={ms_moe_gu:.2} moe_down={ms_moe_down:.2} lm_head={ms_lm_head:.2}"
        );
    }

    fn profile_prefill_breakdown(&self, st: &UniversalMetalState, t_len: usize) {
        let mut ms_norms = 0.0f64;
        let mut ms_mixer_mm = 0.0f64;
        let mut ms_mixer_op = 0.0f64;
        let mut ms_dense_mm = 0.0f64;
        let mut ms_moe_m4 = 0.0f64;
        let n_embd = self.n_embd;

        macro_rules! time_gpu {
            ($acc:expr, $body:expr) => {{
                let pool = AutoreleasePool::new();
                let cb = self.queue.command_buffer(&pool);
                let enc = cb.compute_encoder();
                $body(&enc);
                enc.end();
                cb.commit();
                cb.wait_until_completed();
                $acc += cb.gpu_duration_ms();
            }};
        }

        for (li, layer) in self.layers.iter().enumerate() {
            if let Some(hc_a) = layer.hc_attn {
                let skip_a = li > 0 && layer.ple.is_none();
                time_gpu!(ms_norms, |enc: &MetalComputeEncoder<'_>| {
                    self.encode_hc_mix(enc, st, hc_a, t_len, true, skip_a);
                    if let Some(hc_f) = layer.hc_ffn {
                        self.encode_hc_combine_norm(enc, st, &st.xb2, hc_f.norm, t_len);
                    } else {
                        self.encode_hc_combine(enc, st, &st.xb2, t_len);
                    }
                });
                if let Some(hc_f) = layer.hc_ffn {
                    let next_n = if li + 1 < self.layers.len() {
                        if self.layers[li + 1].ple.is_some() { None } else { Some(self.layers[li + 1].attn_norm) }
                    } else {
                        Some(self.output_norm)
                    };
                    time_gpu!(ms_norms, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_hc_mix(enc, st, hc_f, t_len, true, true);
                        if let Some(nn) = next_n {
                            self.encode_hc_combine_norm(enc, st, &st.xb2, nn, t_len);
                        } else {
                            self.encode_hc_combine(enc, st, &st.xb2, t_len);
                        }
                    });
                }
            } else {
                time_gpu!(ms_norms, |enc: &MetalComputeEncoder<'_>| {
                    self.encode_rmsnorm(enc, Some(layer.attn_norm), &st.x, &st.xb, n_embd, t_len, false, 1.0);
                });
            }
            match &layer.mixer {
                MixerKind::Attention { wq, wk, wv, wo, w_attn_gate, n_head, n_head_kv, head_dim, has_q_gate, is_swa, n_swa, attn_scale, kv_layer_idx, .. } => {
                    let qs = if *has_q_gate { head_dim * 2 } else { *head_dim };
                    let kv_dim = n_head_kv * head_dim;
                    time_gpu!(ms_mixer_mm, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                        self.encode_mm_half(enc, *wq, &st.x_half, &st.q_buf, n_head * qs, n_embd, t_len, false);
                        self.encode_mm_half(enc, *wk, &st.x_half, &st.k_buf, kv_dim, n_embd, t_len, false);
                        if let Some(wv_t) = wv {
                            self.encode_mm_half(enc, *wv_t, &st.x_half, &st.v_buf, kv_dim, n_embd, t_len, false);
                        }
                        if let Some(wg) = w_attn_gate {
                            self.encode_mm_half(enc, *wg, &st.x_half, st.attn_gate_buf.as_ref().unwrap(), n_head * head_dim, n_embd, t_len, false);
                        }
                        self.encode_linear(enc, st, *wo, &st.attn_out, &st.xb2, n_embd, n_head * head_dim, t_len, false);
                    });
                    time_gpu!(ms_mixer_op, |enc: &MetalComputeEncoder<'_>| {
                        if let Some(ref m4) = self.m4 {
                            let fp = UFlashPrefillM4Params {
                                kv_layer_off: st.kv_layer_offs[*kv_layer_idx],
                                n_head: *n_head as u32, n_head_kv: *n_head_kv as u32, head_dim: *head_dim as u32,
                                q_head_stride: qs as u32, has_q_gate: u32::from(*has_q_gate),
                                kv_cap: st.kv_layer_caps[*kv_layer_idx] as u32, pos_start: 0,
                                is_swa: u32::from(*is_swa), n_swa: *n_swa as u32, t_len: t_len as u32, scale: *attn_scale,
                            };
                            let hd_arr = if self.kv_quant == KvQuant::Q8_0 {
                                &m4.flash_prefill_m4_q8_hd
                            } else {
                                &m4.flash_prefill_m4_hd
                            };
                            let (pipe, out_buf_ref) = match *head_dim {
                                64 => (&hd_arr[0], &st.x_half),
                                128 => (&hd_arr[1], &st.x_half),
                                256 => (&hd_arr[2], &st.x_half),
                                512 => (&hd_arr[3], &st.x_half),
                                _ => (m4.flash_prefill_m4.get(), &st.attn_out),
                            };
                            enc.set_pipeline(pipe);
                            enc.set_buffer(&st.q_buf, 0, 0); enc.set_buffer(&st.k_cache, 0, 1);
                            enc.set_buffer(&st.v_cache, 0, 2); enc.set_buffer(out_buf_ref, 0, 3);
                            enc.set_bytes(&fp, 4);
                            enc.dispatch_threadgroups(MtlSize::new(*n_head, (t_len + 15) / 16, 1), MtlSize::new(32, 4, 1));
                        }
                    });
                }
                MixerKind::GatedDeltaNet { wqkv, wgate, ssm_out, ssm_norm, num_k_heads, num_v_heads, s_v, head_map_mode, gdn_layer_idx, .. } => {
                    let conv_dim = 2 * num_k_heads * s_v + num_v_heads * s_v;
                    let d_inner = num_v_heads * s_v;
                    time_gpu!(ms_mixer_mm, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                        self.encode_mm_half(enc, *wqkv, &st.x_half, st.gdn_qkv.as_ref().unwrap(), conv_dim, n_embd, t_len, false);
                        self.encode_mm_half(enc, *wgate, &st.x_half, st.gdn_z.as_ref().unwrap(), d_inner, n_embd, t_len, false);
                        self.encode_linear(enc, st, *ssm_out, st.gdn_out.as_ref().unwrap(), &st.xb2, n_embd, d_inner, t_len, false);
                    });
                    time_gpu!(ms_mixer_op, |enc: &MetalComputeEncoder<'_>| {
                        let sp = UGdnStepParams {
                            ssm_norm_off: ssm_norm.off,
                            state_off: (*gdn_layer_idx * *num_v_heads * *s_v * *s_v) as u64,
                            num_k_heads: *num_k_heads as u32, num_v_heads: *num_v_heads as u32,
                            s_v: *s_v as u32, t_len: t_len as u32, head_map_mode: *head_map_mode, eps: self.rms_eps,
                        };
                        if t_len >= 4 && *s_v == 128 {
                            let qk_half = st.gdn_qk_half.as_ref().unwrap();
                            enc.set_pipeline(&self.pso.gdn_l2norm_qk);
                            enc.set_buffer(st.gdn_qkv_silu.as_ref().unwrap(), 0, 0);
                            enc.set_bytes(&sp, 1);
                            enc.set_buffer(qk_half, 0, 2);
                            enc.dispatch_threadgroups(MtlSize::new(2 * *num_k_heads, t_len, 1), MtlSize::new(128, 1, 1));
                            if t_len >= 16 && self.m4.is_some() {
                                let m4 = self.m4.as_ref().unwrap();
                                let cp = UGdnChunkParams {
                                    state_off: sp.state_off, num_k_heads: *num_k_heads as u32,
                                    num_v_heads: *num_v_heads as u32, t_len: t_len as u32, head_map_mode: *head_map_mode,
                                };
                                let n_chunks = (t_len + 31) / 32;
                                enc.set_pipeline(&m4.gdn_chunk_wy_m4);
                                enc.set_buffer(st.gdn_qkv_silu.as_ref().unwrap(), 0, 0);
                                enc.set_buffer(qk_half, 0, 1);
                                enc.set_buffer(st.gdn_beta.as_ref().unwrap(), 0, 2);
                                enc.set_buffer(st.gdn_gate.as_ref().unwrap(), 0, 3);
                                enc.set_buffer(st.gdn_w_half.as_ref().unwrap(), 0, 4);
                                enc.set_buffer(st.gdn_u_half.as_ref().unwrap(), 0, 5);
                                enc.set_buffer(st.gdn_pqk_half.as_ref().unwrap(), 0, 6);
                                enc.set_bytes(&cp, 7);
                                enc.dispatch_threadgroups(MtlSize::new(*num_v_heads, n_chunks, 1), MtlSize::new(32, 4, 1));

                                enc.set_pipeline(&m4.gdn_chunk_scan_m4);
                                enc.set_buffer(qk_half, 0, 0);
                                enc.set_buffer(st.gdn_w_half.as_ref().unwrap(), 0, 1);
                                enc.set_buffer(st.gdn_u_half.as_ref().unwrap(), 0, 2);
                                enc.set_buffer(st.gdn_pqk_half.as_ref().unwrap(), 0, 3);
                                enc.set_buffer(st.gdn_gate.as_ref().unwrap(), 0, 4);
                                enc.set_buffer(st.ssm_state.as_ref().unwrap(), 0, 5);
                                enc.set_buffer(st.gdn_out.as_ref().unwrap(), 0, 6);
                                enc.set_bytes(&cp, 7);
                                enc.dispatch_threadgroups(MtlSize::new(*num_v_heads, 4, 1), MtlSize::new(32, 4, 1));
                            } else {
                                enc.set_pipeline(&self.pso.gdn_prefill_4sg);
                                enc.set_buffer(st.gdn_qkv_silu.as_ref().unwrap(), 0, 0);
                                enc.set_buffer(st.gdn_beta.as_ref().unwrap(), 0, 1);
                                enc.set_buffer(st.gdn_gate.as_ref().unwrap(), 0, 2);
                                enc.set_buffer(st.ssm_state.as_ref().unwrap(), 0, 3);
                                enc.set_buffer(st.gdn_out.as_ref().unwrap(), 0, 4);
                                enc.set_bytes(&sp, 5);
                                enc.dispatch_threadgroups(MtlSize::new(*num_v_heads, 4, 1), MtlSize::new(32, 4, 1));
                            }
                            enc.set_pipeline(&self.pso.gdn_out_norm);
                            enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                            enc.set_buffer(st.gdn_z.as_ref().unwrap(), 0, 1);
                            enc.set_buffer(st.gdn_out.as_ref().unwrap(), 0, 2);
                            enc.set_bytes(&sp, 3);
                            enc.dispatch_threadgroups(MtlSize::new(*num_v_heads, t_len, 1), MtlSize::new(128, 1, 1));
                        } else {
                            enc.set_pipeline(&self.pso.gdn_step);
                            enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                            enc.set_buffer(st.gdn_qkv_silu.as_ref().unwrap(), 0, 1);
                            enc.set_buffer(st.gdn_beta.as_ref().unwrap(), 0, 2);
                            enc.set_buffer(st.gdn_gate.as_ref().unwrap(), 0, 3);
                            enc.set_buffer(st.gdn_z.as_ref().unwrap(), 0, 4);
                            enc.set_buffer(st.ssm_state.as_ref().unwrap(), 0, 5);
                            enc.set_buffer(st.gdn_out.as_ref().unwrap(), 0, 6);
                            enc.set_bytes(&sp, 7);
                            enc.dispatch_threadgroups(MtlSize::new(*num_v_heads, 1, 1), MtlSize::new(*s_v * 2, 1, 1));
                        }
                    });
                }
                MixerKind::LfmShortConv { in_proj, out_proj, .. } => {
                    time_gpu!(ms_mixer_mm, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_linear(enc, st, *in_proj, &st.xb, st.sc_bcx.as_ref().unwrap(), 3 * n_embd, n_embd, t_len, false);
                        self.encode_linear(enc, st, *out_proj, &st.xb2, &st.xb2, n_embd, n_embd, t_len, false);
                    });
                }
            }
            match &layer.ffn {
                FfnKind::Dense { w_gate, w_up, w_down, n_ff, .. } => {
                    let hb = st.hb.as_ref().unwrap();
                    let hb2 = st.hb2.as_ref().unwrap();
                    time_gpu!(ms_dense_mm, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                        self.encode_mm_half(enc, *w_gate, &st.x_half, hb, *n_ff, n_embd, t_len, false);
                        self.encode_mm_half(enc, *w_up, &st.x_half, hb2, *n_ff, n_embd, t_len, false);
                        self.encode_linear(enc, st, *w_down, hb, &st.xb2, n_embd, *n_ff, t_len, false);
                    });
                }
                FfnKind::MoeOnly { gate_inp, gate_exps, up_exps, down_exps, down_scale, n_expert, k_used, n_ff_exp, act, .. } => {
                    let r_logits = st.router_logits.as_ref().unwrap();
                    let exp_ids = st.exp_ids.as_ref().unwrap();
                    let exp_ws = st.exp_ws.as_ref().unwrap();
                    time_gpu!(ms_moe_m4, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_linear(enc, st, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, t_len, false);
                        self.encode_router_topk(enc, None, r_logits, exp_ids, exp_ws, *n_expert, *k_used, 0, true, 1.0, t_len);
                        self.encode_moe_batched_m4(enc, st, None, None, *gate_exps, *up_exps, *down_exps, *down_scale, &st.xb, false, exp_ids, exp_ws, &st.xb2, *n_expert, *k_used, n_embd, *n_ff_exp, *act, false, t_len);
                    });
                }
                FfnKind::Gemma4ParallelMoe { w_gate, w_up, w_down, n_ff, gate_inp, gate_exps, up_exps, down_exps, down_scale, n_expert, k_used, n_ff_exp, .. } => {
                    let hb = st.hb.as_ref().unwrap();
                    let hb2 = st.hb2.as_ref().unwrap();
                    let r_logits = st.router_logits.as_ref().unwrap();
                    let exp_ids = st.exp_ids.as_ref().unwrap();
                    let exp_ws = st.exp_ws.as_ref().unwrap();
                    time_gpu!(ms_dense_mm, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                        self.encode_mm_half(enc, *w_gate, &st.x_half, hb, *n_ff, n_embd, t_len, false);
                        self.encode_mm_half(enc, *w_up, &st.x_half, hb2, *n_ff, n_embd, t_len, false);
                        self.encode_linear(enc, st, *w_down, hb, &st.xb2, n_embd, *n_ff, t_len, false);
                    });
                    time_gpu!(ms_moe_m4, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_linear(enc, st, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, t_len, false);
                        self.encode_router_topk(enc, None, r_logits, exp_ids, exp_ws, *n_expert, *k_used, 0, true, 1.0, t_len);
                        self.encode_moe_batched_m4(enc, st, None, None, *gate_exps, *up_exps, *down_exps, *down_scale, &st.xb, false, exp_ids, exp_ws, &st.xb2, *n_expert, *k_used, n_embd, *n_ff_exp, 1, false, t_len);
                    });
                }
                FfnKind::QwenMoeShared { gate_inp, gate_exps, up_exps, down_exps, n_expert, k_used, n_ff_exp, w_scale, shexp_gate, shexp_up, shexp_down, n_ff_shexp, .. } => {
                    let hb = st.hb.as_ref().unwrap();
                    let hb2 = st.hb2.as_ref().unwrap();
                    let r_logits = st.router_logits.as_ref().unwrap();
                    let exp_ids = st.exp_ids.as_ref().unwrap();
                    let exp_ws = st.exp_ws.as_ref().unwrap();
                    time_gpu!(ms_dense_mm, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                        self.encode_mm_half(enc, *shexp_gate, &st.x_half, hb, *n_ff_shexp, n_embd, t_len, false);
                        self.encode_mm_half(enc, *shexp_up, &st.x_half, hb2, *n_ff_shexp, n_embd, t_len, false);
                        self.encode_linear(enc, st, *shexp_down, hb, &st.xb2, n_embd, *n_ff_shexp, t_len, false);
                    });
                    time_gpu!(ms_moe_m4, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_linear(enc, st, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, t_len, false);
                        self.encode_router_topk(enc, None, r_logits, exp_ids, exp_ws, *n_expert, *k_used, 0, true, *w_scale, t_len);
                        self.encode_moe_batched_m4(enc, st, None, None, *gate_exps, *up_exps, *down_exps, None, &st.xb, false, exp_ids, exp_ws, &st.xb2, *n_expert, *k_used, n_embd, *n_ff_exp, 0, false, t_len);
                    });
                }
            }
        }
        let tot = ms_norms + ms_mixer_mm + ms_mixer_op + ms_dense_mm + ms_moe_m4;
        eprintln!(
            "[prof-prefill T={t_len}] tot={tot:.2}ms | norms={ms_norms:.2} mixer_mm={ms_mixer_mm:.2} mixer_op={ms_mixer_op:.2} dense_mm={ms_dense_mm:.2} moe_m4={ms_moe_m4:.2}"
        );
    }

    fn profile_mtp_t2_breakdown(&self, st: &UniversalMetalState, pos: usize) {
        let Some(ref mtp) = self.mtp else { return; };
        let Some(mtp_hc_head) = mtp.hc_head else { return; };
        let Some(ref snap) = st.mtp_snap else { return; };
        let n_embd = self.n_embd;
        let t_len = 2usize;
        let hc_mult = self.hc_mult;
        let low_rank = self.hc_low_rank;
        let hc_dim = hc_mult * n_embd;
        let inv_hc = 1.0f32 / (hc_mult as f32);

        macro_rules! time_gpu {
            ($acc:expr, $body:expr) => {{
                let pool = AutoreleasePool::new();
                let cb = self.queue.command_buffer(&pool);
                let enc = cb.compute_encoder();
                $body(&enc);
                enc.end();
                cb.commit();
                cb.wait_until_completed();
                $acc += cb.gpu_duration_ms();
            }};
        }

        // Phase B draft blk.40 vs draft lm_head
        let mut ms_blk40_t1 = 0.0f64;
        let mut ms_blk40_t2 = 0.0f64;
        let mut ms_draft_lm = 0.0f64;
        let res_hc = st.res_hc.as_ref().unwrap();
        let eh_in = st.mtp_eh_in.as_ref().unwrap();
        time_gpu!(ms_blk40_t1, |enc: &MetalComputeEncoder<'_>| {
            self.encode_linear(enc, st, mtp.eh_proj, eh_in, res_hc, n_embd, 2 * n_embd, hc_mult, false);
            let dh = self.encode_layer(enc, st, &mtp.layer, pos, 1, false, Some(mtp_hc_head.norm), 1, None);
            self.encode_hc_mix(enc, st, mtp_hc_head, 1, false, dh);
        });
        time_gpu!(ms_blk40_t2, |enc: &MetalComputeEncoder<'_>| {
            self.encode_linear(enc, st, mtp.eh_proj, eh_in, res_hc, n_embd, 2 * n_embd, 2 * hc_mult, false);
            let dh = self.encode_layer(enc, st, &mtp.layer, pos, 2, false, Some(mtp_hc_head.norm), 2, None);
            self.encode_hc_mix(enc, st, mtp_hc_head, 2, false, dh);
        });
        time_gpu!(ms_draft_lm, |enc: &MetalComputeEncoder<'_>| {
            self.encode_matvec_off_h(enc, self.output_weight, &st.xb, 0, &st.logits_buf, 0, self.vocab_size, n_embd, 1, false, 1.0, 0.0);
        });

        // Re-run embed + hc_init + ple on real draft_toks[0..2] so activations are REAL!
        let draft_toks = st.mtp_draft_toks.as_ref().unwrap();
        let mut ms_embed_ple = 0.0f64;
        time_gpu!(ms_embed_ple, |enc: &MetalComputeEncoder<'_>| {
            let ep = EmbedLookupParams {
                emb_off: self.token_embd.off, ty: self.token_embd.ty,
                n_embd: n_embd as u32, vocab_size: self.vocab_size as u32, scale: self.embd_scale,
            };
            enc.set_pipeline(&self.pso.embed_lookup);
            enc.set_buffer(&self.weight_bufs[self.token_embd.shard], 0, 0);
            enc.set_buffer(draft_toks, 0, 1);
            enc.set_buffer(&st.x, 0, 2);
            enc.set_bytes(&ep, 3);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
            let hp = UHcInitParams { n_embd: n_embd as u32, hc_mult: hc_mult as u32, t_len: t_len as u32, _pad: 0 };
            enc.set_pipeline(&self.pso.hc_init);
            enc.set_buffer(&st.x, 0, 0);
            enc.set_buffer(res_hc, 0, 1);
            enc.set_bytes(&hp, 2);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
        });

        let mut ms_hc_comb = 0.0f64;
        let mut ms_hc_down = 0.0f64;
        let mut ms_hc_up = 0.0f64;
        let mut ms_gdn_proj = 0.0f64;
        let mut ms_gdn_step = 0.0f64;
        let mut ms_gdn_4sg_alt = 0.0f64;
        let mut ms_attn_proj = 0.0f64;
        let mut ms_attn_op = 0.0f64;
        let mut ms_router_mm = 0.0f64;
        let mut ms_router_topk = 0.0f64;
        let mut ms_moe_gu = 0.0f64;
        let mut ms_moe_down = 0.0f64;
        let mut ms_lm_t2 = 0.0f64;
        let mut total_uniq_exps = 0usize;
        let mut total_moe_layers = 0usize;
        let mut min_uniq = 16usize;
        let mut max_uniq = 0usize;

        let hc_xn = st.hc_xn.as_ref().unwrap();
        let hc_lo = st.hc_lo.as_ref().unwrap();
        let hc_inject = st.hc_inject.as_ref().unwrap();
        let mut prev_did_norm = false;

        for (li, layer) in self.layers.iter().enumerate() {
            if let Some(hc_a) = layer.hc_attn {
                let skip_a = prev_did_norm && layer.ple.is_none();
                if !skip_a {
                    time_gpu!(ms_hc_comb, |enc: &MetalComputeEncoder<'_>| {
                        let gp = UHcGroupNormParams {
                            w_off: hc_a.norm.off, n_embd: n_embd as u32,
                            hc_mult: hc_mult as u32, t_len: t_len as u32, eps: self.rms_eps,
                        };
                        enc.set_pipeline(&self.pso.hc_group_rmsnorm);
                        enc.set_buffer(&self.weight_bufs[hc_a.norm.shard], 0, 0);
                        enc.set_buffer(res_hc, 0, 1);
                        enc.set_buffer(hc_xn, 0, 2);
                        enc.set_bytes(&gp, 3);
                        enc.dispatch_threadgroups(MtlSize::new(hc_mult, t_len, 1), MtlSize::new(256, 1, 1));
                    });
                }
                if let Some(w_di) = hc_a.down_inject {
                    let stride = low_rank + hc_mult;
                    time_gpu!(ms_hc_down, |enc: &MetalComputeEncoder<'_>| {
                        let fp = UHcDownFusedParams {
                            w_off: w_di.off, k: hc_dim as u32, low_rank: low_rank as u32,
                            hc_mult: hc_mult as u32, has_inject: 1, scale: inv_hc, _pad: 0,
                        };
                        enc.set_pipeline(if w_di.ty == 12 { &self.pso.hc_down_t_q4_k[0] } else { &self.pso.hc_down_t_q6_k[0] });
                        enc.set_buffer(&self.weight_bufs[w_di.shard], 0, 0);
                        enc.set_buffer(hc_xn, 0, 1);
                        enc.set_buffer(hc_lo, 0, 2);
                        enc.set_buffer(hc_inject, 0, 3);
                        enc.set_bytes(&fp, 4);
                        enc.dispatch_threadgroups(MtlSize::new(stride, 1, 1), MtlSize::new(32, 4, 1));
                    });
                }
                time_gpu!(ms_hc_up, |enc: &MetalComputeEncoder<'_>| {
                    let up = UHcUpGateMeanParams {
                        w_off: hc_a.up.off, n_embd: n_embd as u32, hc_mult: hc_mult as u32,
                        low_rank: low_rank as u32, inv_hc,
                    };
                    enc.set_pipeline(&self.pso.hc_up_gm_t_q4_k[0]);
                    enc.set_buffer(&self.weight_bufs[hc_a.up.shard], 0, 0);
                    enc.set_buffer(hc_lo, 0, 1);
                    enc.set_buffer(hc_xn, 0, 2);
                    enc.set_buffer(&st.xb, 0, 3);
                    enc.set_bytes(&up, 4);
                    enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
                });
            }

            match &layer.mixer {
                MixerKind::GatedDeltaNet {
                    wqkv, wgate, ssm_ba, ssm_conv1d, ssm_dt_bias, ssm_a, ssm_norm, ssm_out,
                    num_k_heads, num_v_heads, s_v, d_conv, head_map_mode, gdn_layer_idx, ..
                } => {
                    let conv_dim = 2 * num_k_heads * s_v + num_v_heads * s_v;
                    let d_inner = num_v_heads * s_v;
                    let gdn_qkv = st.gdn_qkv.as_ref().unwrap();
                    let gdn_qkv_silu = st.gdn_qkv_silu.as_ref().unwrap();
                    let gdn_z = st.gdn_z.as_ref().unwrap();
                    let gdn_ba = st.gdn_ba.as_ref().unwrap();
                    let gdn_beta = st.gdn_beta.as_ref().unwrap();
                    let gdn_gate = st.gdn_gate.as_ref().unwrap();
                    let gdn_out = st.gdn_out.as_ref().unwrap();
                    let conv_state = st.conv_state.as_ref().unwrap();
                    let ssm_state = st.ssm_state.as_ref().unwrap();
                    time_gpu!(ms_gdn_proj, |enc: &MetalComputeEncoder<'_>| {
                        if let Some(ba_w) = ssm_ba {
                            let ba_dim = 2 * num_v_heads;
                            let gp = UGdnQkvZBaParams {
                                wqkv_off: wqkv.off, wgate_off: wgate.off, wba_off: ba_w.off,
                                qkv_dim: conv_dim as u32, z_dim: d_inner as u32, ba_dim: ba_dim as u32,
                                k: n_embd as u32, _pad: 0,
                            };
                            let pipe = if wqkv.ty == 12 { &self.pso.gdn_qkvzba_q4_k[1] } else { &self.pso.gdn_qkvzba_q6_k[1] };
                            enc.set_pipeline(pipe);
                            enc.set_buffer(&self.weight_bufs[wqkv.shard], 0, 0);
                            enc.set_buffer(&self.weight_bufs[wgate.shard], 0, 1);
                            enc.set_buffer(&self.weight_bufs[ba_w.shard], 0, 2);
                            enc.set_buffer(&st.xb, 0, 3);
                            enc.set_buffer(gdn_qkv, 0, 4); enc.set_buffer(gdn_z, 0, 5); enc.set_buffer(gdn_ba, 0, 6);
                            enc.set_bytes(&gp, 7);
                            enc.dispatch_threadgroups(MtlSize::new((conv_dim + d_inner + ba_dim + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
                        }
                    });
                    time_gpu!(ms_gdn_step, |enc: &MetalComputeEncoder<'_>| {
                        let cp = UGdnConvSnapParams {
                            conv_w_off: ssm_conv1d.off,
                            state_off: (*gdn_layer_idx * (*d_conv - 1) * conv_dim) as u64,
                            snap_stride: snap.conv_stride_f32,
                            conv_dim: conv_dim as u32, d_conv: *d_conv as u32, t_len: t_len as u32, _pad: 0,
                        };
                        enc.set_pipeline(&self.pso.gdn_conv1d_silu_snap);
                        enc.set_buffer(&self.weight_bufs[ssm_conv1d.shard], 0, 0);
                        enc.set_buffer(gdn_qkv, 0, 1);
                        enc.set_buffer(conv_state, 0, 2);
                        enc.set_buffer(gdn_qkv_silu, 0, 3);
                        enc.set_bytes(&cp, 4);
                        enc.set_buffer(snap.conv_snap.as_ref().unwrap(), 0, 5);
                        enc.dispatch_threadgroups(MtlSize::new((conv_dim + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));

                        let bp4 = UGdn4SgBaParams {
                            dt_bias_off: ssm_dt_bias.off, ssm_a_off: ssm_a.off,
                            state_off: (*gdn_layer_idx * *num_v_heads * *s_v * *s_v) as u64,
                            snap_stride: snap.ssm_stride_f32,
                            num_k_heads: *num_k_heads as u32, num_v_heads: *num_v_heads as u32,
                            t_len: t_len as u32, head_map_mode: *head_map_mode, eps: self.rms_eps, ba_mode: 2,
                        };
                        enc.set_pipeline(&self.pso.gdn_4sg_ba_snap);
                        enc.set_buffer(&self.weight_bufs[ssm_dt_bias.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[ssm_a.shard], 0, 1);
                        enc.set_buffer(gdn_qkv_silu, 0, 2);
                        enc.set_buffer(gdn_ba, 0, 3);
                        enc.set_buffer(ssm_state, 0, 4);
                        enc.set_buffer(gdn_out, 0, 5);
                        enc.set_bytes(&bp4, 6);
                        enc.set_buffer(snap.ssm_snap.as_ref().unwrap(), 0, 7);
                        enc.dispatch_threadgroups(MtlSize::new(*num_v_heads, 4, 1), MtlSize::new(32, 4, 1));
                        let sp = UGdnStepParams {
                            ssm_norm_off: ssm_norm.off,
                            state_off: bp4.state_off,
                            num_k_heads: *num_k_heads as u32, num_v_heads: *num_v_heads as u32,
                            s_v: *s_v as u32, t_len: t_len as u32, head_map_mode: *head_map_mode, eps: self.rms_eps,
                        };
                        enc.set_pipeline(&self.pso.gdn_out_norm);
                        enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                        enc.set_buffer(gdn_z, 0, 1);
                        enc.set_buffer(gdn_out, 0, 2);
                        enc.set_bytes(&sp, 3);
                        enc.dispatch_threadgroups(MtlSize::new(*num_v_heads, t_len, 1), MtlSize::new(128, 1, 1));
                    });
                    // A/B time the 4-SG snap path on the same layer (doesn't corrupt outputs since we already got gdn_out, wait: it updates ssm_state, fine for profiling run!)
                    time_gpu!(ms_gdn_4sg_alt, |enc: &MetalComputeEncoder<'_>| {
                        let bgp = UGdnBetaGateParams {
                            dt_bias_off: ssm_dt_bias.off, ssm_a_off: ssm_a.off,
                            num_k_heads: *num_k_heads as u32, num_v_heads: *num_v_heads as u32,
                            t_len: t_len as u32, mode: 2,
                        };
                        enc.set_pipeline(&self.pso.gdn_beta_gate);
                        enc.set_buffer(&self.weight_bufs[ssm_dt_bias.shard], 0, 0);
                        enc.set_buffer(gdn_ba, 0, 1); enc.set_buffer(gdn_ba, 0, 2);
                        enc.set_buffer(gdn_beta, 0, 3); enc.set_buffer(gdn_gate, 0, 4);
                        enc.set_bytes(&bgp, 5); enc.set_buffer(&self.weight_bufs[ssm_a.shard], 0, 6);
                        enc.dispatch_threadgroups(MtlSize::new((t_len * *num_v_heads + 63) / 64, 1, 1), MtlSize::new(64, 1, 1));
                        let sp = UGdnStepParams {
                            ssm_norm_off: ssm_norm.off,
                            state_off: (*gdn_layer_idx * *num_v_heads * *s_v * *s_v) as u64,
                            num_k_heads: *num_k_heads as u32, num_v_heads: *num_v_heads as u32,
                            s_v: *s_v as u32, t_len: t_len as u32, head_map_mode: *head_map_mode, eps: self.rms_eps,
                        };
                        enc.set_pipeline(&self.pso.gdn_l2norm_qk);
                        enc.set_buffer(gdn_qkv_silu, 0, 0); enc.set_bytes(&sp, 1);
                        enc.set_buffer(st.gdn_qk_half.as_ref().unwrap(), 0, 2);
                        enc.dispatch_threadgroups(MtlSize::new(2 * *num_k_heads, t_len, 1), MtlSize::new(128, 1, 1));
                        let ssp = UGdnPrefillSnapParams {
                            state_off: sp.state_off, snap_stride: snap.ssm_stride_f32,
                            num_k_heads: *num_k_heads as u32, num_v_heads: *num_v_heads as u32,
                            t_len: t_len as u32, head_map_mode: *head_map_mode,
                        };
                        enc.set_pipeline(&self.pso.gdn_prefill_4sg_snap);
                        enc.set_buffer(gdn_qkv_silu, 0, 0); enc.set_buffer(gdn_beta, 0, 1);
                        enc.set_buffer(gdn_gate, 0, 2); enc.set_buffer(ssm_state, 0, 3);
                        enc.set_buffer(gdn_out, 0, 4); enc.set_bytes(&ssp, 5);
                        enc.set_buffer(snap.ssm_snap.as_ref().unwrap(), 0, 6);
                        enc.dispatch_threadgroups(MtlSize::new(*num_v_heads, 4, 1), MtlSize::new(32, 4, 1));
                        enc.set_pipeline(&self.pso.gdn_out_norm);
                        enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                        enc.set_buffer(gdn_z, 0, 1); enc.set_buffer(gdn_out, 0, 2); enc.set_bytes(&sp, 3);
                        enc.dispatch_threadgroups(MtlSize::new(*num_v_heads, t_len, 1), MtlSize::new(128, 1, 1));
                    });
                    time_gpu!(ms_gdn_proj, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_linear_h(enc, st, *ssm_out, gdn_out, &st.xb2, n_embd, d_inner, t_len, false);
                    });
                }
                MixerKind::Attention {
                    wq, wk, wv, wo, q_norm, k_norm, n_head, n_head_kv, head_dim, rope_dim,
                    rope_theta, has_q_gate, is_swa, n_swa, attn_scale, kv_layer_idx, qsa, ..
                } => {
                    let qs = if *has_q_gate { head_dim * 2 } else { *head_dim };
                    let kv_dim = n_head_kv * head_dim;
                    time_gpu!(ms_attn_proj, |enc: &MetalComputeEncoder<'_>| {
                        let wv_t = wv.unwrap();
                        let (wqk_s, wqk_o, qsa_d, qsa_b) = match qsa {
                            Some(q) => (q.k_proj.shard, q.k_proj.off, q.idx_dim, st.qsa_k_raw_buf.as_ref().unwrap()),
                            None => (wq.shard, 0u64, 0usize, &st.v_buf),
                        };
                        let ap = UAttnQkvKParams {
                            wq_off: wq.off, wk_off: wk.off, wv_off: wv_t.off, wqk_off: wqk_o,
                            q_dim: (n_head * qs) as u32, kv_dim: kv_dim as u32, qsa_dim: qsa_d as u32,
                            k: n_embd as u32, v_ty: wv_t.ty, qsa_q_dim: 0,
                        };
                        enc.set_pipeline(&self.pso.attn_qkvk[1]);
                        enc.set_buffer(&self.weight_bufs[wq.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[wk.shard], 0, 1);
                        enc.set_buffer(&self.weight_bufs[wv_t.shard], 0, 2);
                        enc.set_buffer(&self.weight_bufs[wqk_s], 0, 3);
                        enc.set_buffer(&st.xb, 0, 4);
                        enc.set_buffer(&st.q_buf, 0, 5); enc.set_buffer(&st.k_buf, 0, 6);
                        enc.set_buffer(&st.v_buf, 0, 7); enc.set_buffer(qsa_b, 0, 8);
                        enc.set_bytes(&ap, 9);
                        enc.set_buffer(&self.weight_bufs[wq.shard], 0, 10);
                        enc.set_buffer(&st.v_buf, 0, 11);
                        enc.dispatch_threadgroups(MtlSize::new((n_head * qs + 2 * kv_dim + qsa_d + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
                    });
                    time_gpu!(ms_attn_op, |enc: &MetalComputeEncoder<'_>| {
                        let kv_off = st.kv_layer_offs[*kv_layer_idx];
                        let kv_cap = st.kv_layer_caps[*kv_layer_idx];
                        let (qn_s, qn_o, f0) = q_norm.map_or((0, 0, 0u32), |w| (w.shard, w.off, 1u32));
                        let (kn_s, kn_o, f1) = k_norm.map_or((0, 0, 0u32), |w| (w.shard, w.off, 2u32));
                        let pq = UPostQkvParams {
                            q_norm_off: qn_o, k_norm_off: kn_o, freqs_off: 0, kv_layer_off: kv_off,
                            n_head: *n_head as u32, n_head_kv: *n_head_kv as u32, head_dim: *head_dim as u32,
                            q_head_stride: qs as u32, rope_dim: *rope_dim as u32, pos_start: pos as u32,
                            kv_cap: kv_cap as u32, flags: f0 | f1, theta: *rope_theta, eps: self.rms_eps,
                        };
                        enc.set_pipeline(&self.pso.post_qkv_fused);
                        enc.set_buffer(&self.weight_bufs[qn_s], 0, 0);
                        enc.set_buffer(&self.weight_bufs[kn_s], 0, 1);
                        enc.set_buffer(&self.weight_bufs[0], 0, 2);
                        enc.set_buffer(&st.q_buf, 0, 3); enc.set_buffer(&st.k_buf, 0, 4); enc.set_buffer(&st.v_buf, 0, 5);
                        enc.set_buffer(&st.k_cache, 0, 6); enc.set_buffer(&st.v_cache, 0, 7);
                        enc.set_bytes(&pq, 8);
                        enc.dispatch_threadgroups(MtlSize::new(*n_head + *n_head_kv, t_len, 1), MtlSize::new(128, 1, 1));
                        for t in 0..t_len {
                            self.encode_flash_decode_gqa_at(
                                enc, st, *kv_layer_idx, *n_head, *n_head_kv, *head_dim, qs,
                                *has_q_gate, *is_swa, *n_swa, *attn_scale, pos + t,
                                t * n_head * qs * 4, t * n_head * head_dim * 4,
                            );
                        }
                    });
                    time_gpu!(ms_attn_proj, |enc: &MetalComputeEncoder<'_>| {
                        self.encode_linear_h(enc, st, *wo, &st.attn_out, &st.xb2, n_embd, n_head * head_dim, t_len, false);
                    });
                }
                _ => {}
            }

            if let Some(hc_f) = layer.hc_ffn {
                time_gpu!(ms_hc_comb, |enc: &MetalComputeEncoder<'_>| {
                    self.encode_hc_combine_norm(enc, st, &st.xb2, hc_f.norm, t_len);
                });
                if let Some(w_di) = hc_f.down_inject {
                    let stride = low_rank + hc_mult;
                    time_gpu!(ms_hc_down, |enc: &MetalComputeEncoder<'_>| {
                        let fp = UHcDownFusedParams {
                            w_off: w_di.off, k: hc_dim as u32, low_rank: low_rank as u32,
                            hc_mult: hc_mult as u32, has_inject: 1, scale: inv_hc, _pad: 0,
                        };
                        enc.set_pipeline(if w_di.ty == 12 { &self.pso.hc_down_t_q4_k[0] } else { &self.pso.hc_down_t_q6_k[0] });
                        enc.set_buffer(&self.weight_bufs[w_di.shard], 0, 0);
                        enc.set_buffer(hc_xn, 0, 1); enc.set_buffer(hc_lo, 0, 2); enc.set_buffer(hc_inject, 0, 3);
                        enc.set_bytes(&fp, 4);
                        enc.dispatch_threadgroups(MtlSize::new(stride, 1, 1), MtlSize::new(32, 4, 1));
                    });
                }
                time_gpu!(ms_hc_up, |enc: &MetalComputeEncoder<'_>| {
                    let up = UHcUpGateMeanParams {
                        w_off: hc_f.up.off, n_embd: n_embd as u32, hc_mult: hc_mult as u32,
                        low_rank: low_rank as u32, inv_hc,
                    };
                    enc.set_pipeline(&self.pso.hc_up_gm_t_q4_k[0]);
                    enc.set_buffer(&self.weight_bufs[hc_f.up.shard], 0, 0);
                    enc.set_buffer(hc_lo, 0, 1); enc.set_buffer(hc_xn, 0, 2); enc.set_buffer(&st.xb, 0, 3);
                    enc.set_bytes(&up, 4);
                    enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
                });
            }

            if let FfnKind::QwenMoeShared {
                gate_inp, gate_exps, up_exps, down_exps, n_expert, k_used, n_ff_exp, norm_w, w_scale,
                shexp_gate_inp, shexp_gate, shexp_up, shexp_down, ..
            } = &layer.ffn {
                let hb = st.hb.as_ref().unwrap();
                let r_logits = st.router_logits.as_ref().unwrap();
                let exp_ids = st.exp_ids.as_ref().unwrap();
                let exp_ws = st.exp_ws.as_ref().unwrap();
                let moe_h = st.moe_h.as_ref().unwrap();
                let sg_w = shexp_gate_inp.unwrap();
                let sg_buf = st.shexp_gate.as_ref().unwrap();

                let plan_buf = st.moe_t2_plan.as_ref().unwrap();
                time_gpu!(ms_router_mm, |enc: &MetalComputeEncoder<'_>| {
                    let rmp = URouterMmShexpParams {
                        gate_off: gate_inp.off, shexp_off: sg_w.off,
                        n_expert: *n_expert as u32, k: n_embd as u32,
                    };
                    enc.set_pipeline(&self.pso.router_mm_shexp_t2_f32);
                    enc.set_buffer(&self.weight_bufs[gate_inp.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[sg_w.shard], 0, 1);
                    enc.set_buffer(&st.xb, 0, 2);
                    enc.set_buffer(r_logits, 0, 3);
                    enc.set_buffer(sg_buf, 0, 4);
                    enc.set_bytes(&rmp, 5);
                    enc.dispatch_threadgroups(MtlSize::new((*n_expert + 3) / 4 + 1, 1, 1), MtlSize::new(32, 4, 1));
                });
                time_gpu!(ms_router_topk, |enc: &MetalComputeEncoder<'_>| {
                    let rfp = URouterTopkFastParams {
                        n_expert: *n_expert as u32, k_used: *k_used as u32,
                        norm_w: u32::from(*norm_w), w_scale: *w_scale,
                    };
                    enc.set_pipeline(&self.pso.router_topk_t2_dedup);
                    enc.set_buffer(r_logits, 0, 0);
                    enc.set_buffer(exp_ids, 0, 1);
                    enc.set_buffer(exp_ws, 0, 2);
                    enc.set_buffer(plan_buf, 0, 3);
                    enc.set_bytes(&rfp, 4);
                    enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
                });

                // Measure EXACT routed expert overlap between t=0 and t=1!
                let dbg_ids = self.device.new_buffer_shared(t_len * *k_used * 4).unwrap();
                {
                    let pool = AutoreleasePool::new();
                    let cb = self.queue.command_buffer(&pool);
                    let blit = cb.blit_encoder();
                    blit.copy_buffer(exp_ids, 0, &dbg_ids, 0, t_len * *k_used * 4);
                    blit.end();
                    cb.commit();
                    cb.wait_until_completed();
                }
                let ids = unsafe { dbg_ids.as_slice::<u32>(t_len * *k_used) };
                let mut uniq = Vec::with_capacity(2 * *k_used);
                for &id in ids {
                    if !uniq.contains(&id) { uniq.push(id); }
                }
                total_uniq_exps += uniq.len();
                total_moe_layers += 1;
                min_uniq = min_uniq.min(uniq.len());
                max_uniq = max_uniq.max(uniq.len());

                time_gpu!(ms_moe_gu, |enc: &MetalComputeEncoder<'_>| {
                    let (up_shard, up_off, is_fused) = match up_exps {
                        Some(u) => (u.shard, u.off, 0u32),
                        None => (gate_exps.shard, gate_exps.off, 1u32),
                    };
                    let gp = UMoeGuShexpParams {
                        gate_off: gate_exps.off, up_off, sg_off: shexp_gate.off, su_off: shexp_up.off,
                        k: n_embd as u32, n_ff: *n_ff_exp as u32, k_used: *k_used as u32, is_fused,
                    };
                    enc.set_pipeline(&self.pso.moe_gu_shexp_t2_q4_k);
                    enc.set_buffer(&self.weight_bufs[gate_exps.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[up_shard], 0, 1);
                    enc.set_buffer(&self.weight_bufs[shexp_gate.shard], 0, 2);
                    enc.set_buffer(&self.weight_bufs[shexp_up.shard], 0, 3);
                    enc.set_buffer(&st.xb, 0, 4); enc.set_buffer(plan_buf, 0, 5);
                    enc.set_buffer(moe_h, 0, 6); enc.set_buffer(hb, 0, 7);
                    enc.set_bytes(&gp, 8);
                    enc.dispatch_threadgroups(MtlSize::new((*n_ff_exp + 3) / 4, 17, 1), MtlSize::new(32, 4, 1));
                });
                time_gpu!(ms_moe_down, |enc: &MetalComputeEncoder<'_>| {
                    let dp = UMoeDownShexpParams {
                        down_off: down_exps.off, sdown_off: shexp_down.off,
                        n: n_embd as u32, k: *n_ff_exp as u32, k_used: *k_used as u32, add_res: 0,
                    };
                    let pso_md = if down_exps.ty == 12 { &self.pso.moe_down_shexp_t2_q4_k } else { &self.pso.moe_down_shexp_t2_q6_k };
                    enc.set_pipeline(pso_md);
                    enc.set_buffer(&self.weight_bufs[down_exps.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[shexp_down.shard], 0, 1);
                    enc.set_buffer(moe_h, 0, 2); enc.set_buffer(hb, 0, 3);
                    enc.set_buffer(plan_buf, 0, 4);
                    enc.set_buffer(sg_buf, 0, 5); enc.set_buffer(&st.xb2, 0, 6);
                    enc.set_bytes(&dp, 7);
                    enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
                });

                let next_n = if li + 1 < self.layers.len() {
                    if self.layers[li + 1].ple.is_some() { None } else { Some(self.layers[li + 1].attn_norm) }
                } else { Some(self.output_norm) };
                time_gpu!(ms_hc_comb, |enc: &MetalComputeEncoder<'_>| {
                    if let Some(nn) = next_n {
                        self.encode_hc_combine_norm(enc, st, &st.xb2, nn, t_len);
                    } else {
                        self.encode_hc_combine(enc, st, &st.xb2, t_len);
                    }
                });
                prev_did_norm = next_n.is_some();
            }
        }
        time_gpu!(ms_lm_t2, |enc: &MetalComputeEncoder<'_>| {
            let spec_buf = st.spec_logits_buf.as_ref().unwrap();
            self.encode_small_t_quant(enc, self.output_weight, &st.xb, spec_buf, self.vocab_size, n_embd, t_len, false);
        });

        let trunk_tot = ms_hc_comb + ms_hc_down + ms_hc_up + ms_gdn_proj + ms_gdn_step
            + ms_attn_proj + ms_attn_op + ms_router_mm + ms_router_topk + ms_moe_gu + ms_moe_down + ms_lm_t2;
        let mean_uniq = if total_moe_layers > 0 { total_uniq_exps as f64 / total_moe_layers as f64 } else { 0.0 };
        eprintln!(
            "[prof-mtp-t2 pos={pos}] blk40_t1={ms_blk40_t1:.2}ms blk40_t2={ms_blk40_t2:.2}ms draft_lm={ms_draft_lm:.2}ms embed={ms_embed_ple:.2}ms | trunk={trunk_tot:.2}ms (hc_comb={ms_hc_comb:.2} hc_down={ms_hc_down:.2} hc_up={ms_hc_up:.2} | gdn_proj={ms_gdn_proj:.2} gdn_step={ms_gdn_step:.2} [4sg_alt={ms_gdn_4sg_alt:.2}] | attn_proj={ms_attn_proj:.2} attn_op={ms_attn_op:.2} | router_mm={ms_router_mm:.2} router_topk={ms_router_topk:.2} | moe_gu={ms_moe_gu:.2} moe_down={ms_moe_down:.2} | lm_t2={ms_lm_t2:.2}) | uniq_routed={mean_uniq:.2}/16 (min={min_uniq}, max={max_uniq}, +1 shexp => {:.2}/18 = {:.1}% saved!)",
            mean_uniq + 1.0,
            (1.0 - (mean_uniq + 1.0) / 18.0) * 100.0
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        layer: &UniversalLayer,
        pos_start: usize,
        t_len: usize,
        prev_did_norm: bool,
        next_attn_norm: Option<WT>,
        ffn_rows: usize,
        snap: Option<&MtpVerifySnap>,
    ) -> bool {
        use lora::Inputs;
        let adapter = layer.adapter.as_deref();
        let mixer_lora = adapter.and_then(|a| a.mixer.as_ref());
        let routed_lora = adapter.and_then(|a| a.routed.as_ref());
        let shared_lora = adapter.and_then(|a| a.shared.as_ref());
        let mut mixer_half = false;
        let n_embd = self.n_embd;

        // Optional Qwen4Exp PLE (Engram) module before layer 1's HC mix!
        if let (Some(ple), Some(ref pcfg)) = (layer.ple, &self.ple_cfg) {
            let hc_dim = self.hc_mult * n_embd;
            let ple_dim = pcfg.n_heads * pcfg.head_dim;
            let ple_emb = st.ple_emb.as_ref().unwrap();
            let ple_key = st.ple_key.as_ref().unwrap();
            let ple_val = st.ple_val.as_ref().unwrap();
            let ple_gated = st.ple_gated.as_ref().unwrap();
            let ple_normed = st.ple_normed.as_ref().unwrap();
            let res_hc = st.res_hc.as_ref().unwrap();
            let ple_conv_state = st.ple_conv_state.as_ref().unwrap();

            self.encode_linear(enc, st, ple.key, ple_emb, ple_key, hc_dim, ple_dim, t_len, false);
            self.encode_linear(enc, st, ple.value, ple_emb, ple_val, n_embd, ple_dim, t_len, false);

            let gnp = UPleGateNormParams {
                norm_k_off: ple.norm_key.off,
                norm_q_off: ple.norm_query.off,
                norm_c_off: ple.norm_conv.off,
                n_embd: n_embd as u32,
                hc_mult: self.hc_mult as u32,
                t_len: t_len as u32,
                eps: self.rms_eps,
            };
            enc.set_pipeline(&self.pso.ple_gate_and_norm);
            enc.set_buffer(&self.weight_bufs[ple.norm_key.shard], 0, 0);
            enc.set_buffer(&self.weight_bufs[ple.norm_query.shard], 0, 1);
            enc.set_buffer(&self.weight_bufs[ple.norm_conv.shard], 0, 2);
            enc.set_buffer(ple_key, 0, 3);
            enc.set_buffer(res_hc, 0, 4);
            enc.set_buffer(ple_val, 0, 5);
            enc.set_buffer(ple_gated, 0, 6);
            enc.set_buffer(ple_normed, 0, 7);
            enc.set_bytes(&gnp, 8);
            enc.dispatch_threadgroups(MtlSize::new(self.hc_mult, t_len, 1), MtlSize::new(256, 1, 1));

            if let Some(s) = snap {
                let cp = UPleConvAddSnapParams {
                    conv_w_off: ple.conv1d.off,
                    snap_stride: s.ple_conv_stride_f32,
                    conv_w_ty: ple.conv1d.ty,
                    hc_dim: hc_dim as u32,
                    kern: pcfg.conv_kernel as u32,
                    dil: pcfg.ngram_size as u32,
                    t_len: t_len as u32,
                    _pad: 0,
                };
                enc.set_pipeline(&self.pso.ple_dilated_conv_add_snap);
                enc.set_buffer(&self.weight_bufs[ple.conv1d.shard], 0, 0);
                enc.set_buffer(ple_normed, 0, 1);
                enc.set_buffer(ple_gated, 0, 2);
                enc.set_buffer(ple_conv_state, 0, 3);
                enc.set_buffer(res_hc, 0, 4);
                enc.set_bytes(&cp, 5);
                enc.set_buffer(s.ple_conv_snap.as_ref().unwrap(), 0, 6);
                enc.dispatch_threadgroups(MtlSize::new((hc_dim + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
            } else {
                let cp = UPleConvAddParams {
                    conv_w_off: ple.conv1d.off,
                    conv_w_ty: ple.conv1d.ty,
                    hc_dim: hc_dim as u32,
                    kern: pcfg.conv_kernel as u32,
                    dil: pcfg.ngram_size as u32,
                    t_len: t_len as u32,
                    _pad: 0,
                };
                enc.set_pipeline(&self.pso.ple_dilated_conv_add);
                enc.set_buffer(&self.weight_bufs[ple.conv1d.shard], 0, 0);
                enc.set_buffer(ple_normed, 0, 1);
                enc.set_buffer(ple_gated, 0, 2);
                enc.set_buffer(ple_conv_state, 0, 3);
                enc.set_buffer(res_hc, 0, 4);
                enc.set_bytes(&cp, 5);
                enc.dispatch_threadgroups(MtlSize::new((hc_dim + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
            }
        }

        // Pre-mixer RMSNorm or HC Mix: -> st.xb (+ st.x_half on direct-F16 prefill!)
        let use_hc_attn = layer.hc_attn.is_some();
        let xb_in_x_half = use_hc_attn && self.hc_use_f16(t_len);
        if let Some(hc_a) = layer.hc_attn {
            let skip_a_norm = prev_did_norm && layer.ple.is_none();
            self.encode_hc_mix(enc, st, hc_a, t_len, true, skip_a_norm);
        } else if !prev_did_norm {
            self.encode_rmsnorm(enc, Some(layer.attn_norm), &st.x, &st.xb, n_embd, t_len, false, 1.0);
        }
        let (mixer_dst, mixer_add_res) = if use_hc_attn {
            (&st.xb2, false)
        } else {
            (&st.x, true)
        };
        let mut did_ffn_norms = false;

        // Mixer (Attention / LFM ShortConv / Gated DeltaNet)
        match &layer.mixer {
            MixerKind::Attention {
                wq,
                wk,
                wv,
                wo,
                w_attn_gate,
                q_norm,
                k_norm,
                v_norm_unweighted,
                n_head,
                n_head_kv,
                head_dim,
                rope_dim,
                rope_theta,
                rope_freqs,
                has_q_gate,
                is_swa,
                n_swa,
                attn_scale,
                kv_layer_idx,
                qsa,
            } => {
                let q_head_stride = if *has_q_gate { head_dim * 2 } else { *head_dim };
                let q_proj_dim = n_head * q_head_stride;
                let kv_dim = n_head_kv * head_dim;
                let attn_dim = n_head * head_dim;

                // Loop 5+6: Fuse wq(Q4_K) + wk(Q4_K) + wv(Q4_K/Q6_K) + optional qsa.k_proj(BF16) + optional qsa.q_proj(BF16) into 1 zero-barrier dispatch!
                let will_qsa_sparse = qsa
                    .as_ref()
                    .is_some_and(|q| pos_start + t_len > q.top_k + q.kpool - 1);
                let fuse_attn_qkvk = (1..=5).contains(&t_len)
                    && wq.ty == 12
                    && wk.ty == 12
                    && wv.is_some_and(|v| v.ty == 12 || v.ty == 14)
                    && w_attn_gate.is_none()
                    && q_proj_dim % 2 == 0
                    && kv_dim % 2 == 0
                    && n_embd % 256 == 0
                    && qsa.as_ref().is_none_or(|q| q.k_proj.ty == 30 && q.idx_dim % 2 == 0);
                let fuse_qsa_q = fuse_attn_qkvk
                    && will_qsa_sparse
                    && qsa
                        .as_ref()
                        .is_some_and(|q| q.q_proj.ty == 30 && (q.n_idx_h * q.idx_dim) % 2 == 0);
                let source = self.gemma_inputs.as_ref().and_then(|g| g.blocks[*kv_layer_idx].source);
                let kv_layer_idx = source.as_ref().unwrap_or(kv_layer_idx);
                if source.is_some() {
                    self.encode_linear(enc, st, *wq, &st.xb, &st.q_buf, q_proj_dim, n_embd, t_len, false);
                } else if fuse_attn_qkvk {
                    let wv_t = wv.unwrap();
                    let (wqk_shard, wqk_off, qsa_dim, qsa_buf) = match qsa {
                        Some(q) => (q.k_proj.shard, q.k_proj.off, q.idx_dim, st.qsa_k_raw_buf.as_ref().unwrap()),
                        None => (wq.shard, 0u64, 0usize, &st.v_buf),
                    };
                    let (wqq_shard, wqq_off, qsa_q_dim, qsa_q_buf) = if fuse_qsa_q {
                        let q = qsa.as_ref().unwrap();
                        (
                            q.q_proj.shard,
                            q.q_proj.off as usize,
                            q.n_idx_h * q.idx_dim,
                            st.qsa_q_buf.as_ref().unwrap(),
                        )
                    } else {
                        (wq.shard, 0usize, 0usize, &st.v_buf)
                    };
                    let ap = UAttnQkvKParams {
                        wq_off: wq.off,
                        wk_off: wk.off,
                        wv_off: wv_t.off,
                        wqk_off,
                        q_dim: q_proj_dim as u32,
                        kv_dim: kv_dim as u32,
                        qsa_dim: qsa_dim as u32,
                        k: n_embd as u32,
                        v_ty: wv_t.ty,
                        qsa_q_dim: qsa_q_dim as u32,
                    };
                    let total_rows = q_proj_dim + 2 * kv_dim + qsa_dim + qsa_q_dim;
                    enc.set_pipeline(&self.pso.attn_qkvk[t_len - 1]);
                    enc.set_buffer(&self.weight_bufs[wq.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[wk.shard], 0, 1);
                    enc.set_buffer(&self.weight_bufs[wv_t.shard], 0, 2);
                    enc.set_buffer(&self.weight_bufs[wqk_shard], 0, 3);
                    enc.set_buffer(&st.xb, 0, 4);
                    enc.set_buffer(&st.q_buf, 0, 5);
                    enc.set_buffer(&st.k_buf, 0, 6);
                    enc.set_buffer(&st.v_buf, 0, 7);
                    enc.set_buffer(qsa_buf, 0, 8);
                    enc.set_bytes(&ap, 9);
                    enc.set_buffer(&self.weight_bufs[wqq_shard], wqq_off, 10);
                    enc.set_buffer(qsa_q_buf, 0, 11);
                    enc.dispatch_threadgroups(
                        MtlSize::new((total_rows + 3) / 4, 1, 1),
                        MtlSize::new(32, 4, 1),
                    );
                }

                // Optional Qwen4Exp QSA Indexer (always caches raw+pooled keys; scores & selects top-K only when > top_k!)
                let mut use_qsa_sparse = false;
                if let Some(qsa) = qsa {
                    let k_raw_buf = st.qsa_k_raw_buf.as_ref().unwrap();
                    let k_raw_cache = st.qsa_k_raw_cache.as_ref().unwrap();
                    let k_pool_cache = st.qsa_k_pool_cache.as_ref().unwrap();
                    let max_blocks = (st.max_seq_len / qsa.kpool).max(1);
                    let raw_layer_off = (qsa.qsa_layer_idx * st.max_seq_len * qsa.idx_dim) as u64;
                    let pool_layer_off = (qsa.qsa_layer_idx * max_blocks * qsa.idx_dim) as u64;

                    if !fuse_attn_qkvk {
                        if xb_in_x_half && qsa.idx_dim >= 16 {
                            self.encode_mm_half(enc, qsa.k_proj, &st.x_half, k_raw_buf, qsa.idx_dim, n_embd, t_len, false);
                        } else {
                            self.encode_linear(enc, st, qsa.k_proj, &st.xb, k_raw_buf, qsa.idx_dim, n_embd, t_len, false);
                        }
                    }

                    let first_block = pos_start / qsa.kpool;
                    let end_block = (pos_start + t_len) / qsa.kpool;
                    let n_new_blocks = end_block.saturating_sub(first_block);
                    let pp = UQsaPoolParams {
                        k_norm_off: qsa.k_norm.off,
                        raw_layer_off,
                        pool_layer_off,
                        idx_dim: qsa.idx_dim as u32,
                        rope_dim: *rope_dim as u32,
                        kpool: qsa.kpool as u32,
                        pos_start: pos_start as u32,
                        t_len: t_len as u32,
                        first_block: first_block as u32,
                        n_new_blocks: n_new_blocks as u32,
                        theta: *rope_theta,
                        eps: self.rms_eps,
                        _pad: 0,
                    };
                    enc.set_pipeline(&self.pso.qsa_k_store);
                    enc.set_buffer(k_raw_buf, 0, 0);
                    enc.set_buffer(k_raw_cache, 0, 1);
                    enc.set_bytes(&pp, 2);
                    enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(128, 1, 1));

                    if n_new_blocks > 0 {
                        enc.set_pipeline(&self.pso.qsa_k_pool);
                        enc.set_buffer(&self.weight_bufs[qsa.k_norm.shard], 0, 0);
                        enc.set_buffer(k_raw_cache, 0, 1);
                        enc.set_buffer(k_pool_cache, 0, 2);
                        enc.set_bytes(&pp, 3);
                        enc.dispatch_threadgroups(MtlSize::new(n_new_blocks, 1, 1), MtlSize::new(128, 1, 1));
                    }

                    if will_qsa_sparse {
                        use_qsa_sparse = true;
                        let q_idx_buf = st.qsa_q_buf.as_ref().unwrap();
                        let scores_buf = st.qsa_scores.as_ref().unwrap();
                        let top_buf = st.qsa_top_blocks.as_ref().unwrap();
                        if !fuse_qsa_q {
                            if xb_in_x_half && qsa.n_idx_h * qsa.idx_dim >= 16 {
                                self.encode_mm_half(
                                    enc,
                                    qsa.q_proj,
                                    &st.x_half,
                                    q_idx_buf,
                                    qsa.n_idx_h * qsa.idx_dim,
                                    n_embd,
                                    t_len,
                                    false,
                                );
                            } else {
                                self.encode_linear(
                                    enc,
                                    st,
                                    qsa.q_proj,
                                    &st.xb,
                                    q_idx_buf,
                                    qsa.n_idx_h * qsa.idx_dim,
                                    n_embd,
                                    t_len,
                                    false,
                                );
                            }
                        }
                        let qnp = UQsaQNormRopeParams {
                            q_norm_off: qsa.q_norm.off,
                            n_idx_h: qsa.n_idx_h as u32,
                            idx_dim: qsa.idx_dim as u32,
                            rope_dim: *rope_dim as u32,
                            pos_start: pos_start as u32,
                            theta: *rope_theta,
                            eps: self.rms_eps,
                        };
                        enc.set_pipeline(&self.pso.qsa_q_norm_rope);
                        enc.set_buffer(&self.weight_bufs[qsa.q_norm.shard], 0, 0);
                        enc.set_buffer(q_idx_buf, 0, 1);
                        enc.set_bytes(&qnp, 2);
                        enc.dispatch_threadgroups(MtlSize::new(qsa.n_idx_h, t_len, 1), MtlSize::new(128, 1, 1));

                        let max_n_full = (pos_start + t_len) / qsa.kpool;
                        let sp = UQsaScoreParams {
                            pool_layer_off,
                            n_idx_h: qsa.n_idx_h as u32,
                            idx_dim: qsa.idx_dim as u32,
                            kpool: qsa.kpool as u32,
                            pos_start: pos_start as u32,
                            t_len: t_len as u32,
                            max_blocks: max_blocks as u32,
                            top_blocks: (qsa.top_k / qsa.kpool) as u32,
                            _pad: 0,
                        };
                        enc.set_pipeline(&self.pso.qsa_score_blocks);
                        enc.set_buffer(q_idx_buf, 0, 0);
                        enc.set_buffer(k_pool_cache, 0, 1);
                        enc.set_buffer(scores_buf, 0, 2);
                        enc.set_bytes(&sp, 3);
                        enc.dispatch_threadgroups(
                            MtlSize::new((max_n_full + 3) / 4, t_len, 1),
                            MtlSize::new(32, 4, 1),
                        );

                        enc.set_pipeline(&self.pso.qsa_select_top_blocks);
                        enc.set_buffer(scores_buf, 0, 0);
                        enc.set_buffer(top_buf, 0, 1);
                        enc.set_bytes(&sp, 2);
                        enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
                    }
                }

                if fuse_attn_qkvk {
                    // Already computed q_buf, k_buf, v_buf (+ qsa_k_raw_buf [+ qsa_q_buf]) in 1 zero-barrier dispatch above!
                } else if (2..=5).contains(&t_len)
                    && (((wq.ty == 12 || wq.ty == 14) && n_embd % 256 == 0)
                        || (wq.ty == 8 && n_embd % 32 == 0))
                {
                    self.encode_linear(enc, st, *wq, &st.xb, &st.q_buf, q_proj_dim, n_embd, t_len, false);
                    self.encode_linear(enc, st, *wk, &st.xb, &st.k_buf, kv_dim, n_embd, t_len, false);
                    if let Some(wv_t) = wv {
                        self.encode_linear(enc, st, *wv_t, &st.xb, &st.v_buf, kv_dim, n_embd, t_len, false);
                    }
                    if let Some(wg) = w_attn_gate {
                        self.encode_linear(
                            enc,
                            st,
                            *wg,
                            &st.xb,
                            st.attn_gate_buf.as_ref().unwrap(),
                            attn_dim,
                            n_embd,
                            t_len,
                            false,
                        );
                    }
                } else if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 {
                    if !xb_in_x_half {
                        self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                    }
                    self.encode_mm_half(enc, *wq, &st.x_half, &st.q_buf, q_proj_dim, n_embd, t_len, false);
                    self.encode_mm_half(enc, *wk, &st.x_half, &st.k_buf, kv_dim, n_embd, t_len, false);
                    if let Some(wv_t) = wv {
                        self.encode_mm_half(enc, *wv_t, &st.x_half, &st.v_buf, kv_dim, n_embd, t_len, false);
                    }
                    if let Some(wg) = w_attn_gate {
                        self.encode_mm_half(
                            enc,
                            *wg,
                            &st.x_half,
                            st.attn_gate_buf.as_ref().unwrap(),
                            attn_dim,
                            n_embd,
                            t_len,
                            false,
                        );
                    }
                } else if wq.ty == wk.ty
                    && wv.is_none_or(|v| v.ty == wq.ty)
                    && q_proj_dim % 2 == 0
                    && kv_dim % 2 == 0
                    && quant_slot(wq.ty).is_some()
                {
                    // Fused Q+K+V decode projection: 1 dispatch instead of 3!
                    let qslot = quant_slot(wq.ty).unwrap();
                    let (wv_shard, wv_off, has_v) = match wv {
                        Some(v) => (v.shard, v.off, 1u32),
                        None => (wk.shard, wk.off, 0u32),
                    };
                    let total_rows = q_proj_dim + kv_dim + if has_v != 0 { kv_dim } else { 0 };
                    let qp = UQkvProjParams {
                        wq_off: wq.off,
                        wk_off: wk.off,
                        wv_off,
                        q_dim: q_proj_dim as u32,
                        kv_dim: kv_dim as u32,
                        k: n_embd as u32,
                        has_v,
                    };
                    if (wq.ty == 8 || wq.ty == 2) && q_proj_dim % 4 == 0 && kv_dim % 4 == 0 && n_embd >= 512 {
                        enc.set_pipeline(if wq.ty == 8 { &self.pso.qkv_4r_q8_0 } else { &self.pso.qkv_4r_q4_0 });
                        enc.set_buffer(&self.weight_bufs[wq.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[wk.shard], 0, 1);
                        enc.set_buffer(&self.weight_bufs[wv_shard], 0, 2);
                        enc.set_buffer(&st.xb, 0, 3);
                        enc.set_buffer(&st.q_buf, 0, 4);
                        enc.set_buffer(&st.k_buf, 0, 5);
                        enc.set_buffer(&st.v_buf, 0, 6);
                        enc.set_bytes(&qp, 7);
                        enc.dispatch_threadgroups(
                            MtlSize::new(total_rows / 4, t_len, 1),
                            MtlSize::new(32, 4, 1),
                        );
                    } else {
                        enc.set_pipeline(&self.pso.qkv_proj[qslot]);
                        enc.set_buffer(&self.weight_bufs[wq.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[wk.shard], 0, 1);
                        enc.set_buffer(&self.weight_bufs[wv_shard], 0, 2);
                        enc.set_buffer(&st.xb, 0, 3);
                        enc.set_buffer(&st.q_buf, 0, 4);
                        enc.set_buffer(&st.k_buf, 0, 5);
                        enc.set_buffer(&st.v_buf, 0, 6);
                        enc.set_bytes(&qp, 7);
                        enc.dispatch_threadgroups(
                            MtlSize::new((total_rows + 1) / 2, t_len, 1),
                            MtlSize::new(32, 4, 1),
                        );
                    }
                    if let Some(wg) = w_attn_gate {
                        self.encode_matvec(
                            enc,
                            *wg,
                            &st.xb,
                            st.attn_gate_buf.as_ref().unwrap(),
                            attn_dim,
                            n_embd,
                            t_len,
                            false,
                        );
                    }
                } else {
                    self.encode_matvec(enc, *wq, &st.xb, &st.q_buf, q_proj_dim, n_embd, t_len, false);
                    self.encode_matvec(enc, *wk, &st.xb, &st.k_buf, kv_dim, n_embd, t_len, false);
                    if let Some(wv_t) = wv {
                        self.encode_matvec(enc, *wv_t, &st.xb, &st.v_buf, kv_dim, n_embd, t_len, false);
                    }
                    if let Some(wg) = w_attn_gate {
                        self.encode_matvec(
                            enc,
                            *wg,
                            &st.xb,
                            st.attn_gate_buf.as_ref().unwrap(),
                            attn_dim,
                            n_embd,
                            t_len,
                            false,
                        );
                    }
                }

                // Fused Post-QKV: Q/K/V Head RMSNorm + Neox RoPE + K==V + F16 or Q8_0 KV Store in 1 dispatch!
                let is_q8_kv = self.kv_quant == KvQuant::Q8_0;
                let kv_off = st.kv_layer_offs[*kv_layer_idx];
                let kv_cap = st.kv_layer_caps[*kv_layer_idx];
                {
                    let (qn_shard, qn_off, f0) = match q_norm {
                        Some(w) => (w.shard, w.off, 1u32),
                        None => (0, 0, 0u32),
                    };
                    let (kn_shard, kn_off, f1) = match k_norm {
                        Some(w) => (w.shard, w.off, 2u32),
                        None => (0, 0, 0u32),
                    };
                    let f2 = if *v_norm_unweighted { 4u32 } else { 0u32 };
                    let f3 = if wv.is_none() { 8u32 } else { 0u32 };
                    let (rf_shard, rf_off, f4) = match rope_freqs {
                        Some(w) => (w.shard, w.off, 16u32),
                        None => (0, 0, 0u32),
                    };
                    let f5 = if *is_swa { 32u32 } else { 0u32 };
                    let pq = UPostQkvParams {
                        q_norm_off: qn_off,
                        k_norm_off: kn_off,
                        freqs_off: rf_off,
                        kv_layer_off: kv_off,
                        n_head: *n_head as u32,
                        n_head_kv: *n_head_kv as u32,
                        head_dim: *head_dim as u32,
                        q_head_stride: q_head_stride as u32,
                        rope_dim: *rope_dim as u32,
                        pos_start: pos_start as u32,
                        kv_cap: kv_cap as u32,
                        flags: f0 | f1 | f2 | f3 | f4 | f5,
                        theta: *rope_theta,
                        eps: self.rms_eps,
                    };
                    enc.set_pipeline(if is_q8_kv {
                        &self.pso.post_qkv_fused_q8
                    } else {
                        &self.pso.post_qkv_fused
                    });
                    enc.set_buffer(&self.weight_bufs[qn_shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[kn_shard], 0, 1);
                    enc.set_buffer(&self.weight_bufs[rf_shard], 0, 2);
                    enc.set_buffer(&st.q_buf, 0, 3);
                    enc.set_buffer(&st.k_buf, 0, 4);
                    enc.set_buffer(&st.v_buf, 0, 5);
                    enc.set_buffer(&st.k_cache, 0, 6);
                    enc.set_buffer(&st.v_cache, 0, 7);
                    enc.set_bytes(&pq, 8);
                    enc.dispatch_threadgroups(
                        MtlSize::new(if source.is_some() { *n_head } else { *n_head + *n_head_kv }, t_len, 1),
                        MtlSize::new(128, 1, 1),
                    );
                }

                let mut attn_in_x_half = false;
                if use_qsa_sparse {
                    let qsa = qsa.as_ref().unwrap();
                    let top_blocks = qsa.top_k / qsa.kpool;
                    if t_len == 2 && *head_dim == 256 && top_blocks <= 64 {
                        // Loop 7+8+11: Deduplicated T=2 QSA Split-KV (4 SGs/TG to avoid T=2 register spill,
                        // n_splits=16 -> 64 TGs saturating M5 Max, parallel 64-thread dedup, 1-dispatch 2D reduce!)
                        let top_buf = st.qsa_top_blocks.as_ref().unwrap();
                        let plan_buf = st.qsa_t2_plan.as_ref().unwrap();
                        let gqa_ratio = *n_head / *n_head_kv;
                        let gqa_per_tg = if gqa_ratio >= 4 {
                            4usize
                        } else if gqa_ratio >= 2 {
                            2usize
                        } else {
                            1usize
                        };
                        let groups_per_kv = (gqa_ratio + gqa_per_tg - 1) / gqa_per_tg;
                        let base_tgs = *n_head_kv * groups_per_kv;
                        let n_splits = 16usize;
                        let ssp = UQsaSparseSplitParams {
                            kv_layer_off: kv_off,
                            n_head: *n_head as u32,
                            n_head_kv: *n_head_kv as u32,
                            q_head_stride: q_head_stride as u32,
                            has_q_gate: u32::from(*has_q_gate),
                            pos: pos_start as u32,
                            kpool: qsa.kpool as u32,
                            top_blocks: top_blocks as u32,
                            n_splits: n_splits as u32,
                            gqa_per_tg: gqa_per_tg as u32,
                            scale: *attn_scale,
                        };
                        enc.set_pipeline(&self.pso.qsa_dedup_t2);
                        enc.set_buffer(top_buf, 0, 0);
                        enc.set_buffer(plan_buf, 0, 1);
                        enc.set_bytes(&ssp, 2);
                        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(32, 2, 1));

                        enc.set_pipeline(if is_q8_kv {
                            &self.pso.qsa_sparse_split_t2_q8_256
                        } else {
                            &self.pso.qsa_sparse_split_t2_256
                        });
                        enc.set_buffer(&st.q_buf, 0, 0);
                        enc.set_buffer(&st.k_cache, 0, 1);
                        enc.set_buffer(&st.v_cache, 0, 2);
                        enc.set_buffer(plan_buf, 0, 3);
                        enc.set_buffer(&st.attn_part_o, 0, 4);
                        enc.set_buffer(&st.attn_part_ml, 0, 5);
                        enc.set_bytes(&ssp, 6);
                        enc.dispatch_threadgroups(
                            MtlSize::new(base_tgs, n_splits, 1),
                            MtlSize::new(32, gqa_per_tg, 1),
                        );

                        let rp = UAttnSplitParams {
                            kv_layer_off: kv_off,
                            n_head: *n_head as u32,
                            n_head_kv: *n_head_kv as u32,
                            head_dim: 256,
                            q_head_stride: q_head_stride as u32,
                            has_q_gate: u32::from(*has_q_gate),
                            kv_cap: kv_cap as u32,
                            pos: pos_start as u32,
                            is_swa: 0,
                            n_swa: 0,
                            n_splits: n_splits as u32,
                            scale: *attn_scale,
                            _pad: gqa_per_tg as u32,
                        };
                        enc.set_pipeline(&self.pso.fdec_reduce_t2_256);
                        enc.set_buffer(&st.q_buf, 0, 0);
                        enc.set_buffer(&st.attn_part_o, 0, 1);
                        enc.set_buffer(&st.attn_part_ml, 0, 2);
                        enc.set_buffer(&st.attn_out, 0, 3);
                        enc.set_bytes(&rp, 4);
                        enc.dispatch_threadgroups(
                            MtlSize::new(*n_head, 2, 1),
                            MtlSize::new(32, 1, 1),
                        );
                    } else if t_len <= 5 && *head_dim == 256 {
                        // Loop 6+8+10: GQA-grouped Split-KV QSA sparse attention (up to 8 SGs/TG & 32 splits!)
                        let top_buf = st.qsa_top_blocks.as_ref().unwrap();
                        let gqa_ratio = *n_head / *n_head_kv;
                        let gqa_per_tg = if gqa_ratio >= 8 {
                            8usize
                        } else if gqa_ratio >= 4 {
                            4usize
                        } else if gqa_ratio >= 2 {
                            2usize
                        } else {
                            1usize
                        };
                        let groups_per_kv = (gqa_ratio + gqa_per_tg - 1) / gqa_per_tg;
                        let base_tgs = *n_head_kv * groups_per_kv;
                        let n_splits = if base_tgs <= 4 { 32usize } else { 16usize };
                        for t in 0..t_len {
                            let q_off = t * q_proj_dim * 4;
                            let top_off = t * top_blocks * 4;
                            let o_off = t * attn_dim * 4;
                            let ssp = UQsaSparseSplitParams {
                                kv_layer_off: kv_off,
                                n_head: *n_head as u32,
                                n_head_kv: *n_head_kv as u32,
                                q_head_stride: q_head_stride as u32,
                                has_q_gate: u32::from(*has_q_gate),
                                pos: (pos_start + t) as u32,
                                kpool: qsa.kpool as u32,
                                top_blocks: top_blocks as u32,
                                n_splits: n_splits as u32,
                                gqa_per_tg: gqa_per_tg as u32,
                                scale: *attn_scale,
                            };
                            enc.set_pipeline(if is_q8_kv {
                                &self.pso.qsa_sparse_split_q8_256
                            } else {
                                &self.pso.qsa_sparse_split_256
                            });
                            enc.set_buffer(&st.q_buf, q_off, 0);
                            enc.set_buffer(&st.k_cache, 0, 1);
                            enc.set_buffer(&st.v_cache, 0, 2);
                            enc.set_buffer(top_buf, top_off, 3);
                            enc.set_buffer(&st.attn_part_o, 0, 4);
                            enc.set_buffer(&st.attn_part_ml, 0, 5);
                            enc.set_buffer(&st.attn_out, o_off, 6);
                            enc.set_bytes(&ssp, 7);
                            enc.dispatch_threadgroups(
                                MtlSize::new(base_tgs, n_splits, 1),
                                MtlSize::new(32, gqa_per_tg, 1),
                            );

                            let rp = UAttnSplitParams {
                                kv_layer_off: kv_off,
                                n_head: *n_head as u32,
                                n_head_kv: *n_head_kv as u32,
                                head_dim: 256,
                                q_head_stride: q_head_stride as u32,
                                has_q_gate: u32::from(*has_q_gate),
                                kv_cap: kv_cap as u32,
                                pos: (pos_start + t) as u32,
                                is_swa: 0,
                                n_swa: 0,
                                n_splits: n_splits as u32,
                                scale: *attn_scale,
                                _pad: gqa_per_tg as u32,
                            };
                            enc.set_pipeline(&self.pso.fdec_reduce[2]);
                            enc.set_buffer(&st.q_buf, q_off, 0);
                            enc.set_buffer(&st.attn_part_o, 0, 1);
                            enc.set_buffer(&st.attn_part_ml, 0, 2);
                            enc.set_buffer(&st.attn_out, o_off, 3);
                            enc.set_bytes(&rp, 4);
                            enc.dispatch_threadgroups(
                                MtlSize::new((*n_head + 3) / 4, 1, 1),
                                MtlSize::new(32, 4, 1),
                            );
                        }
                    } else {
                        let sap = UQsaSparseAttnParams {
                            kv_layer_off: kv_off,
                            n_head: *n_head as u32,
                            n_head_kv: *n_head_kv as u32,
                            head_dim: *head_dim as u32,
                            q_head_stride: q_head_stride as u32,
                            has_q_gate: u32::from(*has_q_gate),
                            kv_cap: kv_cap as u32,
                            pos_start: pos_start as u32,
                            kpool: qsa.kpool as u32,
                            top_blocks: top_blocks as u32,
                            scale: *attn_scale,
                            _pad: 0,
                        };
                        enc.set_pipeline(if is_q8_kv {
                            &self.pso.qsa_sparse_attn_q8
                        } else {
                            &self.pso.qsa_sparse_attn_f16
                        });
                        enc.set_buffer(&st.q_buf, 0, 0);
                        enc.set_buffer(&st.k_cache, 0, 1);
                        enc.set_buffer(&st.v_cache, 0, 2);
                        enc.set_buffer(st.qsa_top_blocks.as_ref().unwrap(), 0, 3);
                        enc.set_buffer(&st.attn_out, 0, 4);
                        enc.set_bytes(&sap, 5);
                        enc.dispatch_threadgroups(MtlSize::new(*n_head, t_len, 1), MtlSize::new(32, 4, 1));
                    }
                } else if t_len >= 6
                    && self.m4.is_some()
                    && head_dim % 64 == 0
                    && (!is_q8_kv || matches!(*head_dim, 64 | 128 | 256 | 512))
                {
                    let m4 = self.m4.as_ref().unwrap();
                    let fp = UFlashPrefillM4Params {
                        kv_layer_off: kv_off,
                        n_head: *n_head as u32,
                        n_head_kv: *n_head_kv as u32,
                        head_dim: *head_dim as u32,
                        q_head_stride: q_head_stride as u32,
                        has_q_gate: u32::from(*has_q_gate),
                        kv_cap: kv_cap as u32,
                        pos_start: pos_start as u32,
                        is_swa: u32::from(*is_swa),
                        n_swa: *n_swa as u32,
                        t_len: t_len as u32,
                        scale: *attn_scale,
                    };
                    let hd_arr = if is_q8_kv {
                        &m4.flash_prefill_m4_q8_hd
                    } else {
                        &m4.flash_prefill_m4_hd
                    };
                    let (pipe, out_buf_ref) = match *head_dim {
                        64 => { attn_in_x_half = true; (&hd_arr[0], &st.x_half) }
                        128 => { attn_in_x_half = true; (&hd_arr[1], &st.x_half) }
                        256 => { attn_in_x_half = true; (&hd_arr[2], &st.x_half) }
                        512 => { attn_in_x_half = true; (&hd_arr[3], &st.x_half) }
                        _ => (m4.flash_prefill_m4.get(), &st.attn_out),
                    };
                    enc.set_pipeline(pipe);
                    enc.set_buffer(&st.q_buf, 0, 0);
                    enc.set_buffer(&st.k_cache, 0, 1);
                    enc.set_buffer(&st.v_cache, 0, 2);
                    enc.set_buffer(out_buf_ref, 0, 3);
                    enc.set_bytes(&fp, 4);
                    enc.dispatch_threadgroups(
                        MtlSize::new(*n_head, (t_len + 15) / 16, 1),
                        MtlSize::new(32, 4, 1),
                    );
                } else if t_len <= 5 {
                    for t in 0..t_len {
                        self.encode_flash_decode_gqa_at(
                            enc, st, *kv_layer_idx, *n_head, *n_head_kv, *head_dim, q_head_stride,
                            *has_q_gate, *is_swa, *n_swa, *attn_scale, pos_start + t,
                            t * q_proj_dim * 4, t * attn_dim * 4,
                        );
                    }
                } else {
                    let ap = UAttnParams {
                        kv_layer_off: kv_off,
                        n_head: *n_head as u32,
                        n_head_kv: *n_head_kv as u32,
                        head_dim: *head_dim as u32,
                        q_head_stride: q_head_stride as u32,
                        has_q_gate: u32::from(*has_q_gate),
                        kv_cap: kv_cap as u32,
                        pos_start: pos_start as u32,
                        is_swa: u32::from(*is_swa),
                        n_swa: *n_swa as u32,
                        scale: *attn_scale,
                    };
                    enc.set_pipeline(if is_q8_kv {
                        &self.pso.flash_attn_q8
                    } else {
                        &self.pso.flash_attn_f16
                    });
                    enc.set_buffer(&st.q_buf, 0, 0);
                    enc.set_buffer(&st.k_cache, 0, 1);
                    enc.set_buffer(&st.v_cache, 0, 2);
                    enc.set_buffer(&st.attn_out, 0, 3);
                    enc.set_bytes(&ap, 4);
                    enc.dispatch_threadgroups(MtlSize::new(*n_head, t_len, 1), MtlSize::new(32, 4, 1));
                }

                if w_attn_gate.is_some() {
                    let gate_buf = st.attn_gate_buf.as_ref().unwrap();
                    let n_el = t_len * attn_dim;
                    if attn_in_x_half {
                        let n_u32 = n_el as u32;
                        let n4 = (n_el + 3) / 4;
                        enc.set_pipeline(&self.pso.mul_sigmoid_f16);
                        enc.set_buffer(&st.x_half, 0, 0);
                        enc.set_buffer(gate_buf, 0, 1);
                        enc.set_bytes(&n_u32, 2);
                        enc.dispatch_threadgroups(
                            MtlSize::new((n4 + 255) / 256, 1, 1),
                            MtlSize::new(256, 1, 1),
                        );
                    } else {
                        self.encode_elem_op(enc, &st.attn_out, gate_buf, n_el, 6, 1, 0.0);
                    }
                }
                if let Some(post_norm) = layer.post_attn_norm {
                    // Gemma 4: wo -> xb, then FUSED post_attention_norm + residual + ALL pre-FFN norms in 1 dispatch!
                    if attn_in_x_half {
                        self.encode_mm_half(enc, *wo, &st.x_half, &st.xb, n_embd, attn_dim, t_len, false);
                    } else {
                        self.encode_linear_h(enc, st, *wo, &st.attn_out, &st.xb, n_embd, attn_dim, t_len, false);
                    }
                    match &layer.ffn {
                        FfnKind::Gemma4ParallelMoe { gate_inp_scale, pre_ffw_norm_2, .. } => {
                            let inv_sqrt_d = 1.0 / (n_embd as f32).sqrt();
                            let pp = UGemma4PostAttnParams {
                                post_attn_off: post_norm.off,
                                ffn_norm_off: layer.ffn_norm.off,
                                router_scale_off: gate_inp_scale.off,
                                pre_ffw2_off: pre_ffw_norm_2.off,
                                dim: n_embd as u32,
                                has_moe: 1,
                                inv_sqrt_d,
                                eps: self.rms_eps,
                            };
                            enc.set_pipeline(&self.pso.gemma4_post_attn_norms);
                            enc.set_buffer(&self.weight_bufs[post_norm.shard], 0, 0);
                            enc.set_buffer(&self.weight_bufs[layer.ffn_norm.shard], 0, 1);
                            enc.set_buffer(&self.weight_bufs[gate_inp_scale.shard], 0, 2);
                            enc.set_buffer(&self.weight_bufs[pre_ffw_norm_2.shard], 0, 3);
                            enc.set_buffer(&st.xb, 0, 4);
                            enc.set_buffer(&st.x, 0, 5);
                            enc.set_buffer(&st.xb, 0, 6);
                            enc.set_buffer(st.xb_router.as_ref().unwrap(), 0, 7);
                            enc.set_buffer(st.xb_moe.as_ref().unwrap(), 0, 8);
                            enc.set_bytes(&pp, 9);
                            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
                            did_ffn_norms = true;
                        }
                        FfnKind::Dense { .. } => {
                            let pp = UGemma4PostAttnParams {
                                post_attn_off: post_norm.off,
                                ffn_norm_off: layer.ffn_norm.off,
                                router_scale_off: 0,
                                pre_ffw2_off: 0,
                                dim: n_embd as u32,
                                has_moe: 0,
                                inv_sqrt_d: 1.0,
                                eps: self.rms_eps,
                            };
                            enc.set_pipeline(&self.pso.gemma4_post_attn_norms);
                            enc.set_buffer(&self.weight_bufs[post_norm.shard], 0, 0);
                            enc.set_buffer(&self.weight_bufs[layer.ffn_norm.shard], 0, 1);
                            enc.set_buffer(&self.weight_bufs[layer.ffn_norm.shard], 0, 2);
                            enc.set_buffer(&self.weight_bufs[layer.ffn_norm.shard], 0, 3);
                            enc.set_buffer(&st.xb, 0, 4);
                            enc.set_buffer(&st.x, 0, 5);
                            enc.set_buffer(&st.xb, 0, 6);
                            enc.set_buffer(&st.xb, 0, 7);
                            enc.set_buffer(&st.xb, 0, 8);
                            enc.set_bytes(&pp, 9);
                            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
                            did_ffn_norms = true;
                        }
                        _ => {
                            self.encode_rmsnorm(enc, Some(post_norm), &st.xb, &st.x, n_embd, t_len, true, 1.0);
                        }
                    }
                } else if attn_in_x_half {
                    mixer_half = true;
                    self.encode_mm_half(enc, *wo, &st.x_half, mixer_dst, n_embd, attn_dim, t_len, mixer_add_res);
                } else {
                    self.encode_linear_h(enc, st, *wo, &st.attn_out, mixer_dst, n_embd, attn_dim, t_len, mixer_add_res);
                }
            }
            MixerKind::LfmShortConv {
                in_proj,
                conv_w,
                out_proj,
                l_cache,
                conv_layer_idx,
            } => {
                let sc_bcx = st.sc_bcx.as_ref().unwrap();
                let conv_state = st.conv_state.as_ref().unwrap();
                self.encode_linear(enc, st, *in_proj, &st.xb, sc_bcx, 3 * n_embd, n_embd, t_len, false);
                let state_off = (*conv_layer_idx * (*l_cache - 1) * n_embd) as u64;
                let scp = ULfmShortConvParams {
                    conv_w_off: conv_w.off,
                    state_off,
                    n_embd: n_embd as u32,
                    l_cache: *l_cache as u32,
                    t_len: t_len as u32,
                    _pad: 0,
                };
                if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 {
                    enc.set_pipeline(&self.pso.lfm_shortconv_f16);
                    enc.set_buffer(&self.weight_bufs[conv_w.shard], 0, 0);
                    enc.set_buffer(sc_bcx, 0, 1);
                    enc.set_buffer(conv_state, 0, 2);
                    enc.set_buffer(&st.x_half, 0, 3);
                    enc.set_bytes(&scp, 4);
                    enc.dispatch_threadgroups(
                        MtlSize::new((n_embd + 255) / 256, 1, 1),
                        MtlSize::new(256, 1, 1),
                    );
                    self.encode_mm_half(enc, *out_proj, &st.x_half, &st.x, n_embd, n_embd, t_len, true);
                } else {
                    enc.set_pipeline(&self.pso.lfm_shortconv);
                    enc.set_buffer(&self.weight_bufs[conv_w.shard], 0, 0);
                    enc.set_buffer(sc_bcx, 0, 1);
                    enc.set_buffer(conv_state, 0, 2);
                    enc.set_buffer(&st.xb2, 0, 3);
                    enc.set_bytes(&scp, 4);
                    enc.dispatch_threadgroups(
                        MtlSize::new((n_embd + 255) / 256, 1, 1),
                        MtlSize::new(256, 1, 1),
                    );
                    self.encode_linear(enc, st, *out_proj, &st.xb2, &st.x, n_embd, n_embd, t_len, true);
                }
            }
            MixerKind::GatedDeltaNet {
                wqkv,
                wgate,
                ssm_ba,
                ssm_ba_mode,
                ssm_beta,
                ssm_alpha,
                ssm_conv1d,
                ssm_dt_bias,
                ssm_a,
                ssm_norm,
                ssm_out,
                num_k_heads,
                num_v_heads,
                s_v,
                d_conv,
                head_map_mode,
                gdn_layer_idx,
            } => {
                let conv_dim = 2 * num_k_heads * s_v + num_v_heads * s_v;
                let d_inner = num_v_heads * s_v;
                let gdn_qkv = st.gdn_qkv.as_ref().unwrap();
                let gdn_qkv_silu = st.gdn_qkv_silu.as_ref().unwrap();
                let gdn_z = st.gdn_z.as_ref().unwrap();
                let gdn_out = st.gdn_out.as_ref().unwrap();
                let gdn_ba = st.gdn_ba.as_ref().unwrap();
                let gdn_beta = st.gdn_beta.as_ref().unwrap();
                let gdn_gate = st.gdn_gate.as_ref().unwrap();
                let conv_state = st.conv_state.as_ref().unwrap();
                let ssm_state = st.ssm_state.as_ref().unwrap();

                // Loop 5+7: Fuse wqkv + wgate + ssm_ba (or split beta+alpha) into 1 zero-barrier dispatch!
                let fuse_gdn_qkvzba = (1..=5).contains(&t_len)
                    && wqkv.ty == wgate.ty
                    && (wqkv.ty == 12 || wqkv.ty == 14)
                    && ssm_ba.is_some_and(|b| b.ty == 12)
                    && conv_dim % 2 == 0
                    && d_inner % 2 == 0
                    && n_embd % 256 == 0;
                let fuse_gdn_split_q8 = (t_len == 1 || t_len == 2)
                    && ssm_ba.is_none()
                    && wqkv.ty == 8
                    && wgate.ty == 8
                    && ssm_beta.is_some_and(|w| w.ty == 8)
                    && ssm_alpha.is_some_and(|w| w.ty == 8)
                    && n_embd % 32 == 0;
                let fuse_gdn_q8_q5k = t_len == 1
                    && wqkv.ty == 8
                    && wgate.ty == 8
                    && ssm_ba.is_some_and(|b| b.ty == 13)
                    && n_embd % 256 == 0;
                let gdn_small_t_q = (2..=5).contains(&t_len)
                    && (((wqkv.ty == 12 || wqkv.ty == 14) && n_embd % 256 == 0)
                        || (wqkv.ty == 8 && n_embd % 32 == 0));
                if fuse_gdn_qkvzba {
                    let ba_w = ssm_ba.unwrap();
                    let ba_dim = 2 * num_v_heads;
                    let gp = UGdnQkvZBaParams {
                        wqkv_off: wqkv.off,
                        wgate_off: wgate.off,
                        wba_off: ba_w.off,
                        qkv_dim: conv_dim as u32,
                        z_dim: d_inner as u32,
                        ba_dim: ba_dim as u32,
                        k: n_embd as u32,
                        _pad: 0,
                    };
                    let pipe = if wqkv.ty == 12 {
                        &self.pso.gdn_qkvzba_q4_k[t_len - 1]
                    } else {
                        &self.pso.gdn_qkvzba_q6_k[t_len - 1]
                    };
                    enc.set_pipeline(pipe);
                    enc.set_buffer(&self.weight_bufs[wqkv.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[wgate.shard], 0, 1);
                    enc.set_buffer(&self.weight_bufs[ba_w.shard], 0, 2);
                    enc.set_buffer(&st.xb, 0, 3);
                    enc.set_buffer(gdn_qkv, 0, 4);
                    enc.set_buffer(gdn_z, 0, 5);
                    enc.set_buffer(gdn_ba, 0, 6);
                    enc.set_bytes(&gp, 7);
                    enc.dispatch_threadgroups(
                        MtlSize::new((conv_dim + d_inner + ba_dim + 3) / 4, 1, 1),
                        MtlSize::new(32, 4, 1),
                    );
                } else if fuse_gdn_split_q8 {
                    let b_w = ssm_beta.unwrap();
                    let a_w = ssm_alpha.unwrap();
                    let ba_dim = 2 * num_v_heads;
                    let gp = UGdnQkvZBaSplitParams {
                        wqkv_off: wqkv.off,
                        wgate_off: wgate.off,
                        wbeta_off: b_w.off,
                        walpha_off: a_w.off,
                        qkv_dim: conv_dim as u32,
                        z_dim: d_inner as u32,
                        num_v_heads: *num_v_heads as u32,
                        k: n_embd as u32,
                    };
                    enc.set_pipeline(&self.pso.gdn_qkvzba_split_q8_0[t_len - 1]);
                    enc.set_buffer(&self.weight_bufs[wqkv.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[wgate.shard], 0, 1);
                    enc.set_buffer(&self.weight_bufs[b_w.shard], 0, 2);
                    enc.set_buffer(&self.weight_bufs[a_w.shard], 0, 3);
                    enc.set_buffer(&st.xb, 0, 4);
                    enc.set_buffer(gdn_qkv, 0, 5);
                    enc.set_buffer(gdn_z, 0, 6);
                    enc.set_buffer(gdn_ba, 0, 7);
                    enc.set_bytes(&gp, 8);
                    enc.dispatch_threadgroups(
                        MtlSize::new((conv_dim + d_inner + ba_dim + 3) / 4, 1, 1),
                        MtlSize::new(32, 4, 1),
                    );
                } else if fuse_gdn_q8_q5k {
                    let ba_w = ssm_ba.unwrap();
                    let ba_dim = 2 * num_v_heads;
                    let gp = UGdnQkvZBaParams {
                        wqkv_off: wqkv.off,
                        wgate_off: wgate.off,
                        wba_off: ba_w.off,
                        qkv_dim: conv_dim as u32,
                        z_dim: d_inner as u32,
                        ba_dim: ba_dim as u32,
                        k: n_embd as u32,
                        _pad: 0,
                    };
                    enc.set_pipeline(&self.pso.gdn_qkvzba_t1_q8_q5k);
                    enc.set_buffer(&self.weight_bufs[wqkv.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[wgate.shard], 0, 1);
                    enc.set_buffer(&self.weight_bufs[ba_w.shard], 0, 2);
                    enc.set_buffer(&st.xb, 0, 3);
                    enc.set_buffer(gdn_qkv, 0, 4);
                    enc.set_buffer(gdn_z, 0, 5);
                    enc.set_buffer(gdn_ba, 0, 6);
                    enc.set_bytes(&gp, 7);
                    enc.dispatch_threadgroups(
                        MtlSize::new((conv_dim + d_inner + ba_dim + 3) / 4, 1, 1),
                        MtlSize::new(32, 4, 1),
                    );
                } else if gdn_small_t_q {
                    self.encode_linear(enc, st, *wqkv, &st.xb, gdn_qkv, conv_dim, n_embd, t_len, false);
                    self.encode_linear(enc, st, *wgate, &st.xb, gdn_z, d_inner, n_embd, t_len, false);
                } else if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 {
                    if !xb_in_x_half {
                        self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                    }
                    self.encode_mm_half(enc, *wqkv, &st.x_half, gdn_qkv, conv_dim, n_embd, t_len, false);
                    self.encode_mm_half(enc, *wgate, &st.x_half, gdn_z, d_inner, n_embd, t_len, false);
                } else if wqkv.ty == 8
                    && wgate.ty == 8
                    && conv_dim % 4 == 0
                    && d_inner % 4 == 0
                    && n_embd >= 512
                {
                    // Fused GDN QKV + Z gate decode projection in 1 half4 4-row Q8_0 dispatch!
                    let qp = UQkvProjParams {
                        wq_off: wqkv.off,
                        wk_off: wgate.off,
                        wv_off: wgate.off,
                        q_dim: conv_dim as u32,
                        kv_dim: d_inner as u32,
                        k: n_embd as u32,
                        has_v: 0,
                    };
                    enc.set_pipeline(&self.pso.qkv_4r_q8_0);
                    enc.set_buffer(&self.weight_bufs[wqkv.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[wgate.shard], 0, 1);
                    enc.set_buffer(&self.weight_bufs[wgate.shard], 0, 2);
                    enc.set_buffer(&st.xb, 0, 3);
                    enc.set_buffer(gdn_qkv, 0, 4);
                    enc.set_buffer(gdn_z, 0, 5);
                    enc.set_buffer(gdn_z, 0, 6);
                    enc.set_bytes(&qp, 7);
                    enc.dispatch_threadgroups(
                        MtlSize::new((conv_dim + d_inner) / 4, t_len, 1),
                        MtlSize::new(32, 4, 1),
                    );
                } else if wqkv.ty == wgate.ty
                    && conv_dim % 2 == 0
                    && d_inner % 2 == 0
                    && quant_slot(wqkv.ty).is_some()
                {
                    // Fused GDN QKV + Z gate decode projection using 16-lane uchar4+float4 qkv_proj!
                    let qslot = quant_slot(wqkv.ty).unwrap();
                    let qp = UQkvProjParams {
                        wq_off: wqkv.off,
                        wk_off: wgate.off,
                        wv_off: wgate.off,
                        q_dim: conv_dim as u32,
                        kv_dim: d_inner as u32,
                        k: n_embd as u32,
                        has_v: 0,
                    };
                    enc.set_pipeline(&self.pso.qkv_proj[qslot]);
                    enc.set_buffer(&self.weight_bufs[wqkv.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[wgate.shard], 0, 1);
                    enc.set_buffer(&self.weight_bufs[wgate.shard], 0, 2);
                    enc.set_buffer(&st.xb, 0, 3);
                    enc.set_buffer(gdn_qkv, 0, 4);
                    enc.set_buffer(gdn_z, 0, 5);
                    enc.set_buffer(gdn_z, 0, 6);
                    enc.set_bytes(&qp, 7);
                    enc.dispatch_threadgroups(
                        MtlSize::new((conv_dim + d_inner) / 2, t_len, 1),
                        MtlSize::new(32, 4, 1),
                    );
                } else {
                    self.encode_matvec(enc, *wqkv, &st.xb, gdn_qkv, conv_dim, n_embd, t_len, false);
                    self.encode_matvec(enc, *wgate, &st.xb, gdn_z, d_inner, n_embd, t_len, false);
                }

                // Beta & Gate (skip separate u_gdn_beta_gate dispatch when fused into u_gdn_4sg_ba[_snap]!)
                let effective_ba_mode = if fuse_gdn_split_q8 { 2u32 } else { *ssm_ba_mode };
                let fuse_ba_snap = snap.is_some() && (effective_ba_mode == 2 || effective_ba_mode == 0) && *s_v == 128;
                let fuse_ba_4sg = snap.is_none() && t_len < 4 && (effective_ba_mode == 2 || effective_ba_mode == 0) && *s_v == 128;
                let fuse_ba_step = snap.is_none() && t_len < 4 && effective_ba_mode == 2 && *s_v != 128;
                let skip_beta_gate = fuse_ba_snap || fuse_ba_4sg || fuse_ba_step;
                let bgp = UGdnBetaGateParams {
                    dt_bias_off: ssm_dt_bias.off,
                    ssm_a_off: ssm_a.off,
                    num_k_heads: *num_k_heads as u32,
                    num_v_heads: *num_v_heads as u32,
                    t_len: t_len as u32,
                    mode: effective_ba_mode,
                };
                if fuse_gdn_split_q8 {
                    // Already computed contiguous [beta | alpha] -> gdn_ba inside fused u_gdn_qkvzba_split_q8_0!
                    if !skip_beta_gate {
                        enc.set_pipeline(&self.pso.gdn_beta_gate);
                        enc.set_buffer(&self.weight_bufs[ssm_dt_bias.shard], 0, 0);
                        enc.set_buffer(gdn_ba, 0, 1);
                        enc.set_buffer(gdn_ba, 0, 2);
                        enc.set_buffer(gdn_beta, 0, 3);
                        enc.set_buffer(gdn_gate, 0, 4);
                        enc.set_bytes(&bgp, 5);
                        enc.set_buffer(&self.weight_bufs[ssm_a.shard], 0, 6);
                        let bg_tot = t_len * num_v_heads;
                        enc.dispatch_threadgroups(MtlSize::new((bg_tot + 63) / 64, 1, 1), MtlSize::new(64, 1, 1));
                    }
                } else if let Some(ba_w) = ssm_ba {
                    if fuse_gdn_qkvzba || fuse_gdn_q8_q5k {
                        // Already computed gdn_ba inside fused u_gdn_qkvzba_* above!
                    } else if gdn_small_t_q {
                        self.encode_linear(enc, st, *ba_w, &st.xb, gdn_ba, 2 * num_v_heads, n_embd, t_len, false);
                    } else if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 {
                        self.encode_mm_half(enc, *ba_w, &st.x_half, gdn_ba, 2 * num_v_heads, n_embd, t_len, false);
                    } else {
                        self.encode_matvec(enc, *ba_w, &st.xb, gdn_ba, 2 * num_v_heads, n_embd, t_len, false);
                    }
                    if !skip_beta_gate {
                        enc.set_pipeline(&self.pso.gdn_beta_gate);
                        enc.set_buffer(&self.weight_bufs[ssm_dt_bias.shard], 0, 0);
                        enc.set_buffer(gdn_ba, 0, 1);
                        enc.set_buffer(gdn_ba, 0, 2);
                        enc.set_buffer(gdn_beta, 0, 3);
                        enc.set_buffer(gdn_gate, 0, 4);
                        enc.set_bytes(&bgp, 5);
                        enc.set_buffer(&self.weight_bufs[ssm_a.shard], 0, 6);
                        let bg_tot = t_len * num_v_heads;
                        enc.dispatch_threadgroups(MtlSize::new((bg_tot + 63) / 64, 1, 1), MtlSize::new(64, 1, 1));
                    }
                } else {
                    let b_w = ssm_beta.unwrap();
                    let a_w = ssm_alpha.unwrap();
                    if (2..=5).contains(&t_len) && b_w.ty == 8 && a_w.ty == 8 && n_embd % 32 == 0 {
                        self.encode_linear(enc, st, b_w, &st.xb, gdn_beta, *num_v_heads, n_embd, t_len, false);
                        self.encode_linear(enc, st, a_w, &st.xb, gdn_gate, *num_v_heads, n_embd, t_len, false);
                    } else if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 {
                        self.encode_mm_half(enc, b_w, &st.x_half, gdn_beta, *num_v_heads, n_embd, t_len, false);
                        self.encode_mm_half(enc, a_w, &st.x_half, gdn_gate, *num_v_heads, n_embd, t_len, false);
                    } else if b_w.ty == 8 && a_w.ty == 8 && num_v_heads % 4 == 0 && n_embd >= 512 {
                        let qp = UQkvProjParams {
                            wq_off: b_w.off,
                            wk_off: a_w.off,
                            wv_off: a_w.off,
                            q_dim: *num_v_heads as u32,
                            kv_dim: *num_v_heads as u32,
                            k: n_embd as u32,
                            has_v: 0,
                        };
                        enc.set_pipeline(&self.pso.qkv_4r_q8_0);
                        enc.set_buffer(&self.weight_bufs[b_w.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[a_w.shard], 0, 1);
                        enc.set_buffer(&self.weight_bufs[a_w.shard], 0, 2);
                        enc.set_buffer(&st.xb, 0, 3);
                        enc.set_buffer(gdn_beta, 0, 4);
                        enc.set_buffer(gdn_gate, 0, 5);
                        enc.set_buffer(gdn_gate, 0, 6);
                        enc.set_bytes(&qp, 7);
                        enc.dispatch_threadgroups(
                            MtlSize::new((2 * *num_v_heads) / 4, t_len, 1),
                            MtlSize::new(32, 4, 1),
                        );
                    } else {
                        self.encode_matvec(enc, b_w, &st.xb, gdn_beta, *num_v_heads, n_embd, t_len, false);
                        self.encode_matvec(enc, a_w, &st.xb, gdn_gate, *num_v_heads, n_embd, t_len, false);
                    }
                    enc.set_pipeline(&self.pso.gdn_beta_gate);
                    enc.set_buffer(&self.weight_bufs[ssm_dt_bias.shard], 0, 0);
                    enc.set_buffer(gdn_beta, 0, 1);
                    enc.set_buffer(gdn_gate, 0, 2);
                    enc.set_buffer(gdn_beta, 0, 3);
                    enc.set_buffer(gdn_gate, 0, 4);
                    enc.set_bytes(&bgp, 5);
                    enc.set_buffer(&self.weight_bufs[ssm_a.shard], 0, 6);
                    let bg_tot = t_len * num_v_heads;
                    enc.dispatch_threadgroups(MtlSize::new((bg_tot + 63) / 64, 1, 1), MtlSize::new(64, 1, 1));
                }

                // Conv1d + SiLU
                if let Some(s) = snap {
                    let cp = UGdnConvSnapParams {
                        conv_w_off: ssm_conv1d.off,
                        state_off: (*gdn_layer_idx * (*d_conv - 1) * conv_dim) as u64,
                        snap_stride: s.conv_stride_f32,
                        conv_dim: conv_dim as u32,
                        d_conv: *d_conv as u32,
                        t_len: t_len as u32,
                        _pad: 0,
                    };
                    enc.set_pipeline(&self.pso.gdn_conv1d_silu_snap);
                    enc.set_buffer(&self.weight_bufs[ssm_conv1d.shard], 0, 0);
                    enc.set_buffer(gdn_qkv, 0, 1);
                    enc.set_buffer(conv_state, 0, 2);
                    enc.set_buffer(gdn_qkv_silu, 0, 3);
                    enc.set_bytes(&cp, 4);
                    enc.set_buffer(s.conv_snap.as_ref().unwrap(), 0, 5);
                    enc.dispatch_threadgroups(
                        MtlSize::new((conv_dim + 255) / 256, 1, 1),
                        MtlSize::new(256, 1, 1),
                    );
                } else {
                    let cp = UGdnConvParams {
                        conv_w_off: ssm_conv1d.off,
                        state_off: (*gdn_layer_idx * (*d_conv - 1) * conv_dim) as u64,
                        conv_dim: conv_dim as u32,
                        d_conv: *d_conv as u32,
                        t_len: t_len as u32,
                        _pad: 0,
                    };
                    enc.set_pipeline(&self.pso.gdn_conv1d_silu);
                    enc.set_buffer(&self.weight_bufs[ssm_conv1d.shard], 0, 0);
                    enc.set_buffer(gdn_qkv, 0, 1);
                    enc.set_buffer(conv_state, 0, 2);
                    enc.set_buffer(gdn_qkv_silu, 0, 3);
                    enc.set_bytes(&cp, 4);
                    enc.dispatch_threadgroups(
                        MtlSize::new((conv_dim + 255) / 256, 1, 1),
                        MtlSize::new(256, 1, 1),
                    );
                }

                // Gated DeltaNet recurrent step + gated RMSNorm
                {
                    let sp = UGdnStepParams {
                        ssm_norm_off: ssm_norm.off,
                        state_off: (*gdn_layer_idx * *num_v_heads * *s_v * *s_v) as u64,
                        num_k_heads: *num_k_heads as u32,
                        num_v_heads: *num_v_heads as u32,
                        s_v: *s_v as u32,
                        t_len: t_len as u32,
                        head_map_mode: *head_map_mode,
                        eps: self.rms_eps,
                    };
                    if fuse_ba_snap {
                        // Loop 4+7: 128-TG 4-SG GDN + inline Q/K L2Norm + inline Beta/Gate + SSM Snapshot + parallel OutNorm!
                        let s = snap.unwrap();
                        let bp4 = UGdn4SgBaParams {
                            dt_bias_off: ssm_dt_bias.off,
                            ssm_a_off: ssm_a.off,
                            state_off: sp.state_off,
                            snap_stride: s.ssm_stride_f32,
                            num_k_heads: *num_k_heads as u32,
                            num_v_heads: *num_v_heads as u32,
                            t_len: t_len as u32,
                            head_map_mode: *head_map_mode,
                            eps: self.rms_eps,
                            ba_mode: effective_ba_mode,
                        };
                        enc.set_pipeline(&self.pso.gdn_4sg_ba_snap);
                        enc.set_buffer(&self.weight_bufs[ssm_dt_bias.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[ssm_a.shard], 0, 1);
                        enc.set_buffer(gdn_qkv_silu, 0, 2);
                        enc.set_buffer(gdn_ba, 0, 3);
                        enc.set_buffer(ssm_state, 0, 4);
                        enc.set_buffer(gdn_out, 0, 5);
                        enc.set_bytes(&bp4, 6);
                        enc.set_buffer(s.ssm_snap.as_ref().unwrap(), 0, 7);
                        enc.dispatch_threadgroups(
                            MtlSize::new(*num_v_heads, 4, 1),
                            MtlSize::new(32, 4, 1),
                        );

                        enc.set_pipeline(&self.pso.gdn_out_norm);
                        enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                        enc.set_buffer(gdn_z, 0, 1);
                        enc.set_buffer(gdn_out, 0, 2);
                        enc.set_bytes(&sp, 3);
                        enc.dispatch_threadgroups(
                            MtlSize::new(*num_v_heads, t_len, 1),
                            MtlSize::new(128, 1, 1),
                        );
                        self.encode_linear_h(enc, st, *ssm_out, gdn_out, mixer_dst, n_embd, d_inner, t_len, mixer_add_res);
                    } else if (t_len >= 4 || snap.is_some()) && *s_v == 128 {
                        // Fast L2-norm Q/K + Metal 4 Chunked WY GDN (for T >= 16) or 4-SG scan (+ optional snapshot!) + parallel RMSNorm!
                        let qk_half = st.gdn_qk_half.as_ref().unwrap();
                        enc.set_pipeline(&self.pso.gdn_l2norm_qk);
                        enc.set_buffer(gdn_qkv_silu, 0, 0);
                        enc.set_bytes(&sp, 1);
                        enc.set_buffer(qk_half, 0, 2);
                        enc.dispatch_threadgroups(
                            MtlSize::new(2 * *num_k_heads, t_len, 1),
                            MtlSize::new(128, 1, 1),
                        );

                        if let Some(s) = snap {
                            let ssp = UGdnPrefillSnapParams {
                                state_off: sp.state_off,
                                snap_stride: s.ssm_stride_f32,
                                num_k_heads: *num_k_heads as u32,
                                num_v_heads: *num_v_heads as u32,
                                t_len: t_len as u32,
                                head_map_mode: *head_map_mode,
                            };
                            enc.set_pipeline(&self.pso.gdn_prefill_4sg_snap);
                            enc.set_buffer(gdn_qkv_silu, 0, 0);
                            enc.set_buffer(gdn_beta, 0, 1);
                            enc.set_buffer(gdn_gate, 0, 2);
                            enc.set_buffer(ssm_state, 0, 3);
                            enc.set_buffer(gdn_out, 0, 4);
                            enc.set_bytes(&ssp, 5);
                            enc.set_buffer(s.ssm_snap.as_ref().unwrap(), 0, 6);
                            enc.dispatch_threadgroups(
                                MtlSize::new(*num_v_heads, 4, 1),
                                MtlSize::new(32, 4, 1),
                            );
                        } else if t_len >= 16 && self.m4.is_some() {
                            let m4 = self.m4.as_ref().unwrap();
                            let cp = UGdnChunkParams {
                                state_off: sp.state_off,
                                num_k_heads: *num_k_heads as u32,
                                num_v_heads: *num_v_heads as u32,
                                t_len: t_len as u32,
                                head_map_mode: *head_map_mode,
                            };
                            let n_chunks = (t_len + 31) / 32;
                            let w_half = st.gdn_w_half.as_ref().unwrap();
                            let u_half = st.gdn_u_half.as_ref().unwrap();
                            let pqk_half = st.gdn_pqk_half.as_ref().unwrap();

                            enc.set_pipeline(&m4.gdn_chunk_wy_m4);
                            enc.set_buffer(gdn_qkv_silu, 0, 0);
                            enc.set_buffer(qk_half, 0, 1);
                            enc.set_buffer(gdn_beta, 0, 2);
                            enc.set_buffer(gdn_gate, 0, 3);
                            enc.set_buffer(w_half, 0, 4);
                            enc.set_buffer(u_half, 0, 5);
                            enc.set_buffer(pqk_half, 0, 6);
                            enc.set_bytes(&cp, 7);
                            enc.dispatch_threadgroups(
                                MtlSize::new(*num_v_heads, n_chunks, 1),
                                MtlSize::new(32, 4, 1),
                            );

                            enc.set_pipeline(&m4.gdn_chunk_scan_m4);
                            enc.set_buffer(qk_half, 0, 0);
                            enc.set_buffer(w_half, 0, 1);
                            enc.set_buffer(u_half, 0, 2);
                            enc.set_buffer(pqk_half, 0, 3);
                            enc.set_buffer(gdn_gate, 0, 4);
                            enc.set_buffer(ssm_state, 0, 5);
                            enc.set_buffer(gdn_out, 0, 6);
                            enc.set_bytes(&cp, 7);
                            enc.dispatch_threadgroups(
                                MtlSize::new(*num_v_heads, 4, 1),
                                MtlSize::new(32, 4, 1),
                            );
                        } else {
                            enc.set_pipeline(&self.pso.gdn_prefill_4sg);
                            enc.set_buffer(gdn_qkv_silu, 0, 0);
                            enc.set_buffer(gdn_beta, 0, 1);
                            enc.set_buffer(gdn_gate, 0, 2);
                            enc.set_buffer(ssm_state, 0, 3);
                            enc.set_buffer(gdn_out, 0, 4);
                            enc.set_bytes(&sp, 5);
                            enc.dispatch_threadgroups(
                                MtlSize::new(*num_v_heads, 4, 1),
                                MtlSize::new(32, 4, 1),
                            );
                        }

                        let gdn_in_x_half =
                            !gdn_small_t_q && t_len >= 4 && self.m4.is_some() && d_inner % 32 == 0;
                        if gdn_in_x_half {
                            mixer_half = true;
                            enc.set_pipeline(&self.pso.gdn_out_norm_f16);
                            enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                            enc.set_buffer(gdn_z, 0, 1);
                            enc.set_buffer(gdn_out, 0, 2);
                            enc.set_buffer(&st.x_half, 0, 3);
                            enc.set_bytes(&sp, 4);
                            enc.dispatch_threadgroups(
                                MtlSize::new(*num_v_heads, t_len, 1),
                                MtlSize::new(128, 1, 1),
                            );
                            // Output projection + residual directly from F16 x_half!
                            self.encode_mm_half(enc, *ssm_out, &st.x_half, mixer_dst, n_embd, d_inner, t_len, mixer_add_res);
                        } else {
                            enc.set_pipeline(&self.pso.gdn_out_norm);
                            enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                            enc.set_buffer(gdn_z, 0, 1);
                            enc.set_buffer(gdn_out, 0, 2);
                            enc.set_bytes(&sp, 3);
                            enc.dispatch_threadgroups(
                                MtlSize::new(*num_v_heads, t_len, 1),
                                MtlSize::new(128, 1, 1),
                            );
                            self.encode_linear_h(enc, st, *ssm_out, gdn_out, mixer_dst, n_embd, d_inner, t_len, mixer_add_res);
                        }
                    } else if fuse_ba_4sg {
                        let bp4 = UGdn4SgBaParams {
                            dt_bias_off: ssm_dt_bias.off,
                            ssm_a_off: ssm_a.off,
                            state_off: sp.state_off,
                            snap_stride: 0,
                            num_k_heads: *num_k_heads as u32,
                            num_v_heads: *num_v_heads as u32,
                            t_len: t_len as u32,
                            head_map_mode: *head_map_mode,
                            eps: self.rms_eps,
                            ba_mode: effective_ba_mode,
                        };
                        enc.set_pipeline(&self.pso.gdn_4sg_ba);
                        enc.set_buffer(&self.weight_bufs[ssm_dt_bias.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[ssm_a.shard], 0, 1);
                        enc.set_buffer(gdn_qkv_silu, 0, 2);
                        enc.set_buffer(gdn_ba, 0, 3);
                        enc.set_buffer(ssm_state, 0, 4);
                        enc.set_buffer(gdn_out, 0, 5);
                        enc.set_bytes(&bp4, 6);
                        enc.set_buffer(ssm_state, 0, 7);
                        enc.dispatch_threadgroups(
                            MtlSize::new(*num_v_heads, 4, 1),
                            MtlSize::new(32, 4, 1),
                        );

                        enc.set_pipeline(&self.pso.gdn_out_norm);
                        enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                        enc.set_buffer(gdn_z, 0, 1);
                        enc.set_buffer(gdn_out, 0, 2);
                        enc.set_bytes(&sp, 3);
                        enc.dispatch_threadgroups(
                            MtlSize::new(*num_v_heads, t_len, 1),
                            MtlSize::new(128, 1, 1),
                        );
                        self.encode_linear_h(enc, st, *ssm_out, gdn_out, mixer_dst, n_embd, d_inner, t_len, mixer_add_res);
                    } else if fuse_ba_step {
                        let sbp = UGdnStepBaParams {
                            ssm_norm_off: ssm_norm.off,
                            dt_bias_off: ssm_dt_bias.off,
                            ssm_a_off: ssm_a.off,
                            state_off: sp.state_off,
                            num_k_heads: *num_k_heads as u32,
                            num_v_heads: *num_v_heads as u32,
                            s_v: *s_v as u32,
                            t_len: t_len as u32,
                            head_map_mode: *head_map_mode,
                            eps: self.rms_eps,
                        };
                        enc.set_pipeline(&self.pso.gdn_step_ba);
                        enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[ssm_dt_bias.shard], 0, 1);
                        enc.set_buffer(&self.weight_bufs[ssm_a.shard], 0, 2);
                        enc.set_buffer(gdn_qkv_silu, 0, 3);
                        enc.set_buffer(gdn_ba, 0, 4);
                        enc.set_buffer(gdn_z, 0, 5);
                        enc.set_buffer(ssm_state, 0, 6);
                        enc.set_buffer(gdn_out, 0, 7);
                        enc.set_bytes(&sbp, 8);
                        enc.dispatch_threadgroups(
                            MtlSize::new(*num_v_heads, 1, 1),
                            MtlSize::new(*s_v * 2, 1, 1),
                        );
                        self.encode_linear_h(enc, st, *ssm_out, gdn_out, mixer_dst, n_embd, d_inner, t_len, mixer_add_res);
                    } else {
                        enc.set_pipeline(&self.pso.gdn_step);
                        enc.set_buffer(&self.weight_bufs[ssm_norm.shard], 0, 0);
                        enc.set_buffer(gdn_qkv_silu, 0, 1);
                        enc.set_buffer(gdn_beta, 0, 2);
                        enc.set_buffer(gdn_gate, 0, 3);
                        enc.set_buffer(gdn_z, 0, 4);
                        enc.set_buffer(ssm_state, 0, 5);
                        enc.set_buffer(gdn_out, 0, 6);
                        enc.set_bytes(&sp, 7);
                        enc.dispatch_threadgroups(
                            MtlSize::new(*num_v_heads, 1, 1),
                            MtlSize::new(*s_v * 2, 1, 1),
                        );
                        self.encode_linear_h(enc, st, *ssm_out, gdn_out, mixer_dst, n_embd, d_inner, t_len, mixer_add_res);
                    }
                }
            }
        }

        if let Some(proj) = mixer_lora {
            let x = if mixer_half { &st.x_half }
                else if matches!(layer.mixer, MixerKind::GatedDeltaNet { .. }) { st.gdn_out.as_ref().unwrap() }
                else { &st.attn_out };
            proj.add(enc, x, mixer_half, mixer_dst, t_len, Inputs::Dense);
        }

        if use_hc_attn {
            if let Some(hc_f) = layer.hc_ffn {
                self.encode_hc_combine_norm(enc, st, &st.xb2, hc_f.norm, t_len);
                did_ffn_norms = true;
            } else {
                self.encode_hc_combine(enc, st, &st.xb2, t_len);
            }
        }

        if ffn_rows < t_len {
            debug_assert!(!use_hc_attn && 2 * ffn_rows <= t_len);
            let offset = (t_len - ffn_rows) * n_embd * 4;
            let keep_tail = |buf: &MetalBuffer| {
                self.encode_copy_off(enc, buf, offset, buf, 0, ffn_rows * n_embd);
            };
            keep_tail(&st.x);
            if did_ffn_norms {
                keep_tail(&st.xb);
                if matches!(layer.ffn, FfnKind::Gemma4ParallelMoe { .. }) {
                    keep_tail(st.xb_router.as_ref().unwrap());
                    keep_tail(st.xb_moe.as_ref().unwrap());
                }
            }
        }
        let t_len = ffn_rows;

        // FFN / MoE Block
        let mut handled_layer_scale = false;
        let mut did_next_norm = false;
        match &layer.ffn {
            FfnKind::Dense {
                w_gate,
                w_up,
                w_down,
                n_ff,
                act,
            } => {
                let hb = st.hb.as_ref().unwrap();
                let hb2 = st.hb2.as_ref().unwrap();
                if !did_ffn_norms {
                    self.encode_rmsnorm(enc, Some(layer.ffn_norm), &st.x, &st.xb, n_embd, t_len, false, 1.0);
                }
                let mut act_in_x_half = false;
                if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 {
                    self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                    self.encode_mm_half(enc, *w_gate, &st.x_half, hb, *n_ff, n_embd, t_len, false);
                    self.encode_mm_half(enc, *w_up, &st.x_half, hb2, *n_ff, n_embd, t_len, false);
                    if n_ff % 32 == 0 {
                        let n_el = t_len * *n_ff;
                        let ap = UActF16Params {
                            n: n_el as u32,
                            act_type: *act,
                        };
                        enc.set_pipeline(&self.pso.dense_act_f16);
                        enc.set_buffer(hb, 0, 0);
                        enc.set_buffer(hb2, 0, 1);
                        enc.set_buffer(&st.x_half, 0, 2);
                        enc.set_bytes(&ap, 3);
                        let n4 = (n_el + 3) / 4;
                        enc.dispatch_threadgroups(
                            MtlSize::new((n4 + 255) / 256, 1, 1),
                            MtlSize::new(256, 1, 1),
                        );
                        act_in_x_half = true;
                    } else {
                        self.encode_elem_op(enc, hb, hb2, t_len * *n_ff, *act, 1, 0.0);
                    }
                } else if (2..=3).contains(&t_len) && w_gate.ty == 8 && w_up.ty == 8 && n_embd % 32 == 0 {
                    // Loop 6: Register-resident T=2..3 Q8_0 GEMM (1x DRAM weight reads instead of T x!)
                    self.encode_linear(enc, st, *w_gate, &st.xb, hb, *n_ff, n_embd, t_len, false);
                    self.encode_linear(enc, st, *w_up, &st.xb, hb2, *n_ff, n_embd, t_len, false);
                    self.encode_elem_op(enc, hb, hb2, t_len * *n_ff, *act, 1, 0.0);
                } else if w_gate.ty == w_up.ty && quant_slot(w_gate.ty).is_some() {
                    self.encode_dense_gu(enc, *w_gate, *w_up, &st.xb, hb, n_embd, *n_ff, *act, t_len);
                } else {
                    self.encode_matvec(enc, *w_gate, &st.xb, hb, *n_ff, n_embd, t_len, false);
                    self.encode_matvec(enc, *w_up, &st.xb, hb2, *n_ff, n_embd, t_len, false);
                    self.encode_elem_op(enc, hb, hb2, t_len * *n_ff, *act, 1, 0.0);
                }
                if let Some(post_ffw) = layer.post_ffw_norm {
                    if act_in_x_half {
                        self.encode_mm_half(enc, *w_down, &st.x_half, &st.xb2, n_embd, *n_ff, t_len, false);
                    } else {
                        self.encode_linear(enc, st, *w_down, hb, &st.xb2, n_embd, *n_ff, t_len, false);
                    }
                    let (sc_shard, sc_off, has_sc) = match layer.layer_output_scale {
                        Some(s) => { handled_layer_scale = true; (s.shard, s.off, 1u32) }
                        None => (post_ffw.shard, 0, 0u32),
                    };
                    let (nn_shard, nn_off, has_nn) = match next_attn_norm {
                        Some(nn) => { did_next_norm = true; (nn.shard, nn.off, 1u32) }
                        None => (post_ffw.shard, 0, 0u32),
                    };
                    let ep = UGemma4EpilogueParams {
                        post_norm2_off: 0,
                        post_norm_off: post_ffw.off,
                        layer_scale_off: sc_off,
                        next_attn_norm_off: nn_off,
                        dim: n_embd as u32,
                        has_moe: 0,
                        has_scale: has_sc,
                        has_next_norm: has_nn,
                        eps: self.rms_eps,
                        _pad: 0,
                    };
                    enc.set_pipeline(&self.pso.gemma4_ffn_epilogue);
                    enc.set_buffer(&self.weight_bufs[post_ffw.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[post_ffw.shard], 0, 1);
                    enc.set_buffer(&self.weight_bufs[sc_shard], 0, 2);
                    enc.set_buffer(&self.weight_bufs[nn_shard], 0, 3);
                    enc.set_buffer(&st.xb2, 0, 4);
                    enc.set_buffer(&st.xb2, 0, 5);
                    enc.set_buffer(&st.x, 0, 6);
                    enc.set_buffer(&st.xb, 0, 7);
                    enc.set_bytes(&ep, 8);
                    enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
                } else if act_in_x_half {
                    self.encode_mm_half(enc, *w_down, &st.x_half, &st.x, n_embd, *n_ff, t_len, true);
                } else {
                    self.encode_linear(enc, st, *w_down, hb, &st.x, n_embd, *n_ff, t_len, true);
                }
            }
            FfnKind::MoeOnly {
                gate_inp,
                exp_probs_b,
                gate_exps,
                up_exps,
                down_exps,
                down_scale,
                n_expert,
                k_used,
                n_ff_exp,
                gating_func,
                act,
                w_scale,
            } => {
                let r_logits = st.router_logits.as_ref().unwrap();
                let exp_ids = st.exp_ids.as_ref().unwrap();
                let exp_ws = st.exp_ws.as_ref().unwrap();
                let moe_h = st.moe_h.as_ref().unwrap();

                self.encode_rmsnorm(enc, Some(layer.ffn_norm), &st.x, &st.xb, n_embd, t_len, false, 1.0);
                if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 && n_ff_exp % 32 == 0 {
                    self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                    if *n_expert >= 16 {
                        self.encode_mm_half(enc, *gate_inp, &st.x_half, r_logits, *n_expert, n_embd, t_len, false);
                    } else {
                        self.encode_matvec(enc, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, t_len, false);
                    }
                    self.encode_router_topk(enc, *exp_probs_b, r_logits, exp_ids, exp_ws, *n_expert, *k_used, *gating_func, true, *w_scale, t_len);
                    self.encode_moe_batched_m4(
                        enc, st, layer.split.as_ref(), None, *gate_exps, *up_exps, *down_exps, *down_scale,
                        &st.x_half, true, exp_ids, exp_ws, &st.x,
                        *n_expert, *k_used, n_embd, *n_ff_exp, *act, true, t_len,
                    );
                } else {
                    self.encode_linear(enc, st, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, t_len, false);
                    self.encode_router_topk(enc, *exp_probs_b, r_logits, exp_ids, exp_ws, *n_expert, *k_used, *gating_func, true, *w_scale, t_len);
                    self.encode_moe_gate_up(enc, *gate_exps, *up_exps, &st.xb, exp_ids, moe_h, n_embd, *n_ff_exp, *k_used, *act, t_len);
                    self.encode_moe_down(enc, *down_exps, *down_scale, moe_h, exp_ids, exp_ws, &st.x, n_embd, *n_ff_exp, *k_used, true, t_len);
                }
            }
            FfnKind::Gemma4ParallelMoe {
                w_gate,
                w_up,
                w_down,
                n_ff,
                post_ffw_norm_1,
                pre_ffw_norm_2,
                gate_inp,
                gate_inp_scale,
                gate_exps,
                up_exps,
                down_exps,
                down_scale,
                post_ffw_norm_2,
                n_expert,
                k_used,
                n_ff_exp,
            } => {
                let hb = st.hb.as_ref().unwrap();
                let hb2 = st.hb2.as_ref().unwrap();
                let aux_x = st.aux_x.as_ref().unwrap();
                let r_logits = st.router_logits.as_ref().unwrap();
                let exp_ids = st.exp_ids.as_ref().unwrap();
                let exp_ws = st.exp_ws.as_ref().unwrap();
                let moe_h = st.moe_h.as_ref().unwrap();

                // 1. Dense MLP branch: ffn_norm(x) -> GeGLU -> post_ffw_norm_1 -> aux_x
                if !did_ffn_norms {
                    self.encode_rmsnorm(enc, Some(layer.ffn_norm), &st.x, &st.xb, n_embd, t_len, false, 1.0);
                }
                let mut act_in_x_half = false;
                if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 {
                    self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                    self.encode_mm_half(enc, *w_gate, &st.x_half, hb, *n_ff, n_embd, t_len, false);
                    self.encode_mm_half(enc, *w_up, &st.x_half, hb2, *n_ff, n_embd, t_len, false);
                    if n_ff % 32 == 0 {
                        let n_el = t_len * *n_ff;
                        let ap = UActF16Params { n: n_el as u32, act_type: 1 };
                        enc.set_pipeline(&self.pso.dense_act_f16);
                        enc.set_buffer(hb, 0, 0);
                        enc.set_buffer(hb2, 0, 1);
                        enc.set_buffer(&st.x_half, 0, 2);
                        enc.set_bytes(&ap, 3);
                        let n4 = (n_el + 3) / 4;
                        enc.dispatch_threadgroups(MtlSize::new((n4 + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
                        act_in_x_half = true;
                    } else {
                        self.encode_elem_op(enc, hb, hb2, t_len * *n_ff, 1, 1, 0.0); // GeLU_tanh
                    }
                } else if (2..=3).contains(&t_len) && w_gate.ty == 8 && w_up.ty == 8 && n_embd % 32 == 0 {
                    // Loop 6: Register-resident T=2..3 Q8_0 GEMM (1x DRAM weight reads instead of T x!)
                    self.encode_linear(enc, st, *w_gate, &st.xb, hb, *n_ff, n_embd, t_len, false);
                    self.encode_linear(enc, st, *w_up, &st.xb, hb2, *n_ff, n_embd, t_len, false);
                    self.encode_elem_op(enc, hb, hb2, t_len * *n_ff, 1, 1, 0.0);
                } else if w_gate.ty == w_up.ty && quant_slot(w_gate.ty).is_some() {
                    self.encode_dense_gu(enc, *w_gate, *w_up, &st.xb, hb, n_embd, *n_ff, 1, t_len);
                } else {
                    self.encode_matvec(enc, *w_gate, &st.xb, hb, *n_ff, n_embd, t_len, false);
                    self.encode_matvec(enc, *w_up, &st.xb, hb2, *n_ff, n_embd, t_len, false);
                    self.encode_elem_op(enc, hb, hb2, t_len * *n_ff, 1, 1, 0.0); // GeLU_tanh
                }
                if act_in_x_half {
                    self.encode_mm_half(enc, *w_down, &st.x_half, &st.xb2, n_embd, *n_ff, t_len, false);
                } else {
                    self.encode_linear(enc, st, *w_down, hb, &st.xb2, n_embd, *n_ff, t_len, false);
                }
                self.encode_rmsnorm(enc, Some(*post_ffw_norm_1), &st.xb2, aux_x, n_embd, t_len, false, 1.0);

                // 2. Router on `x`: already computed in xb_router when did_ffn_norms!
                let router_in = if did_ffn_norms {
                    st.xb_router.as_ref().unwrap()
                } else {
                    let inv_sqrt_d = 1.0 / (n_embd as f32).sqrt();
                    self.encode_rmsnorm(enc, Some(*gate_inp_scale), &st.x, &st.xb, n_embd, t_len, false, inv_sqrt_d);
                    &st.xb
                };
                self.encode_linear(enc, st, *gate_inp, router_in, r_logits, *n_expert, n_embd, t_len, false);
                self.encode_router_topk(enc, None, r_logits, exp_ids, exp_ws, *n_expert, *k_used, 0, true, 1.0, t_len);

                // 3. MoE Experts: already computed in xb_moe when did_ffn_norms!
                let moe_in = if did_ffn_norms {
                    st.xb_moe.as_ref().unwrap()
                } else {
                    self.encode_rmsnorm(enc, Some(*pre_ffw_norm_2), &st.x, &st.xb, n_embd, t_len, false, 1.0);
                    &st.xb
                };
                if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 && n_ff_exp % 32 == 0 {
                    self.encode_moe_batched_m4(
                        enc, st, layer.split.as_ref(), None, *gate_exps, *up_exps, *down_exps, *down_scale,
                        moe_in, false, exp_ids, exp_ws, &st.xb2,
                        *n_expert, *k_used, n_embd, *n_ff_exp, 1, false, t_len,
                    );
                } else {
                    self.encode_moe_gate_up(enc, *gate_exps, *up_exps, moe_in, exp_ids, moe_h, n_embd, *n_ff_exp, *k_used, 1, t_len);
                    self.encode_moe_down(enc, *down_exps, *down_scale, moe_h, exp_ids, exp_ws, &st.xb2, n_embd, *n_ff_exp, *k_used, false, t_len);
                }
                // 4. Fused post_ffw_norm_2 + aux_x + post_ffw_norm + residual + layer_output_scale + next_attn_norm!
                let post_ffw = layer.post_ffw_norm.unwrap();
                let (sc_shard, sc_off, has_sc) = match layer.layer_output_scale {
                    Some(s) => { handled_layer_scale = true; (s.shard, s.off, 1u32) }
                    None => (post_ffw.shard, 0, 0u32),
                };
                let (nn_shard, nn_off, has_nn) = match next_attn_norm {
                    Some(nn) => { did_next_norm = true; (nn.shard, nn.off, 1u32) }
                    None => (post_ffw.shard, 0, 0u32),
                };
                let ep = UGemma4EpilogueParams {
                    post_norm2_off: post_ffw_norm_2.off,
                    post_norm_off: post_ffw.off,
                    layer_scale_off: sc_off,
                    next_attn_norm_off: nn_off,
                    dim: n_embd as u32,
                    has_moe: 1,
                    has_scale: has_sc,
                    has_next_norm: has_nn,
                    eps: self.rms_eps,
                    _pad: 0,
                };
                enc.set_pipeline(&self.pso.gemma4_ffn_epilogue);
                enc.set_buffer(&self.weight_bufs[post_ffw_norm_2.shard], 0, 0);
                enc.set_buffer(&self.weight_bufs[post_ffw.shard], 0, 1);
                enc.set_buffer(&self.weight_bufs[sc_shard], 0, 2);
                enc.set_buffer(&self.weight_bufs[nn_shard], 0, 3);
                enc.set_buffer(aux_x, 0, 4);
                enc.set_buffer(&st.xb2, 0, 5);
                enc.set_buffer(&st.x, 0, 6);
                enc.set_buffer(&st.xb, 0, 7);
                enc.set_bytes(&ep, 8);
                enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
            }
            FfnKind::QwenMoeShared {
                gate_inp,
                exp_probs_b,
                gate_exps,
                up_exps,
                down_exps,
                n_expert,
                k_used,
                n_ff_exp,
                gating_func,
                norm_w,
                w_scale,
                shexp_gate_inp,
                shexp_gate,
                shexp_up,
                shexp_down,
                n_ff_shexp,
            } => {
                let hb = st.hb.as_ref().unwrap();
                let hb2 = st.hb2.as_ref().unwrap();
                let r_logits = st.router_logits.as_ref().unwrap();
                let exp_ids = st.exp_ids.as_ref().unwrap();
                let exp_ws = st.exp_ws.as_ref().unwrap();
                let moe_h = st.moe_h.as_ref().unwrap();

                let use_hc_ffn = layer.hc_ffn.is_some();
                let (ffn_dst, ffn_add_res) = if use_hc_ffn {
                    (&st.xb2, false)
                } else {
                    (&st.x, true)
                };

                // Post-attention RMSNorm or HC Mix -> st.xb (+ st.x_half on direct-F16 prefill!)
                let ffn_xb_in_x_half = use_hc_ffn && self.hc_use_f16(t_len);
                if let Some(hc_f) = layer.hc_ffn {
                    self.encode_hc_mix(enc, st, hc_f, t_len, true, did_ffn_norms);
                } else {
                    self.encode_rmsnorm(enc, Some(layer.ffn_norm), &st.x, &st.xb, n_embd, t_len, false, 1.0);
                }

                // Loop 2+4+6 Fast Path (decode & small verify batches): fuse Router+Shexp, MoE+Shexp GateUp & Zero-Barrier Down!
                // Supports 3 quant families:
                //   0 = Q4_K routed/shared + Q4_K/Q6_K down (Qwen4-35B-A3B, T=1..=5, T=2 dedup!)
                //   1 = Q5_K routed + Q6_K down + Q8_0 shared (Qwen3-Coder-Next T=1..2, Ornith-1.5-122B T=1..=5 + T=2 dedup!)
                //   2 = Q8_0 routed + Q8_0 shared (MiniCPM5-15B-A2.5B ungated T=1..=3, Ornith-1.5-122B MTP blk.48 T=1..=5!)
                let fused_family: Option<u8> = if layer.split.is_none() && t_len <= self.fused_shexp_max_t
                    && *n_ff_exp == *n_ff_shexp
                    && *k_used <= 16
                    && *n_expert <= 512
                {
                    let q4k_ok = shexp_gate_inp.is_some_and(|w| w.ty == 0)
                        && exp_probs_b.is_none()
                        && *gating_func == 0
                        && *n_expert <= 256
                        && gate_exps.ty == 12
                        && up_exps.is_none_or(|u| u.ty == 12)
                        && shexp_gate.ty == 12
                        && shexp_up.ty == 12
                        && down_exps.ty == shexp_down.ty
                        && (down_exps.ty == 12 || down_exps.ty == 14);
                    let q5k_q6k_q8_ok = shexp_gate_inp.is_some_and(|w| w.ty == 0)
                        && exp_probs_b.is_none()
                        && *gating_func == 0
                        && (*n_expert <= 256 || (t_len <= 2 && gate_inp.ty == 0 && n_embd % 4 == 0))
                        && gate_exps.ty == 13
                        && up_exps.is_none_or(|u| u.ty == 13)
                        && down_exps.ty == 14
                        && shexp_gate.ty == 8
                        && shexp_up.ty == 8
                        && shexp_down.ty == 8;
                    let q8_ok = (shexp_gate_inp.is_none()
                        || (shexp_gate_inp.is_some_and(|w| w.ty == 0)
                            && exp_probs_b.is_none()
                            && *gating_func == 0
                            && *n_expert <= 256))
                        && *gating_func <= 1
                        && (t_len <= 3 || shexp_gate_inp.is_some())
                        && gate_exps.ty == 8
                        && up_exps.is_none_or(|u| u.ty == 8)
                        && down_exps.ty == 8
                        && shexp_gate.ty == 8
                        && shexp_up.ty == 8
                        && shexp_down.ty == 8;
                    if q4k_ok {
                        Some(0)
                    } else if q5k_q6k_q8_ok {
                        Some(1)
                    } else if q8_ok {
                        Some(2)
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(fam) = fused_family {
                    let has_sg = shexp_gate_inp.is_some();
                    let (up_shard, up_off, is_fused) = match up_exps {
                        Some(u) => (u.shard, u.off, 0u32),
                        None => (gate_exps.shard, gate_exps.off, 1u32),
                    };
                    let gp = UMoeGuShexpParams {
                        gate_off: gate_exps.off,
                        up_off,
                        sg_off: shexp_gate.off,
                        su_off: shexp_up.off,
                        k: n_embd as u32,
                        n_ff: *n_ff_exp as u32,
                        k_used: *k_used as u32,
                        is_fused,
                    };
                    let dp_add_res = if fam == 0 {
                        u32::from(ffn_add_res)
                    } else {
                        u32::from(ffn_add_res) | (u32::from(has_sg) << 1)
                    };
                    let dp = UMoeDownShexpParams {
                        down_off: down_exps.off,
                        sdown_off: shexp_down.off,
                        n: n_embd as u32,
                        k: *n_ff_exp as u32,
                        k_used: *k_used as u32,
                        add_res: dp_add_res,
                    };

                    if (fam == 0 || fam == 1)
                        && t_len == 2
                        && *n_expert <= 256
                        && *k_used <= 8
                        && gate_inp.ty == 0
                        && n_embd % 4 == 0
                        && has_sg
                    {
                        // Loop 4+6 T=2 Fast Path: 1x F32 Router+Shexp GEMM -> 4-barrier Top-K + Dedup -> Deduplicated Gate+Up & Zero-Barrier Down!
                        let sg_w = shexp_gate_inp.unwrap();
                        let sg_buf = st.shexp_gate.as_ref().unwrap();
                        let plan_buf = st.moe_t2_plan.as_ref().unwrap();
                        let rmp = URouterMmShexpParams {
                            gate_off: gate_inp.off,
                            shexp_off: sg_w.off,
                            n_expert: *n_expert as u32,
                            k: n_embd as u32,
                        };
                        enc.set_pipeline(&self.pso.router_mm_shexp_t2_f32);
                        enc.set_buffer(&self.weight_bufs[gate_inp.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[sg_w.shard], 0, 1);
                        enc.set_buffer(&st.xb, 0, 2);
                        enc.set_buffer(r_logits, 0, 3);
                        enc.set_buffer(sg_buf, 0, 4);
                        enc.set_bytes(&rmp, 5);
                        enc.dispatch_threadgroups(
                            MtlSize::new((*n_expert + 3) / 4 + 1, 1, 1),
                            MtlSize::new(32, 4, 1),
                        );

                        let rfp = URouterTopkFastParams {
                            n_expert: *n_expert as u32,
                            k_used: *k_used as u32,
                            norm_w: u32::from(*norm_w),
                            w_scale: *w_scale,
                        };
                        enc.set_pipeline(&self.pso.router_topk_t2_dedup);
                        enc.set_buffer(r_logits, 0, 0);
                        enc.set_buffer(exp_ids, 0, 1);
                        enc.set_buffer(exp_ws, 0, 2);
                        enc.set_buffer(plan_buf, 0, 3);
                        enc.set_bytes(&rfp, 4);
                        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

                        let pso_gu_t2 = if fam == 0 {
                            &self.pso.moe_gu_shexp_t2_q4_k
                        } else {
                            &self.pso.moe_gu_shexp_t2_q5k_q8
                        };
                        enc.set_pipeline(pso_gu_t2);
                        enc.set_buffer(&self.weight_bufs[gate_exps.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[up_shard], 0, 1);
                        enc.set_buffer(&self.weight_bufs[shexp_gate.shard], 0, 2);
                        enc.set_buffer(&self.weight_bufs[shexp_up.shard], 0, 3);
                        enc.set_buffer(&st.xb, 0, 4);
                        enc.set_buffer(plan_buf, 0, 5);
                        enc.set_buffer(moe_h, 0, 6);
                        enc.set_buffer(hb, 0, 7);
                        enc.set_bytes(&gp, 8);
                        enc.dispatch_threadgroups(
                            MtlSize::new((*n_ff_exp + 3) / 4, 17, 1),
                            MtlSize::new(32, 4, 1),
                        );

                        let pso_md_t2 = if fam == 0 {
                            if down_exps.ty == 12 {
                                &self.pso.moe_down_shexp_t2_q4_k
                            } else {
                                &self.pso.moe_down_shexp_t2_q6_k
                            }
                        } else {
                            &self.pso.moe_down_shexp_t2_q6k_q8
                        };
                        enc.set_pipeline(pso_md_t2);
                        enc.set_buffer(&self.weight_bufs[down_exps.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[shexp_down.shard], 0, 1);
                        enc.set_buffer(moe_h, 0, 2);
                        enc.set_buffer(hb, 0, 3);
                        enc.set_buffer(plan_buf, 0, 4);
                        enc.set_buffer(sg_buf, 0, 5);
                        enc.set_buffer(ffn_dst, 0, 6);
                        enc.set_bytes(&dp, 7);
                        enc.dispatch_threadgroups(
                            MtlSize::new((n_embd + 3) / 4, 1, 1),
                            MtlSize::new(32, 4, 1),
                        );
                    } else {
                        if let Some(sg_w) = shexp_gate_inp {
                            let sg_buf = st.shexp_gate.as_ref().unwrap();
                            if (t_len == 1 || t_len == 2) && gate_inp.ty == 0 && n_embd % 4 == 0 {
                                // Fused Router+Shexp F32 GEMM (works for ANY n_expert, incl. 512!)
                                let rmp = URouterMmShexpParams {
                                    gate_off: gate_inp.off,
                                    shexp_off: sg_w.off,
                                    n_expert: *n_expert as u32,
                                    k: n_embd as u32,
                                };
                                enc.set_pipeline(if t_len == 1 {
                                    &self.pso.router_mm_shexp_t1_f32
                                } else {
                                    &self.pso.router_mm_shexp_t2_f32
                                });
                                enc.set_buffer(&self.weight_bufs[gate_inp.shard], 0, 0);
                                enc.set_buffer(&self.weight_bufs[sg_w.shard], 0, 1);
                                enc.set_buffer(&st.xb, 0, 2);
                                enc.set_buffer(r_logits, 0, 3);
                                enc.set_buffer(sg_buf, 0, 4);
                                enc.set_bytes(&rmp, 5);
                                enc.dispatch_threadgroups(
                                    MtlSize::new((*n_expert + 3) / 4 + 1, 1, 1),
                                    MtlSize::new(32, 4, 1),
                                );

                                if t_len == 1 && *n_expert <= 256 && exp_probs_b.is_none() && *gating_func == 0 {
                                    let rfp = URouterTopkFastParams {
                                        n_expert: *n_expert as u32,
                                        k_used: *k_used as u32,
                                        norm_w: u32::from(*norm_w),
                                        w_scale: *w_scale,
                                    };
                                    enc.set_pipeline(&self.pso.router_topk_t1_fast);
                                    enc.set_buffer(r_logits, 0, 0);
                                    enc.set_buffer(exp_ids, 0, 1);
                                    enc.set_buffer(exp_ws, 0, 2);
                                    enc.set_bytes(&rfp, 3);
                                    enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
                                } else {
                                    self.encode_router_topk(
                                        enc,
                                        *exp_probs_b,
                                        r_logits,
                                        exp_ids,
                                        exp_ws,
                                        *n_expert,
                                        *k_used,
                                        *gating_func,
                                        *norm_w,
                                        *w_scale,
                                        t_len,
                                    );
                                }
                            } else {
                                self.encode_matvec(enc, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, t_len, false);
                                let rp = URouterTopkShexpParams {
                                    shexp_w_off: sg_w.off,
                                    n_expert: *n_expert as u32,
                                    k_used: *k_used as u32,
                                    n_embd: n_embd as u32,
                                    norm_w: u32::from(*norm_w),
                                    w_scale: *w_scale,
                                    _pad: 0,
                                };
                                enc.set_pipeline(&self.pso.router_topk_shexp);
                                enc.set_buffer(&self.weight_bufs[sg_w.shard], 0, 0);
                                enc.set_buffer(r_logits, 0, 1);
                                enc.set_buffer(&st.xb, 0, 2);
                                enc.set_buffer(exp_ids, 0, 3);
                                enc.set_buffer(exp_ws, 0, 4);
                                enc.set_buffer(sg_buf, 0, 5);
                                enc.set_bytes(&rp, 6);
                                enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
                            }
                        } else {
                            // Ungated shared expert (MiniCPM5): fast F32 router matvec + 1-barrier 512E sigmoid top-K!
                            self.encode_matvec(enc, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, t_len, false);
                            self.encode_router_topk(
                                enc,
                                *exp_probs_b,
                                r_logits,
                                exp_ids,
                                exp_ws,
                                *n_expert,
                                *k_used,
                                *gating_func,
                                *norm_w,
                                *w_scale,
                                t_len,
                            );
                        }

                        let pso_gu = match fam {
                            0 => &self.pso.moe_gu_shexp_q4_k,
                            1 => &self.pso.moe_gu_shexp_q5k_q8,
                            _ if n_embd % 32 == 0 => &self.pso.moe_gu_shexp_q8_0_h,
                            _ => &self.pso.moe_gu_shexp_q8_0,
                        };
                        enc.set_pipeline(pso_gu);
                        enc.set_buffer(&self.weight_bufs[gate_exps.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[up_shard], 0, 1);
                        enc.set_buffer(&self.weight_bufs[shexp_gate.shard], 0, 2);
                        enc.set_buffer(&self.weight_bufs[shexp_up.shard], 0, 3);
                        enc.set_buffer(&st.xb, 0, 4);
                        enc.set_buffer(exp_ids, 0, 5);
                        enc.set_buffer(moe_h, 0, 6);
                        enc.set_buffer(hb, 0, 7);
                        enc.set_bytes(&gp, 8);
                        enc.dispatch_threadgroups(
                            MtlSize::new((*n_ff_exp + 3) / 4, *k_used + 1, t_len),
                            MtlSize::new(32, 4, 1),
                        );

                        let pso_md = match fam {
                            0 => {
                                if down_exps.ty == 12 {
                                    &self.pso.moe_down_shexp_q4_k
                                } else {
                                    &self.pso.moe_down_shexp_q6_k
                                }
                            }
                            1 => &self.pso.moe_down_shexp_q6k_q8,
                            _ if *n_ff_exp % 32 == 0 => &self.pso.moe_down_shexp_q8_0_h,
                            _ => &self.pso.moe_down_shexp_q8_0,
                        };
                        let sg_buf_ref = st.shexp_gate.as_ref().unwrap_or(exp_ws);
                        enc.set_pipeline(pso_md);
                        enc.set_buffer(&self.weight_bufs[down_exps.shard], 0, 0);
                        enc.set_buffer(&self.weight_bufs[shexp_down.shard], 0, 1);
                        enc.set_buffer(moe_h, 0, 2);
                        enc.set_buffer(hb, 0, 3);
                        enc.set_buffer(exp_ids, 0, 4);
                        enc.set_buffer(exp_ws, 0, 5);
                        enc.set_buffer(sg_buf_ref, 0, 6);
                        enc.set_buffer(ffn_dst, 0, 7);
                        enc.set_bytes(&dp, 8);
                        enc.dispatch_threadgroups(
                            MtlSize::new((n_embd + 3) / 4, t_len, 1),
                            MtlSize::new(32, 4, 1),
                        );
                    }
                    if let Some(proj) = routed_lora {
                        proj.add(enc, moe_h, false, ffn_dst, t_len, Inputs::Routed(*k_used, exp_ids, exp_ws));
                    }
                    if let Some(proj) = shared_lora {
                        let mode = if has_sg { Inputs::Gated(st.shexp_gate.as_ref().unwrap()) } else { Inputs::Dense };
                        proj.add(enc, hb, false, ffn_dst, t_len, mode);
                    }
                } else {
                // 1. Routed MoE -> adds into ffn_dst!
                let mut shexp_fused_done = false;
                if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 {
                    if !ffn_xb_in_x_half {
                        self.encode_f32_to_f16(enc, &st.xb, &st.x_half, t_len * n_embd);
                    }
                    self.encode_mm_half(enc, *gate_inp, &st.x_half, r_logits, *n_expert, n_embd, t_len, false);
                    // Also reuse x_half right away for shared expert Gate + Up!
                    self.encode_mm_half(enc, *shexp_gate, &st.x_half, hb, *n_ff_shexp, n_embd, t_len, false);
                    self.encode_mm_half(enc, *shexp_up, &st.x_half, hb2, *n_ff_shexp, n_embd, t_len, false);
                } else {
                    self.encode_matvec(enc, *gate_inp, &st.xb, r_logits, *n_expert, n_embd, t_len, false);
                    if shexp_gate.ty == shexp_up.ty && quant_slot(shexp_gate.ty).is_some() {
                        self.encode_dense_gu(enc, *shexp_gate, *shexp_up, &st.xb, hb, n_embd, *n_ff_shexp, 0, t_len);
                        shexp_fused_done = true;
                    } else {
                        self.encode_matvec(enc, *shexp_gate, &st.xb, hb, *n_ff_shexp, n_embd, t_len, false);
                        self.encode_matvec(enc, *shexp_up, &st.xb, hb2, *n_ff_shexp, n_embd, t_len, false);
                    }
                }
                self.encode_router_topk(
                    enc,
                    *exp_probs_b,
                    r_logits,
                    exp_ids,
                    exp_ws,
                    *n_expert,
                    *k_used,
                    *gating_func,
                    *norm_w,
                    *w_scale,
                    t_len,
                );
                if t_len >= 4 && self.m4.is_some() && n_embd % 32 == 0 && n_ff_exp % 32 == 0 {
                    self.encode_moe_batched_m4(
                        enc, st, layer.split.as_ref(), routed_lora, *gate_exps, *up_exps, *down_exps, None,
                        &st.x_half, true, exp_ids, exp_ws, ffn_dst,
                        *n_expert, *k_used, n_embd, *n_ff_exp, 0, ffn_add_res, t_len,
                    );
                } else if let Some(bank) = &layer.split {
                    let shape = [n_embd as u32, *n_ff_exp as u32, *k_used as u32, u32::from(ffn_add_res)];
                    let bind = |w: WT, idx| enc.set_buffer(&self.weight_bufs[w.shard], w.off as usize, idx);
                    enc.set_pipeline(&self.pso.split_gate_up);
                    bind(*gate_exps, 0);
                    bind(up_exps.unwrap(), 1);
                    bind(bank.cold_gate, 2);
                    bind(bank.cold_up, 3);
                    bind(bank.remap, 4);
                    enc.set_buffer(&st.xb, 0, 5);
                    enc.set_buffer(exp_ids, 0, 6);
                    enc.set_buffer(moe_h, 0, 7);
                    enc.set_bytes(&shape, 8);
                    enc.dispatch_threadgroups(MtlSize::new(*n_ff_exp / 4, *k_used, t_len), MtlSize::new(32, 4, 1));

                    enc.set_pipeline(&self.pso.split_down);
                    bind(*down_exps, 0);
                    bind(bank.cold_down, 1);
                    bind(bank.remap, 2);
                    enc.set_buffer(moe_h, 0, 3);
                    enc.set_buffer(exp_ids, 0, 4);
                    enc.set_buffer(exp_ws, 0, 5);
                    enc.set_buffer(ffn_dst, 0, 6);
                    enc.set_bytes(&shape, 7);
                    enc.set_bytes(&u32::from(down_exps.ty == GgmlType::Q4K as u32), 8);
                    enc.dispatch_threadgroups(MtlSize::new(n_embd / 4, t_len, 1), MtlSize::new(32, 4, 1));
                } else {
                    self.encode_moe_gate_up(enc, *gate_exps, *up_exps, &st.xb, exp_ids, moe_h, n_embd, *n_ff_exp, *k_used, 0, t_len);
                    self.encode_moe_down(enc, *down_exps, None, moe_h, exp_ids, exp_ws, ffn_dst, n_embd, *n_ff_exp, *k_used, ffn_add_res, t_len);
                    if let Some(proj) = routed_lora {
                        proj.add(enc, moe_h, false, ffn_dst, t_len, Inputs::Routed(*k_used, exp_ids, exp_ws));
                    }
                }

                // 2. Shared expert finish: SwiGLU(hb, hb2) -> down -> optional sigmoid(shexp_gate) -> += ffn_dst!
                let (shexp_dst, shexp_add_res) = if shexp_gate_inp.is_some() {
                    (st.aux_x.as_ref().unwrap(), false)
                } else {
                    (ffn_dst, true)
                };
                let shared_half = !shexp_fused_done && t_len >= 4 && self.m4.is_some() && n_ff_shexp % 32 == 0;
                if shared_half {
                    let n_el = t_len * *n_ff_shexp;
                    let ap = UActF16Params { n: n_el as u32, act_type: 0 };
                    enc.set_pipeline(&self.pso.dense_act_f16);
                    enc.set_buffer(hb, 0, 0);
                    enc.set_buffer(hb2, 0, 1);
                    enc.set_buffer(&st.x_half, 0, 2);
                    enc.set_bytes(&ap, 3);
                    let n4 = (n_el + 3) / 4;
                    enc.dispatch_threadgroups(MtlSize::new((n4 + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
                    self.encode_mm_half(enc, *shexp_down, &st.x_half, shexp_dst, n_embd, *n_ff_shexp, t_len, shexp_add_res);
                } else {
                    if !shexp_fused_done {
                        self.encode_elem_op(enc, hb, hb2, t_len * *n_ff_shexp, 0, 1, 0.0); // SiLU
                    }
                    self.encode_linear(enc, st, *shexp_down, hb, shexp_dst, n_embd, *n_ff_shexp, t_len, shexp_add_res);
                }
                if let Some(proj) = shared_lora {
                    let x = if shared_half { &st.x_half } else { hb };
                    proj.add(enc, x, shared_half, shexp_dst, t_len, Inputs::Dense);
                }
                if let Some(shexp_gate_inp) = shexp_gate_inp {
                    let aux_x = st.aux_x.as_ref().unwrap();
                    let shexp_gate_buf = st.shexp_gate.as_ref().unwrap();
                    if shexp_gate_inp.ty == 0 && n_embd % 4 == 0 {
                        // Fused scalar sigmoid gate + residual add: 3 dispatches -> 1!
                        let gp = UShexpGateAddParams {
                            w_off: shexp_gate_inp.off,
                            n_embd: n_embd as u32,
                            _pad: 0,
                        };
                        enc.set_pipeline(&self.pso.shexp_gate_add);
                        enc.set_buffer(&self.weight_bufs[shexp_gate_inp.shard], 0, 0);
                        enc.set_buffer(&st.xb, 0, 1);
                        enc.set_buffer(aux_x, 0, 2);
                        enc.set_buffer(ffn_dst, 0, 3);
                        enc.set_bytes(&gp, 4);
                        enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
                    } else {
                        self.encode_matvec(enc, *shexp_gate_inp, &st.xb, shexp_gate_buf, 1, n_embd, t_len, false);
                        self.encode_elem_op(enc, aux_x, shexp_gate_buf, t_len * n_embd, 5, n_embd, 0.0);
                        self.encode_elem_op(enc, ffn_dst, aux_x, t_len * n_embd, 2, 1, 0.0);
                    }
                }
                }
                if use_hc_ffn {
                    if let Some(nn) = next_attn_norm {
                        self.encode_hc_combine_norm(enc, st, &st.xb2, nn, t_len);
                        did_next_norm = true;
                    } else {
                        self.encode_hc_combine(enc, st, &st.xb2, t_len);
                    }
                }
            }
        }

        // Optional Gemma 4 layer output scalar multiplier (when not already folded into epilogue)
        if !handled_layer_scale {
            if let Some(sc_w) = layer.layer_output_scale {
                let n = t_len * n_embd;
                let sp = UWeightScaleParams {
                    scale_off: sc_w.off,
                    n: n as u32,
                    _pad: 0,
                };
                enc.set_pipeline(&self.pso.mul_weight_scalar);
                enc.set_buffer(&self.weight_bufs[sc_w.shard], 0, 0);
                enc.set_buffer(&st.x, 0, 1);
                enc.set_bytes(&sp, 2);
                enc.dispatch_threadgroups(MtlSize::new((n + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
            }
        }
        did_next_norm
    }

    // ========================================================================
    // Low-level Encoder Helpers
    // ========================================================================

    #[inline]
    fn encode_f32_to_f16(
        &self,
        enc: &MetalComputeEncoder<'_>,
        src: &MetalBuffer,
        dst: &MetalBuffer,
        n: usize,
    ) {
        let n_u32 = n as u32;
        let n4 = (n + 3) / 4;
        enc.set_pipeline(&self.pso.f32_to_f16);
        enc.set_buffer(src, 0, 0);
        enc.set_buffer(dst, 0, 1);
        enc.set_bytes(&n_u32, 2);
        enc.dispatch_threadgroups(MtlSize::new((n4 + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_mm_half(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: WT,
        x_half: &MetalBuffer,
        y: &MetalBuffer,
        n: usize,
        k: usize,
        t_len: usize,
        add_res: bool,
    ) {
        self.encode_mm_half_yoff(enc, w, x_half, y, 0, n, k, t_len, add_res);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_mm_half_yoff(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: WT,
        x_half: &MetalBuffer,
        y: &MetalBuffer,
        y_off: usize,
        n: usize,
        k: usize,
        t_len: usize,
        add_res: bool,
    ) {
        let m4 = self.m4.as_ref().unwrap();
        let p = UMmDhParams {
            w_off: w.off,
            ty: w.ty,
            t_len: t_len as u32,
            n: n as u32,
            k: k as u32,
            add_res: u32::from(add_res),
            _pad: 0,
        };
        if w.ty == 8 && (2..=8).contains(&t_len) && k % 32 == 0 {
            // Compile-time unrolled small-T Q8_0 GEMM: 100% registers, 0 barriers, 1x DRAM reads!
            enc.set_pipeline(&self.pso.mm_small_t_q8_0_h[t_len - 2]);
            enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
            enc.set_buffer(x_half, 0, 1);
            enc.set_buffer(y, y_off, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(
                MtlSize::new((n + 3) / 4, 1, 1),
                MtlSize::new(32, 4, 1),
            );
            return;
        }
        if w.ty == 8 && (9..=16).contains(&t_len) && k % 32 == 0 {
            // Loop 11: Metal 4 NRB=16 Q8_0 TensorOp verify GEMM (zero wasted tile columns for T=9..16 PLD!)
            enc.set_pipeline(&m4.mm_dh16_2sg_q8_0);
            enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
            enc.set_buffer(x_half, 0, 1);
            enc.set_buffer(y, y_off, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(
                MtlSize::new((t_len + 15) / 16, (n + 31) / 32, 1),
                MtlSize::new(32, 2, 1),
            );
            return;
        }
        if let Some(qslot) = quant_slot(w.ty) {
            if t_len >= 128 && k % 32 == 0 {
                // Loop 11: Double-buffered NRB=128 (2x64) 4-SG Metal 4 GEMM: 2x less weight DRAM & dequant!
                enc.set_pipeline(&m4.mm_dh128_db[qslot]);
                enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
                enc.set_buffer(x_half, 0, 1);
                enc.set_buffer(y, y_off, 2);
                enc.set_bytes(&p, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new((t_len + 127) / 128, (n + 31) / 32, 1),
                    MtlSize::new(32, 4, 1),
                );
                return;
            }
            // Large-K (e.g. w_down K=21504): NK=64 DB with deq32/pair64;
            // Normal-K (e.g. w_gate/QKV): NK=32 DB 4KB shmem (48.0 TFLOP/s)!
            let pipe = if k >= 8192 && k % 64 == 0 {
                &m4.mm_dh64_2sg_db[qslot]
            } else {
                &m4.mm_dh32_2sg[qslot]
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
            enc.set_buffer(x_half, 0, 1);
            enc.set_buffer(y, y_off, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(
                MtlSize::new((t_len + 63) / 64, (n + 31) / 32, 1),
                MtlSize::new(32, 2, 1),
            );
            return;
        }
        enc.set_pipeline(&m4.mm_dh_32x64x32);
        enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
        enc.set_buffer(x_half, 0, 1);
        enc.set_buffer(y, y_off, 2);
        enc.set_bytes(&p, 3);
        enc.dispatch_threadgroups(
            MtlSize::new((t_len + 63) / 64, (n + 31) / 32, 1),
            MtlSize::new(32, 4, 1),
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_flash_decode_gqa(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        kv_layer_idx: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        q_head_stride: usize,
        has_q_gate: bool,
        is_swa: bool,
        n_swa: usize,
        attn_scale: f32,
        pos: usize,
    ) {
        self.encode_flash_decode_gqa_at(
            enc, st, kv_layer_idx, n_head, n_head_kv, head_dim, q_head_stride,
            has_q_gate, is_swa, n_swa, attn_scale, pos, 0, 0,
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_flash_decode_gqa_at(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        kv_layer_idx: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        q_head_stride: usize,
        has_q_gate: bool,
        is_swa: bool,
        n_swa: usize,
        attn_scale: f32,
        pos: usize,
        q_off: usize,
        o_off: usize,
    ) {
        let kv_off = st.kv_layer_offs[kv_layer_idx];
        let kv_cap = st.kv_layer_caps[kv_layer_idx];
        let eff_kv = if is_swa && n_swa > 0 {
            (pos + 1).min(n_swa)
        } else {
            pos + 1
        };
        let hd_slot = match head_dim {
            64 => Some(0usize),
            128 => Some(1usize),
            256 => Some(2usize),
            512 => Some(3usize),
            _ => None,
        };
        if let Some(slot_i) = hd_slot {
            let gqa_ratio = n_head / n_head_kv;
            let is_q8 = self.kv_quant == KvQuant::Q8_0;
            // Loop 10: For F16 HD=128 with gqa_ratio >= 8, share each KV load across QPG=2 or 4 Q heads per SG
            // (MiniCPM5: gqa_ratio=16 -> 4 SGs x QPG=4 = ALL 16 Q heads in ONE TG, 4x less KV DRAM traffic!).
            // For other shapes, uncap TG width to 8 SGs/TG when gqa_ratio >= 8, and raise MAX_SPLITS to 32!
            let (qpg_mode, gqa_per_tg, nsg_tg) = if !is_q8 && head_dim == 128 && gqa_ratio >= 16 {
                (4usize, 16usize, 4usize)
            } else if !is_q8 && head_dim == 128 && gqa_ratio >= 8 {
                (2usize, 8usize, 4usize)
            } else if gqa_ratio >= 8 {
                (1usize, 8usize, 8usize)
            } else if gqa_ratio >= 4 {
                (1usize, 4usize, 4usize)
            } else if gqa_ratio >= 2 {
                (1usize, 2usize, 2usize)
            } else {
                (1usize, 1usize, 1usize)
            };
            let groups_per_kv = (gqa_ratio + gqa_per_tg - 1) / gqa_per_tg;
            let base_tgs = n_head_kv * groups_per_kv;
            let n_splits = if eff_kv < 32 {
                1usize
            } else {
                // Saturate all 40 M5 Max cores (>= 64-128 TGs) while keeping >= 16 KV tokens/split
                let target_tgs = if eff_kv >= 512 { 128usize } else { 64usize };
                let want = (target_tgs + base_tgs - 1) / base_tgs;
                let max_by_kv = (eff_kv / 16).max(1);
                want.min(max_by_kv).clamp(1, 32)
            };
            let sp = UAttnSplitParams {
                kv_layer_off: kv_off,
                n_head: n_head as u32,
                n_head_kv: n_head_kv as u32,
                head_dim: head_dim as u32,
                q_head_stride: q_head_stride as u32,
                has_q_gate: u32::from(has_q_gate),
                kv_cap: kv_cap as u32,
                pos: pos as u32,
                is_swa: u32::from(is_swa),
                n_swa: n_swa as u32,
                n_splits: n_splits as u32,
                scale: attn_scale,
                _pad: gqa_per_tg as u32,
            };
            let pipe = match qpg_mode {
                4 => &self.pso.fdec_split_qpg4_128,
                2 => &self.pso.fdec_split_qpg2_128,
                _ => {
                    if is_q8 {
                        &self.pso.fdec_split_q8[slot_i]
                    } else {
                        &self.pso.fdec_split[slot_i]
                    }
                }
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(&st.q_buf, q_off, 0);
            enc.set_buffer(&st.k_cache, 0, 1);
            enc.set_buffer(&st.v_cache, 0, 2);
            enc.set_buffer(&st.attn_part_o, 0, 3);
            enc.set_buffer(&st.attn_part_ml, 0, 4);
            enc.set_buffer(&st.attn_out, o_off, 5);
            enc.set_bytes(&sp, 6);
            enc.dispatch_threadgroups(
                MtlSize::new(base_tgs, n_splits, 1),
                MtlSize::new(32, nsg_tg, 1),
            );
            if n_splits > 1 {
                enc.set_pipeline(&self.pso.fdec_reduce[slot_i]);
                enc.set_buffer(&st.q_buf, q_off, 0);
                enc.set_buffer(&st.attn_part_o, 0, 1);
                enc.set_buffer(&st.attn_part_ml, 0, 2);
                enc.set_buffer(&st.attn_out, o_off, 3);
                enc.set_bytes(&sp, 4);
                enc.dispatch_threadgroups(
                    MtlSize::new((n_head + 3) / 4, 1, 1),
                    MtlSize::new(32, 4, 1),
                );
            }
            return;
        }
        // Fallback for exotic head_dim not in {64, 128, 256, 512}
        let ap = UAttnParams {
            kv_layer_off: kv_off,
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            q_head_stride: q_head_stride as u32,
            has_q_gate: u32::from(has_q_gate),
            kv_cap: kv_cap as u32,
            pos_start: pos as u32,
            is_swa: u32::from(is_swa),
            n_swa: n_swa as u32,
            scale: attn_scale,
        };
        enc.set_pipeline(if self.kv_quant == KvQuant::Q8_0 {
            &self.pso.flash_attn_q8
        } else {
            &self.pso.flash_attn_f16
        });
        enc.set_buffer(&st.q_buf, q_off, 0);
        enc.set_buffer(&st.k_cache, 0, 1);
        enc.set_buffer(&st.v_cache, 0, 2);
        enc.set_buffer(&st.attn_out, o_off, 3);
        enc.set_bytes(&ap, 4);
        enc.dispatch_threadgroups(MtlSize::new(n_head, 1, 1), MtlSize::new(32, 4, 1));
    }

    /// Register-resident small-batch (T=2..=5) Q4_K / Q6_K GEMM directly on F32 X:
    /// reads quantized weights ONCE across all T tokens with zero F16 conversion!
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_small_t_quant(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: WT,
        x: &MetalBuffer,
        y: &MetalBuffer,
        n: usize,
        k: usize,
        t_len: usize,
        add_res: bool,
    ) -> bool {
        if t_len == 8 && w.ty == 12 && n >= 1024 && k % 256 == 0 {
            let p = UMmDhParams {
                w_off: w.off,
                ty: w.ty,
                t_len: 8,
                n: n as u32,
                k: k as u32,
                add_res: u32::from(add_res),
                _pad: 0,
            };
            enc.set_pipeline(&self.pso.mm_t8_q4_k);
            enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
            enc.set_buffer(x, 0, 1);
            enc.set_buffer(y, 0, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(MtlSize::new((n + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
            return true;
        }
        if !(2..=5).contains(&t_len) {
            return false;
        }
        let ok_q8 = w.ty == 8 && k % 32 == 0;
        let ok_qk = (w.ty == 12 || w.ty == 14) && k % 256 == 0;
        if !ok_q8 && !ok_qk {
            return false;
        }
        let idx = t_len - 2;
        let p = UMmDhParams {
            w_off: w.off,
            ty: w.ty,
            t_len: t_len as u32,
            n: n as u32,
            k: k as u32,
            add_res: u32::from(add_res),
            _pad: 0,
        };
        if n < 1024 && k >= 1024 {
            let pipe = match w.ty {
                8 => &self.pso.mm_ks_q8_0[idx],
                12 => &self.pso.mm_ks_q4_k[idx],
                _ => &self.pso.mm_ks_q6_k[idx],
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
            enc.set_buffer(x, 0, 1);
            enc.set_buffer(y, 0, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(MtlSize::new(n, 1, 1), MtlSize::new(32, 4, 1));
        } else {
            let pipe = match w.ty {
                8 => &self.pso.mm_small_t_q8_0[idx],
                12 => &self.pso.mm_small_t_q4_k[idx],
                _ => &self.pso.mm_small_t_q6_k[idx],
            };
            enc.set_pipeline(pipe);
            enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
            enc.set_buffer(x, 0, 1);
            enc.set_buffer(y, 0, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(MtlSize::new((n + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
        }
        true
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_linear(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        w: WT,
        x: &MetalBuffer,
        y: &MetalBuffer,
        n: usize,
        k: usize,
        t_len: usize,
        add_res: bool,
    ) {
        if self.encode_small_t_quant(enc, w, x, y, n, k, t_len, add_res) {
            return;
        }
        if t_len >= 4 && self.m4.is_some() && k % 32 == 0 && n >= 16 {
            self.encode_f32_to_f16(enc, x, &st.x_half, t_len * k);
            self.encode_mm_half(enc, w, &st.x_half, y, n, k, t_len, add_res);
        } else {
            self.encode_matvec(enc, w, x, y, n, k, t_len, add_res);
        }
    }

    /// Like `encode_linear`, but uses half4 Q8_0 decode (safe for bounded inputs: wo, ssm_out, lm_head).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_linear_h(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        w: WT,
        x: &MetalBuffer,
        y: &MetalBuffer,
        n: usize,
        k: usize,
        t_len: usize,
        add_res: bool,
    ) {
        if self.encode_small_t_quant(enc, w, x, y, n, k, t_len, add_res) {
            return;
        }
        if t_len >= 4 && self.m4.is_some() && k % 32 == 0 && n >= 16 {
            self.encode_f32_to_f16(enc, x, &st.x_half, t_len * k);
            self.encode_mm_half(enc, w, &st.x_half, y, n, k, t_len, add_res);
        } else {
            self.encode_matvec_h(enc, w, x, y, n, k, t_len, add_res);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_matvec(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: WT,
        x: &MetalBuffer,
        y: &MetalBuffer,
        n: usize,
        k: usize,
        t_len: usize,
        add_res: bool,
    ) {
        self.encode_matvec_off(enc, w, x, 0, y, 0, n, k, t_len, add_res, 1.0, 0.0);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_matvec_h(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: WT,
        x: &MetalBuffer,
        y: &MetalBuffer,
        n: usize,
        k: usize,
        t_len: usize,
        add_res: bool,
    ) {
        self.encode_matvec_off_h(enc, w, x, 0, y, 0, n, k, t_len, add_res, 1.0, 0.0);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_matvec_off(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: WT,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        n: usize,
        k: usize,
        t_len: usize,
        add_res: bool,
        scale: f32,
        softcap: f32,
    ) {
        self.encode_matvec_off_impl(enc, w, x, x_off, y, y_off, n, k, t_len, add_res, scale, softcap, false);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_matvec_off_h(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: WT,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        n: usize,
        k: usize,
        t_len: usize,
        add_res: bool,
        scale: f32,
        softcap: f32,
    ) {
        self.encode_matvec_off_impl(enc, w, x, x_off, y, y_off, n, k, t_len, add_res, scale, softcap, true);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_matvec_off_impl(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: WT,
        x: &MetalBuffer,
        x_off: usize,
        y: &MetalBuffer,
        y_off: usize,
        n: usize,
        k: usize,
        t_len: usize,
        add_res: bool,
        scale: f32,
        softcap: f32,
        q8_half_safe: bool,
    ) {
        let p = UMatVecParams {
            w_off: w.off,
            ty: w.ty,
            n: n as u32,
            k: k as u32,
            add_res: u32::from(add_res),
            scale,
            softcap,
        };
        if let Some(qslot) = quant_slot(w.ty) {
            if w.ty == 0 && k >= 512 && n >= 64 {
                enc.set_pipeline(&self.pso.mv4sg_4r_f32);
                enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
                enc.set_buffer(x, x_off, 1);
                enc.set_buffer(y, y_off, 2);
                enc.set_bytes(&p, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new((n + 3) / 4, t_len, 1),
                    MtlSize::new(32, 4, 1),
                );
                return;
            }
            if w.ty == 12 && k >= 1024 && n >= 256 {
                enc.set_pipeline(&self.pso.mv4sg_4r_q4_k);
                enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
                enc.set_buffer(x, x_off, 1);
                enc.set_buffer(y, y_off, 2);
                enc.set_bytes(&p, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new((n + 3) / 4, t_len, 1),
                    MtlSize::new(32, 4, 1),
                );
                return;
            }
            if (w.ty == 2 || w.ty == 8) && k >= 512 && n >= 256 {
                // 4-row vectorized Q4_0 / Q8_0: cuts X loads in half -> 595+ GB/s!
                let pipe = if w.ty == 2 {
                    &self.pso.mv4sg_4r_q4_0
                } else if q8_half_safe {
                    &self.pso.mv4sg_4r_q8_0_h
                } else {
                    &self.pso.mv4sg_4r_q8_0
                };
                enc.set_pipeline(pipe);
                enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
                enc.set_buffer(x, x_off, 1);
                enc.set_buffer(y, y_off, 2);
                enc.set_bytes(&p, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new((n + 3) / 4, t_len, 1),
                    MtlSize::new(32, 4, 1),
                );
                return;
            }
            // Use 4-SG K-split per 2 rows when K has >= 4 chunks (max occupancy + 550+ GB/s on lm_head & small-N!)
            let min_k_for_4sg = match w.ty {
                12 | 13 | 14 => 1024, // >= 4 superblocks of 256
                _ => 512,
            };
            let use_4sg = k >= min_k_for_4sg;
            if use_4sg {
                enc.set_pipeline(&self.pso.mv4sg[qslot]);
                enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
                enc.set_buffer(x, x_off, 1);
                enc.set_buffer(y, y_off, 2);
                enc.set_bytes(&p, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new((n + 1) / 2, t_len, 1),
                    MtlSize::new(32, 4, 1),
                );
            } else {
                enc.set_pipeline(&self.pso.mv1sg[qslot]);
                enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
                enc.set_buffer(x, x_off, 1);
                enc.set_buffer(y, y_off, 2);
                enc.set_bytes(&p, 3);
                enc.dispatch_threadgroups(
                    MtlSize::new((n + 7) / 8, t_len, 1),
                    MtlSize::new(32, 4, 1),
                );
            }
        } else {
            enc.set_pipeline(&self.pso.matvec);
            enc.set_buffer(&self.weight_bufs[w.shard], 0, 0);
            enc.set_buffer(x, x_off, 1);
            enc.set_buffer(y, y_off, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(
                MtlSize::new((n + 7) / 8, t_len, 1),
                MtlSize::new(32, 4, 1),
            );
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_dense_gu(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w_gate: WT,
        w_up: WT,
        x: &MetalBuffer,
        h_out: &MetalBuffer,
        k: usize,
        n_ff: usize,
        act_type: u32,
        t_len: usize,
    ) {
        let qslot = quant_slot(w_gate.ty).unwrap();
        let p = UDenseGuParams {
            gate_off: w_gate.off,
            up_off: w_up.off,
            k: k as u32,
            n_ff: n_ff as u32,
            act_type,
            _pad: 0,
        };
        if (w_gate.ty == 8 || w_gate.ty == 2) && k >= 512 && n_ff >= 256 {
            enc.set_pipeline(if w_gate.ty == 8 {
                &self.pso.dense_gu_4r_q8_0
            } else {
                &self.pso.dense_gu_4r_q4_0
            });
            enc.set_buffer(&self.weight_bufs[w_gate.shard], 0, 0);
            enc.set_buffer(&self.weight_bufs[w_up.shard], 0, 1);
            enc.set_buffer(x, 0, 2);
            enc.set_buffer(h_out, 0, 3);
            enc.set_bytes(&p, 4);
            enc.dispatch_threadgroups(
                MtlSize::new((n_ff + 1) / 2, t_len, 1),
                MtlSize::new(32, 4, 1),
            );
            return;
        }
        enc.set_pipeline(&self.pso.dense_gu[qslot]);
        enc.set_buffer(&self.weight_bufs[w_gate.shard], 0, 0);
        enc.set_buffer(&self.weight_bufs[w_up.shard], 0, 1);
        enc.set_buffer(x, 0, 2);
        enc.set_buffer(h_out, 0, 3);
        enc.set_bytes(&p, 4);
        enc.dispatch_threadgroups(
            MtlSize::new((n_ff + 3) / 4, t_len, 1),
            MtlSize::new(32, 4, 1),
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: Option<WT>,
        inp: &MetalBuffer,
        out: &MetalBuffer,
        dim: usize,
        t_len: usize,
        add_res: bool,
        scale: f32,
    ) {
        self.encode_rmsnorm_in_off(enc, w, inp, 0, out, dim, t_len, add_res, scale);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm_in_off(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: Option<WT>,
        inp: &MetalBuffer,
        in_off: usize,
        out: &MetalBuffer,
        dim: usize,
        t_len: usize,
        add_res: bool,
        scale: f32,
    ) {
        let (shard, w_off, has_w) = match w {
            Some(wt) => (wt.shard, wt.off, 1u32),
            None => (0, 0, 0u32),
        };
        let p = URmsNormParams {
            w_off,
            dim: dim as u32,
            has_weight: has_w,
            add_res: u32::from(add_res),
            eps: self.rms_eps,
            scale,
            _pad: 0,
        };
        enc.set_pipeline(&self.pso.rmsnorm);
        enc.set_buffer(&self.weight_bufs[shard], 0, 0);
        enc.set_buffer(inp, in_off, 1);
        enc.set_buffer(out, 0, 2);
        enc.set_bytes(&p, 3);
        enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm_heads(
        &self,
        enc: &MetalComputeEncoder<'_>,
        w: Option<WT>,
        buf: &MetalBuffer,
        head_dim: usize,
        head_stride: usize,
        n_head: usize,
        t_len: usize,
    ) {
        let (shard, w_off, has_w) = match w {
            Some(wt) => (wt.shard, wt.off, 1u32),
            None => (0, 0, 0u32),
        };
        let p = UHeadNormParams {
            w_off,
            head_dim: head_dim as u32,
            head_stride: head_stride as u32,
            n_head: n_head as u32,
            has_weight: has_w,
            eps: self.rms_eps,
            _pad: 0,
        };
        enc.set_pipeline(&self.pso.rmsnorm_heads);
        enc.set_buffer(&self.weight_bufs[shard], 0, 0);
        enc.set_buffer(buf, 0, 1);
        enc.set_bytes(&p, 2);
        enc.dispatch_threadgroups(MtlSize::new(n_head, t_len, 1), MtlSize::new(128, 1, 1));
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_rope(
        &self,
        enc: &MetalComputeEncoder<'_>,
        freqs: Option<WT>,
        buf: &MetalBuffer,
        head_dim: usize,
        head_stride: usize,
        rope_dim: usize,
        n_head: usize,
        pos_start: usize,
        t_len: usize,
        theta: f32,
    ) {
        let (shard, freqs_off, has_freqs) = match freqs {
            Some(wt) => (wt.shard, wt.off, 1u32),
            None => (0, 0, 0u32),
        };
        let p = URopeParams {
            freqs_off,
            has_freqs,
            head_dim: head_dim as u32,
            head_stride: head_stride as u32,
            rope_dim: rope_dim as u32,
            n_head: n_head as u32,
            pos_start: pos_start as u32,
            theta,
            _pad: 0,
        };
        enc.set_pipeline(&self.pso.rope_neox);
        enc.set_buffer(&self.weight_bufs[shard], 0, 0);
        enc.set_buffer(buf, 0, 1);
        enc.set_bytes(&p, 2);
        enc.dispatch_threadgroups(MtlSize::new(n_head, t_len, 1), MtlSize::new(128, 1, 1));
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_router_topk(
        &self,
        enc: &MetalComputeEncoder<'_>,
        bias: Option<WT>,
        logits: &MetalBuffer,
        out_ids: &MetalBuffer,
        out_ws: &MetalBuffer,
        n_expert: usize,
        k_used: usize,
        gating_func: u32,
        norm_w: bool,
        w_scale: f32,
        t_len: usize,
    ) {
        let (shard, bias_off, has_bias) = match bias {
            Some(wt) => (wt.shard, wt.off, 1u32),
            None => (0, 0, 0u32),
        };
        let p = URouterTopkParams {
            bias_off,
            has_bias,
            n_expert: n_expert as u32,
            k_used: k_used as u32,
            gating_func,
            norm_w: u32::from(norm_w),
            w_scale,
        };
        if n_expert <= 512 && k_used <= 16 && gating_func <= 1 {
            enc.set_pipeline(&self.pso.router_topk_512_fast);
            enc.set_buffer(&self.weight_bufs[shard], 0, 0);
            enc.set_buffer(logits, 0, 1);
            enc.set_buffer(out_ids, 0, 2);
            enc.set_buffer(out_ws, 0, 3);
            enc.set_bytes(&p, 4);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(256, 1, 1));
        } else {
            enc.set_pipeline(&self.pso.router_topk);
            enc.set_buffer(&self.weight_bufs[shard], 0, 0);
            enc.set_buffer(logits, 0, 1);
            enc.set_buffer(out_ids, 0, 2);
            enc.set_buffer(out_ws, 0, 3);
            enc.set_bytes(&p, 4);
            enc.dispatch_threadgroups(MtlSize::new(t_len, 1, 1), MtlSize::new(128, 1, 1));
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_moe_gate_up(
        &self,
        enc: &MetalComputeEncoder<'_>,
        gate: WT,
        up: Option<WT>,
        x: &MetalBuffer,
        exp_ids: &MetalBuffer,
        h_out: &MetalBuffer,
        k: usize,
        n_ff: usize,
        k_used: usize,
        act_type: u32,
        t_len: usize,
    ) {
        let (up_shard, up_off, up_ty, is_fused) = match up {
            Some(u) => (u.shard, u.off, u.ty, 0u32),
            None => (gate.shard, gate.off, gate.ty, 1u32),
        };
        let p = UMoeGateUpParams {
            gate_off: gate.off,
            up_off,
            gate_ty: gate.ty,
            up_ty,
            k: k as u32,
            n_ff: n_ff as u32,
            k_used: k_used as u32,
            is_fused,
            act_type,
            _pad: 0,
        };
        if gate.ty == up_ty {
            if let Some(qslot) = quant_slot(gate.ty) {
                enc.set_pipeline(&self.pso.moe_gu[qslot]);
                enc.set_buffer(&self.weight_bufs[gate.shard], 0, 0);
                enc.set_buffer(&self.weight_bufs[up_shard], 0, 1);
                enc.set_buffer(x, 0, 2);
                enc.set_buffer(exp_ids, 0, 3);
                enc.set_buffer(h_out, 0, 4);
                enc.set_bytes(&p, 5);
                enc.dispatch_threadgroups(
                    MtlSize::new((n_ff + 3) / 4, k_used, t_len),
                    MtlSize::new(32, 4, 1),
                );
                return;
            }
        }
        enc.set_pipeline(&self.pso.moe_gate_up_act);
        enc.set_buffer(&self.weight_bufs[gate.shard], 0, 0);
        enc.set_buffer(&self.weight_bufs[up_shard], 0, 1);
        enc.set_buffer(x, 0, 2);
        enc.set_buffer(exp_ids, 0, 3);
        enc.set_buffer(h_out, 0, 4);
        enc.set_bytes(&p, 5);
        enc.dispatch_threadgroups(
            MtlSize::new((n_ff + 3) / 4, k_used, t_len),
            MtlSize::new(32, 4, 1),
        );
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_moe_down(
        &self,
        enc: &MetalComputeEncoder<'_>,
        down: WT,
        scale: Option<WT>,
        h_in: &MetalBuffer,
        exp_ids: &MetalBuffer,
        exp_ws: &MetalBuffer,
        y_out: &MetalBuffer,
        n: usize,
        k: usize,
        k_used: usize,
        add_res: bool,
        t_len: usize,
    ) {
        let (sc_shard, sc_off, has_scale) = match scale {
            Some(s) => (s.shard, s.off, 1u32),
            None => (down.shard, 0, 0u32),
        };
        let p = UMoeDownParams {
            down_off: down.off,
            scale_off: sc_off,
            ty: down.ty,
            n: n as u32,
            k: k as u32,
            k_used: k_used as u32,
            has_scale,
            add_res: u32::from(add_res),
        };
        if let Some(qslot) = quant_slot(down.ty) {
            enc.set_pipeline(&self.pso.moe_down[qslot]);
            enc.set_buffer(&self.weight_bufs[down.shard], 0, 0);
            enc.set_buffer(&self.weight_bufs[sc_shard], 0, 1);
            enc.set_buffer(h_in, 0, 2);
            enc.set_buffer(exp_ids, 0, 3);
            enc.set_buffer(exp_ws, 0, 4);
            enc.set_buffer(y_out, 0, 5);
            enc.set_bytes(&p, 6);
            enc.dispatch_threadgroups(
                MtlSize::new((n + 3) / 4, t_len, 1),
                MtlSize::new(32, 4, 1),
            );
        } else {
            enc.set_pipeline(&self.pso.moe_down_reduce);
            enc.set_buffer(&self.weight_bufs[down.shard], 0, 0);
            enc.set_buffer(&self.weight_bufs[sc_shard], 0, 1);
            enc.set_buffer(h_in, 0, 2);
            enc.set_buffer(exp_ids, 0, 3);
            enc.set_buffer(exp_ws, 0, 4);
            enc.set_buffer(y_out, 0, 5);
            enc.set_bytes(&p, 6);
            enc.dispatch_threadgroups(
                MtlSize::new((n + 7) / 8, t_len, 1),
                MtlSize::new(32, 4, 1),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_batched_m4(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        split: Option<&SplitExperts>,
        adapter: Option<&lora::Projection>,
        gate: WT,
        up: Option<WT>,
        down: WT,
        down_scale: Option<WT>,
        x: &MetalBuffer,
        x_is_half: bool,
        exp_ids: &MetalBuffer,
        exp_ws: &MetalBuffer,
        y_out: &MetalBuffer,
        n_expert: usize,
        k_used: usize,
        n_embd: usize,
        n_ff: usize,
        act_type: u32,
        add_res: bool,
        t_len: usize,
    ) {
        let m4 = self.m4.as_ref().unwrap();
        let moe_x_half = st.moe_x_half.as_ref().unwrap();
        let moe_g_buf = st.moe_g_buf.as_ref().unwrap();
        let moe_u_buf = st.moe_u_buf.as_ref().unwrap();
        let moe_act_half = st.moe_act_half.as_ref().unwrap();
        let moe_y_slots = st.moe_y_slots.as_ref().unwrap();
        let moe_tiles = st.moe_tiles.as_ref().unwrap();
        let moe_hids = st.moe_hids.as_ref().unwrap();
        let moe_n_tiles = st.moe_n_tiles.as_ref().unwrap();
        let moe_ind_gu = st.moe_ind_gu.as_ref().unwrap();
        let moe_ind_down = st.moe_ind_down.as_ref().unwrap();

        let (up_shard, up_off, up_ty, is_fused) = match up {
            Some(u) => (u.shard, u.off, u.ty, 0u32),
            None => (gate.shard, gate.off, gate.ty, 1u32),
        };
        let use_1ct = gate.ty == up_ty
            && quant_slot(gate.ty).is_some()
            && quant_slot(down.ty).is_some();
        let avg_cnt = (t_len * k_used) / n_expert.max(1);
        // Select M5 Max cold-DRAM championship tile geometry (eliminates expert bucket splitting!):
        //  - k64_32x16 (tile_b=16, NK=64, 4KB, deq32/pair64): Ornith/Qwen3 sparse MoE (356 GB/s!)
        //  - k64_32x32 (tile_b=32, NK=64, 4KB, deq32/pair64): Gemma 4 26B Q4_0 MoE (311 GB/s, 1.05x split!)
        //  - db_32x64  (tile_b=64, NK=32 DB, 4KB/8KB):        LFM2.5 dense-bucket MoE (0.388 ms, 1.06x split!)
        let k64_ok = n_embd % 64 == 0 && n_ff % 64 == 0;
        let (tile_b, nra, nsg, mode_id) = if split.is_some() {
            // All split projections are 256-aligned and use one common tile size.
            debug_assert!(use_1ct && k64_ok);
            (32u32, 32usize, 2usize, 4u8)
        } else if use_1ct {
            if avg_cnt <= 10 {
                if k64_ok { (16u32, 32usize, 2usize, 3u8) } // k64_32x16
                else      { (16u32, 32usize, 2usize, 1u8) } // db_32x16
            } else if avg_cnt <= 22 {
                if k64_ok { (32u32, 32usize, 2usize, 4u8) } // k64_32x32
                else      { (32u32, 32usize, 2usize, 0u8) } // db_32x32
            } else if avg_cnt >= 96 && k64_ok {
                (128u32, 32usize, 4usize, 6u8) // Loop 13: k64_32x128 DB (NSG=4, 2x weight reuse!)
            } else if k64_ok {
                (64u32, 32usize, 2usize, 5u8) // Loop 13: k64_32x64 DB (NSG=2, 8KB DB, 1 barrier/64K!)
            } else {
                (64u32, 32usize, 2usize, 2u8) // db_32x64
            }
        } else {
            (32u32, 32usize, 4usize, 255u8) // fallback
        };
        let n_ff_tiles_1 = (n_ff + nra - 1) / nra;
        let n_embd_tiles_1 = (n_embd + nra - 1) / nra;

        // 1. Build expert-grouped tiles & indirect dispatch args on GPU (parallel 256-thread!)
        {
            let bp = UMoeTileBuildParams {
                t_len: t_len as u32,
                n_expert: n_expert as u32,
                k_used: k_used as u32,
                // For 1-cT stacked Gate+Up, dispatch 2 * n_ff_tiles in grid.y!
                n_ff_tiles: (if use_1ct { 2 * n_ff_tiles_1 } else { n_ff_tiles_1 }) as u32,
                n_embd_tiles: n_embd_tiles_1 as u32,
                _pad: tile_b,
            };
            enc.set_pipeline(&self.pso.moe_build_tiles);
            enc.set_buffer(exp_ids, 0, 0);
            enc.set_buffer(moe_tiles, 0, 1);
            enc.set_buffer(moe_hids, 0, 2);
            enc.set_buffer(moe_n_tiles, 0, 3);
            enc.set_buffer(moe_ind_gu, 0, 4);
            enc.set_buffer(moe_ind_down, 0, 5);
            enc.set_bytes(&bp, 6);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
        }

        if let Some(bank) = split {
            enc.set_pipeline(&self.pso.split_moe_tiles);
            enc.set_buffer(moe_tiles, 0, 0);
            enc.set_buffer(moe_n_tiles, 0, 1);
            enc.set_buffer(&self.weight_bufs[bank.remap.shard], bank.remap.off as usize, 2);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
        }

        // 2. Gather X -> moe_x_half in expert-grouped order
        {
            let total = t_len * k_used;
            let gp = UMoeGatherParams {
                total: total as u32,
                k_used: k_used as u32,
                k: n_embd as u32,
                _pad: 0,
            };
            enc.set_pipeline(if x_is_half {
                &self.pso.moe_gather_h2h
            } else {
                &self.pso.moe_gather_x_half
            });
            enc.set_buffer(x, 0, 0);
            enc.set_buffer(moe_hids, 0, 1);
            enc.set_buffer(moe_x_half, 0, 2);
            enc.set_bytes(&gp, 3);
            enc.dispatch_threadgroups(MtlSize::new(total, 1, 1), MtlSize::new(256, 1, 1));
        }

        // 3. Gate + Up + Activation on Metal 4 Neural Accelerators (1-cT double-buffered!)
        {
            let gup = UMoeGuM4Params {
                gate_off: gate.off,
                up_off,
                gate_ty: gate.ty,
                up_ty,
                k: n_embd as u32,
                n_ff: n_ff as u32,
                is_fused,
                act_type,
            };
            if use_1ct {
                let qslot = quant_slot(gate.ty).unwrap();
                let pipe = match mode_id {
                    6 => &m4.moe_gu_1ct_k64_32x128[qslot],
                    5 => &m4.moe_gu_1ct_k64_32x64[qslot],
                    4 => &m4.moe_gu_1ct_k64_32x32[qslot],
                    3 => &m4.moe_gu_1ct_k64_32x16[qslot],
                    2 => &m4.moe_gu_1ct_32x64[qslot],
                    1 => &m4.moe_gu_1ct_32x16[qslot],
                    _ => &m4.moe_gu_1ct_32x32[qslot],
                };
                enc.set_pipeline(pipe);
                enc.set_buffer(&self.weight_bufs[gate.shard], 0, 0);
                enc.set_buffer(&self.weight_bufs[up_shard], 0, 1);
                enc.set_buffer(moe_x_half, 0, 2);
                enc.set_buffer(moe_g_buf, 0, 3);
                enc.set_buffer(moe_u_buf, 0, 4);
                enc.set_buffer(moe_tiles, 0, 5);
                enc.set_buffer(moe_n_tiles, 0, 6);
                enc.set_bytes(&gup, 7);
                enc.dispatch_threadgroups_indirect(moe_ind_gu, 0, MtlSize::new(32, nsg, 1));

                if let Some(bank) = split {
                    let cold = UMoeGuM4Params {
                        gate_off: bank.cold_gate.off, up_off: bank.cold_up.off,
                        gate_ty: bank.cold_gate.ty, up_ty: bank.cold_up.ty, ..gup
                    };
                    enc.set_pipeline(&self.pso.split_gu_q2);
                    enc.set_buffer(&self.weight_bufs[bank.cold_gate.shard], 0, 0);
                    enc.set_buffer(&self.weight_bufs[bank.cold_up.shard], 0, 1);
                    enc.set_bytes(&cold, 7);
                    enc.dispatch_threadgroups_indirect(moe_ind_gu, 0, MtlSize::new(32, nsg, 1));
                }

                // Vectorized float4 -> half4 SiLU/GeLU activation into moe_act_half!
                let n_el = t_len * k_used * n_ff;
                let ap = UActF16Params {
                    n: n_el as u32,
                    act_type,
                };
                enc.set_pipeline(&self.pso.dense_act_f16);
                enc.set_buffer(moe_g_buf, 0, 0);
                enc.set_buffer(moe_u_buf, 0, 1);
                enc.set_buffer(moe_act_half, 0, 2);
                enc.set_bytes(&ap, 3);
                let n4 = (n_el + 3) / 4;
                enc.dispatch_threadgroups(
                    MtlSize::new((n4 + 255) / 256, 1, 1),
                    MtlSize::new(256, 1, 1),
                );
            } else {
                enc.set_pipeline(&m4.moe_gu_act_m4);
                enc.set_buffer(&self.weight_bufs[gate.shard], 0, 0);
                enc.set_buffer(&self.weight_bufs[up_shard], 0, 1);
                enc.set_buffer(moe_x_half, 0, 2);
                enc.set_buffer(moe_act_half, 0, 3);
                enc.set_buffer(moe_tiles, 0, 4);
                enc.set_buffer(moe_n_tiles, 0, 5);
                enc.set_bytes(&gup, 6);
                enc.dispatch_threadgroups_indirect(moe_ind_gu, 0, MtlSize::new(32, 4, 1));
            }
        }

        // 4. Down GEMM + router weight * down_scale scatter on Metal 4 (1-cT double-buffered!)
        {
            let (sc_shard, sc_off, has_scale) = match down_scale {
                Some(s) => (s.shard, s.off, 1u32),
                None => (down.shard, 0, 0u32),
            };
            let dp = UMoeDownM4Params {
                down_off: down.off,
                scale_off: sc_off,
                ty: down.ty,
                n: n_embd as u32,
                k: n_ff as u32,
                has_scale,
            };
            let tg_sg = if use_1ct {
                let qslot = quant_slot(down.ty).unwrap();
                let pipe = match mode_id {
                    6 => &m4.moe_down_k64_32x128[qslot],
                    5 => &m4.moe_down_k64_32x64[qslot],
                    4 => &m4.moe_down_k64_32x32[qslot],
                    3 => &m4.moe_down_k64_32x16[qslot],
                    2 => &m4.moe_down_db_32x64[qslot],
                    1 => &m4.moe_down_db_32x16[qslot],
                    _ => &m4.moe_down_db_32x32[qslot],
                };
                enc.set_pipeline(pipe);
                nsg
            } else if let Some(qslot) = quant_slot(down.ty) {
                enc.set_pipeline(&m4.moe_down_m4_q[qslot]);
                4usize
            } else {
                enc.set_pipeline(&m4.moe_down_m4);
                4usize
            };
            enc.set_buffer(&self.weight_bufs[down.shard], 0, 0);
            enc.set_buffer(&self.weight_bufs[sc_shard], 0, 1);
            enc.set_buffer(moe_act_half, 0, 2);
            enc.set_buffer(moe_y_slots, 0, 3);
            enc.set_buffer(moe_tiles, 0, 4);
            enc.set_buffer(moe_hids, 0, 5);
            enc.set_buffer(moe_n_tiles, 0, 6);
            enc.set_buffer(exp_ws, 0, 7);
            enc.set_bytes(&dp, 8);
            enc.dispatch_threadgroups_indirect(moe_ind_down, 0, MtlSize::new(32, tg_sg, 1));
            if let Some(bank) = split {
                let cold = UMoeDownM4Params {
                    down_off: bank.cold_down.off, ty: bank.cold_down.ty, ..dp
                };
                enc.set_pipeline(&self.pso.split_down_q2);
                enc.set_buffer(&self.weight_bufs[bank.cold_down.shard], 0, 0);
                enc.set_bytes(&cold, 8);
                enc.dispatch_threadgroups_indirect(moe_ind_down, 0, MtlSize::new(32, tg_sg, 1));
            }
        }

        if let Some(proj) = adapter {
            // Grouped half activations are scattered to router-weighted slots.
            proj.add(enc, moe_act_half, true, moe_y_slots, t_len * k_used,
                lora::Inputs::Grouped(exp_ids, exp_ws, moe_hids));
        }
        // 5. Reduce k_used slots -> y_out (vectorized float4!)
        {
            let rp = UMoeReduceParams {
                t_len: t_len as u32,
                k_used: k_used as u32,
                n: n_embd as u32,
                add_res: u32::from(add_res),
            };
            enc.set_pipeline(&self.pso.moe_reduce_slots);
            enc.set_buffer(moe_y_slots, 0, 0);
            enc.set_buffer(y_out, 0, 1);
            enc.set_bytes(&rp, 2);
            let n4 = (n_embd + 3) / 4;
            enc.dispatch_threadgroups(
                MtlSize::new((n4 + 255) / 256, t_len, 1),
                MtlSize::new(256, 1, 1),
            );
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn encode_elem_op(
        &self,
        enc: &MetalComputeEncoder<'_>,
        a: &MetalBuffer,
        b: &MetalBuffer,
        n: usize,
        mode: u32,
        stride: usize,
        scalar: f32,
    ) {
        let p = UElemParams {
            n: n as u32,
            mode,
            stride: stride as u32,
            scalar,
        };
        enc.set_pipeline(&self.pso.elem_op);
        enc.set_buffer(a, 0, 0);
        enc.set_buffer(b, 0, 1);
        enc.set_bytes(&p, 2);
        enc.dispatch_threadgroups(MtlSize::new((n + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
    }

    #[inline]
    fn hc_use_f16(&self, t_len: usize) -> bool {
        t_len >= 16 && self.m4.is_some() && self.n_embd % 32 == 0 && (self.hc_mult * self.n_embd) % 32 == 0
    }

    #[inline]
    fn encode_hc_mix(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        hc: HcMixWeights,
        t_len: usize,
        need_inject: bool,
        skip_norm: bool,
    ) {
        let hc_mult = self.hc_mult;
        let low_rank = self.hc_low_rank;
        let hc_dim = hc_mult * self.n_embd;
        let inv_hc = 1.0f32 / (hc_mult as f32);
        let res_hc = st.res_hc.as_ref().unwrap();
        let hc_xn = st.hc_xn.as_ref().unwrap();
        let hc_lo_inj = st.hc_lo_inj.as_ref().unwrap();
        let hc_lo = st.hc_lo.as_ref().unwrap();
        let hc_inject = st.hc_inject.as_ref().unwrap();
        let hc_gate = st.hc_gate.as_ref().unwrap();
        let use_f16 = self.hc_use_f16(t_len);

        // 1. Grouped RMSNorm: res_hc [T, hc, n_embd] -> hc_xn [T, hc_dim] (F16 on prefill, F32 on decode!)
        if !skip_norm {
            let gp = UHcGroupNormParams {
                w_off: hc.norm.off,
                n_embd: self.n_embd as u32,
                hc_mult: hc_mult as u32,
                t_len: t_len as u32,
                eps: self.rms_eps,
            };
            enc.set_pipeline(if use_f16 {
                &self.pso.hc_group_rmsnorm_f16
            } else {
                &self.pso.hc_group_rmsnorm
            });
            enc.set_buffer(&self.weight_bufs[hc.norm.shard], 0, 0);
            enc.set_buffer(res_hc, 0, 1);
            enc.set_buffer(hc_xn, 0, 2);
            enc.set_bytes(&gp, 3);
            enc.dispatch_threadgroups(MtlSize::new(hc_mult, t_len, 1), MtlSize::new(256, 1, 1));
        }

        // 2. Low-rank down + inject projection + 1/hc scaling + SiLU(lo)
        let mut lo_in_x_half = false;
        let want_lo_f16 = t_len >= 6 && self.m4.is_some() && low_rank % 32 == 0;
        if let Some(w_di) = hc.down_inject {
            let stride = low_rank + hc_mult;
            if t_len == 1 && (w_di.ty == 12 || w_di.ty == 14) && hc_dim % 256 == 0 {
                // Fused HC Down+Inject + 1/hc + SiLU + Split (eliminates hc_down_epilogue!)
                let fp = UHcDownFusedParams {
                    w_off: w_di.off,
                    k: hc_dim as u32,
                    low_rank: low_rank as u32,
                    hc_mult: hc_mult as u32,
                    has_inject: 1,
                    scale: inv_hc,
                    _pad: 0,
                };
                enc.set_pipeline(if w_di.ty == 12 {
                    &self.pso.hc_down_fused_q4_k
                } else {
                    &self.pso.hc_down_fused_q6_k
                });
                enc.set_buffer(&self.weight_bufs[w_di.shard], 0, 0);
                enc.set_buffer(hc_xn, 0, 1);
                enc.set_buffer(hc_lo, 0, 2);
                enc.set_buffer(hc_inject, 0, 3);
                enc.set_bytes(&fp, 4);
                enc.dispatch_threadgroups(
                    MtlSize::new((stride + 1) / 2, t_len, 1),
                    MtlSize::new(32, 4, 1),
                );
            } else if (2..=5).contains(&t_len) && (w_di.ty == 12 || w_di.ty == 14) && hc_dim % 256 == 0 {
                let fp = UHcDownFusedParams {
                    w_off: w_di.off,
                    k: hc_dim as u32,
                    low_rank: low_rank as u32,
                    hc_mult: hc_mult as u32,
                    has_inject: 1,
                    scale: inv_hc,
                    _pad: 0,
                };
                let idx = t_len - 2;
                enc.set_pipeline(if w_di.ty == 12 {
                    &self.pso.hc_down_t_q4_k[idx]
                } else {
                    &self.pso.hc_down_t_q6_k[idx]
                });
                enc.set_buffer(&self.weight_bufs[w_di.shard], 0, 0);
                enc.set_buffer(hc_xn, 0, 1);
                enc.set_buffer(hc_lo, 0, 2);
                enc.set_buffer(hc_inject, 0, 3);
                enc.set_bytes(&fp, 4);
                enc.dispatch_threadgroups(MtlSize::new(stride, 1, 1), MtlSize::new(32, 4, 1));
            } else {
                if use_f16 {
                    self.encode_mm_half(enc, w_di, hc_xn, hc_lo_inj, stride, hc_dim, t_len, false);
                } else {
                    self.encode_linear(enc, st, w_di, hc_xn, hc_lo_inj, stride, hc_dim, t_len, false);
                }
                let ep = UHcDownEpiParams {
                    low_rank: low_rank as u32,
                    hc_mult: hc_mult as u32,
                    t_len: t_len as u32,
                    has_inject: 1,
                    scale: inv_hc,
                    _pad: 0,
                };
                if want_lo_f16 {
                    enc.set_pipeline(&self.pso.hc_down_epilogue_f16);
                    enc.set_buffer(hc_lo_inj, 0, 0);
                    enc.set_buffer(&st.x_half, 0, 1);
                    enc.set_buffer(hc_inject, 0, 2);
                    enc.set_bytes(&ep, 3);
                    lo_in_x_half = true;
                } else {
                    enc.set_pipeline(&self.pso.hc_down_epilogue);
                    enc.set_buffer(hc_lo_inj, 0, 0);
                    enc.set_buffer(hc_lo, 0, 1);
                    enc.set_buffer(hc_inject, 0, 2);
                    enc.set_bytes(&ep, 3);
                }
                let total = t_len * stride;
                enc.dispatch_threadgroups(MtlSize::new((total + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
            }
        } else {
            let w_d = hc.down.unwrap();
            if t_len == 1 && !need_inject && (w_d.ty == 12 || w_d.ty == 14) && hc_dim % 256 == 0 {
                let fp = UHcDownFusedParams {
                    w_off: w_d.off,
                    k: hc_dim as u32,
                    low_rank: low_rank as u32,
                    hc_mult: hc_mult as u32,
                    has_inject: 0,
                    scale: inv_hc,
                    _pad: 0,
                };
                enc.set_pipeline(if w_d.ty == 12 {
                    &self.pso.hc_down_fused_q4_k
                } else {
                    &self.pso.hc_down_fused_q6_k
                });
                enc.set_buffer(&self.weight_bufs[w_d.shard], 0, 0);
                enc.set_buffer(hc_xn, 0, 1);
                enc.set_buffer(hc_lo, 0, 2);
                enc.set_buffer(hc_inject, 0, 3);
                enc.set_bytes(&fp, 4);
                enc.dispatch_threadgroups(
                    MtlSize::new((low_rank + 1) / 2, t_len, 1),
                    MtlSize::new(32, 4, 1),
                );
            } else if (2..=5).contains(&t_len)
                && !need_inject
                && (w_d.ty == 12 || w_d.ty == 14)
                && hc_dim % 256 == 0
            {
                let fp = UHcDownFusedParams {
                    w_off: w_d.off,
                    k: hc_dim as u32,
                    low_rank: low_rank as u32,
                    hc_mult: hc_mult as u32,
                    has_inject: 0,
                    scale: inv_hc,
                    _pad: 0,
                };
                let idx = t_len - 2;
                enc.set_pipeline(if w_d.ty == 12 {
                    &self.pso.hc_down_t_q4_k[idx]
                } else {
                    &self.pso.hc_down_t_q6_k[idx]
                });
                enc.set_buffer(&self.weight_bufs[w_d.shard], 0, 0);
                enc.set_buffer(hc_xn, 0, 1);
                enc.set_buffer(hc_lo, 0, 2);
                enc.set_buffer(hc_inject, 0, 3);
                enc.set_bytes(&fp, 4);
                enc.dispatch_threadgroups(MtlSize::new(low_rank, 1, 1), MtlSize::new(32, 4, 1));
            } else {
                if use_f16 {
                    self.encode_mm_half(enc, w_d, hc_xn, hc_lo_inj, low_rank, hc_dim, t_len, false);
                } else {
                    self.encode_linear(enc, st, w_d, hc_xn, hc_lo_inj, low_rank, hc_dim, t_len, false);
                }
                let ep = UHcDownEpiParams {
                    low_rank: low_rank as u32,
                    hc_mult: hc_mult as u32,
                    t_len: t_len as u32,
                    has_inject: 0,
                    scale: inv_hc,
                    _pad: 0,
                };
                if want_lo_f16 {
                    enc.set_pipeline(&self.pso.hc_down_epilogue_f16);
                    enc.set_buffer(hc_lo_inj, 0, 0);
                    enc.set_buffer(&st.x_half, 0, 1);
                    enc.set_buffer(hc_inject, 0, 2);
                    enc.set_bytes(&ep, 3);
                    lo_in_x_half = true;
                } else {
                    enc.set_pipeline(&self.pso.hc_down_epilogue);
                    enc.set_buffer(hc_lo_inj, 0, 0);
                    enc.set_buffer(hc_lo, 0, 1);
                    enc.set_buffer(hc_inject, 0, 2);
                    enc.set_bytes(&ep, 3);
                }
                let total = t_len * low_rank;
                enc.dispatch_threadgroups(MtlSize::new((total + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
                if need_inject {
                    let w_inj = hc.inject.unwrap();
                    if use_f16 {
                        self.encode_mm_half(enc, w_inj, hc_xn, hc_inject, hc_mult, hc_dim, t_len, false);
                        self.encode_elem_op(enc, hc_inject, hc_inject, t_len * hc_mult, 3, 0, inv_hc);
                    } else {
                        self.encode_matvec_off(
                            enc,
                            w_inj,
                            hc_xn,
                            0,
                            hc_inject,
                            0,
                            hc_mult,
                            hc_dim,
                            t_len,
                            false,
                            inv_hc,
                            0.0,
                        );
                    }
                }
            }
        }

        // 3 + 4. Fused Up (Q4_K K=256) + Sigmoid Gate + Stream Mean -> st.xb [T, n_embd]!
        if t_len == 1 && hc.up.ty == 12 && low_rank == 256 {
            let up = UHcUpGateMeanParams {
                w_off: hc.up.off,
                n_embd: self.n_embd as u32,
                hc_mult: hc_mult as u32,
                low_rank: low_rank as u32,
                inv_hc,
            };
            enc.set_pipeline(&self.pso.hc_up_gate_mean_q4_k);
            enc.set_buffer(&self.weight_bufs[hc.up.shard], 0, 0);
            enc.set_buffer(hc_lo, 0, 1);
            enc.set_buffer(hc_xn, 0, 2);
            enc.set_buffer(&st.xb, 0, 3);
            enc.set_bytes(&up, 4);
            enc.dispatch_threadgroups(
                MtlSize::new((self.n_embd + 3) / 4, t_len, 1),
                MtlSize::new(32, 4, 1),
            );
        } else if (2..=5).contains(&t_len) && hc.up.ty == 12 && low_rank == 256 {
            let up = UHcUpGateMeanParams {
                w_off: hc.up.off,
                n_embd: self.n_embd as u32,
                hc_mult: hc_mult as u32,
                low_rank: low_rank as u32,
                inv_hc,
            };
            enc.set_pipeline(&self.pso.hc_up_gm_t_q4_k[t_len - 2]);
            enc.set_buffer(&self.weight_bufs[hc.up.shard], 0, 0);
            enc.set_buffer(hc_lo, 0, 1);
            enc.set_buffer(hc_xn, 0, 2);
            enc.set_buffer(&st.xb, 0, 3);
            enc.set_bytes(&up, 4);
            enc.dispatch_threadgroups(MtlSize::new((self.n_embd + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
        } else {
            if lo_in_x_half {
                self.encode_mm_half(enc, hc.up, &st.x_half, hc_gate, hc_dim, low_rank, t_len, false);
            } else {
                self.encode_linear(enc, st, hc.up, hc_lo, hc_gate, hc_dim, low_rank, t_len, false);
            }
            let mp = UHcGateMeanParams {
                n_embd: self.n_embd as u32,
                hc_mult: hc_mult as u32,
                t_len: t_len as u32,
                inv_hc,
            };
            if use_f16 {
                enc.set_pipeline(&self.pso.hc_gate_mean_f16);
                enc.set_buffer(hc_xn, 0, 0);
                enc.set_buffer(hc_gate, 0, 1);
                enc.set_buffer(&st.xb, 0, 2);
                enc.set_buffer(&st.x_half, 0, 3);
                enc.set_bytes(&mp, 4);
            } else {
                enc.set_pipeline(&self.pso.hc_gate_mean);
                enc.set_buffer(hc_xn, 0, 0);
                enc.set_buffer(hc_gate, 0, 1);
                enc.set_buffer(&st.xb, 0, 2);
                enc.set_bytes(&mp, 3);
            }
            let total4 = t_len * (self.n_embd / 4);
            enc.dispatch_threadgroups(MtlSize::new((total4 + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
        }
    }

    #[inline]
    fn encode_hc_combine(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        block_out: &MetalBuffer,
        t_len: usize,
    ) {
        let cp = UHcCombineParams {
            n_embd: self.n_embd as u32,
            hc_mult: self.hc_mult as u32,
            t_len: t_len as u32,
            _pad: 0,
        };
        enc.set_pipeline(&self.pso.hc_combine);
        enc.set_buffer(block_out, 0, 0);
        enc.set_buffer(st.hc_inject.as_ref().unwrap(), 0, 1);
        enc.set_buffer(st.res_hc.as_ref().unwrap(), 0, 2);
        enc.set_bytes(&cp, 3);
        let n4 = t_len * (self.n_embd / 4);
        enc.dispatch_threadgroups(MtlSize::new((n4 + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
    }

    #[inline]
    fn encode_hc_combine_norm(
        &self,
        enc: &MetalComputeEncoder<'_>,
        st: &UniversalMetalState,
        block_out: &MetalBuffer,
        next_norm: WT,
        t_len: usize,
    ) {
        let cp = UHcCombineNormParams {
            next_norm_off: next_norm.off,
            n_embd: self.n_embd as u32,
            hc_mult: self.hc_mult as u32,
            t_len: t_len as u32,
            eps: self.rms_eps,
        };
        enc.set_pipeline(if self.hc_use_f16(t_len) {
            &self.pso.hc_combine_norm_f16
        } else {
            &self.pso.hc_combine_norm
        });
        enc.set_buffer(&self.weight_bufs[next_norm.shard], 0, 0);
        enc.set_buffer(block_out, 0, 1);
        enc.set_buffer(st.hc_inject.as_ref().unwrap(), 0, 2);
        enc.set_buffer(st.res_hc.as_ref().unwrap(), 0, 3);
        enc.set_buffer(st.hc_xn.as_ref().unwrap(), 0, 4);
        enc.set_bytes(&cp, 5);
        enc.dispatch_threadgroups(MtlSize::new(self.hc_mult, t_len, 1), MtlSize::new(256, 1, 1));
    }

    #[inline]
    fn encode_copy_off(
        &self,
        enc: &MetalComputeEncoder<'_>,
        src: &MetalBuffer,
        src_off: usize,
        dst: &MetalBuffer,
        dst_off: usize,
        n: usize,
    ) {
        let n_u32 = n as u32;
        enc.set_pipeline(&self.pso.copy_f32);
        enc.set_buffer(src, src_off, 0);
        enc.set_buffer(dst, dst_off, 1);
        enc.set_bytes(&n_u32, 2);
        enc.dispatch_threadgroups(MtlSize::new((n + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
    }
}

// Q3_K and Q6_K both store one fp16 multiplier and 16 signed scales
// per 256 weights. Repack the integers exactly, without a quantization pass.
fn widen_q3_k(src: &[u8], dst: &mut [u8]) -> Result<(), String> {
    if src.len() % 110 != 0 || dst.len() % 210 != 0 || src.len() / 110 != dst.len() / 210 {
        return Err("invalid Q3_K block length".into());
    }
    for (q3, q6) in src.chunks_exact(110).zip(dst.chunks_exact_mut(210)) {
        q6[..192].fill(0);
        for i in 0..16 {
            let lo = (q3[96 + i % 8] >> (4 * (i / 8))) & 15;
            let hi = (q3[104 + i % 4] >> (2 * (i / 4))) & 3;
            q6[192 + i] = (lo | (hi << 4)).wrapping_sub(32);
        }
        for group in 0..8 {
            for lane in 0..32 {
                let low = (q3[32 + 32 * (group / 4) + lane] >> (2 * (group % 4))) & 3;
                let high = (q3[lane] >> group) & 1;
                let biased = 28 + low + high * 4;
                let off = 64 * (group / 4) + 32 * (group % 2) + lane;
                q6[off] |= (biased & 15) << (4 * ((group / 2) % 2));
                q6[128 + 32 * (group / 4) + lane] |= (biased >> 4) << (2 * (group % 4));
            }
        }
        q6[208..].copy_from_slice(&q3[108..]);
    }
    Ok(())
}

#[test]
fn q3_projection_repack_preserves_every_weight() {
    let mut seed = 91u32;
    let mut src = vec![0u8; 110 * 128];
    for block in src.chunks_exact_mut(110) {
        for b in &mut block[..108] {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }
        block[108..].copy_from_slice(&0x3481u16.to_le_bytes());
    }
    let mut dst = vec![0xff; 210 * 128];
    widen_q3_k(&src, &mut dst).unwrap();
    let mut a = vec![0.; 256 * 128];
    let mut b = a.clone();
    crate::quant::dequantize_row(GgmlType::Q3K, &src, &mut a).unwrap();
    crate::quant::dequantize_row(GgmlType::Q6K, &dst, &mut b).unwrap();
    assert_eq!(a, b);
    assert!(widen_q3_k(&src[1..], &mut dst).is_err());
}

fn check_supported_quant(t: &TensorInfo) -> Result<(), String> {
    match t.ggml_type {
        GgmlType::F32
        | GgmlType::F16
        | GgmlType::BF16
        | GgmlType::Q2_0
        | GgmlType::Q4_0
        | GgmlType::Q5_0
        | GgmlType::Q8_0
        | GgmlType::Q4K
        | GgmlType::Q5K
        | GgmlType::Q6K
        | GgmlType::IQ3XXS
        | GgmlType::IQ4NL
        | GgmlType::IQ2S
        | GgmlType::IQ4XS => Ok(()),
        other => Err(format!(
            "tensor '{}' has unsupported Metal quant type {}",
            t.name,
            other.name()
        )),
    }
}

fn check_supported_ple_quant(t: &TensorInfo) -> Result<(), String> {
    match t.ggml_type {
        GgmlType::F32
        | GgmlType::F16
        | GgmlType::BF16
        | GgmlType::Q4_0
        | GgmlType::Q5_0
        | GgmlType::Q5_1
        | GgmlType::Q8_0
        | GgmlType::IQ4NL
        | GgmlType::IQ4XS => Ok(()),
        other => Err(format!(
            "PLE table '{}' has unsupported Metal quant type {}",
            t.name,
            other.name()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dequantize_row;

    #[test]
    fn split_experts_match_cpu_dots() {
        let device = MetalDevice::system_default().unwrap();
        let queue = device.new_queue().unwrap();
        let lib = device.compile_library(UNIVERSAL_MSL).unwrap();
        let gu = device.new_pipeline(&lib, "split_gate_up").unwrap();
        let down = device.new_pipeline(&lib, "split_down").unwrap();
        let mut seed = 137u32;
        let mut matrix = |ty: GgmlType, size: usize, scale_offset: usize| {
            let mut raw = vec![0u8; 256 * size];
            for block in raw.chunks_exact_mut(size) {
                for byte in block.iter_mut() {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *byte = (seed >> 24) as u8;
                }
                block[scale_offset..scale_offset+2].copy_from_slice(&0x1000u16.to_le_bytes());
                if size != 210 {
                    block[scale_offset+2..scale_offset+4].copy_from_slice(&0x1400u16.to_le_bytes());
                }
            }
            let mut values = vec![0f32; 256 * 256];
            dequantize_row(ty, &raw, &mut values).unwrap();
            (device.new_buffer_from_slice(&raw).unwrap(), values)
        };
        let (gh, gh_cpu) = matrix(GgmlType::Q4K, 144, 0);
        let (uh, uh_cpu) = matrix(GgmlType::Q4K, 144, 0);
        let (gc, gc_cpu) = matrix(GgmlType::Q2K, 84, 80);
        let (uc, uc_cpu) = matrix(GgmlType::Q2K, 84, 80);
        let (dc, dc_cpu) = matrix(GgmlType::Q2K, 84, 80);
        let x: Vec<_> = (0..256).map(|i| (i as f32 * 0.42).sin()).collect();
        let input = device.new_buffer_from_slice(&x).unwrap();
        let ids = device.new_buffer_from_slice(&[1u32, 0]).unwrap();
        let map = device.new_buffer_from_slice(&[-1f32, 0.]).unwrap();
        let weights = device.new_buffer_from_slice(&[0.25f32, 0.75]).unwrap();
        let h = device.new_buffer_shared(512 * 4).unwrap();
        let y = device.new_buffer_shared(256 * 4).unwrap();
        let shape = [256u32, 256, 2, 0];
        let dot = |w: &[f32], row: usize, a: &[f32]| -> f32 {
            w[row*256..][..256].iter().zip(a).map(|(x, y)| x*y).sum()
        };
        let mut expected = Vec::new();
        for (g, u) in [(&gh_cpu, &uh_cpu), (&gc_cpu, &uc_cpu)] {
            for row in 0..256 {
                let v = dot(g, row, &x);
                expected.push(v / (1. + (-v).exp()) * dot(u, row, &x));
            }
        }
        let check = |got: &[f32], reference: &[f32]| {
            let error = got.iter().zip(reference).map(|(a,b)| (a-b).powi(2)).sum::<f32>();
            let norm = reference.iter().map(|v| v*v).sum::<f32>();
            assert!((error/norm).sqrt() < 0.005, "relative error {}", (error/norm).sqrt());
        };
        for (ty, bytes, off) in [(GgmlType::Q4K, 144, 0), (GgmlType::Q6K, 210, 208)] {
            let (dh, dh_cpu) = matrix(ty, bytes, off);
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&gu);
            for (i, buf) in [&gh, &uh, &gc, &uc, &map, &input, &ids, &h].into_iter().enumerate() {
                enc.set_buffer(buf, 0, i);
            }
            enc.set_bytes(&shape, 8);
            enc.dispatch_threadgroups(MtlSize::new(64, 2, 1), MtlSize::new(32, 4, 1));
            enc.set_pipeline(&down);
            for (i, buf) in [&dh, &dc, &map, &h, &ids, &weights, &y].into_iter().enumerate() {
                enc.set_buffer(buf, 0, i);
            }
            enc.set_bytes(&shape, 7);
            enc.set_bytes(&u32::from(ty == GgmlType::Q4K), 8);
            enc.dispatch_threadgroups(MtlSize::new(64, 1, 1), MtlSize::new(32, 4, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();
            check(unsafe { h.as_slice::<f32>(512) }, &expected);
            let output: Vec<_> = (0..256).map(|r| {
                0.25 * dot(&dh_cpu, r, &expected) + 0.75 * dot(&dc_cpu, r, &expected[256..])
            }).collect();
            check(unsafe { y.as_slice::<f32>(256) }, &output);
        }
        // The batched path uses a common descriptor list. Verify that hot
        // and cold kernels neither skip nor overwrite the other bank's rows.
        if device.supports_metal4() {
            let lib4 = device.compile_library_metal4(UNIVERSAL_M4_MSL).unwrap();
            let remap = device.new_pipeline(&lib, "split_moe_tiles").unwrap();
            let tiles = device.new_buffer_from_slice(&[1u32, 0, 1, 0, 0, 1, 1, 0]).unwrap();
            let count = device.new_buffer_from_slice(&[2u32]).unwrap();
            let xh: Vec<_> = x.iter().cycle().take(512).map(|&a| crate::quant::f32_to_f16(a)).collect();
            let xh = device.new_buffer_from_slice(&xh).unwrap();
            let g = device.new_buffer_shared(512 * 4).unwrap();
            let u = device.new_buffer_shared(512 * 4).unwrap();
            let out = device.new_buffer_shared(512 * 2).unwrap();
            let slots = device.new_buffer_from_slice(&[0u32, 1]).unwrap();
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&remap);
            enc.set_buffer(&tiles, 0, 0);
            enc.set_buffer(&count, 0, 1);
            enc.set_buffer(&map, 0, 2);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
            let mut pipes = Vec::new();
            for (suf, ty, gate, up) in [("q4_k", 12, &gh, &uh), ("q2_k", 10, &gc, &uc)] {
                let gu = format!("u_moe_gu_1ct_k64_32x32_{suf}");
                let dn = format!("u_moe_down_k64_32x32_{suf}");
                pipes.push(device.new_pipeline(&lib4, &gu).unwrap());
                enc.set_pipeline(pipes.last().unwrap());
                for (i, buf) in [gate, up, &xh, &g, &u, &tiles, &count].into_iter().enumerate() {
                    enc.set_buffer(buf, 0, i);
                }
                enc.set_bytes(&UMoeGuM4Params {
                    gate_off: 0, up_off: 0, gate_ty: ty, up_ty: ty, k: 256,
                    n_ff: 256, is_fused: 0, act_type: 0,
                }, 7);
                enc.dispatch_threadgroups(MtlSize::new(2, 16, 1), MtlSize::new(32, 2, 1));
                pipes.push(device.new_pipeline(&lib4, &dn).unwrap());
                enc.set_pipeline(pipes.last().unwrap());
                for (i, buf) in [gate, gate, &xh, &out, &tiles, &slots, &count, &weights].into_iter().enumerate() {
                    enc.set_buffer(buf, 0, i);
                }
                enc.set_bytes(&UMoeDownM4Params {
                    down_off: 0, scale_off: 0, ty, n: 256, k: 256, has_scale: 0,
                }, 8);
                enc.dispatch_threadgroups(MtlSize::new(2, 8, 1), MtlSize::new(32, 2, 1));
            }
            enc.end();
            cb.commit();
            cb.wait_until_completed();
            for (slot, (wg, wu, weight)) in [(&gh_cpu, &uh_cpu, 0.25), (&gc_cpu, &uc_cpu, 0.75)].into_iter().enumerate() {
                let rows = slot * 256..(slot + 1) * 256;
                let gd: Vec<_> = (0..256).map(|r| dot(wg, r, &x)).collect();
                let ud: Vec<_> = (0..256).map(|r| dot(wu, r, &x)).collect();
                check(&unsafe { g.as_slice::<f32>(512) }[rows.clone()], &gd);
                check(&unsafe { u.as_slice::<f32>(512) }[rows.clone()], &ud);
                let yd: Vec<_> = gd.iter().map(|v| v * weight).collect();
                let got: Vec<_> = unsafe { out.as_slice::<u16>(512) }[rows].iter()
                    .map(|&v| crate::quant::f16_to_f32(v)).collect();
                check(&got, &yd);
            }
        }

    }

    #[test]
    fn test_universal_metal_compile_and_quant_dots() {
        let device = MetalDevice::system_default().expect("Metal device");
        let queue = device.new_queue().expect("Metal queue");
        let lib = device
            .compile_library(UNIVERSAL_MSL)
            .expect("universal.metal failed to compile");
        let pso_mv = device.new_pipeline(&lib, "u_matvec").expect("u_matvec");
        let pso_emb = device
            .new_pipeline(&lib, "u_embed_lookup")
            .expect("u_embed_lookup");

        // Test every supported quant type (K=512, N=8) against CPU dequantize_row!
        let k = 512usize;
        let n = 8usize;
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.0173).sin() * 0.7).collect();
        let x_buf = device.new_buffer_from_slice(&x).unwrap();
        let y_buf = device.new_buffer_shared(n * 4).unwrap();
        let tok_buf = device.new_buffer_from_slice(&[3u32]).unwrap();
        let emb_out = device.new_buffer_shared(k * 4).unwrap();

        // Deterministic valid test blocks for each quant type
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q2_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ4NL,
            GgmlType::IQ4XS,
            GgmlType::IQ3XXS,
            GgmlType::IQ2S,
        ];

        for ty in types {
            let rb = ty.row_bytes(k);
            let mut raw = vec![0u8; n * rb];
            let mut seed = 0x1234_5678u64 ^ (ty as u64);
            let mut next_u8 = || -> u8 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as u8
            };
            // Populate valid finite f16/f32/bf16 scales and quant payloads
            match ty {
                GgmlType::F32 => {
                    for i in 0..(n * k) {
                        let v = ((i as f32) * 0.031).cos() * 0.5;
                        raw[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                GgmlType::F16 => {
                    for i in 0..(n * k) {
                        let v = crate::quant::f32_to_f16(((i as f32) * 0.031).cos() * 0.5);
                        raw[i * 2..(i + 1) * 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
                GgmlType::BF16 => {
                    for i in 0..(n * k) {
                        let bits = (((i as f32) * 0.031).cos() * 0.5).to_bits();
                        let b = (bits >> 16) as u16;
                        raw[i * 2..(i + 1) * 2].copy_from_slice(&b.to_le_bytes());
                    }
                }
                GgmlType::Q8_0
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q2_0
                | GgmlType::IQ4NL
                | GgmlType::IQ4XS
                | GgmlType::IQ3XXS
                | GgmlType::IQ2S => {
                    let bs = ty.type_size();
                    for b in 0..(raw.len() / bs) {
                        let d_val = match ty {
                            GgmlType::IQ4NL | GgmlType::IQ4XS => 0.002 + (b % 5) as f32 * 0.0005,
                            _ => 0.05 + (b % 7) as f32 * 0.01,
                        };
                        let d = crate::quant::f32_to_f16(d_val);
                        raw[b * bs..b * bs + 2].copy_from_slice(&d.to_le_bytes());
                        for j in 2..bs {
                            raw[b * bs + j] = next_u8();
                        }
                    }
                }
                GgmlType::Q4K | GgmlType::Q5K => {
                    let bs = ty.type_size();
                    for b in 0..(raw.len() / bs) {
                        let d = crate::quant::f32_to_f16(0.04 + (b % 5) as f32 * 0.01);
                        let dmin = crate::quant::f32_to_f16(0.02 + (b % 3) as f32 * 0.01);
                        raw[b * bs..b * bs + 2].copy_from_slice(&d.to_le_bytes());
                        raw[b * bs + 2..b * bs + 4].copy_from_slice(&dmin.to_le_bytes());
                        for j in 4..bs {
                            raw[b * bs + j] = next_u8();
                        }
                    }
                }
                GgmlType::Q6K => {
                    let bs = ty.type_size(); // 210, d at [208..210]
                    for b in 0..(raw.len() / bs) {
                        for j in 0..208 {
                            raw[b * bs + j] = next_u8();
                        }
                        let d = crate::quant::f32_to_f16(0.03 + (b % 5) as f32 * 0.01);
                        raw[b * bs + 208..b * bs + 210].copy_from_slice(&d.to_le_bytes());
                    }
                }
                _ => unreachable!(),
            }

            let suf = QUANT_SUFFIXES[quant_slot(ty as u32).unwrap()];
            let pso_mv4sg = device.new_pipeline(&lib, &format!("u_mv4sg_{suf}")).unwrap();
            let pso_mv1sg = device.new_pipeline(&lib, &format!("u_mv1sg_{suf}")).unwrap();
            let y_mv4_buf = device.new_buffer_shared(n * 4).unwrap();
            let y_mv1_buf = device.new_buffer_shared(n * 4).unwrap();

            let w_buf = device.new_buffer_from_slice(&raw).unwrap();
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();

            let p = UMatVecParams {
                w_off: 0,
                ty: ty as u32,
                n: n as u32,
                k: k as u32,
                add_res: 0,
                scale: 1.0,
                softcap: 0.0,
            };
            enc.set_pipeline(&pso_mv);
            enc.set_buffer(&w_buf, 0, 0);
            enc.set_buffer(&x_buf, 0, 1);
            enc.set_buffer(&y_buf, 0, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(MtlSize::new((n + 7) / 8, 1, 1), MtlSize::new(32, 4, 1));

            enc.set_pipeline(&pso_mv4sg);
            enc.set_buffer(&w_buf, 0, 0);
            enc.set_buffer(&x_buf, 0, 1);
            enc.set_buffer(&y_mv4_buf, 0, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(MtlSize::new((n + 1) / 2, 1, 1), MtlSize::new(32, 4, 1));

            enc.set_pipeline(&pso_mv1sg);
            enc.set_buffer(&w_buf, 0, 0);
            enc.set_buffer(&x_buf, 0, 1);
            enc.set_buffer(&y_mv1_buf, 0, 2);
            enc.set_bytes(&p, 3);
            enc.dispatch_threadgroups(MtlSize::new((n + 7) / 8, 1, 1), MtlSize::new(32, 4, 1));

            let ep = EmbedLookupParams {
                emb_off: 0,
                ty: ty as u32,
                n_embd: k as u32,
                vocab_size: n as u32,
                scale: 1.0,
            };
            enc.set_pipeline(&pso_emb);
            enc.set_buffer(&w_buf, 0, 0);
            enc.set_buffer(&tok_buf, 0, 1);
            enc.set_buffer(&emb_out, 0, 2);
            enc.set_bytes(&ep, 3);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

            enc.end();
            cb.commit();
            cb.wait_until_completed();

            let gpu_y = unsafe { y_buf.as_slice::<f32>(n) };
            let gpu_mv4 = unsafe { y_mv4_buf.as_slice::<f32>(n) };
            let gpu_mv1 = unsafe { y_mv1_buf.as_slice::<f32>(n) };
            let mut row_f32 = vec![0.0f32; k];
            for r in 0..n {
                dequantize_row(ty, &raw[r * rb..(r + 1) * rb], &mut row_f32).unwrap();
                let cpu_dot: f32 = row_f32.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                for (tag, got) in [
                    ("u_matvec", gpu_y[r]),
                    ("u_mv4sg", gpu_mv4[r]),
                    ("u_mv1sg", gpu_mv1[r]),
                ] {
                    let tol = if tag != "u_matvec" && matches!(ty, GgmlType::Q4K | GgmlType::Q5K) {
                        0.5 + 2e-3 * cpu_dot.abs()
                    } else {
                        1e-3 + 1e-4 * cpu_dot.abs()
                    };
                    let err = (got - cpu_dot).abs();
                    assert!(
                        err < tol,
                        "{} {} row {} mismatch: gpu={} cpu={} err={}",
                        ty.name(),
                        tag,
                        r,
                        got,
                        cpu_dot,
                        err
                    );
                }
            }

            // Verify embed_lookup on row 3
            dequantize_row(ty, &raw[3 * rb..4 * rb], &mut row_f32).unwrap();
            let gpu_emb = unsafe { emb_out.as_slice::<f32>(k) };
            for i in 0..k {
                let err = (gpu_emb[i] - row_f32[i]).abs();
                assert!(
                    err < 1e-4,
                    "{} embed[{}] mismatch: gpu={} cpu={} err={}",
                    ty.name(),
                    i,
                    gpu_emb[i],
                    row_f32[i],
                    err
                );
            }

            // Verify Metal 4 mpp::tensor_ops::matmul2d (u_mm_dh_32x64x32) with add_res=0 and add_res=1!
            if device.supports_metal4() {
                let lib4 = device
                    .compile_library_metal4(UNIVERSAL_M4_MSL)
                    .expect("universal_m4.metal failed to compile");
                let pso_m4 = device
                    .new_pipeline(&lib4, "u_mm_dh_32x64x32")
                    .expect("u_mm_dh_32x64x32");
                let suf = QUANT_SUFFIXES[quant_slot(ty as u32).unwrap()];
                let pso_m4_k64 = device
                    .new_pipeline(&lib4, &format!("u_mm_dh64_2sg_db_{suf}"))
                    .expect("u_mm_dh64_2sg_db");
                let pso_m4_32 = device
                    .new_pipeline(&lib4, &format!("u_mm_dh32_2sg_{suf}"))
                    .expect("u_mm_dh32_2sg");
                let _ = device.new_pipeline(&lib4, "u_moe_gu_act_m4").expect("u_moe_gu_act_m4");
                let _ = device.new_pipeline(&lib4, "u_moe_down_m4").expect("u_moe_down_m4");
                let _ = device.new_pipeline(&lib4, &format!("u_moe_gu_1ct_k64_32x32_{suf}")).unwrap();
                let _ = device.new_pipeline(&lib4, &format!("u_moe_down_k64_32x32_{suf}")).unwrap();
                let _ = device.new_pipeline(&lib4, &format!("u_moe_gu_1ct_32x64_{suf}")).unwrap();
                let _ = device.new_pipeline(&lib4, &format!("u_moe_down_db_32x64_{suf}")).unwrap();

                let t_len = 5usize;
                let mut x_half_host = vec![0u16; t_len * k];
                let mut x_f32_host = vec![0.0f32; t_len * k];
                for t in 0..t_len {
                    for i in 0..k {
                        let v = ((i as f32) * 0.0173 + (t as f32) * 0.37).sin() * 0.5;
                        let h = crate::quant::f32_to_f16(v);
                        x_half_host[t * k + i] = h;
                        x_f32_host[t * k + i] = crate::quant::f16_to_f32(h);
                    }
                }
                let xh_buf = device.new_buffer_from_slice(&x_half_host).unwrap();
                let mut y_init = vec![0.0f32; t_len * n];
                for i in 0..y_init.len() {
                    y_init[i] = (i as f32) * 0.25 - 2.0;
                }
                let ym4_buf = device.new_buffer_from_slice(&y_init).unwrap();
                let ym4_k64_buf = device.new_buffer_from_slice(&y_init).unwrap();
                let ym4_32_buf = device.new_buffer_from_slice(&y_init).unwrap();

                let pool4 = AutoreleasePool::new();
                let cb4 = queue.command_buffer(&pool4);
                let enc4 = cb4.compute_encoder();
                let mp = UMmDhParams {
                    w_off: 0,
                    ty: ty as u32,
                    t_len: t_len as u32,
                    n: n as u32,
                    k: k as u32,
                    add_res: 1,
                    _pad: 0,
                };
                enc4.set_pipeline(&pso_m4);
                enc4.set_buffer(&w_buf, 0, 0);
                enc4.set_buffer(&xh_buf, 0, 1);
                enc4.set_buffer(&ym4_buf, 0, 2);
                enc4.set_bytes(&mp, 3);
                enc4.dispatch_threadgroups(
                    MtlSize::new((t_len + 63) / 64, (n + 31) / 32, 1),
                    MtlSize::new(32, 4, 1),
                );
                enc4.set_pipeline(&pso_m4_k64);
                enc4.set_buffer(&w_buf, 0, 0);
                enc4.set_buffer(&xh_buf, 0, 1);
                enc4.set_buffer(&ym4_k64_buf, 0, 2);
                enc4.set_bytes(&mp, 3);
                enc4.dispatch_threadgroups(
                    MtlSize::new((t_len + 63) / 64, (n + 31) / 32, 1),
                    MtlSize::new(32, 2, 1),
                );
                enc4.set_pipeline(&pso_m4_32);
                enc4.set_buffer(&w_buf, 0, 0);
                enc4.set_buffer(&xh_buf, 0, 1);
                enc4.set_buffer(&ym4_32_buf, 0, 2);
                enc4.set_bytes(&mp, 3);
                enc4.dispatch_threadgroups(
                    MtlSize::new((t_len + 63) / 64, (n + 31) / 32, 1),
                    MtlSize::new(32, 2, 1),
                );
                enc4.end();
                cb4.commit();
                cb4.wait_until_completed();

                let gpu_m4 = unsafe { ym4_buf.as_slice::<f32>(t_len * n) };
                let gpu_k64 = unsafe { ym4_k64_buf.as_slice::<f32>(t_len * n) };
                let gpu_32 = unsafe { ym4_32_buf.as_slice::<f32>(t_len * n) };
                for t in 0..t_len {
                    for r in 0..n {
                        dequantize_row(ty, &raw[r * rb..(r + 1) * rb], &mut row_f32).unwrap();
                        let cpu_dot: f32 = row_f32
                            .iter()
                            .zip(x_f32_host[t * k..(t + 1) * k].iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        let expected = y_init[t * n + r] + cpu_dot;
                        let tol = 0.1 + 5e-3 * expected.abs();
                        for (tag, got) in [
                            ("32x64x32", gpu_m4[t * n + r]),
                            ("dh64_2sg_db", gpu_k64[t * n + r]),
                            ("dh32_2sg_db", gpu_32[t * n + r]),
                        ] {
                            let err = (got - expected).abs();
                            assert!(
                                err < tol,
                                "{} M4 {}[t={},r={}] mismatch: gpu={} expected={} err={}",
                                ty.name(),
                                tag,
                                t,
                                r,
                                got,
                                expected,
                                err
                            );
                        }
                    }
                }
            }
        }

        // Verify IQ4_NL PLE gather with Qwen3.8-Flash-Next's exact head_dim=160 (5 blocks/row)!
        {
            let pso_ple = device.new_pipeline(&lib, "u_ple_gather").unwrap();
            let hd = 160usize;
            let n_rows = 4usize;
            let rb = GgmlType::IQ4NL.row_bytes(hd);
            let mut raw = vec![0u8; n_rows * rb];
            for r in 0..n_rows {
                for b in 0..(hd / 32) {
                    let off = r * rb + b * 18;
                    let d = crate::quant::f32_to_f16(0.004 + (r * 5 + b) as f32 * 0.0007);
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    for j in 0..16 {
                        raw[off + 2 + j] = ((r * 37 + b * 23 + j * 11) & 0xFF) as u8;
                    }
                }
            }
            let row_ids = [3u32, 1u32, 0u32, 2u32];
            let w_buf = device.new_buffer_from_slice(&raw).unwrap();
            let ids_buf = device.new_buffer_from_slice(&row_ids).unwrap();
            let out_ple = device.new_buffer_shared(4 * hd * 4).unwrap();
            let gp = UPleGatherParams {
                table_off: 0,
                ty: GgmlType::IQ4NL as u32,
                head_dim: hd as u32,
                n_heads: 2,
                t_len: 2,
                scale: 1.25,
                _pad: 0,
            };
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso_ple);
            enc.set_buffer(&w_buf, 0, 0);
            enc.set_buffer(&ids_buf, 0, 1);
            enc.set_buffer(&out_ple, 0, 2);
            enc.set_bytes(&gp, 3);
            enc.dispatch_threadgroups(MtlSize::new(2, 2, 1), MtlSize::new(128, 1, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();
            let gpu_ple = unsafe { out_ple.as_slice::<f32>(4 * hd) };
            let mut ref_row = vec![0.0f32; hd];
            for (slot, &rid) in row_ids.iter().enumerate() {
                dequantize_row(
                    GgmlType::IQ4NL,
                    &raw[(rid as usize) * rb..(rid as usize + 1) * rb],
                    &mut ref_row,
                )
                .unwrap();
                for i in 0..hd {
                    let err = (gpu_ple[slot * hd + i] - ref_row[i] * 1.25).abs();
                    assert!(err < 1e-4, "IQ4_NL PLE gather slot {slot} idx {i} err={err}");
                }
            }
        }
    }

    #[test]
    fn test_gdn_chunked_wy_m4_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        if !device.supports_metal4() {
            return;
        }
        let queue = device.new_queue().expect("Metal queue");
        let lib3 = device.compile_library(UNIVERSAL_MSL).expect("universal.metal");
        let lib4 = device
            .compile_library_metal4(UNIVERSAL_M4_MSL)
            .expect("universal_m4.metal");

        let pso_ref = device.new_pipeline(&lib3, "u_gdn_step").unwrap();
        let pso_l2 = device.new_pipeline(&lib3, "u_gdn_l2norm_qk").unwrap();
        let pso_norm = device.new_pipeline(&lib3, "u_gdn_out_norm").unwrap();
        let pso_wy = device.new_pipeline(&lib4, "u_gdn_chunk_wy_m4").unwrap();
        let pso_scan = device.new_pipeline(&lib4, "u_gdn_chunk_scan_m4").unwrap();

        let t_len = 75usize; // 2 full chunks of 32 + 1 partial chunk of 11!
        let hk = 2usize;
        let hv = 4usize;
        let sv = 128usize;
        let qkv_dim = (2 * hk + hv) * sv;
        let n_chunks = (t_len + 31) / 32;

        let mut qkv = vec![0.0f32; t_len * qkv_dim];
        for i in 0..qkv.len() {
            qkv[i] = ((i as f32) * 0.037 + 0.1).sin() * 0.6;
        }
        let mut beta = vec![0.0f32; t_len * hv];
        let mut gate = vec![0.0f32; t_len * hv];
        for i in 0..beta.len() {
            beta[i] = 0.05 + 0.45 * (0.5 + 0.5 * ((i as f32) * 0.23).sin());
            gate[i] = -0.02 - 0.18 * (0.5 + 0.5 * ((i as f32) * 0.19).cos());
        }
        let z: Vec<f32> = (0..(t_len * hv * sv))
            .map(|i| ((i as f32) * 0.029).cos() * 0.8)
            .collect();
        let norm_w: Vec<f32> = (0..sv).map(|i| 0.8 + 0.3 * ((i as f32) * 0.11).sin()).collect();
        let init_state: Vec<f32> = (0..(hv * sv * sv))
            .map(|i| ((i as f32) * 0.013).sin() * 0.05)
            .collect();

        for head_map_mode in [0u32, 1u32] {
            let norm_buf = device.new_buffer_from_slice(&norm_w).unwrap();
            let qkv_ref = device.new_buffer_from_slice(&qkv).unwrap();
            let qkv_m4 = device.new_buffer_from_slice(&qkv).unwrap();
            let beta_buf = device.new_buffer_from_slice(&beta).unwrap();
            let gate_buf = device.new_buffer_from_slice(&gate).unwrap();
            let z_buf = device.new_buffer_from_slice(&z).unwrap();
            let state_ref = device.new_buffer_from_slice(&init_state).unwrap();
            let state_m4 = device.new_buffer_from_slice(&init_state).unwrap();
            let out_ref = device.new_buffer_shared(t_len * hv * sv * 4).unwrap();
            let out_m4 = device.new_buffer_shared(t_len * hv * sv * 4).unwrap();
            let qk_half = device.new_buffer_private(2 * hk * t_len * sv * 2).unwrap();
            let w_half = device.new_buffer_private(hv * t_len * sv * 2).unwrap();
            let u_half = device.new_buffer_private(hv * t_len * sv * 2).unwrap();
            let pqk_half = device.new_buffer_private(hv * n_chunks * 32 * 32 * 2).unwrap();

            let sp = UGdnStepParams {
                ssm_norm_off: 0,
                state_off: 0,
                num_k_heads: hk as u32,
                num_v_heads: hv as u32,
                s_v: sv as u32,
                t_len: t_len as u32,
                head_map_mode,
                eps: 1e-6,
            };
            let cp = UGdnChunkParams {
                state_off: 0,
                num_k_heads: hk as u32,
                num_v_heads: hv as u32,
                t_len: t_len as u32,
                head_map_mode,
            };

            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();

            // Exact F32 sequential reference
            enc.set_pipeline(&pso_ref);
            enc.set_buffer(&norm_buf, 0, 0);
            enc.set_buffer(&qkv_ref, 0, 1);
            enc.set_buffer(&beta_buf, 0, 2);
            enc.set_buffer(&gate_buf, 0, 3);
            enc.set_buffer(&z_buf, 0, 4);
            enc.set_buffer(&state_ref, 0, 5);
            enc.set_buffer(&out_ref, 0, 6);
            enc.set_bytes(&sp, 7);
            enc.dispatch_threadgroups(MtlSize::new(hv, 1, 1), MtlSize::new(sv * 2, 1, 1));

            // Metal 4 Chunked WY pipeline
            enc.set_pipeline(&pso_l2);
            enc.set_buffer(&qkv_m4, 0, 0);
            enc.set_bytes(&sp, 1);
            enc.set_buffer(&qk_half, 0, 2);
            enc.dispatch_threadgroups(MtlSize::new(2 * hk, t_len, 1), MtlSize::new(128, 1, 1));

            enc.set_pipeline(&pso_wy);
            enc.set_buffer(&qkv_m4, 0, 0);
            enc.set_buffer(&qk_half, 0, 1);
            enc.set_buffer(&beta_buf, 0, 2);
            enc.set_buffer(&gate_buf, 0, 3);
            enc.set_buffer(&w_half, 0, 4);
            enc.set_buffer(&u_half, 0, 5);
            enc.set_buffer(&pqk_half, 0, 6);
            enc.set_bytes(&cp, 7);
            enc.dispatch_threadgroups(MtlSize::new(hv, n_chunks, 1), MtlSize::new(32, 4, 1));

            enc.set_pipeline(&pso_scan);
            enc.set_buffer(&qk_half, 0, 0);
            enc.set_buffer(&w_half, 0, 1);
            enc.set_buffer(&u_half, 0, 2);
            enc.set_buffer(&pqk_half, 0, 3);
            enc.set_buffer(&gate_buf, 0, 4);
            enc.set_buffer(&state_m4, 0, 5);
            enc.set_buffer(&out_m4, 0, 6);
            enc.set_bytes(&cp, 7);
            enc.dispatch_threadgroups(MtlSize::new(hv, 4, 1), MtlSize::new(32, 4, 1));

            enc.set_pipeline(&pso_norm);
            enc.set_buffer(&norm_buf, 0, 0);
            enc.set_buffer(&z_buf, 0, 1);
            enc.set_buffer(&out_m4, 0, 2);
            enc.set_bytes(&sp, 3);
            enc.dispatch_threadgroups(MtlSize::new(hv, t_len, 1), MtlSize::new(128, 1, 1));

            enc.end();
            cb.commit();
            cb.wait_until_completed();

            let o_r = unsafe { out_ref.as_slice::<f32>(t_len * hv * sv) };
            let o_m = unsafe { out_m4.as_slice::<f32>(t_len * hv * sv) };
            let mut max_out_err = 0.0f32;
            for i in 0..o_r.len() {
                max_out_err = max_out_err.max((o_r[i] - o_m[i]).abs());
            }
            assert!(
                max_out_err < 1e-2,
                "GDN chunked WY out mismatch (mode={head_map_mode}): max_err={max_out_err}"
            );

            let s_r = unsafe { state_ref.as_slice::<f32>(hv * sv * sv) };
            let s_m = unsafe { state_m4.as_slice::<f32>(hv * sv * sv) };
            let mut max_st_err = 0.0f32;
            for i in 0..s_r.len() {
                max_st_err = max_st_err.max((s_r[i] - s_m[i]).abs());
            }
            assert!(
                max_st_err < 1e-2,
                "GDN chunked WY state mismatch (mode={head_map_mode}): max_err={max_st_err}"
            );
        }
    }

    #[test]
    fn gpu_stochastic_sampling_matches_cpu_sampler() {
        let device = MetalDevice::system_default().unwrap();
        let queue = device.new_queue().unwrap();
        let lib = device.compile_library(UNIVERSAL_MSL).unwrap();
        let pso_rep = device.new_pipeline(&lib, "u_apply_repeat_penalty").unwrap();
        let pso_am1 = device.new_pipeline(&lib, "u_argmax_s1").unwrap();
        let pso_prep = device.new_pipeline(&lib, "u_sample_prep").unwrap();
        let pso_col = device.new_pipeline(&lib, "u_sample_collect").unwrap();
        let pso_draw = device.new_pipeline(&lib, "u_sample_draw").unwrap();

        let vocab = 151_936usize;
        let n_blocks = (vocab + 1023) / 1024;
        let logits_buf = device.new_buffer_shared(vocab * 4).unwrap();
        let am_vals = device.new_buffer_private(n_blocks * 4).unwrap();
        let am_idxs = device.new_buffer_private(n_blocks * 4).unwrap();
        let out_tok = device.new_buffer_shared(4 * 4).unwrap();
        let recent_ring = device.new_buffer_shared(68 * 4).unwrap();
        let sample_meta = device.new_buffer_private(4 * 4).unwrap();
        let cand_ids = device.new_buffer_private(1024 * 4).unwrap();
        let cand_vals = device.new_buffer_private(1024 * 4).unwrap();

        // Construct deterministic realistic logits with ~30 competitive tokens + duplicates in recent window
        let mut base = vec![-12.0f32; vocab];
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for (i, v) in base.iter_mut().enumerate() {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            if i % 4096 == 17 {
                *v = 5.0 + ((s & 1023) as f32) * 0.006;
            }
        }
        base[42] = 11.4;
        base[1337] = 11.2;
        base[99999] = 10.9;
        base[150000] = 10.6;
        let recent = vec![42u32, 1337, 42, 42, 7]; // 42 appears 3 times -> must be penalized ONCE!

        let params = SamplingParams {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.25,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
            max_tokens: 16,
            stop: vec![],
        };

        // Test 12 independent seeds -> EVERY seed must produce the EXACT same token as CPU Sampler!
        for step in 0..12u64 {
            let seed = 0xDEAD_BEEF_CAFE_0001u64.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut cpu_logits = base.clone();
            let mut cpu_sampler = Sampler::new(Some(seed));
            let cpu_tok = cpu_sampler.sample(&mut cpu_logits, &recent, &params);

            unsafe {
                logits_buf.as_mut_slice::<f32>(vocab).copy_from_slice(&base);
                let ring = recent_ring.as_mut_slice::<u32>(68);
                ring.fill(0);
                ring[0] = recent.len() as u32;
                ring[1] = recent.len() as u32;
                ring[4..4 + recent.len()].copy_from_slice(&recent);
            }
            let slot = (step as u32) & 3;
            let sp = GpuSampleParams {
                vocab_size: vocab as u32,
                n_blocks: n_blocks as u32,
                out_slot: slot,
                top_k: params.top_k as u32,
                temperature: params.temperature,
                top_p: params.top_p,
                min_p: params.min_p,
                repeat_penalty: params.repeat_penalty,
                repeat_last_n: params.repeat_last_n as u32,
                rng_lo: seed as u32,
                rng_hi: (seed >> 32) as u32,
                _pad: 0,
            };
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso_rep);
            enc.set_buffer(&logits_buf, 0, 0);
            enc.set_buffer(&recent_ring, 0, 1);
            enc.set_bytes(&sp, 2);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(64, 1, 1));

            let vocab_u32 = vocab as u32;
            enc.set_pipeline(&pso_am1);
            enc.set_buffer(&logits_buf, 0, 0);
            enc.set_buffer(&am_vals, 0, 1);
            enc.set_buffer(&am_idxs, 0, 2);
            enc.set_bytes(&vocab_u32, 3);
            enc.dispatch_threadgroups(MtlSize::new(n_blocks, 1, 1), MtlSize::new(256, 1, 1));

            enc.set_pipeline(&pso_prep);
            enc.set_buffer(&am_vals, 0, 0);
            enc.set_buffer(&am_idxs, 0, 1);
            enc.set_buffer(&sample_meta, 0, 2);
            enc.set_buffer(&cand_ids, 0, 3);
            enc.set_buffer(&cand_vals, 0, 4);
            enc.set_buffer(&out_tok, 0, 5);
            enc.set_buffer(&recent_ring, 0, 6);
            enc.set_bytes(&sp, 7);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

            enc.set_pipeline(&pso_col);
            enc.set_buffer(&logits_buf, 0, 0);
            enc.set_buffer(&sample_meta, 0, 1);
            enc.set_buffer(&cand_ids, 0, 2);
            enc.set_buffer(&cand_vals, 0, 3);
            enc.set_bytes(&sp, 4);
            enc.dispatch_threadgroups(MtlSize::new(n_blocks, 1, 1), MtlSize::new(256, 1, 1));

            enc.set_pipeline(&pso_draw);
            enc.set_buffer(&sample_meta, 0, 0);
            enc.set_buffer(&cand_ids, 0, 1);
            enc.set_buffer(&cand_vals, 0, 2);
            enc.set_buffer(&out_tok, 0, 3);
            enc.set_buffer(&recent_ring, 0, 4);
            enc.set_bytes(&sp, 5);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(512, 1, 1));

            enc.end();
            cb.commit();
            cb.wait_until_completed();

            let gpu_tok = unsafe { out_tok.as_slice::<u32>(4)[slot as usize] };
            let ring_after = unsafe { recent_ring.as_slice::<u32>(68) };
            assert_eq!(gpu_tok, cpu_tok, "GPU vs CPU stochastic mismatch on step {step}");
            assert_eq!(ring_after[0], (recent.len() + 1) as u32);
            assert_eq!(ring_after[4 + recent.len()], gpu_tok);
        }
    }

    #[test]
    fn test_m4_quant_and_gdn_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        if !device.supports_metal4() {
            return;
        }
        let queue = device.new_queue().expect("Metal queue");
        let lib3 = device.compile_library(UNIVERSAL_MSL).expect("universal.metal");
        let lib4 = device.compile_library_metal4(UNIVERSAL_M4_MSL).expect("universal_m4.metal");

        // 1. Test M4 dense GEMM (dh32_2sg and dh64_2sg_db) across Q4_K, Q5_K, Q6_K, BF16, Q8_0
        let k = 512usize;
        let n = 64usize;
        let t_len = 39usize;
        let x_f32: Vec<f32> = (0..(t_len * k)).map(|i| ((i as f32) * 0.017 + 0.3).sin() * 0.4).collect();
        let x_h: Vec<u16> = x_f32.iter().map(|&v| crate::quant::f32_to_f16(v)).collect();
        let x_f16_rt: Vec<f32> = x_h.iter().map(|&h| crate::quant::f16_to_f32(h)).collect();
        let x_buf = device.new_buffer_from_slice(&x_h).unwrap();
        let y_buf = device.new_buffer_shared(t_len * n * 4).unwrap();

        for (ty, suf) in [
            (GgmlType::Q8_0, "q8_0"),
            (GgmlType::Q4K, "q4_k"),
            (GgmlType::Q5K, "q5_k"),
            (GgmlType::Q6K, "q6_k"),
            (GgmlType::BF16, "bf16"),
        ] {
            let rb = ty.row_bytes(k);
            let mut raw = vec![0u8; n * rb];
            let mut seed: u64 = 0xCAFE_BABE_1234_5678 ^ (ty as u64);
            let mut next_u8 = || -> u8 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as u8
            };
            match ty {
                GgmlType::BF16 => {
                    for i in 0..(n * k) {
                        let b = ((((i as f32) * 0.031).cos() * 0.5).to_bits() >> 16) as u16;
                        raw[i * 2..(i + 1) * 2].copy_from_slice(&b.to_le_bytes());
                    }
                }
                GgmlType::Q8_0 => {
                    let bs = ty.type_size();
                    for b in 0..(raw.len() / bs) {
                        let d = crate::quant::f32_to_f16(0.05 + (b % 7) as f32 * 0.01);
                        raw[b * bs..b * bs + 2].copy_from_slice(&d.to_le_bytes());
                        for j in 2..bs { raw[b * bs + j] = next_u8(); }
                    }
                }
                GgmlType::Q4K | GgmlType::Q5K => {
                    let bs = ty.type_size();
                    for b in 0..(raw.len() / bs) {
                        let d = crate::quant::f32_to_f16(0.04 + (b % 5) as f32 * 0.01);
                        let dmin = crate::quant::f32_to_f16(0.02 + (b % 3) as f32 * 0.01);
                        raw[b * bs..b * bs + 2].copy_from_slice(&d.to_le_bytes());
                        raw[b * bs + 2..b * bs + 4].copy_from_slice(&dmin.to_le_bytes());
                        for j in 4..bs { raw[b * bs + j] = next_u8(); }
                    }
                }
                GgmlType::Q6K => {
                    let bs = ty.type_size();
                    for b in 0..(raw.len() / bs) {
                        for j in 0..208 { raw[b * bs + j] = next_u8(); }
                        let d = crate::quant::f32_to_f16(0.03 + (b % 5) as f32 * 0.01);
                        raw[b * bs + 208..b * bs + 210].copy_from_slice(&d.to_le_bytes());
                    }
                }
                _ => unreachable!(),
            }
            let w_buf = device.new_buffer_from_slice(&raw).unwrap();
            let mut w_f32 = vec![0.0f32; n * k];
            for r in 0..n {
                dequantize_row(ty, &raw[r * rb..(r + 1) * rb], &mut w_f32[r * k..(r + 1) * k]).unwrap();
            }
            let w_f16_rt: Vec<f32> = w_f32.iter().map(|&v| crate::quant::f16_to_f32(crate::quant::f32_to_f16(v))).collect();

            for kname in [format!("u_mm_dh32_2sg_{suf}"), format!("u_mm_dh64_2sg_db_{suf}")] {
                let pso = device.new_pipeline(&lib4, &kname).unwrap();
                let mp = UMmDhParams {
                    w_off: 0, ty: ty as u32, t_len: t_len as u32, n: n as u32, k: k as u32, add_res: 0, _pad: 0,
                };
                let pool = AutoreleasePool::new();
                let cb = queue.command_buffer(&pool);
                let enc = cb.compute_encoder();
                enc.set_pipeline(&pso);
                enc.set_buffer(&w_buf, 0, 0);
                enc.set_buffer(&x_buf, 0, 1);
                enc.set_buffer(&y_buf, 0, 2);
                enc.set_bytes(&mp, 3);
                enc.dispatch_threadgroups(MtlSize::new((t_len + 63) / 64, (n + 31) / 32, 1), MtlSize::new(32, 2, 1));
                enc.end();
                cb.commit();
                cb.wait_until_completed();

                let gpu_y = unsafe { y_buf.as_slice::<f32>(t_len * n) };
                let mut max_err = 0.0f32;
                let mut max_err_f16 = 0.0f32;
                let mut sample = (0usize, 0usize, 0.0f32, 0.0f32);
                for t in 0..t_len {
                    for r in 0..n {
                        let mut cpu = 0.0f32;
                        let mut cpu16 = 0.0f32;
                        for c in 0..k {
                            cpu += w_f32[r * k + c] * x_f16_rt[t * k + c];
                            cpu16 += w_f16_rt[r * k + c] * x_f16_rt[t * k + c];
                        }
                        let e = (gpu_y[t * n + r] - cpu).abs();
                        let e16 = (gpu_y[t * n + r] - cpu16).abs();
                        if e16 > max_err_f16 {
                            max_err_f16 = e16;
                            sample = (t, r, gpu_y[t * n + r], cpu16);
                        }
                        max_err = max_err.max(e);
                    }
                }
                eprintln!("{kname}: max_err_f32={max_err:.6} max_err_f16={max_err_f16:.6} worst=({},{}, gpu={:.4}, cpu16={:.4})", sample.0, sample.1, sample.2, sample.3);
                assert!(max_err_f16 < 0.02, "{kname} FP16-ref mismatch: {max_err_f16}");
            }
        }

        // 2. Test GDN chunked WY M4 with extreme Qwen3-Coder-Next gate values (up to -4000!)
        let pso_ref = device.new_pipeline(&lib3, "u_gdn_step").unwrap();
        let pso_l2 = device.new_pipeline(&lib3, "u_gdn_l2norm_qk").unwrap();
        let pso_norm = device.new_pipeline(&lib3, "u_gdn_out_norm").unwrap();
        let pso_wy = device.new_pipeline(&lib4, "u_gdn_chunk_wy_m4").unwrap();
        let pso_scan = device.new_pipeline(&lib4, "u_gdn_chunk_scan_m4").unwrap();

        let gt = 39usize;
        let hk = 2usize;
        let hv = 4usize;
        let sv = 128usize;
        let qkv_dim = (2 * hk + hv) * sv;
        let n_chunks = (gt + 31) / 32;
        let qkv: Vec<f32> = (0..(gt * qkv_dim)).map(|i| ((i as f32) * 0.037 + 0.1).sin() * 0.6).collect();
        let beta: Vec<f32> = (0..(gt * hv)).map(|i| 0.05 + 0.9 * (0.5 + 0.5 * ((i as f32) * 0.23).sin())).collect();
        // Mix of normal small decays and extreme Qwen3Next decays (ssm_a = -304, dt_bias = +14)!
        let gate: Vec<f32> = (0..(gt * hv)).map(|i| {
            let h = i % hv;
            match h {
                0 => -0.02 - 0.1 * (0.5 + 0.5 * ((i as f32) * 0.19).cos()),
                1 => -50.0 - 200.0 * (0.5 + 0.5 * ((i as f32) * 0.31).sin()),
                2 => if (i / hv) % 5 == 0 { -4000.0 } else { -0.01 },
                _ => -4000.0,
            }
        }).collect();
        let z: Vec<f32> = (0..(gt * hv * sv)).map(|i| ((i as f32) * 0.029).cos() * 0.8).collect();
        let norm_w: Vec<f32> = (0..sv).map(|i| 0.01 + 0.005 * ((i as f32) * 0.11).sin()).collect();
        let init_state = vec![0.0f32; hv * sv * sv];

        let norm_buf = device.new_buffer_from_slice(&norm_w).unwrap();
        let qkv_ref = device.new_buffer_from_slice(&qkv).unwrap();
        let qkv_m4 = device.new_buffer_from_slice(&qkv).unwrap();
        let beta_buf = device.new_buffer_from_slice(&beta).unwrap();
        let gate_buf = device.new_buffer_from_slice(&gate).unwrap();
        let z_buf = device.new_buffer_from_slice(&z).unwrap();
        let state_ref = device.new_buffer_from_slice(&init_state).unwrap();
        let state_m4 = device.new_buffer_from_slice(&init_state).unwrap();
        let out_ref = device.new_buffer_shared(gt * hv * sv * 4).unwrap();
        let out_m4 = device.new_buffer_shared(gt * hv * sv * 4).unwrap();
        let qk_half = device.new_buffer_private(2 * hk * gt * sv * 2).unwrap();
        let w_half = device.new_buffer_private(hv * gt * sv * 2).unwrap();
        let u_half = device.new_buffer_private(hv * gt * sv * 2).unwrap();
        let pqk_half = device.new_buffer_private(hv * n_chunks * 1024 * 2).unwrap();

        let sp = UGdnStepParams {
            ssm_norm_off: 0, state_off: 0, num_k_heads: hk as u32, num_v_heads: hv as u32,
            s_v: sv as u32, t_len: gt as u32, head_map_mode: 0, eps: 1e-6,
        };
        let cp = UGdnChunkParams {
            state_off: 0, num_k_heads: hk as u32, num_v_heads: hv as u32, t_len: gt as u32, head_map_mode: 0,
        };
        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        enc.set_pipeline(&pso_ref);
        enc.set_buffer(&norm_buf, 0, 0); enc.set_buffer(&qkv_ref, 0, 1); enc.set_buffer(&beta_buf, 0, 2);
        enc.set_buffer(&gate_buf, 0, 3); enc.set_buffer(&z_buf, 0, 4); enc.set_buffer(&state_ref, 0, 5);
        enc.set_buffer(&out_ref, 0, 6); enc.set_bytes(&sp, 7);
        enc.dispatch_threadgroups(MtlSize::new(hv, 1, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_l2);
        enc.set_buffer(&qkv_m4, 0, 0); enc.set_bytes(&sp, 1); enc.set_buffer(&qk_half, 0, 2);
        enc.dispatch_threadgroups(MtlSize::new(2 * hk, gt, 1), MtlSize::new(128, 1, 1));

        enc.set_pipeline(&pso_wy);
        enc.set_buffer(&qkv_m4, 0, 0); enc.set_buffer(&qk_half, 0, 1); enc.set_buffer(&beta_buf, 0, 2);
        enc.set_buffer(&gate_buf, 0, 3); enc.set_buffer(&w_half, 0, 4); enc.set_buffer(&u_half, 0, 5);
        enc.set_buffer(&pqk_half, 0, 6); enc.set_bytes(&cp, 7);
        enc.dispatch_threadgroups(MtlSize::new(hv, n_chunks, 1), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_scan);
        enc.set_buffer(&qk_half, 0, 0); enc.set_buffer(&w_half, 0, 1); enc.set_buffer(&u_half, 0, 2);
        enc.set_buffer(&pqk_half, 0, 3); enc.set_buffer(&gate_buf, 0, 4); enc.set_buffer(&state_m4, 0, 5);
        enc.set_buffer(&out_m4, 0, 6); enc.set_bytes(&cp, 7);
        enc.dispatch_threadgroups(MtlSize::new(hv, 4, 1), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_norm);
        enc.set_buffer(&norm_buf, 0, 0); enc.set_buffer(&z_buf, 0, 1); enc.set_buffer(&out_m4, 0, 2);
        enc.set_bytes(&sp, 3);
        enc.dispatch_threadgroups(MtlSize::new(hv, gt, 1), MtlSize::new(128, 1, 1));

        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let r_out = unsafe { out_ref.as_slice::<f32>(gt * hv * sv) };
        let m_out = unsafe { out_m4.as_slice::<f32>(gt * hv * sv) };
        for h in 0..hv {
            let mut max_e = 0.0f32;
            let mut nans = 0usize;
            for t in 0..gt {
                for j in 0..sv {
                    let idx = (t * hv + h) * sv + j;
                    if !m_out[idx].is_finite() { nans += 1; }
                    else { max_e = max_e.max((r_out[idx] - m_out[idx]).abs()); }
                }
            }
            eprintln!("GDN extreme head {h}: max_err={max_e:.6} nans={nans}");
            assert_eq!(nans, 0, "GDN head {h} produced NaNs");
            assert!(max_e < 1e-3, "GDN head {h} mismatch: max_err={max_e}");
        }
    }

    #[test]
    fn test_qwen4exp_kernels_and_small_t_parity() {
        let device = MetalDevice::system_default().unwrap();
        let queue = device.new_queue().unwrap();
        let lib = device.compile_library(UNIVERSAL_MSL).unwrap();

        // 1. Q5_0 PLE gather parity vs CPU dequant
        let pso_ple_gather = device.new_pipeline(&lib, "u_ple_gather").unwrap();
        let head_dim = 128usize; // 4 Q5_0 blocks (22 bytes each = 88 bytes/row)
        let n_rows = 4usize;
        let rb_q5_0 = (head_dim / 32) * 22;
        let mut q5_raw = vec![0u8; n_rows * rb_q5_0];
        for r in 0..n_rows {
            for b in 0..(head_dim / 32) {
                let off = r * rb_q5_0 + b * 22;
                let d_bits: u16 = 0x3800u16.wrapping_add(((r * 4 + b) as u16) * 0x0040); // ~0.5..1.0 f16
                q5_raw[off] = (d_bits & 0xFF) as u8;
                q5_raw[off + 1] = (d_bits >> 8) as u8;
                let qh: u32 = 0xA5A5_3C3Cu32.rotate_left((r * 7 + b * 3) as u32);
                q5_raw[off + 2..off + 6].copy_from_slice(&qh.to_le_bytes());
                for j in 0..16 {
                    q5_raw[off + 6 + j] = ((r * 31 + b * 17 + j * 13) & 0xFF) as u8;
                }
            }
        }
        let row_ids = [2u32, 0u32, 3u32, 1u32];
        let w_buf = device.new_buffer_from_slice(&q5_raw).unwrap();
        let ids_buf = device.new_buffer_from_slice(&row_ids).unwrap();
        let out_ple = device.new_buffer_shared(4 * head_dim * 4).unwrap();
        let gp = UPleGatherParams {
            table_off: 0, ty: 6, head_dim: head_dim as u32, n_heads: 2, t_len: 2, scale: 1.5, _pad: 0,
        };
        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        enc.set_pipeline(&pso_ple_gather);
        enc.set_buffer(&w_buf, 0, 0);
        enc.set_buffer(&ids_buf, 0, 1);
        enc.set_buffer(&out_ple, 0, 2);
        enc.set_bytes(&gp, 3);
        enc.dispatch_threadgroups(MtlSize::new(2, 2, 1), MtlSize::new(128, 1, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let gpu_ple = unsafe { out_ple.as_slice::<f32>(4 * head_dim) };
        let mut max_ple_err = 0.0f32;
        for (slot, &rid) in row_ids.iter().enumerate() {
            for b in 0..(head_dim / 32) {
                let off = (rid as usize) * rb_q5_0 + b * 22;
                let d_bits = u16::from_le_bytes([q5_raw[off], q5_raw[off + 1]]);
                let d = crate::quant::f16_to_f32(d_bits);
                let qh = u32::from_le_bytes(q5_raw[off + 2..off + 6].try_into().unwrap());
                for j in 0..16 {
                    let byte = q5_raw[off + 6 + j];
                    let q0 = ((byte & 0x0F) as i32 | ((((qh >> j) & 1) as i32) << 4)) - 16;
                    let q1 = ((byte >> 4) as i32 | ((((qh >> (j + 16)) & 1) as i32) << 4)) - 16;
                    let e0 = (gpu_ple[slot * head_dim + b * 32 + j] - d * (q0 as f32) * 1.5).abs();
                    let e1 = (gpu_ple[slot * head_dim + b * 32 + j + 16] - d * (q1 as f32) * 1.5).abs();
                    max_ple_err = max_ple_err.max(e0).max(e1);
                }
            }
        }
        assert!(max_ple_err < 1e-4, "Q5_0 PLE gather mismatch: {max_ple_err}");

        // 2. Small-T Q4_K & Q6_K GEMMs (1-SG/row & 4-SG K-split) vs reference mv4sg!
        let n = 64usize;
        let k = 512usize;
        let t_len = 2usize;
        let x: Vec<f32> = (0..(t_len * k)).map(|i| ((i as f32) * 0.073 - 0.5).sin() * 0.4).collect();
        let x_buf = device.new_buffer_from_slice(&x).unwrap();
        for (ty, blk_bytes, mv_name, st_name, ks_name) in [
            (12u32, 144usize, "u_mv4sg_q4_k", "u_mm_t2_q4_k", "u_mm_ks_t2_q4_k"),
            (14u32, 210usize, "u_mv4sg_q6_k", "u_mm_t2_q6_k", "u_mm_ks_t2_q6_k"),
        ] {
            let nb = k / 256;
            let mut w_raw = vec![0u8; n * nb * blk_bytes];
            for r in 0..n {
                for b in 0..nb {
                    let off = (r * nb + b) * blk_bytes;
                    if ty == 12 {
                        // Q4_K: d=0.25 (0x3400), dmin=0.125 (0x3000)
                        w_raw[off] = 0x00; w_raw[off + 1] = 0x34;
                        w_raw[off + 2] = 0x00; w_raw[off + 3] = 0x30;
                        for j in 4..blk_bytes {
                            w_raw[off + j] = ((r * 29 + b * 13 + j * 7) & 0xFF) as u8;
                        }
                    } else {
                        // Q6_K: d at end (bytes 208..210) = 0.0625 (0x2C00)
                        for j in 0..208 {
                            w_raw[off + j] = ((r * 23 + b * 19 + j * 11) & 0xFF) as u8;
                        }
                        w_raw[off + 208] = 0x00; w_raw[off + 209] = 0x2C;
                    }
                }
            }
            let wb = device.new_buffer_from_slice(&w_raw).unwrap();
            let y_ref = device.new_buffer_shared(t_len * n * 4).unwrap();
            let y_st = device.new_buffer_shared(t_len * n * 4).unwrap();
            let y_ks = device.new_buffer_shared(t_len * n * 4).unwrap();

            let pso_mv = device.new_pipeline(&lib, mv_name).unwrap();
            let pso_st = device.new_pipeline(&lib, st_name).unwrap();
            let pso_ks = device.new_pipeline(&lib, ks_name).unwrap();
            let mp = UMatVecParams { w_off: 0, ty, n: n as u32, k: k as u32, add_res: 0, scale: 1.0, softcap: 0.0 };
            let dp = UMmDhParams { w_off: 0, ty, t_len: t_len as u32, n: n as u32, k: k as u32, add_res: 0, _pad: 0 };

            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso_mv);
            enc.set_buffer(&wb, 0, 0); enc.set_buffer(&x_buf, 0, 1); enc.set_buffer(&y_ref, 0, 2); enc.set_bytes(&mp, 3);
            enc.dispatch_threadgroups(MtlSize::new((n + 1) / 2, t_len, 1), MtlSize::new(32, 4, 1));

            enc.set_pipeline(&pso_st);
            enc.set_buffer(&wb, 0, 0); enc.set_buffer(&x_buf, 0, 1); enc.set_buffer(&y_st, 0, 2); enc.set_bytes(&dp, 3);
            enc.dispatch_threadgroups(MtlSize::new((n + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));

            enc.set_pipeline(&pso_ks);
            enc.set_buffer(&wb, 0, 0); enc.set_buffer(&x_buf, 0, 1); enc.set_buffer(&y_ks, 0, 2); enc.set_bytes(&dp, 3);
            enc.dispatch_threadgroups(MtlSize::new(n, 1, 1), MtlSize::new(32, 4, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();

            let r_sl = unsafe { y_ref.as_slice::<f32>(t_len * n) };
            let st_sl = unsafe { y_st.as_slice::<f32>(t_len * n) };
            let ks_sl = unsafe { y_ks.as_slice::<f32>(t_len * n) };
            let gty = if ty == 12 { GgmlType::Q4K } else { GgmlType::Q6K };
            let mut row_f32 = vec![0.0f32; k];
            let mut max_st_cpu = 0.0f32;
            let mut max_st_mv = 0.0f32;
            let mut max_ks_cpu = 0.0f32;
            let mut max_mv_cpu = 0.0f32;
            for r in 0..n {
                crate::quant::dequantize_row(gty, &w_raw[r * nb * blk_bytes..(r + 1) * nb * blk_bytes], &mut row_f32).unwrap();
                for t in 0..t_len {
                    let cpu: f32 = row_f32.iter().zip(&x[t * k..(t + 1) * k]).map(|(a, b)| a * b).sum();
                    let idx = t * n + r;
                    let denom = cpu.abs().max(1.0);
                    max_st_cpu = max_st_cpu.max((st_sl[idx] - cpu).abs() / denom);
                    max_st_mv = max_st_mv.max((st_sl[idx] - r_sl[idx]).abs() / r_sl[idx].abs().max(1.0));
                    max_ks_cpu = max_ks_cpu.max((ks_sl[idx] - cpu).abs() / denom);
                    max_mv_cpu = max_mv_cpu.max((r_sl[idx] - cpu).abs() / denom);
                }
            }
            eprintln!("{st_name}: rel_err_st_mv={max_st_mv:.2e} rel_err_st_cpu={max_st_cpu:.2e} rel_err_ks_cpu={max_ks_cpu:.2e} rel_err_mv_cpu={max_mv_cpu:.2e}");
            assert!(max_st_cpu < 5e-4, "{st_name} rel mismatch vs exact CPU FP32: {max_st_cpu}");
            assert!(max_ks_cpu < 5e-4, "{ks_name} rel mismatch vs exact CPU FP32: {max_ks_cpu}");
        }

        // 3. QSA top-K radix block selection exact parity!
        let pso_top = device.new_pipeline(&lib, "u_qsa_select_top_blocks").unwrap();
        let n_blocks_total = 600usize;
        let top_k_blocks = 512usize;
        let scores: Vec<f32> = (0..n_blocks_total)
            .map(|i| ((i as f32) * 1.618034).sin() * 10.0 + ((i % 17) as f32) * 0.03)
            .collect();
        let sc_buf = device.new_buffer_from_slice(&scores).unwrap();
        let top_buf = device.new_buffer_shared(top_k_blocks * 4).unwrap();
        let qsp = UQsaScoreParams {
            pool_layer_off: 0,
            n_idx_h: 4,
            idx_dim: 128,
            kpool: 4,
            pos_start: (n_blocks_total * 4) as u32,
            t_len: 1,
            max_blocks: n_blocks_total as u32,
            top_blocks: top_k_blocks as u32,
            _pad: 0,
        };
        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        enc.set_pipeline(&pso_top);
        enc.set_buffer(&sc_buf, 0, 0);
        enc.set_buffer(&top_buf, 0, 1);
        enc.set_bytes(&qsp, 2);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let mut gpu_top = unsafe { top_buf.as_slice::<u32>(top_k_blocks).to_vec() };
        gpu_top.sort_unstable();
        gpu_top.dedup();
        assert_eq!(gpu_top.len(), top_k_blocks, "QSA top-K returned duplicate blocks");
        let mut cpu_idx: Vec<usize> = (0..n_blocks_total).collect();
        cpu_idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let thresh = scores[cpu_idx[top_k_blocks - 1]];
        for &b in &gpu_top {
            assert!(scores[b as usize] >= thresh - 1e-6, "QSA selected block {b} below top-K threshold");
        }

        // 4. u_mtp_eh_prep + u_ple_hash_snap exact parity!
        let pso_eh = device.new_pipeline(&lib, "u_mtp_eh_prep").unwrap();
        let d = 256usize;
        let hc = 4usize;
        let enorm: Vec<f32> = (0..d).map(|i| 0.8 + 0.001 * (i as f32)).collect();
        let hnorm: Vec<f32> = (0..(hc * d)).map(|i| 0.9 + 0.0005 * (i as f32)).collect();
        let tok_e: Vec<f32> = (0..(2 * d)).map(|i| ((i as f32) * 0.13).sin()).collect();
        let h_prev: Vec<f32> = (0..(hc * d)).map(|i| ((i as f32) * 0.07).cos()).collect();
        let h_batch: Vec<f32> = (0..(2 * hc * d)).map(|i| ((i as f32) * 0.11).sin()).collect();
        let b_en = device.new_buffer_from_slice(&enorm).unwrap();
        let b_hn = device.new_buffer_from_slice(&hnorm).unwrap();
        let b_te = device.new_buffer_from_slice(&tok_e).unwrap();
        let b_hp = device.new_buffer_from_slice(&h_prev).unwrap();
        let b_hb = device.new_buffer_from_slice(&h_batch).unwrap();
        let b_eh = device.new_buffer_shared(2 * hc * 2 * d * 4).unwrap();
        let ehp = UMtpEhPrepParams {
            enorm_off: 0, hnorm_off: 0, n_embd: d as u32, hc_mult: hc as u32,
            t_len: 2, shift_mode: 1, eps: 1e-6, _pad: 0,
        };
        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        enc.set_pipeline(&pso_eh);
        enc.set_buffer(&b_en, 0, 0); enc.set_buffer(&b_hn, 0, 1); enc.set_buffer(&b_te, 0, 2);
        enc.set_buffer(&b_hp, 0, 3); enc.set_buffer(&b_hb, 0, 4); enc.set_buffer(&b_eh, 0, 5);
        enc.set_bytes(&ehp, 6);
        enc.dispatch_threadgroups(MtlSize::new(hc, 2, 1), MtlSize::new(256, 1, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();
        let eh_gpu = unsafe { b_eh.as_slice::<f32>(2 * hc * 2 * d) };
        let mut max_eh_err = 0.0f32;
        for t in 0..2 {
            let e_src = &tok_e[t * d..(t + 1) * d];
            let e_rms = (e_src.iter().map(|v| v * v).sum::<f32>() / (d as f32) + 1e-6).sqrt();
            for c in 0..hc {
                let h_src = if t == 0 {
                    &h_prev[c * d..(c + 1) * d]
                } else {
                    &h_batch[((t - 1) * hc + c) * d..((t - 1) * hc + c + 1) * d]
                };
                let h_rms = (h_src.iter().map(|v| v * v).sum::<f32>() / (d as f32) + 1e-6).sqrt();
                let base = (t * hc + c) * 2 * d;
                for i in 0..d {
                    let ref_e = (e_src[i] / e_rms) * enorm[i];
                    let ref_h = (h_src[i] / h_rms) * hnorm[c * d + i];
                    max_eh_err = max_eh_err
                        .max((eh_gpu[base + i] - ref_e).abs())
                        .max((eh_gpu[base + d + i] - ref_h).abs());
                }
            }
        }
        assert!(max_eh_err < 1e-5, "u_mtp_eh_prep mismatch: {max_eh_err}");
    }

    #[test]
    fn test_loop4_router_moe_dedup_and_gdn_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        let lib = device
            .compile_library(UNIVERSAL_MSL)
            .expect("compile universal.metal");
        let queue = device.new_queue().expect("cmd queue");

        // 1. Router F32 GEMM+Shexp + Fast Top-K + T=2 Dedup exact parity vs u_router_topk_shexp!
        let n_expert = 256usize;
        let k_used = 8usize;
        let n_embd = 512usize;
        let n_ff = 256usize; // 1 Q4_K/Q6_K superblock = 256
        let w_gate: Vec<f32> = (0..(n_expert * n_embd))
            .map(|i| (((i * 73 + 19) % 199) as f32 - 99.0) * 0.005)
            .collect();
        let w_shexp: Vec<f32> = (0..n_embd)
            .map(|i| (((i * 31 + 7) % 101) as f32 - 50.0) * 0.01)
            .collect();
        // Make t=0 and t=1 correlated so ~4-5 experts overlap AND 3-4 differ!
        let mut x_host = vec![0.0f32; 2 * n_embd];
        for i in 0..n_embd {
            let v0 = ((i as f32) * 0.17).sin() * 0.6 + ((i as f32) * 0.03).cos() * 0.4;
            x_host[i] = v0;
            x_host[n_embd + i] = v0 * 0.75 + ((i as f32) * 0.29).cos() * 0.35;
        }
        let bw_gate = device.new_buffer_from_slice(&w_gate).unwrap();
        let bw_shexp = device.new_buffer_from_slice(&w_shexp).unwrap();
        let bx = device.new_buffer_from_slice(&x_host).unwrap();
        let b_logits = device.new_buffer_shared(2 * n_expert * 4).unwrap();
        let b_sg = device.new_buffer_shared(2 * 4).unwrap();
        let b_ids_ref = device.new_buffer_shared(2 * k_used * 4).unwrap();
        let b_ws_ref = device.new_buffer_shared(2 * k_used * 4).unwrap();
        let b_sg_ref = device.new_buffer_shared(2 * 4).unwrap();
        let b_ids_t1 = device.new_buffer_shared(k_used * 4).unwrap();
        let b_ws_t1 = device.new_buffer_shared(k_used * 4).unwrap();
        let b_ids_t2 = device.new_buffer_shared(2 * k_used * 4).unwrap();
        let b_ws_t2 = device.new_buffer_shared(2 * k_used * 4).unwrap();
        let b_plan = device.new_buffer_shared(512).unwrap();

        let pso_rmm2 = device.new_pipeline(&lib, "u_router_mm_shexp_t2_f32").unwrap();
        let pso_tk_ref = device.new_pipeline(&lib, "u_router_topk_shexp").unwrap();
        let pso_tk1 = device.new_pipeline(&lib, "u_router_topk_t1_fast").unwrap();
        let pso_tk2 = device.new_pipeline(&lib, "u_router_topk_t2_dedup").unwrap();

        let rmp = URouterMmShexpParams {
            gate_off: 0, shexp_off: 0, n_expert: n_expert as u32, k: n_embd as u32,
        };
        let rp_ref = URouterTopkShexpParams {
            shexp_w_off: 0, n_expert: n_expert as u32, k_used: k_used as u32,
            n_embd: n_embd as u32, norm_w: 1, w_scale: 1.0, _pad: 0,
        };
        let rfp = URouterTopkFastParams {
            n_expert: n_expert as u32, k_used: k_used as u32, norm_w: 1, w_scale: 1.0,
        };

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        enc.set_pipeline(&pso_rmm2);
        enc.set_buffer(&bw_gate, 0, 0); enc.set_buffer(&bw_shexp, 0, 1); enc.set_buffer(&bx, 0, 2);
        enc.set_buffer(&b_logits, 0, 3); enc.set_buffer(&b_sg, 0, 4); enc.set_bytes(&rmp, 5);
        enc.dispatch_threadgroups(MtlSize::new((n_expert + 3) / 4 + 1, 1, 1), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_tk_ref);
        enc.set_buffer(&bw_shexp, 0, 0); enc.set_buffer(&b_logits, 0, 1); enc.set_buffer(&bx, 0, 2);
        enc.set_buffer(&b_ids_ref, 0, 3); enc.set_buffer(&b_ws_ref, 0, 4); enc.set_buffer(&b_sg_ref, 0, 5);
        enc.set_bytes(&rp_ref, 6);
        enc.dispatch_threadgroups(MtlSize::new(2, 1, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_tk1);
        enc.set_buffer(&b_logits, 0, 0); enc.set_buffer(&b_ids_t1, 0, 1); enc.set_buffer(&b_ws_t1, 0, 2);
        enc.set_bytes(&rfp, 3);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_tk2);
        enc.set_buffer(&b_logits, 0, 0); enc.set_buffer(&b_ids_t2, 0, 1); enc.set_buffer(&b_ws_t2, 0, 2);
        enc.set_buffer(&b_plan, 0, 3); enc.set_bytes(&rfp, 4);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let sg_new = unsafe { b_sg.as_slice::<f32>(2) };
        let sg_ref = unsafe { b_sg_ref.as_slice::<f32>(2) };
        for t in 0..2 {
            assert!((sg_new[t] - sg_ref[t]).abs() < 1e-5, "shexp_gate mismatch t={t}: {} vs {}", sg_new[t], sg_ref[t]);
        }
        let ids_ref = unsafe { b_ids_ref.as_slice::<u32>(2 * k_used) };
        let ws_ref = unsafe { b_ws_ref.as_slice::<f32>(2 * k_used) };
        let ids_t1 = unsafe { b_ids_t1.as_slice::<u32>(k_used) };
        let ws_t1 = unsafe { b_ws_t1.as_slice::<f32>(k_used) };
        let ids_t2 = unsafe { b_ids_t2.as_slice::<u32>(2 * k_used) };
        let ws_t2 = unsafe { b_ws_t2.as_slice::<f32>(2 * k_used) };
        assert_eq!(ids_t1, &ids_ref[..k_used], "router_topk_t1_fast IDs mismatch!");
        assert_eq!(ids_t2, ids_ref, "router_topk_t2_dedup IDs mismatch!");
        for i in 0..k_used {
            assert!((ws_t1[i] - ws_ref[i]).abs() < 1e-6);
        }
        for i in 0..(2 * k_used) {
            assert!((ws_t2[i] - ws_ref[i]).abs() < 1e-6);
        }
        let plan_u32 = unsafe { b_plan.as_slice::<u32>(64) };
        let n_uniq = plan_u32[0] as usize;
        assert!(n_uniq >= k_used && n_uniq <= 2 * k_used, "invalid n_uniq={n_uniq}");

        // 2. MoE GateUp T=2 Dedup + Zero-Barrier Down (Q4_K & Q6_K) exact parity vs non-dedup!
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        fn next_u8(r: &mut u64) -> u8 {
            *r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*r >> 56) as u8
        }
        let make_q4k = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 256;
            let mut v = vec![0u8; n_rows * nb * 144];
            for b in 0..(n_rows * nb) {
                let off = b * 144;
                let d_bits: u16 = 0x2800; // ~0.03125
                let dm_bits: u16 = 0x2400;
                v[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                v[off + 2..off + 4].copy_from_slice(&dm_bits.to_le_bytes());
                for j in 4..144 { v[off + j] = next_u8(rng) & 0x3F; }
            }
            v
        };
        let make_q6k = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 256;
            let mut v = vec![0u8; n_rows * nb * 210];
            for b in 0..(n_rows * nb) {
                let off = b * 210;
                for j in 0..208 { v[off + j] = next_u8(rng) & 0x3F; }
                let d_bits: u16 = 0x2800;
                v[off + 208..off + 210].copy_from_slice(&d_bits.to_le_bytes());
            }
            v
        };
        let wg_exp = device.new_buffer_from_slice(&make_q4k(&mut rng, n_expert * n_ff, n_embd)).unwrap();
        let wu_exp = device.new_buffer_from_slice(&make_q4k(&mut rng, n_expert * n_ff, n_embd)).unwrap();
        let wg_sh = device.new_buffer_from_slice(&make_q4k(&mut rng, n_ff, n_embd)).unwrap();
        let wu_sh = device.new_buffer_from_slice(&make_q4k(&mut rng, n_ff, n_embd)).unwrap();
        let wd4_exp = device.new_buffer_from_slice(&make_q4k(&mut rng, n_expert * n_embd, n_ff)).unwrap();
        let wd4_sh = device.new_buffer_from_slice(&make_q4k(&mut rng, n_embd, n_ff)).unwrap();
        let wd6_exp = device.new_buffer_from_slice(&make_q6k(&mut rng, n_expert * n_embd, n_ff)).unwrap();
        let wd6_sh = device.new_buffer_from_slice(&make_q6k(&mut rng, n_embd, n_ff)).unwrap();

        let h_moe_ref = device.new_buffer_shared(2 * k_used * n_ff * 4).unwrap();
        let h_sh_ref = device.new_buffer_shared(2 * n_ff * 4).unwrap();
        let h_moe_t2 = device.new_buffer_shared(2 * k_used * n_ff * 4).unwrap();
        let h_sh_t2 = device.new_buffer_shared(2 * n_ff * 4).unwrap();
        let y4_ref = device.new_buffer_shared(2 * n_embd * 4).unwrap();
        let y4_t2 = device.new_buffer_shared(2 * n_embd * 4).unwrap();
        let y6_ref = device.new_buffer_shared(2 * n_embd * 4).unwrap();
        let y6_t2 = device.new_buffer_shared(2 * n_embd * 4).unwrap();

        let pso_gu_ref = device.new_pipeline(&lib, "u_moe_gu_shexp_q4_k").unwrap();
        let pso_gu_t2 = device.new_pipeline(&lib, "u_moe_gu_shexp_t2_q4_k").unwrap();
        let pso_md4_ref = device.new_pipeline(&lib, "u_moe_down_shexp_q4_k").unwrap();
        let pso_md4_t2 = device.new_pipeline(&lib, "u_moe_down_shexp_t2_q4_k").unwrap();
        let pso_md6_ref = device.new_pipeline(&lib, "u_moe_down_shexp_q6_k").unwrap();
        let pso_md6_t2 = device.new_pipeline(&lib, "u_moe_down_shexp_t2_q6_k").unwrap();

        let gp = UMoeGuShexpParams {
            gate_off: 0, up_off: 0, sg_off: 0, su_off: 0,
            k: n_embd as u32, n_ff: n_ff as u32, k_used: k_used as u32, is_fused: 0,
        };
        let dp = UMoeDownShexpParams {
            down_off: 0, sdown_off: 0, n: n_embd as u32, k: n_ff as u32, k_used: k_used as u32, add_res: 0,
        };

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        enc.set_pipeline(&pso_gu_ref);
        enc.set_buffer(&wg_exp, 0, 0); enc.set_buffer(&wu_exp, 0, 1); enc.set_buffer(&wg_sh, 0, 2); enc.set_buffer(&wu_sh, 0, 3);
        enc.set_buffer(&bx, 0, 4); enc.set_buffer(&b_ids_ref, 0, 5); enc.set_buffer(&h_moe_ref, 0, 6); enc.set_buffer(&h_sh_ref, 0, 7);
        enc.set_bytes(&gp, 8);
        enc.dispatch_threadgroups(MtlSize::new((n_ff + 3) / 4, k_used + 1, 2), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_gu_t2);
        enc.set_buffer(&wg_exp, 0, 0); enc.set_buffer(&wu_exp, 0, 1); enc.set_buffer(&wg_sh, 0, 2); enc.set_buffer(&wu_sh, 0, 3);
        enc.set_buffer(&bx, 0, 4); enc.set_buffer(&b_plan, 0, 5); enc.set_buffer(&h_moe_t2, 0, 6); enc.set_buffer(&h_sh_t2, 0, 7);
        enc.set_bytes(&gp, 8);
        enc.dispatch_threadgroups(MtlSize::new((n_ff + 3) / 4, 17, 1), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_md4_ref);
        enc.set_buffer(&wd4_exp, 0, 0); enc.set_buffer(&wd4_sh, 0, 1); enc.set_buffer(&h_moe_ref, 0, 2); enc.set_buffer(&h_sh_ref, 0, 3);
        enc.set_buffer(&b_ids_ref, 0, 4); enc.set_buffer(&b_ws_ref, 0, 5); enc.set_buffer(&b_sg, 0, 6); enc.set_buffer(&y4_ref, 0, 7);
        enc.set_bytes(&dp, 8);
        enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 2, 1), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_md4_t2);
        enc.set_buffer(&wd4_exp, 0, 0); enc.set_buffer(&wd4_sh, 0, 1); enc.set_buffer(&h_moe_t2, 0, 2); enc.set_buffer(&h_sh_t2, 0, 3);
        enc.set_buffer(&b_plan, 0, 4); enc.set_buffer(&b_sg, 0, 5); enc.set_buffer(&y4_t2, 0, 6);
        enc.set_bytes(&dp, 7);
        enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_md6_ref);
        enc.set_buffer(&wd6_exp, 0, 0); enc.set_buffer(&wd6_sh, 0, 1); enc.set_buffer(&h_moe_ref, 0, 2); enc.set_buffer(&h_sh_ref, 0, 3);
        enc.set_buffer(&b_ids_ref, 0, 4); enc.set_buffer(&b_ws_ref, 0, 5); enc.set_buffer(&b_sg, 0, 6); enc.set_buffer(&y6_ref, 0, 7);
        enc.set_bytes(&dp, 8);
        enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 2, 1), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_md6_t2);
        enc.set_buffer(&wd6_exp, 0, 0); enc.set_buffer(&wd6_sh, 0, 1); enc.set_buffer(&h_moe_t2, 0, 2); enc.set_buffer(&h_sh_t2, 0, 3);
        enc.set_buffer(&b_plan, 0, 4); enc.set_buffer(&b_sg, 0, 5); enc.set_buffer(&y6_t2, 0, 6);
        enc.set_bytes(&dp, 7);
        enc.dispatch_threadgroups(MtlSize::new((n_embd + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let hm_r = unsafe { h_moe_ref.as_slice::<f32>(2 * k_used * n_ff) };
        let hm_2 = unsafe { h_moe_t2.as_slice::<f32>(2 * k_used * n_ff) };
        let hs_r = unsafe { h_sh_ref.as_slice::<f32>(2 * n_ff) };
        let hs_2 = unsafe { h_sh_t2.as_slice::<f32>(2 * n_ff) };
        let max_gu_err = hm_r.iter().zip(hm_2).chain(hs_r.iter().zip(hs_2))
            .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0)).fold(0.0f32, f32::max);
        assert!(max_gu_err < 1e-5, "u_moe_gu_shexp_t2_q4_k rel mismatch: {max_gu_err}");

        let y4_r = unsafe { y4_ref.as_slice::<f32>(2 * n_embd) };
        let y4_2 = unsafe { y4_t2.as_slice::<f32>(2 * n_embd) };
        let y6_r = unsafe { y6_ref.as_slice::<f32>(2 * n_embd) };
        let y6_2 = unsafe { y6_t2.as_slice::<f32>(2 * n_embd) };
        let max_d4 = y4_r.iter().zip(y4_2).map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0)).fold(0.0f32, f32::max);
        let max_d6 = y6_r.iter().zip(y6_2).map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0)).fold(0.0f32, f32::max);
        assert!(max_d4 < 1e-5, "u_moe_down_shexp_t2_q4_k rel mismatch: {max_d4}");
        assert!(max_d6 < 1e-5, "u_moe_down_shexp_t2_q6_k rel mismatch: {max_d6}");

        // 3. u_gdn_4sg_ba_snap + u_gdn_out_norm exact parity vs u_gdn_step_ba_snap!
        let hk = 2usize;
        let hv = 4usize;
        let sv = 128usize;
        let t_gdn = 2usize;
        let qkv_dim = (2 * hk + hv) * sv;
        let w_norm: Vec<f32> = (0..sv).map(|i| 0.8 + 0.002 * (i as f32)).collect();
        let w_dt: Vec<f32> = (0..hv).map(|i| -0.5 + 0.2 * (i as f32)).collect();
        let w_a: Vec<f32> = (0..hv).map(|i| -0.4 - 0.1 * (i as f32)).collect();
        let qkv_s: Vec<f32> = (0..(t_gdn * qkv_dim)).map(|i| ((i as f32) * 0.11).sin() * 0.5).collect();
        let ba_s: Vec<f32> = (0..(t_gdn * 2 * hv)).map(|i| ((i as f32) * 0.37).cos() * 0.4).collect();
        let z_s: Vec<f32> = (0..(t_gdn * hv * sv)).map(|i| ((i as f32) * 0.19).sin()).collect();
        let ssm0: Vec<f32> = (0..(hv * sv * sv)).map(|i| ((i as f32) * 0.013).sin() * 0.1).collect();

        let bw_n = device.new_buffer_from_slice(&w_norm).unwrap();
        let bw_dt = device.new_buffer_from_slice(&w_dt).unwrap();
        let bw_a = device.new_buffer_from_slice(&w_a).unwrap();
        let b_qkv = device.new_buffer_from_slice(&qkv_s).unwrap();
        let b_ba = device.new_buffer_from_slice(&ba_s).unwrap();
        let b_z = device.new_buffer_from_slice(&z_s).unwrap();
        let b_s_ref = device.new_buffer_from_slice(&ssm0).unwrap();
        let b_s_new = device.new_buffer_from_slice(&ssm0).unwrap();
        let b_sn_ref = device.new_buffer_shared(hv * sv * sv * 4).unwrap();
        let b_sn_new = device.new_buffer_shared(hv * sv * sv * 4).unwrap();
        let b_o_ref = device.new_buffer_shared(t_gdn * hv * sv * 4).unwrap();
        let b_o_new = device.new_buffer_shared(t_gdn * hv * sv * 4).unwrap();

        let pso_gref = device.new_pipeline(&lib, "u_gdn_step_ba_snap").unwrap();
        let pso_gnew = device.new_pipeline(&lib, "u_gdn_4sg_ba_snap").unwrap();
        let pso_gon = device.new_pipeline(&lib, "u_gdn_out_norm").unwrap();

        let sbp = UGdnStepBaSnapParams {
            ssm_norm_off: 0, dt_bias_off: 0, ssm_a_off: 0, state_off: 0, snap_stride: (hv * sv * sv) as u64,
            num_k_heads: hk as u32, num_v_heads: hv as u32, s_v: sv as u32, t_len: t_gdn as u32,
            head_map_mode: 0x100, eps: 1e-6,
        };
        let bp4 = UGdn4SgBaParams {
            dt_bias_off: 0, ssm_a_off: 0, state_off: 0, snap_stride: (hv * sv * sv) as u64,
            num_k_heads: hk as u32, num_v_heads: hv as u32, t_len: t_gdn as u32,
            head_map_mode: 0x100, eps: 1e-6, ba_mode: 2,
        };
        let sp = UGdnStepParams {
            ssm_norm_off: 0, state_off: 0, num_k_heads: hk as u32, num_v_heads: hv as u32,
            s_v: sv as u32, t_len: t_gdn as u32, head_map_mode: 0x100, eps: 1e-6,
        };

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        enc.set_pipeline(&pso_gref);
        enc.set_buffer(&bw_n, 0, 0); enc.set_buffer(&bw_dt, 0, 1); enc.set_buffer(&bw_a, 0, 2);
        enc.set_buffer(&b_qkv, 0, 3); enc.set_buffer(&b_ba, 0, 4); enc.set_buffer(&b_z, 0, 5);
        enc.set_buffer(&b_s_ref, 0, 6); enc.set_buffer(&b_o_ref, 0, 7); enc.set_bytes(&sbp, 8);
        enc.set_buffer(&b_sn_ref, 0, 9);
        enc.dispatch_threadgroups(MtlSize::new(hv, 1, 1), MtlSize::new(sv * 2, 1, 1));

        enc.set_pipeline(&pso_gnew);
        enc.set_buffer(&bw_dt, 0, 0); enc.set_buffer(&bw_a, 0, 1); enc.set_buffer(&b_qkv, 0, 2);
        enc.set_buffer(&b_ba, 0, 3); enc.set_buffer(&b_s_new, 0, 4); enc.set_buffer(&b_o_new, 0, 5);
        enc.set_bytes(&bp4, 6); enc.set_buffer(&b_sn_new, 0, 7);
        enc.dispatch_threadgroups(MtlSize::new(hv, 4, 1), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_gon);
        enc.set_buffer(&bw_n, 0, 0); enc.set_buffer(&b_z, 0, 1); enc.set_buffer(&b_o_new, 0, 2);
        enc.set_bytes(&sp, 3);
        enc.dispatch_threadgroups(MtlSize::new(hv, t_gdn, 1), MtlSize::new(128, 1, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let o_r = unsafe { b_o_ref.as_slice::<f32>(t_gdn * hv * sv) };
        let o_n = unsafe { b_o_new.as_slice::<f32>(t_gdn * hv * sv) };
        let s_r = unsafe { b_s_ref.as_slice::<f32>(hv * sv * sv) };
        let s_n = unsafe { b_s_new.as_slice::<f32>(hv * sv * sv) };
        let sn_r = unsafe { b_sn_ref.as_slice::<f32>(hv * sv * sv) };
        let sn_n = unsafe { b_sn_new.as_slice::<f32>(hv * sv * sv) };
        let max_o = o_r.iter().zip(o_n).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_s = s_r.iter().zip(s_n).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_sn = sn_r.iter().zip(sn_n).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_o < 1e-4 && max_s < 1e-4 && max_sn < 1e-4, "u_gdn_4sg_ba_snap mismatch: out={max_o} state={max_s} snap={max_sn}");
    }

    #[test]
    fn test_loop5_fused_mixers_and_hc_f16_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        let lib = device.compile_library(UNIVERSAL_MSL).expect("compile universal.metal");
        let queue = device.new_queue().expect("cmd queue");

        let mut rng: u64 = 0x1234_5678_9abc_def0;
        fn next_u8(r: &mut u64) -> u8 {
            *r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*r >> 56) as u8
        }
        let make_q4k = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 256;
            let mut v = vec![0u8; n_rows * nb * 144];
            for b in 0..(n_rows * nb) {
                let off = b * 144;
                v[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes()); // 0.0625
                v[off + 2..off + 4].copy_from_slice(&0x2800u16.to_le_bytes());
                for j in 4..144 { v[off + j] = next_u8(rng) & 0x3F; }
            }
            v
        };
        let make_q6k = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 256;
            let mut v = vec![0u8; n_rows * nb * 210];
            for b in 0..(n_rows * nb) {
                let off = b * 210;
                for j in 0..208 { v[off + j] = next_u8(rng) & 0x3F; }
                v[off + 208..off + 210].copy_from_slice(&0x2800u16.to_le_bytes());
            }
            v
        };
        let make_bf16 = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u16> {
            (0..(n_rows * k_cols))
                .map(|_| {
                    let f = ((next_u8(rng) as f32) - 128.0) * 0.005;
                    (f.to_bits() >> 16) as u16
                })
                .collect()
        };

        // 1. Fused GDN QKV+Z+BA (Q4_K & Q6_K) & Fused Attn Q+K+V(Q6_K)+QSA_K(BF16) vs u_mv4sg references!
        let k = 512usize;
        let t_len = 2usize;
        let x: Vec<f32> = (0..(t_len * k)).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let bx = device.new_buffer_from_slice(&x).unwrap();

        let qkv_d = 64usize;
        let z_d = 32usize;
        let ba_d = 16usize;
        let w_qkv6 = device.new_buffer_from_slice(&make_q6k(&mut rng, qkv_d, k)).unwrap();
        let w_z6 = device.new_buffer_from_slice(&make_q6k(&mut rng, z_d, k)).unwrap();
        let w_ba4 = device.new_buffer_from_slice(&make_q4k(&mut rng, ba_d, k)).unwrap();
        let w_q4 = device.new_buffer_from_slice(&make_q4k(&mut rng, qkv_d, k)).unwrap();
        let w_k4 = device.new_buffer_from_slice(&make_q4k(&mut rng, z_d, k)).unwrap();
        let w_qk_bf = device.new_buffer_from_slice(&make_bf16(&mut rng, ba_d, k)).unwrap();

        let y_gdn_qkv = device.new_buffer_shared(t_len * qkv_d * 4).unwrap();
        let y_gdn_z = device.new_buffer_shared(t_len * z_d * 4).unwrap();
        let y_gdn_ba = device.new_buffer_shared(t_len * ba_d * 4).unwrap();
        let r_gdn_qkv = device.new_buffer_shared(t_len * qkv_d * 4).unwrap();
        let r_gdn_z = device.new_buffer_shared(t_len * z_d * 4).unwrap();
        let r_gdn_ba = device.new_buffer_shared(t_len * ba_d * 4).unwrap();

        let y_aq = device.new_buffer_shared(t_len * qkv_d * 4).unwrap();
        let y_ak = device.new_buffer_shared(t_len * z_d * 4).unwrap();
        let y_av = device.new_buffer_shared(t_len * z_d * 4).unwrap();
        let y_aqk = device.new_buffer_shared(t_len * ba_d * 4).unwrap();
        let r_aq = device.new_buffer_shared(t_len * qkv_d * 4).unwrap();
        let r_ak = device.new_buffer_shared(t_len * z_d * 4).unwrap();
        let r_aqk = device.new_buffer_shared(t_len * ba_d * 4).unwrap();

        let pso_gdn6 = device.new_pipeline(&lib, "u_gdn_qkvzba_t2_q6_k").unwrap();
        let pso_attn = device.new_pipeline(&lib, "u_attn_qkvk_t2").unwrap();
        let pso_ks4 = device.new_pipeline(&lib, "u_mm_ks_t2_q4_k").unwrap();
        let pso_mv6 = device.new_pipeline(&lib, "u_mv4sg_q6_k").unwrap();
        let pso_mvbf = device.new_pipeline(&lib, "u_mv4sg_bf16").unwrap();

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        let gp = UGdnQkvZBaParams {
            wqkv_off: 0, wgate_off: 0, wba_off: 0,
            qkv_dim: qkv_d as u32, z_dim: z_d as u32, ba_dim: ba_d as u32, k: k as u32, _pad: 0,
        };
        enc.set_pipeline(&pso_gdn6);
        enc.set_buffer(&w_qkv6, 0, 0); enc.set_buffer(&w_z6, 0, 1); enc.set_buffer(&w_ba4, 0, 2);
        enc.set_buffer(&bx, 0, 3); enc.set_buffer(&y_gdn_qkv, 0, 4); enc.set_buffer(&y_gdn_z, 0, 5); enc.set_buffer(&y_gdn_ba, 0, 6);
        enc.set_bytes(&gp, 7);
        enc.dispatch_threadgroups(MtlSize::new((qkv_d + z_d + ba_d + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));

        let ap = UAttnQkvKParams {
            wq_off: 0, wk_off: 0, wv_off: 0, wqk_off: 0,
            q_dim: qkv_d as u32, kv_dim: z_d as u32, qsa_dim: ba_d as u32, k: k as u32, v_ty: 14, qsa_q_dim: 0,
        };
        enc.set_pipeline(&pso_attn);
        enc.set_buffer(&w_q4, 0, 0); enc.set_buffer(&w_k4, 0, 1); enc.set_buffer(&w_z6, 0, 2); enc.set_buffer(&w_qk_bf, 0, 3);
        enc.set_buffer(&bx, 0, 4); enc.set_buffer(&y_aq, 0, 5); enc.set_buffer(&y_ak, 0, 6); enc.set_buffer(&y_av, 0, 7); enc.set_buffer(&y_aqk, 0, 8);
        enc.set_bytes(&ap, 9);
        enc.set_buffer(&w_q4, 0, 10); enc.set_buffer(&y_av, 0, 11);
        enc.dispatch_threadgroups(MtlSize::new((qkv_d + 2 * z_d + ba_d + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));

        // Reference runs (exact FP32 u_mm_ks_t2_q4_k for Q4_K T=2, u_mv4sg for Q6_K/BF16)
        let run_mv = |pso: &MetalPipeline, w: &MetalBuffer, y: &MetalBuffer, n: usize, ty: u32| {
            let mp = UMatVecParams { w_off: 0, ty, n: n as u32, k: k as u32, add_res: 0, scale: 1.0, softcap: 0.0 };
            enc.set_pipeline(pso);
            enc.set_buffer(w, 0, 0); enc.set_buffer(&bx, 0, 1); enc.set_buffer(y, 0, 2); enc.set_bytes(&mp, 3);
            enc.dispatch_threadgroups(MtlSize::new((n + 1) / 2, t_len, 1), MtlSize::new(32, 4, 1));
        };
        let run_ks4 = |w: &MetalBuffer, y: &MetalBuffer, n: usize| {
            let dp = UMmDhParams { w_off: 0, ty: 12, t_len: t_len as u32, n: n as u32, k: k as u32, add_res: 0, _pad: 0 };
            enc.set_pipeline(&pso_ks4);
            enc.set_buffer(w, 0, 0); enc.set_buffer(&bx, 0, 1); enc.set_buffer(y, 0, 2); enc.set_bytes(&dp, 3);
            enc.dispatch_threadgroups(MtlSize::new(n, 1, 1), MtlSize::new(32, 4, 1));
        };
        run_mv(&pso_mv6, &w_qkv6, &r_gdn_qkv, qkv_d, 14);
        run_mv(&pso_mv6, &w_z6, &r_gdn_z, z_d, 14);
        run_ks4(&w_ba4, &r_gdn_ba, ba_d);
        run_ks4(&w_q4, &r_aq, qkv_d);
        run_ks4(&w_k4, &r_ak, z_d);
        run_mv(&pso_mvbf, &w_qk_bf, &r_aqk, ba_d, 30);
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let check_rel = |a: &MetalBuffer, b: &MetalBuffer, n: usize, name: &str| {
            let sa = unsafe { a.as_slice::<f32>(n) };
            let sb = unsafe { b.as_slice::<f32>(n) };
            let err = sa.iter().zip(sb).map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1.0)).fold(0.0f32, f32::max);
            assert!(err < 1e-4, "{name} mismatch: {err}");
        };
        check_rel(&y_gdn_qkv, &r_gdn_qkv, t_len * qkv_d, "gdn_qkv6");
        check_rel(&y_gdn_z, &r_gdn_z, t_len * z_d, "gdn_z6");
        check_rel(&y_gdn_ba, &r_gdn_ba, t_len * ba_d, "gdn_ba4");
        check_rel(&y_aq, &r_aq, t_len * qkv_d, "attn_q4");
        check_rel(&y_ak, &r_ak, t_len * z_d, "attn_k4");
        check_rel(&y_av, &r_gdn_z, t_len * z_d, "attn_v6");
        check_rel(&y_aqk, &r_aqk, t_len * ba_d, "attn_qsa_k_bf16");

        // 2. Direct-F16 Prefill HC (u_hc_combine_norm_f16 + u_hc_gate_mean_f16) vs F32 reference!
        let hc_m = 4usize;
        let d_e = 256usize;
        let t_hc = 4usize;
        let nw: Vec<f32> = (0..(hc_m * d_e)).map(|i| 0.8 + 0.001 * (i as f32)).collect();
        let bout: Vec<f32> = (0..(t_hc * d_e)).map(|i| ((i as f32) * 0.17).sin() * 0.4).collect();
        let inj: Vec<f32> = (0..(t_hc * hc_m)).map(|i| ((i as f32) * 0.31).cos() * 0.5).collect();
        let res0: Vec<f32> = (0..(t_hc * hc_m * d_e)).map(|i| ((i as f32) * 0.09).sin() * 0.6).collect();
        let gate: Vec<f32> = (0..(t_hc * hc_m * d_e)).map(|i| ((i as f32) * 0.23).cos()).collect();

        let b_nw = device.new_buffer_from_slice(&nw).unwrap();
        let b_bo = device.new_buffer_from_slice(&bout).unwrap();
        let b_inj = device.new_buffer_from_slice(&inj).unwrap();
        let b_res_f32 = device.new_buffer_from_slice(&res0).unwrap();
        let b_res_f16 = device.new_buffer_from_slice(&res0).unwrap();
        let b_xn_f32 = device.new_buffer_shared(t_hc * hc_m * d_e * 4).unwrap();
        let b_xn_f16 = device.new_buffer_shared(t_hc * hc_m * d_e * 2).unwrap();
        let b_gate = device.new_buffer_from_slice(&gate).unwrap();
        let b_out_f32 = device.new_buffer_shared(t_hc * d_e * 4).unwrap();
        let b_out_f16 = device.new_buffer_shared(t_hc * d_e * 4).unwrap();
        let b_out_half = device.new_buffer_shared(t_hc * d_e * 2).unwrap();

        let pso_cn32 = device.new_pipeline(&lib, "u_hc_combine_norm").unwrap();
        let pso_cn16 = device.new_pipeline(&lib, "u_hc_combine_norm_f16").unwrap();
        let pso_gm32 = device.new_pipeline(&lib, "u_hc_gate_mean").unwrap();
        let pso_gm16 = device.new_pipeline(&lib, "u_hc_gate_mean_f16").unwrap();

        let cnp = UHcCombineNormParams {
            next_norm_off: 0, n_embd: d_e as u32, hc_mult: hc_m as u32, t_len: t_hc as u32, eps: 1e-6,
        };
        let gmp = UHcGateMeanParams {
            n_embd: d_e as u32, hc_mult: hc_m as u32, t_len: t_hc as u32, inv_hc: 0.25,
        };
        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        enc.set_pipeline(&pso_cn32);
        enc.set_buffer(&b_nw, 0, 0); enc.set_buffer(&b_bo, 0, 1); enc.set_buffer(&b_inj, 0, 2);
        enc.set_buffer(&b_res_f32, 0, 3); enc.set_buffer(&b_xn_f32, 0, 4); enc.set_bytes(&cnp, 5);
        enc.dispatch_threadgroups(MtlSize::new(hc_m, t_hc, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_cn16);
        enc.set_buffer(&b_nw, 0, 0); enc.set_buffer(&b_bo, 0, 1); enc.set_buffer(&b_inj, 0, 2);
        enc.set_buffer(&b_res_f16, 0, 3); enc.set_buffer(&b_xn_f16, 0, 4); enc.set_bytes(&cnp, 5);
        enc.dispatch_threadgroups(MtlSize::new(hc_m, t_hc, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_gm32);
        enc.set_buffer(&b_xn_f32, 0, 0); enc.set_buffer(&b_gate, 0, 1); enc.set_buffer(&b_out_f32, 0, 2); enc.set_bytes(&gmp, 3);
        enc.dispatch_threadgroups(MtlSize::new(((t_hc * d_e / 4) + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_gm16);
        enc.set_buffer(&b_xn_f16, 0, 0); enc.set_buffer(&b_gate, 0, 1); enc.set_buffer(&b_out_f16, 0, 2); enc.set_buffer(&b_out_half, 0, 3); enc.set_bytes(&gmp, 4);
        enc.dispatch_threadgroups(MtlSize::new(((t_hc * d_e / 4) + 255) / 256, 1, 1), MtlSize::new(256, 1, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let o32 = unsafe { b_out_f32.as_slice::<f32>(t_hc * d_e) };
        let o16 = unsafe { b_out_f16.as_slice::<f32>(t_hc * d_e) };
        let oh = unsafe { b_out_half.as_slice::<u16>(t_hc * d_e) };
        let max_hc_err = o32.iter().zip(o16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_half_err = o16.iter().zip(oh).map(|(a, &h)| (a - crate::quant::f16_to_f32(h)).abs()).fold(0.0f32, f32::max);
        assert!(max_hc_err < 2e-3, "Direct-F16 HC mismatch: {max_hc_err}");
        assert!(max_half_err < 2e-3, "Direct-F16 HC out_half mismatch: {max_half_err}");
    }

    #[test]
    fn test_loop6_fleet_kernels_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        let lib = device.compile_library(UNIVERSAL_MSL).expect("compile universal.metal");
        let queue = device.new_queue().expect("cmd queue");

        let mut rng: u64 = 0xfeed_face_cafe_beef;
        fn next_u8(r: &mut u64) -> u8 {
            *r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*r >> 56) as u8
        }
        let make_q8_0 = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 32;
            let mut v = vec![0u8; n_rows * nb * 34];
            for b in 0..(n_rows * nb) {
                let off = b * 34;
                v[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes()); // ~0.015625
                for j in 2..34 { v[off + j] = next_u8(rng); }
            }
            v
        };
        let make_q5k = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 256;
            let mut v = vec![0u8; n_rows * nb * 176];
            for b in 0..(n_rows * nb) {
                let off = b * 176;
                v[off..off + 2].copy_from_slice(&0x2800u16.to_le_bytes());
                v[off + 2..off + 4].copy_from_slice(&0x2400u16.to_le_bytes());
                for j in 4..176 { v[off + j] = next_u8(rng) & 0x3F; }
            }
            v
        };
        let make_q6k = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 256;
            let mut v = vec![0u8; n_rows * nb * 210];
            for b in 0..(n_rows * nb) {
                let off = b * 210;
                for j in 0..208 { v[off + j] = next_u8(rng) & 0x3F; }
                v[off + 208..off + 210].copy_from_slice(&0x2800u16.to_le_bytes());
            }
            v
        };

        // 1. QSA Split-KV Sparse Attention (u_qsa_sparse_split_256 + u_fdec_reduce_256) vs u_qsa_sparse_attn_f16!
        let n_head = 16usize;
        let n_head_kv = 2usize;
        let hd = 256usize;
        let q_stride = 512usize; // has_q_gate = 1
        let kpool = 64usize;
        let top_blocks = 8usize;
        let pos = 700usize;
        let kv_cap = 1024usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q_vec: Vec<f32> = (0..(n_head * q_stride)).map(|i| ((i as f32) * 0.07).sin() * 0.4).collect();
        let k_vec: Vec<u16> = (0..(kv_cap * n_head_kv * hd)).map(|i| crate::quant::f32_to_f16(((i as f32) * 0.03).cos() * 0.3)).collect();
        let v_vec: Vec<u16> = (0..(kv_cap * n_head_kv * hd)).map(|i| crate::quant::f32_to_f16(((i as f32) * 0.05).sin() * 0.3)).collect();
        let top_vec: Vec<u32> = vec![0, 2, 3, 5, 6, 7, 9, 10];
        let bq = device.new_buffer_from_slice(&q_vec).unwrap();
        let bk = device.new_buffer_from_slice(&k_vec).unwrap();
        let bv = device.new_buffer_from_slice(&v_vec).unwrap();
        let btop = device.new_buffer_from_slice(&top_vec).unwrap();
        let bpo = device.new_buffer_private(n_head * 16 * hd * 4).unwrap();
        let bpml = device.new_buffer_private(n_head * 16 * 2 * 4).unwrap();
        let bo_ref = device.new_buffer_shared(n_head * hd * 4).unwrap();
        let bo_new = device.new_buffer_shared(n_head * hd * 4).unwrap();

        let pso_qsa_ref = device.new_pipeline(&lib, "u_qsa_sparse_attn_f16").unwrap();
        let pso_qsa_sp = device.new_pipeline(&lib, "u_qsa_sparse_split_256").unwrap();
        let pso_qsa_red = device.new_pipeline(&lib, "u_fdec_reduce_256").unwrap();

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        let sap = UQsaSparseAttnParams {
            kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32, head_dim: hd as u32,
            q_head_stride: q_stride as u32, has_q_gate: 1, kv_cap: kv_cap as u32, pos_start: pos as u32,
            kpool: kpool as u32, top_blocks: top_blocks as u32, scale, _pad: 0,
        };
        enc.set_pipeline(&pso_qsa_ref);
        enc.set_buffer(&bq, 0, 0); enc.set_buffer(&bk, 0, 1); enc.set_buffer(&bv, 0, 2);
        enc.set_buffer(&btop, 0, 3); enc.set_buffer(&bo_ref, 0, 4); enc.set_bytes(&sap, 5);
        enc.dispatch_threadgroups(MtlSize::new(n_head, 1, 1), MtlSize::new(32, 4, 1));

        let ssp = UQsaSparseSplitParams {
            kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32,
            q_head_stride: q_stride as u32, has_q_gate: 1, pos: pos as u32, kpool: kpool as u32,
            top_blocks: top_blocks as u32, n_splits: 16, gqa_per_tg: 4, scale,
        };
        enc.set_pipeline(&pso_qsa_sp);
        enc.set_buffer(&bq, 0, 0); enc.set_buffer(&bk, 0, 1); enc.set_buffer(&bv, 0, 2);
        enc.set_buffer(&btop, 0, 3); enc.set_buffer(&bpo, 0, 4); enc.set_buffer(&bpml, 0, 5);
        enc.set_buffer(&bo_new, 0, 6); enc.set_bytes(&ssp, 7);
        enc.dispatch_threadgroups(MtlSize::new(4, 16, 1), MtlSize::new(32, 4, 1));

        let rp = UAttnSplitParams {
            kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32, head_dim: hd as u32,
            q_head_stride: q_stride as u32, has_q_gate: 1, kv_cap: kv_cap as u32, pos: pos as u32,
            is_swa: 0, n_swa: 0, n_splits: 16, scale, _pad: 4,
        };
        enc.set_pipeline(&pso_qsa_red);
        enc.set_buffer(&bq, 0, 0); enc.set_buffer(&bpo, 0, 1); enc.set_buffer(&bpml, 0, 2);
        enc.set_buffer(&bo_new, 0, 3); enc.set_bytes(&rp, 4);
        enc.dispatch_threadgroups(MtlSize::new(n_head / 4, 1, 1), MtlSize::new(32, 4, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let qsa_r = unsafe { bo_ref.as_slice::<f32>(n_head * hd) };
        let qsa_n = unsafe { bo_new.as_slice::<f32>(n_head * hd) };
        let max_qsa = qsa_r.iter().zip(qsa_n).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_qsa < 2e-3, "u_qsa_sparse_split_256 mismatch: {max_qsa}");

        // 2. u_router_topk_512_fast (softmax 512E k=10 & sigmoid+bias 160E k=16) vs u_router_topk!
        let lg512: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        let lg160: Vec<f32> = (0..160).map(|i| ((i as f32) * 0.29).cos() * 2.5).collect();
        let bias160: Vec<f32> = (0..160).map(|i| ((i as f32) * 0.13).sin() * 0.4).collect();
        let blg512 = device.new_buffer_from_slice(&lg512).unwrap();
        let blg160 = device.new_buffer_from_slice(&lg160).unwrap();
        let bbias = device.new_buffer_from_slice(&bias160).unwrap();
        let id512_r = device.new_buffer_shared(10 * 4).unwrap();
        let w512_r = device.new_buffer_shared(10 * 4).unwrap();
        let id512_n = device.new_buffer_shared(10 * 4).unwrap();
        let w512_n = device.new_buffer_shared(10 * 4).unwrap();
        let id160_r = device.new_buffer_shared(16 * 4).unwrap();
        let w160_r = device.new_buffer_shared(16 * 4).unwrap();
        let id160_n = device.new_buffer_shared(16 * 4).unwrap();
        let w160_n = device.new_buffer_shared(16 * 4).unwrap();

        let pso_rt_ref = device.new_pipeline(&lib, "u_router_topk").unwrap();
        let pso_rt_512 = device.new_pipeline(&lib, "u_router_topk_512_fast").unwrap();

        let p512 = URouterTopkParams { bias_off: 0, has_bias: 0, n_expert: 512, k_used: 10, gating_func: 0, norm_w: 1, w_scale: 1.0 };
        let p160 = URouterTopkParams { bias_off: 0, has_bias: 1, n_expert: 160, k_used: 16, gating_func: 1, norm_w: 1, w_scale: 3.66 };
        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        enc.set_pipeline(&pso_rt_ref);
        enc.set_buffer(&bbias, 0, 0); enc.set_buffer(&blg512, 0, 1); enc.set_buffer(&id512_r, 0, 2); enc.set_buffer(&w512_r, 0, 3); enc.set_bytes(&p512, 4);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));
        enc.set_pipeline(&pso_rt_512);
        enc.set_buffer(&bbias, 0, 0); enc.set_buffer(&blg512, 0, 1); enc.set_buffer(&id512_n, 0, 2); enc.set_buffer(&w512_n, 0, 3); enc.set_bytes(&p512, 4);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_rt_ref);
        enc.set_buffer(&bbias, 0, 0); enc.set_buffer(&blg160, 0, 1); enc.set_buffer(&id160_r, 0, 2); enc.set_buffer(&w160_r, 0, 3); enc.set_bytes(&p160, 4);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));
        enc.set_pipeline(&pso_rt_512);
        enc.set_buffer(&bbias, 0, 0); enc.set_buffer(&blg160, 0, 1); enc.set_buffer(&id160_n, 0, 2); enc.set_buffer(&w160_n, 0, 3); enc.set_bytes(&p160, 4);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        assert_eq!(unsafe { id512_r.as_slice::<u32>(10) }, unsafe { id512_n.as_slice::<u32>(10) }, "router 512 ids");
        assert_eq!(unsafe { id160_r.as_slice::<u32>(16) }, unsafe { id160_n.as_slice::<u32>(16) }, "router 160 sigmoid+bias ids");
        for i in 0..10 { assert!((unsafe { w512_r.as_slice::<f32>(10)[i] - w512_n.as_slice::<f32>(10)[i] }).abs() < 1e-6); }
        for i in 0..16 { assert!((unsafe { w160_r.as_slice::<f32>(16)[i] - w160_n.as_slice::<f32>(16)[i] }).abs() < 1e-5); }

        // 3. u_mm_t2_q8_0 & u_mm_ks_t2_q8_0 vs u_mv4sg_q8_0, plus Q5K/Q6K+Q8 T=2 dedup vs T=1 fused!
        let k_d = 512usize;
        let n_d = 64usize;
        let n_ff = 256usize;
        let n_exp = 32usize;
        let k_u = 8usize;
        let x2: Vec<f32> = (0..(2 * k_d)).map(|i| ((i as f32) * 0.17).sin() * 0.4).collect();
        let bx2 = device.new_buffer_from_slice(&x2).unwrap();
        let wq8 = device.new_buffer_from_slice(&make_q8_0(&mut rng, n_d, k_d)).unwrap();
        let y_q8_ref = device.new_buffer_shared(2 * n_d * 4).unwrap();
        let y_q8_1 = device.new_buffer_shared(2 * n_d * 4).unwrap();
        let y_q8_ks = device.new_buffer_shared(2 * n_d * 4).unwrap();

        let wg5 = device.new_buffer_from_slice(&make_q5k(&mut rng, n_exp * n_ff, k_d)).unwrap();
        let wu5 = device.new_buffer_from_slice(&make_q5k(&mut rng, n_exp * n_ff, k_d)).unwrap();
        let wd6 = device.new_buffer_from_slice(&make_q6k(&mut rng, n_exp * k_d, n_ff)).unwrap();
        let wsg8 = device.new_buffer_from_slice(&make_q8_0(&mut rng, n_ff, k_d)).unwrap();
        let wsu8 = device.new_buffer_from_slice(&make_q8_0(&mut rng, n_ff, k_d)).unwrap();
        let wsd8 = device.new_buffer_from_slice(&make_q8_0(&mut rng, k_d, n_ff)).unwrap();
        let rlg2: Vec<f32> = (0..(2 * n_exp)).map(|i| ((i as f32) * 0.23).sin() * 2.0).collect();
        let brlg2 = device.new_buffer_from_slice(&rlg2).unwrap();
        let bsg2 = device.new_buffer_from_slice(&[0.65f32, 0.35f32]).unwrap();
        let bids2 = device.new_buffer_shared(2 * k_u * 4).unwrap();
        let bws2 = device.new_buffer_shared(2 * k_u * 4).unwrap();
        let bplan2 = device.new_buffer_shared(512).unwrap();
        let hm_a = device.new_buffer_shared(2 * k_u * n_ff * 4).unwrap();
        let hs_a = device.new_buffer_shared(2 * n_ff * 4).unwrap();
        let hm_b = device.new_buffer_shared(2 * k_u * n_ff * 4).unwrap();
        let hs_b = device.new_buffer_shared(2 * n_ff * 4).unwrap();
        let ym_a = device.new_buffer_shared(2 * k_d * 4).unwrap();
        let ym_b = device.new_buffer_shared(2 * k_d * 4).unwrap();

        let pso_mv8 = device.new_pipeline(&lib, "u_mv4sg_q8_0").unwrap();
        let pso_mm8 = device.new_pipeline(&lib, "u_mm_t2_q8_0").unwrap();
        let pso_ks8 = device.new_pipeline(&lib, "u_mm_ks_t2_q8_0").unwrap();
        let pso_ded = device.new_pipeline(&lib, "u_router_topk_t2_dedup").unwrap();
        let pso_gu_a = device.new_pipeline(&lib, "u_moe_gu_shexp_q5k_q8").unwrap();
        let pso_gu_b = device.new_pipeline(&lib, "u_moe_gu_shexp_t2_q5k_q8").unwrap();
        let pso_dn_a = device.new_pipeline(&lib, "u_moe_down_shexp_q6k_q8").unwrap();
        let pso_dn_b = device.new_pipeline(&lib, "u_moe_down_shexp_t2_q6k_q8").unwrap();

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        let mp8 = UMatVecParams { w_off: 0, ty: 8, n: n_d as u32, k: k_d as u32, add_res: 0, scale: 1.0, softcap: 0.0 };
        enc.set_pipeline(&pso_mv8);
        enc.set_buffer(&wq8, 0, 0); enc.set_buffer(&bx2, 0, 1); enc.set_buffer(&y_q8_ref, 0, 2); enc.set_bytes(&mp8, 3);
        enc.dispatch_threadgroups(MtlSize::new((n_d + 1) / 2, 2, 1), MtlSize::new(32, 4, 1));
        let dmp8 = UMmDhParams { w_off: 0, ty: 8, t_len: 2, n: n_d as u32, k: k_d as u32, add_res: 0, _pad: 0 };
        enc.set_pipeline(&pso_mm8);
        enc.set_buffer(&wq8, 0, 0); enc.set_buffer(&bx2, 0, 1); enc.set_buffer(&y_q8_1, 0, 2); enc.set_bytes(&dmp8, 3);
        enc.dispatch_threadgroups(MtlSize::new((n_d + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
        enc.set_pipeline(&pso_ks8);
        enc.set_buffer(&wq8, 0, 0); enc.set_buffer(&bx2, 0, 1); enc.set_buffer(&y_q8_ks, 0, 2); enc.set_bytes(&dmp8, 3);
        enc.dispatch_threadgroups(MtlSize::new(n_d, 1, 1), MtlSize::new(32, 4, 1));

        let rfp = URouterTopkFastParams { n_expert: n_exp as u32, k_used: k_u as u32, norm_w: 1, w_scale: 1.0 };
        enc.set_pipeline(&pso_ded);
        enc.set_buffer(&brlg2, 0, 0); enc.set_buffer(&bids2, 0, 1); enc.set_buffer(&bws2, 0, 2); enc.set_buffer(&bplan2, 0, 3); enc.set_bytes(&rfp, 4);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

        let gp = UMoeGuShexpParams { gate_off: 0, up_off: 0, sg_off: 0, su_off: 0, k: k_d as u32, n_ff: n_ff as u32, k_used: k_u as u32, is_fused: 0 };
        enc.set_pipeline(&pso_gu_a);
        enc.set_buffer(&wg5, 0, 0); enc.set_buffer(&wu5, 0, 1); enc.set_buffer(&wsg8, 0, 2); enc.set_buffer(&wsu8, 0, 3);
        enc.set_buffer(&bx2, 0, 4); enc.set_buffer(&bids2, 0, 5); enc.set_buffer(&hm_a, 0, 6); enc.set_buffer(&hs_a, 0, 7); enc.set_bytes(&gp, 8);
        enc.dispatch_threadgroups(MtlSize::new((n_ff + 3) / 4, k_u + 1, 2), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_gu_b);
        enc.set_buffer(&wg5, 0, 0); enc.set_buffer(&wu5, 0, 1); enc.set_buffer(&wsg8, 0, 2); enc.set_buffer(&wsu8, 0, 3);
        enc.set_buffer(&bx2, 0, 4); enc.set_buffer(&bplan2, 0, 5); enc.set_buffer(&hm_b, 0, 6); enc.set_buffer(&hs_b, 0, 7); enc.set_bytes(&gp, 8);
        enc.dispatch_threadgroups(MtlSize::new((n_ff + 3) / 4, 17, 1), MtlSize::new(32, 4, 1));

        let dp = UMoeDownShexpParams { down_off: 0, sdown_off: 0, n: k_d as u32, k: n_ff as u32, k_used: k_u as u32, add_res: 2 };
        enc.set_pipeline(&pso_dn_a);
        enc.set_buffer(&wd6, 0, 0); enc.set_buffer(&wsd8, 0, 1); enc.set_buffer(&hm_a, 0, 2); enc.set_buffer(&hs_a, 0, 3);
        enc.set_buffer(&bids2, 0, 4); enc.set_buffer(&bws2, 0, 5); enc.set_buffer(&bsg2, 0, 6); enc.set_buffer(&ym_a, 0, 7); enc.set_bytes(&dp, 8);
        enc.dispatch_threadgroups(MtlSize::new((k_d + 3) / 4, 2, 1), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_dn_b);
        enc.set_buffer(&wd6, 0, 0); enc.set_buffer(&wsd8, 0, 1); enc.set_buffer(&hm_b, 0, 2); enc.set_buffer(&hs_b, 0, 3);
        enc.set_buffer(&bplan2, 0, 4); enc.set_buffer(&bsg2, 0, 5); enc.set_buffer(&ym_b, 0, 6); enc.set_bytes(&dp, 7);
        enc.dispatch_threadgroups(MtlSize::new((k_d + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let check = |a: &MetalBuffer, b: &MetalBuffer, n: usize, label: &str| {
            let sa = unsafe { a.as_slice::<f32>(n) };
            let sb = unsafe { b.as_slice::<f32>(n) };
            let e = sa.iter().zip(sb).map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1.0)).fold(0.0f32, f32::max);
            assert!(e < 1e-4, "{label} mismatch: {e}");
        };
        check(&y_q8_ref, &y_q8_1, 2 * n_d, "u_mm_t2_q8_0");
        check(&y_q8_ref, &y_q8_ks, 2 * n_d, "u_mm_ks_t2_q8_0");
        check(&hm_a, &hm_b, 2 * k_u * n_ff, "u_moe_gu_shexp_t2_q5k_q8");
        check(&hs_a, &hs_b, 2 * n_ff, "u_moe_gu_shexp_t2_q5k_q8_shexp");
        check(&ym_a, &ym_b, 2 * k_d, "u_moe_down_shexp_t2_q6k_q8");
    }

    #[test]
    fn test_loop7_speed_kernels_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        let lib = device.compile_library(UNIVERSAL_MSL).expect("compile universal.metal");
        let queue = device.new_queue().expect("cmd queue");

        let mut rng: u64 = 0x7007_cafe_1234_abcd;
        fn next_u8(r: &mut u64) -> u8 {
            *r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*r >> 56) as u8
        }
        let make_q8_0 = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 32;
            let mut v = vec![0u8; n_rows * nb * 34];
            for b in 0..(n_rows * nb) {
                let off = b * 34;
                v[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes());
                for j in 2..34 { v[off + j] = next_u8(rng); }
            }
            v
        };
        let make_q4_0 = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 32;
            let mut v = vec![0u8; n_rows * nb * 18];
            for b in 0..(n_rows * nb) {
                let off = b * 18;
                v[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
                for j in 2..18 { v[off + j] = next_u8(rng); }
            }
            v
        };
        let make_q4k = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 256;
            let mut v = vec![0u8; n_rows * nb * 144];
            for b in 0..(n_rows * nb) {
                let off = b * 144;
                v[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
                v[off + 2..off + 4].copy_from_slice(&0x2800u16.to_le_bytes());
                for j in 4..144 { v[off + j] = next_u8(rng) & 0x3F; }
            }
            v
        };
        let make_q5k = |rng: &mut u64, n_rows: usize, k_cols: usize| -> Vec<u8> {
            let nb = k_cols / 256;
            let mut v = vec![0u8; n_rows * nb * 176];
            for b in 0..(n_rows * nb) {
                let off = b * 176;
                v[off..off + 2].copy_from_slice(&0x2800u16.to_le_bytes());
                v[off + 2..off + 4].copy_from_slice(&0x2400u16.to_le_bytes());
                for j in 4..176 { v[off + j] = next_u8(rng) & 0x3F; }
            }
            v
        };
        let check_rel = |a: &MetalBuffer, b: &MetalBuffer, n: usize, tol: f32, label: &str| {
            let sa = unsafe { a.as_slice::<f32>(n) };
            let sb = unsafe { b.as_slice::<f32>(n) };
            let err = sa
                .iter()
                .zip(sb)
                .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1.0))
                .fold(0.0f32, f32::max);
            assert!(err < tol, "{label} mismatch: {err}");
        };

        // 1. u_gdn_qkvzba_split_t2_q8_0 & u_gdn_qkvzba_t1_q8_q5k vs u_mv4sg references!
        let k = 512usize;
        let qkv_d = 64usize;
        let z_d = 32usize;
        let nv = 16usize;
        let ba_d = 2 * nv;
        let x2: Vec<f32> = (0..(2 * k)).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
        let bx2 = device.new_buffer_from_slice(&x2).unwrap();
        let w_qkv = device.new_buffer_from_slice(&make_q8_0(&mut rng, qkv_d, k)).unwrap();
        let w_z = device.new_buffer_from_slice(&make_q8_0(&mut rng, z_d, k)).unwrap();
        let w_b = device.new_buffer_from_slice(&make_q8_0(&mut rng, nv, k)).unwrap();
        let w_a = device.new_buffer_from_slice(&make_q8_0(&mut rng, nv, k)).unwrap();
        let w_ba5 = device.new_buffer_from_slice(&make_q5k(&mut rng, ba_d, k)).unwrap();

        let y_qkv = device.new_buffer_shared(2 * qkv_d * 4).unwrap();
        let y_z = device.new_buffer_shared(2 * z_d * 4).unwrap();
        let y_ba = device.new_buffer_shared(2 * ba_d * 4).unwrap();
        let r_qkv = device.new_buffer_shared(2 * qkv_d * 4).unwrap();
        let r_z = device.new_buffer_shared(2 * z_d * 4).unwrap();
        let r_b = device.new_buffer_shared(2 * nv * 4).unwrap();
        let r_a = device.new_buffer_shared(2 * nv * 4).unwrap();

        let y1_qkv = device.new_buffer_shared(qkv_d * 4).unwrap();
        let y1_z = device.new_buffer_shared(z_d * 4).unwrap();
        let y1_ba5 = device.new_buffer_shared(ba_d * 4).unwrap();
        let r1_ba5 = device.new_buffer_shared(ba_d * 4).unwrap();

        let pso_mv8 = device.new_pipeline(&lib, "u_mv4sg_q8_0").unwrap();
        let pso_mv5 = device.new_pipeline(&lib, "u_mv4sg_q5_k").unwrap();
        let pso_gsp2 = device.new_pipeline(&lib, "u_gdn_qkvzba_split_t2_q8_0").unwrap();
        let pso_gq85 = device.new_pipeline(&lib, "u_gdn_qkvzba_t1_q8_q5k").unwrap();

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        let gp_sp = UGdnQkvZBaSplitParams {
            wqkv_off: 0, wgate_off: 0, wbeta_off: 0, walpha_off: 0,
            qkv_dim: qkv_d as u32, z_dim: z_d as u32, num_v_heads: nv as u32, k: k as u32,
        };
        enc.set_pipeline(&pso_gsp2);
        enc.set_buffer(&w_qkv, 0, 0); enc.set_buffer(&w_z, 0, 1); enc.set_buffer(&w_b, 0, 2); enc.set_buffer(&w_a, 0, 3);
        enc.set_buffer(&bx2, 0, 4); enc.set_buffer(&y_qkv, 0, 5); enc.set_buffer(&y_z, 0, 6); enc.set_buffer(&y_ba, 0, 7);
        enc.set_bytes(&gp_sp, 8);
        enc.dispatch_threadgroups(MtlSize::new((qkv_d + z_d + ba_d + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));

        let gp_5 = UGdnQkvZBaParams {
            wqkv_off: 0, wgate_off: 0, wba_off: 0,
            qkv_dim: qkv_d as u32, z_dim: z_d as u32, ba_dim: ba_d as u32, k: k as u32, _pad: 0,
        };
        enc.set_pipeline(&pso_gq85);
        enc.set_buffer(&w_qkv, 0, 0); enc.set_buffer(&w_z, 0, 1); enc.set_buffer(&w_ba5, 0, 2);
        enc.set_buffer(&bx2, 0, 3); enc.set_buffer(&y1_qkv, 0, 4); enc.set_buffer(&y1_z, 0, 5); enc.set_buffer(&y1_ba5, 0, 6);
        enc.set_bytes(&gp_5, 7);
        enc.dispatch_threadgroups(MtlSize::new((qkv_d + z_d + ba_d + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));

        let run_mv = |pso: &MetalPipeline, w: &MetalBuffer, y: &MetalBuffer, n: usize, ty: u32, tl: usize| {
            let mp = UMatVecParams { w_off: 0, ty, n: n as u32, k: k as u32, add_res: 0, scale: 1.0, softcap: 0.0 };
            enc.set_pipeline(pso);
            enc.set_buffer(w, 0, 0); enc.set_buffer(&bx2, 0, 1); enc.set_buffer(y, 0, 2); enc.set_bytes(&mp, 3);
            enc.dispatch_threadgroups(MtlSize::new((n + 1) / 2, tl, 1), MtlSize::new(32, 4, 1));
        };
        run_mv(&pso_mv8, &w_qkv, &r_qkv, qkv_d, 8, 2);
        run_mv(&pso_mv8, &w_z, &r_z, z_d, 8, 2);
        run_mv(&pso_mv8, &w_b, &r_b, nv, 8, 2);
        run_mv(&pso_mv8, &w_a, &r_a, nv, 8, 2);
        run_mv(&pso_mv5, &w_ba5, &r1_ba5, ba_d, 13, 1);
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        check_rel(&y_qkv, &r_qkv, 2 * qkv_d, 2e-3, "gdn_split_qkv");
        check_rel(&y_z, &r_z, 2 * z_d, 2e-3, "gdn_split_z");
        let s_ba = unsafe { y_ba.as_slice::<f32>(2 * ba_d) };
        let s_rb = unsafe { r_b.as_slice::<f32>(2 * nv) };
        let s_ra = unsafe { r_a.as_slice::<f32>(2 * nv) };
        for t in 0..2 {
            for h in 0..nv {
                assert!((s_ba[t * ba_d + h] - s_rb[t * nv + h]).abs() < 2e-3, "gdn_split_beta mismatch");
                assert!((s_ba[t * ba_d + nv + h] - s_ra[t * nv + h]).abs() < 2e-3, "gdn_split_alpha mismatch");
            }
        }
        check_rel(&y1_qkv, &r_qkv, qkv_d, 2e-3, "gdn_q8_q5k_qkv");
        check_rel(&y1_z, &r_z, z_d, 2e-3, "gdn_q8_q5k_z");
        check_rel(&y1_ba5, &r1_ba5, ba_d, 2e-3, "gdn_q8_q5k_ba");

        // 2. u_gdn_4sg_ba with ba_mode=0 (interleaved Qwen3-Coder-Next) vs u_gdn_beta_gate + u_gdn_step!
        let hk = 2usize;
        let hv = 4usize;
        let sv = 128usize;
        let gqkv_d = (2 * hk + hv) * sv;
        let w_norm: Vec<f32> = (0..sv).map(|i| 0.8 + 0.002 * (i as f32)).collect();
        let w_dt: Vec<f32> = (0..hv).map(|i| -0.4 + 0.15 * (i as f32)).collect();
        let w_am: Vec<f32> = (0..hv).map(|i| -0.5 - 0.1 * (i as f32)).collect();
        let qkv_s: Vec<f32> = (0..gqkv_d).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let ba_m0: Vec<f32> = (0..(2 * hv)).map(|i| ((i as f32) * 0.41).cos() * 0.5).collect();
        let z_s: Vec<f32> = (0..(hv * sv)).map(|i| ((i as f32) * 0.17).sin()).collect();
        let ssm0: Vec<f32> = (0..(hv * sv * sv)).map(|i| ((i as f32) * 0.011).sin() * 0.1).collect();
        let bw_n = device.new_buffer_from_slice(&w_norm).unwrap();
        let bw_dt = device.new_buffer_from_slice(&w_dt).unwrap();
        let bw_a = device.new_buffer_from_slice(&w_am).unwrap();
        let b_qkv = device.new_buffer_from_slice(&qkv_s).unwrap();
        let b_bam0 = device.new_buffer_from_slice(&ba_m0).unwrap();
        let b_z = device.new_buffer_from_slice(&z_s).unwrap();
        let b_beta = device.new_buffer_shared(hv * 4).unwrap();
        let b_gate = device.new_buffer_shared(hv * 4).unwrap();
        let b_s_ref = device.new_buffer_from_slice(&ssm0).unwrap();
        let b_s_new = device.new_buffer_from_slice(&ssm0).unwrap();
        let b_o_ref = device.new_buffer_shared(hv * sv * 4).unwrap();
        let b_o_new = device.new_buffer_shared(hv * sv * 4).unwrap();

        let pso_bg = device.new_pipeline(&lib, "u_gdn_beta_gate").unwrap();
        let pso_gs = device.new_pipeline(&lib, "u_gdn_step").unwrap();
        let pso_g4 = device.new_pipeline(&lib, "u_gdn_4sg_ba").unwrap();
        let pso_gon = device.new_pipeline(&lib, "u_gdn_out_norm").unwrap();

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        let bgp = UGdnBetaGateParams {
            dt_bias_off: 0, ssm_a_off: 0, num_k_heads: hk as u32, num_v_heads: hv as u32, t_len: 1, mode: 0,
        };
        enc.set_pipeline(&pso_bg);
        enc.set_buffer(&bw_dt, 0, 0); enc.set_buffer(&b_bam0, 0, 1); enc.set_buffer(&b_bam0, 0, 2);
        enc.set_buffer(&b_beta, 0, 3); enc.set_buffer(&b_gate, 0, 4); enc.set_bytes(&bgp, 5); enc.set_buffer(&bw_a, 0, 6);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(64, 1, 1));

        let gsp = UGdnStepParams {
            ssm_norm_off: 0, state_off: 0, num_k_heads: hk as u32, num_v_heads: hv as u32,
            s_v: sv as u32, t_len: 1, head_map_mode: 0, eps: 1e-6,
        };
        enc.set_pipeline(&pso_gs);
        enc.set_buffer(&bw_n, 0, 0); enc.set_buffer(&b_qkv, 0, 1); enc.set_buffer(&b_beta, 0, 2);
        enc.set_buffer(&b_gate, 0, 3); enc.set_buffer(&b_z, 0, 4); enc.set_buffer(&b_s_ref, 0, 5);
        enc.set_buffer(&b_o_ref, 0, 6); enc.set_bytes(&gsp, 7);
        enc.dispatch_threadgroups(MtlSize::new(hv, 1, 1), MtlSize::new(sv * 2, 1, 1));

        let bp4 = UGdn4SgBaParams {
            dt_bias_off: 0, ssm_a_off: 0, state_off: 0, snap_stride: 0,
            num_k_heads: hk as u32, num_v_heads: hv as u32, t_len: 1, head_map_mode: 0, eps: 1e-6, ba_mode: 0,
        };
        enc.set_pipeline(&pso_g4);
        enc.set_buffer(&bw_dt, 0, 0); enc.set_buffer(&bw_a, 0, 1); enc.set_buffer(&b_qkv, 0, 2);
        enc.set_buffer(&b_bam0, 0, 3); enc.set_buffer(&b_s_new, 0, 4); enc.set_buffer(&b_o_new, 0, 5);
        enc.set_bytes(&bp4, 6); enc.set_buffer(&b_s_new, 0, 7);
        enc.dispatch_threadgroups(MtlSize::new(hv, 4, 1), MtlSize::new(32, 4, 1));

        enc.set_pipeline(&pso_gon);
        enc.set_buffer(&bw_n, 0, 0); enc.set_buffer(&b_z, 0, 1); enc.set_buffer(&b_o_new, 0, 2); enc.set_bytes(&gsp, 3);
        enc.dispatch_threadgroups(MtlSize::new(hv, 1, 1), MtlSize::new(128, 1, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();
        check_rel(&b_o_ref, &b_o_new, hv * sv, 2e-4, "gdn_4sg_ba_mode0_out");
        check_rel(&b_s_ref, &b_s_new, hv * sv * sv, 2e-4, "gdn_4sg_ba_mode0_state");

        // 3. 2-SG half4 MoE kernels (u_moe_gu_shexp_q8_0_h, u_moe_down_shexp_q8_0_2sg, u_moe_down_2sg_q4_0, u_moe_down_2sg_q4_k)!
        let n_e = 16usize;
        let k_u = 8usize;
        let n_m = 64usize;
        let k_m = 256usize;
        let wg8 = device.new_buffer_from_slice(&make_q8_0(&mut rng, n_e * k_m, k)).unwrap();
        let wu8 = device.new_buffer_from_slice(&make_q8_0(&mut rng, n_e * k_m, k)).unwrap();
        let wsg8 = device.new_buffer_from_slice(&make_q8_0(&mut rng, k_m, k)).unwrap();
        let wsu8 = device.new_buffer_from_slice(&make_q8_0(&mut rng, k_m, k)).unwrap();
        let wd8 = device.new_buffer_from_slice(&make_q8_0(&mut rng, n_e * n_m, k_m)).unwrap();
        let wsd8 = device.new_buffer_from_slice(&make_q8_0(&mut rng, n_m, k_m)).unwrap();
        let wd40 = device.new_buffer_from_slice(&make_q4_0(&mut rng, n_e * n_m, k_m)).unwrap();
        let wd4k = device.new_buffer_from_slice(&make_q4k(&mut rng, n_e * n_m, k_m)).unwrap();
        let eids: Vec<u32> = vec![1, 3, 5, 7, 9, 11, 13, 15];
        let ews: Vec<f32> = vec![0.2, 0.15, 0.12, 0.13, 0.1, 0.1, 0.1, 0.1];
        let esc: Vec<f32> = (0..n_e).map(|i| 0.8 + 0.02 * (i as f32)).collect();
        let b_eids = device.new_buffer_from_slice(&eids).unwrap();
        let b_ews = device.new_buffer_from_slice(&ews).unwrap();
        let b_esc = device.new_buffer_from_slice(&esc).unwrap();
        let b_sg = device.new_buffer_from_slice(&[0.7f32]).unwrap();
        let hm_r = device.new_buffer_shared(k_u * k_m * 4).unwrap();
        let hs_r = device.new_buffer_shared(k_m * 4).unwrap();
        let hm_n = device.new_buffer_shared(k_u * k_m * 4).unwrap();
        let hs_n = device.new_buffer_shared(k_m * 4).unwrap();
        let y8_r = device.new_buffer_shared(n_m * 4).unwrap();
        let y8_n = device.new_buffer_shared(n_m * 4).unwrap();
        let y40_r = device.new_buffer_shared(n_m * 4).unwrap();
        let y40_n = device.new_buffer_shared(n_m * 4).unwrap();
        let y4k_r = device.new_buffer_shared(n_m * 4).unwrap();
        let y4k_n = device.new_buffer_shared(n_m * 4).unwrap();

        let pso_gu8_r = device.new_pipeline(&lib, "u_moe_gu_shexp_q8_0").unwrap();
        let pso_gu8_h = device.new_pipeline(&lib, "u_moe_gu_shexp_q8_0_h").unwrap();
        let pso_dn8_r = device.new_pipeline(&lib, "u_moe_down_shexp_q8_0").unwrap();
        let pso_dn8_2 = device.new_pipeline(&lib, "u_moe_down_shexp_q8_0_2sg").unwrap();
        let pso_dn40_r = device.new_pipeline(&lib, "u_moe_down_q4_0").unwrap();
        let pso_dn40_2 = device.new_pipeline(&lib, "u_moe_down_2sg_q4_0").unwrap();
        let pso_dn4k_r = device.new_pipeline(&lib, "u_moe_down_q4_k").unwrap();
        let pso_dn4k_2 = device.new_pipeline(&lib, "u_moe_down_2sg_q4_k").unwrap();

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        let mgp = UMoeGuShexpParams {
            gate_off: 0, up_off: 0, sg_off: 0, su_off: 0,
            k: k as u32, n_ff: k_m as u32, k_used: k_u as u32, is_fused: 0,
        };
        enc.set_pipeline(&pso_gu8_r);
        enc.set_buffer(&wg8, 0, 0); enc.set_buffer(&wu8, 0, 1); enc.set_buffer(&wsg8, 0, 2); enc.set_buffer(&wsu8, 0, 3);
        enc.set_buffer(&bx2, 0, 4); enc.set_buffer(&b_eids, 0, 5); enc.set_buffer(&hm_r, 0, 6); enc.set_buffer(&hs_r, 0, 7);
        enc.set_bytes(&mgp, 8);
        enc.dispatch_threadgroups(MtlSize::new(k_m / 4, k_u + 1, 1), MtlSize::new(32, 4, 1));
        enc.set_pipeline(&pso_gu8_h);
        enc.set_buffer(&wg8, 0, 0); enc.set_buffer(&wu8, 0, 1); enc.set_buffer(&wsg8, 0, 2); enc.set_buffer(&wsu8, 0, 3);
        enc.set_buffer(&bx2, 0, 4); enc.set_buffer(&b_eids, 0, 5); enc.set_buffer(&hm_n, 0, 6); enc.set_buffer(&hs_n, 0, 7);
        enc.set_bytes(&mgp, 8);
        enc.dispatch_threadgroups(MtlSize::new(k_m / 4, k_u + 1, 1), MtlSize::new(32, 4, 1));

        let mdp8 = UMoeDownShexpParams {
            down_off: 0, sdown_off: 0, n: n_m as u32, k: k_m as u32, k_used: k_u as u32, add_res: 2,
        };
        enc.set_pipeline(&pso_dn8_r);
        enc.set_buffer(&wd8, 0, 0); enc.set_buffer(&wsd8, 0, 1); enc.set_buffer(&hm_r, 0, 2); enc.set_buffer(&hs_r, 0, 3);
        enc.set_buffer(&b_eids, 0, 4); enc.set_buffer(&b_ews, 0, 5); enc.set_buffer(&b_sg, 0, 6); enc.set_buffer(&y8_r, 0, 7);
        enc.set_bytes(&mdp8, 8);
        enc.dispatch_threadgroups(MtlSize::new(n_m / 4, 1, 1), MtlSize::new(32, 4, 1));
        enc.set_pipeline(&pso_dn8_2);
        enc.set_buffer(&wd8, 0, 0); enc.set_buffer(&wsd8, 0, 1); enc.set_buffer(&hm_r, 0, 2); enc.set_buffer(&hs_r, 0, 3);
        enc.set_buffer(&b_eids, 0, 4); enc.set_buffer(&b_ews, 0, 5); enc.set_buffer(&b_sg, 0, 6); enc.set_buffer(&y8_n, 0, 7);
        enc.set_bytes(&mdp8, 8);
        enc.dispatch_threadgroups(MtlSize::new(n_m / 2, 1, 1), MtlSize::new(32, 4, 1));

        let mdp40 = UMoeDownParams { down_off: 0, scale_off: 0, ty: 2, n: n_m as u32, k: k_m as u32, k_used: k_u as u32, has_scale: 1, add_res: 0 };
        enc.set_pipeline(&pso_dn40_r);
        enc.set_buffer(&wd40, 0, 0); enc.set_buffer(&b_esc, 0, 1); enc.set_buffer(&hm_r, 0, 2);
        enc.set_buffer(&b_eids, 0, 3); enc.set_buffer(&b_ews, 0, 4); enc.set_buffer(&y40_r, 0, 5); enc.set_bytes(&mdp40, 6);
        enc.dispatch_threadgroups(MtlSize::new(n_m / 4, 1, 1), MtlSize::new(32, 4, 1));
        enc.set_pipeline(&pso_dn40_2);
        enc.set_buffer(&wd40, 0, 0); enc.set_buffer(&b_esc, 0, 1); enc.set_buffer(&hm_r, 0, 2);
        enc.set_buffer(&b_eids, 0, 3); enc.set_buffer(&b_ews, 0, 4); enc.set_buffer(&y40_n, 0, 5); enc.set_bytes(&mdp40, 6);
        enc.dispatch_threadgroups(MtlSize::new(n_m / 2, 1, 1), MtlSize::new(32, 4, 1));

        let mdp4k = UMoeDownParams { down_off: 0, scale_off: 0, ty: 12, n: n_m as u32, k: k_m as u32, k_used: k_u as u32, has_scale: 0, add_res: 0 };
        enc.set_pipeline(&pso_dn4k_r);
        enc.set_buffer(&wd4k, 0, 0); enc.set_buffer(&b_esc, 0, 1); enc.set_buffer(&hm_r, 0, 2);
        enc.set_buffer(&b_eids, 0, 3); enc.set_buffer(&b_ews, 0, 4); enc.set_buffer(&y4k_r, 0, 5); enc.set_bytes(&mdp4k, 6);
        enc.dispatch_threadgroups(MtlSize::new(n_m / 4, 1, 1), MtlSize::new(32, 4, 1));
        enc.set_pipeline(&pso_dn4k_2);
        enc.set_buffer(&wd4k, 0, 0); enc.set_buffer(&b_esc, 0, 1); enc.set_buffer(&hm_r, 0, 2);
        enc.set_buffer(&b_eids, 0, 3); enc.set_buffer(&b_ews, 0, 4); enc.set_buffer(&y4k_n, 0, 5); enc.set_bytes(&mdp4k, 6);
        enc.dispatch_threadgroups(MtlSize::new(n_m / 2, 1, 1), MtlSize::new(32, 4, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        check_rel(&hm_r, &hm_n, k_u * k_m, 2e-3, "u_moe_gu_shexp_q8_0_h");
        check_rel(&hs_r, &hs_n, k_m, 2e-3, "u_moe_gu_shexp_q8_0_h_shexp");
        check_rel(&y8_r, &y8_n, n_m, 2e-3, "u_moe_down_shexp_q8_0_2sg");
        check_rel(&y40_r, &y40_n, n_m, 2e-3, "u_moe_down_2sg_q4_0");
        check_rel(&y4k_r, &y4k_n, n_m, 1e-5, "u_moe_down_2sg_q4_k");

        // 4. u_qsa_dedup_t2 + u_qsa_sparse_split_t2_256 vs exact per-token u_qsa_sparse_attn_f16
        //    at BOTH normal pos (700) AND exact block-boundary pos (638: n_full0=9, n_full1=10)!
        let n_head = 16usize;
        let n_head_kv = 2usize;
        let hd = 256usize;
        let q_stride = 512usize;
        let kpool = 64usize;
        let top_blocks = 8usize;
        let kv_cap = 1024usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q2_vec: Vec<f32> = (0..(2 * n_head * q_stride)).map(|i| ((i as f32) * 0.07).sin() * 0.4).collect();
        let k_vec: Vec<u16> = (0..(kv_cap * n_head_kv * hd)).map(|i| crate::quant::f32_to_f16(((i as f32) * 0.03).cos() * 0.3)).collect();
        let v_vec: Vec<u16> = (0..(kv_cap * n_head_kv * hd)).map(|i| crate::quant::f32_to_f16(((i as f32) * 0.05).sin() * 0.3)).collect();
        let top2_vec: Vec<u32> = vec![
            0, 1, 2, 3, 5, 6, 7, 8, // t=0 (blocks < 9)
            0, 2, 3, 4, 5, 6, 8, 9, // t=1 (overlaps 6/8 + adds newly completed block 9!)
        ];
        let bq2 = device.new_buffer_from_slice(&q2_vec).unwrap();
        let bk = device.new_buffer_from_slice(&k_vec).unwrap();
        let bv = device.new_buffer_from_slice(&v_vec).unwrap();
        let btop2 = device.new_buffer_from_slice(&top2_vec).unwrap();
        let bplan = device.new_buffer_private(1040).unwrap();
        let bpo2 = device.new_buffer_private(2 * n_head * 16 * hd * 4).unwrap();
        let bpml2 = device.new_buffer_private(2 * n_head * 16 * 2 * 4).unwrap();
        let bo_ref = device.new_buffer_shared(2 * n_head * hd * 4).unwrap();
        let bo_new = device.new_buffer_shared(2 * n_head * hd * 4).unwrap();

        let pso_qsa_ref = device.new_pipeline(&lib, "u_qsa_sparse_attn_f16").unwrap();
        let pso_ded = device.new_pipeline(&lib, "u_qsa_dedup_t2").unwrap();
        let pso_sp2 = device.new_pipeline(&lib, "u_qsa_sparse_split_t2_256").unwrap();
        let pso_red = device.new_pipeline(&lib, "u_fdec_reduce_256").unwrap();

        for &pos0 in &[700usize, 638usize] {
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            let sap = UQsaSparseAttnParams {
                kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32, head_dim: hd as u32,
                q_head_stride: q_stride as u32, has_q_gate: 1, kv_cap: kv_cap as u32, pos_start: pos0 as u32,
                kpool: kpool as u32, top_blocks: top_blocks as u32, scale, _pad: 0,
            };
            enc.set_pipeline(&pso_qsa_ref);
            enc.set_buffer(&bq2, 0, 0); enc.set_buffer(&bk, 0, 1); enc.set_buffer(&bv, 0, 2);
            enc.set_buffer(&btop2, 0, 3); enc.set_buffer(&bo_ref, 0, 4); enc.set_bytes(&sap, 5);
            enc.dispatch_threadgroups(MtlSize::new(n_head, 2, 1), MtlSize::new(32, 4, 1));

            let ssp = UQsaSparseSplitParams {
                kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32,
                q_head_stride: q_stride as u32, has_q_gate: 1, pos: pos0 as u32, kpool: kpool as u32,
                top_blocks: top_blocks as u32, n_splits: 16, gqa_per_tg: 4, scale,
            };
            enc.set_pipeline(&pso_ded);
            enc.set_buffer(&btop2, 0, 0); enc.set_buffer(&bplan, 0, 1); enc.set_bytes(&ssp, 2);
            enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(32, 2, 1));

            enc.set_pipeline(&pso_sp2);
            enc.set_buffer(&bq2, 0, 0); enc.set_buffer(&bk, 0, 1); enc.set_buffer(&bv, 0, 2);
            enc.set_buffer(&bplan, 0, 3); enc.set_buffer(&bpo2, 0, 4); enc.set_buffer(&bpml2, 0, 5);
            enc.set_bytes(&ssp, 6);
            enc.dispatch_threadgroups(MtlSize::new(4, 16, 1), MtlSize::new(32, 4, 1));

            for t in 0..2usize {
                let rp = UAttnSplitParams {
                    kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32, head_dim: hd as u32,
                    q_head_stride: q_stride as u32, has_q_gate: 1, kv_cap: kv_cap as u32, pos: (pos0 + t) as u32,
                    is_swa: 0, n_swa: 0, n_splits: 16, scale, _pad: 4,
                };
                enc.set_pipeline(&pso_red);
                enc.set_buffer(&bq2, t * n_head * q_stride * 4, 0);
                enc.set_buffer(&bpo2, t * n_head * 16 * hd * 4, 1);
                enc.set_buffer(&bpml2, t * n_head * 16 * 2 * 4, 2);
                enc.set_buffer(&bo_new, t * n_head * hd * 4, 3);
                enc.set_bytes(&rp, 4);
                enc.dispatch_threadgroups(MtlSize::new(n_head / 4, 1, 1), MtlSize::new(32, 4, 1));
            }
            enc.end();
            cb.commit();
            cb.wait_until_completed();

            check_rel(&bo_ref, &bo_new, 2 * n_head * hd, 2e-3, &format!("u_qsa_sparse_split_t2_256_pos{pos0}"));
        }
    }

    #[test]
    fn test_loop8_q8_kv_and_hist_sampling_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        let lib = device.compile_library(UNIVERSAL_MSL).expect("compile universal.metal");
        let queue = device.new_queue().expect("cmd queue");

        // 1. Zero-contention histogram sampling with min_p = 0.0 & 262,144 vocab (Gemma-4 stress test!)
        //    Verify that even when 200,000+ logits sit within max_l - 14.0, EVERY true top-64 token
        //    is collected with ZERO overflow and exact CPU Sampler parity!
        let vocab = 262_144usize;
        let mut base = vec![0.0f32; vocab];
        for i in 0..vocab {
            // 200,000+ logits clustered in [2.0, 5.0] -> old max_l - 14 cutoff would hit ALL 262K tokens!
            base[i] = 2.0 + (((i as u32).wrapping_mul(2654435761) >> 24) as f32) * (3.0 / 256.0);
        }
        // Put true top-64 tokens at HIGH IDs near the end of vocab (would be dropped by atomic overflow!)
        for r in 0..64usize {
            base[260_000 + r * 31] = 14.0 - (r as f32) * 0.05;
        }
        let b_logits = device.new_buffer_from_slice(&base).unwrap();
        let n_blocks = (vocab + 1023) / 1024;
        let b_av = device.new_buffer_private(n_blocks * 4).unwrap();
        let b_ai = device.new_buffer_private(n_blocks * 4).unwrap();
        let b_meta = device.new_buffer_shared(4 * 4).unwrap();
        let b_hist = device.new_buffer_shared(128 * 4).unwrap();
        unsafe { b_hist.as_mut_slice::<u32>(128).fill(0); }
        let b_cid = device.new_buffer_shared(1024 * 4).unwrap();
        let b_cval = device.new_buffer_shared(1024 * 4).unwrap();
        let b_out = device.new_buffer_shared(4 * 4).unwrap();
        let b_ring = device.new_buffer_shared(68 * 4).unwrap();
        unsafe { b_ring.as_mut_slice::<u32>(68).fill(0); }

        let pso_am1 = device.new_pipeline(&lib, "u_argmax_s1").unwrap();
        let pso_prep = device.new_pipeline(&lib, "u_sample_prep").unwrap();
        let pso_hist = device.new_pipeline(&lib, "u_sample_hist").unwrap();
        let pso_cut = device.new_pipeline(&lib, "u_sample_cutoff").unwrap();
        let pso_col = device.new_pipeline(&lib, "u_sample_collect").unwrap();
        let pso_draw = device.new_pipeline(&lib, "u_sample_draw").unwrap();

        let params = SamplingParams {
            temperature: 1.0,
            top_k: 64,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: Some(999),
            max_tokens: 16,
            stop: vec![],
        };
        let mut cpu_s = Sampler::new(Some(999));
        let seed_gpu = cpu_s.next_gpu_seed();
        let mut cpu_s2 = Sampler::new(Some(seed_gpu));
        let mut cpu_logits = base.clone();
        let cpu_tok = cpu_s2.sample(&mut cpu_logits, &[], &params);

        let sp = GpuSampleParams {
            vocab_size: vocab as u32,
            n_blocks: n_blocks as u32,
            out_slot: 0,
            top_k: 64,
            temperature: 1.0,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            rng_lo: seed_gpu as u32,
            rng_hi: (seed_gpu >> 32) as u32,
            _pad: 0,
        };
        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        let vocab_u32 = vocab as u32;
        enc.set_pipeline(&pso_am1);
        enc.set_buffer(&b_logits, 0, 0); enc.set_buffer(&b_av, 0, 1); enc.set_buffer(&b_ai, 0, 2); enc.set_bytes(&vocab_u32, 3);
        enc.dispatch_threadgroups(MtlSize::new(n_blocks, 1, 1), MtlSize::new(256, 1, 1));
        enc.set_pipeline(&pso_prep);
        enc.set_buffer(&b_av, 0, 0); enc.set_buffer(&b_ai, 0, 1); enc.set_buffer(&b_meta, 0, 2);
        enc.set_buffer(&b_cid, 0, 3); enc.set_buffer(&b_cval, 0, 4); enc.set_buffer(&b_out, 0, 5);
        enc.set_buffer(&b_ring, 0, 6); enc.set_bytes(&sp, 7);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
        enc.set_pipeline(&pso_hist);
        enc.set_buffer(&b_logits, 0, 0); enc.set_buffer(&b_meta, 0, 1); enc.set_buffer(&b_hist, 0, 2); enc.set_bytes(&sp, 3);
        enc.dispatch_threadgroups(MtlSize::new(n_blocks, 1, 1), MtlSize::new(256, 1, 1));
        enc.set_pipeline(&pso_cut);
        enc.set_buffer(&b_meta, 0, 0); enc.set_buffer(&b_hist, 0, 1); enc.set_bytes(&sp, 2);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));
        enc.set_pipeline(&pso_col);
        enc.set_buffer(&b_logits, 0, 0); enc.set_buffer(&b_meta, 0, 1); enc.set_buffer(&b_cid, 0, 2);
        enc.set_buffer(&b_cval, 0, 3); enc.set_bytes(&sp, 4);
        enc.dispatch_threadgroups(MtlSize::new(n_blocks, 1, 1), MtlSize::new(256, 1, 1));
        enc.set_pipeline(&pso_draw);
        enc.set_buffer(&b_meta, 0, 0); enc.set_buffer(&b_cid, 0, 1); enc.set_buffer(&b_cval, 0, 2);
        enc.set_buffer(&b_out, 0, 3); enc.set_buffer(&b_ring, 0, 4); enc.set_bytes(&sp, 5);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(512, 1, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let raw_cnt = unsafe { b_meta.as_slice::<u32>(4)[2] };
        assert!(raw_cnt >= 64 && raw_cnt <= 128, "expected tight candidate count ~64, got {raw_cnt}");
        let gpu_tok = unsafe { b_out.as_slice::<u32>(4)[0] };
        assert_eq!(gpu_tok, cpu_tok, "histogram GPU sample must match CPU exact top-64 draw");
        // Verify histogram self-zeroed cleanly!
        let hist_sum: u32 = unsafe { b_hist.as_slice::<u32>(128).iter().sum() };
        assert_eq!(hist_sum, 0, "u_sample_cutoff must self-zero global_hist");

        // 2. Native GPU Q8_0 KV Cache end-to-end parity (u_post_qkv_fused_q8 + u_fdec_split_q8_{64,128,256,512}
        //    + u_flash_attn_q8 + Metal 4 u_flash_prefill_m4_q8_128 + u_qsa_sparse_split_t2_q8_256) vs F16 KV!
        let pso_pq_f16 = device.new_pipeline(&lib, "u_post_qkv_fused").unwrap();
        let pso_pq_q8 = device.new_pipeline(&lib, "u_post_qkv_fused_q8").unwrap();
        let pso_fa_f16 = device.new_pipeline(&lib, "u_flash_attn_f16").unwrap();
        let pso_fa_q8 = device.new_pipeline(&lib, "u_flash_attn_q8").unwrap();
        let lib4 = if device.supports_metal4() {
            device.compile_library_metal4(UNIVERSAL_M4_MSL).ok()
        } else {
            None
        };

        for &hd in &[64usize, 128, 256, 512] {
            let n_head = 8usize;
            let n_head_kv = 2usize;
            let t_seq = 48usize;
            let q_vec: Vec<f32> = (0..(t_seq * n_head * hd)).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
            let k_vec: Vec<f32> = (0..(t_seq * n_head_kv * hd)).map(|i| ((i as f32) * 0.09).cos() * 0.6).collect();
            let v_vec: Vec<f32> = (0..(t_seq * n_head_kv * hd)).map(|i| ((i as f32) * 0.07).sin() * 0.6).collect();
            let kn_vec: Vec<f32> = (0..hd).map(|i| 0.9 + 0.001 * (i as f32)).collect();
            let bq_f16 = device.new_buffer_from_slice(&q_vec).unwrap();
            let bq_q8 = device.new_buffer_from_slice(&q_vec).unwrap();
            let bk_in = device.new_buffer_from_slice(&k_vec).unwrap();
            let bv_in = device.new_buffer_from_slice(&v_vec).unwrap();
            let bkn = device.new_buffer_from_slice(&kn_vec).unwrap();

            let kv_f16_k = device.new_buffer_private(t_seq * n_head_kv * hd * 2).unwrap();
            let kv_f16_v = device.new_buffer_private(t_seq * n_head_kv * hd * 2).unwrap();
            let kv_q8_k = device.new_buffer_private(t_seq * n_head_kv * (hd / 32) * 34).unwrap();
            let kv_q8_v = device.new_buffer_private(t_seq * n_head_kv * (hd / 32) * 34).unwrap();

            let bo_dec_f16 = device.new_buffer_shared(n_head * hd * 4).unwrap();
            let bo_dec_q8 = device.new_buffer_shared(n_head * hd * 4).unwrap();
            let bo_fa_f16 = device.new_buffer_shared(t_seq * n_head * hd * 4).unwrap();
            let bo_fa_q8 = device.new_buffer_shared(t_seq * n_head * hd * 4).unwrap();
            let bpo = device.new_buffer_private(n_head * 16 * hd * 4).unwrap();
            let bpml = device.new_buffer_private(n_head * 16 * 2 * 4).unwrap();

            let pso_fd_f16 = device.new_pipeline(&lib, &format!("u_fdec_split_{hd}")).unwrap();
            let pso_fd_q8 = device.new_pipeline(&lib, &format!("u_fdec_split_q8_{hd}")).unwrap();
            let pso_fd_red = device.new_pipeline(&lib, &format!("u_fdec_reduce_{hd}")).unwrap();

            let pq = UPostQkvParams {
                q_norm_off: 0, k_norm_off: 0, freqs_off: 0, kv_layer_off: 0,
                n_head: n_head as u32, n_head_kv: n_head_kv as u32, head_dim: hd as u32,
                q_head_stride: hd as u32, rope_dim: hd as u32, pos_start: 0, kv_cap: t_seq as u32,
                flags: 1 | 2 | 4, theta: 10_000.0, eps: 1e-6,
            };
            let scale = 1.0f32 / (hd as f32).sqrt();
            let sp = UAttnSplitParams {
                kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32, head_dim: hd as u32,
                q_head_stride: hd as u32, has_q_gate: 0, kv_cap: t_seq as u32, pos: (t_seq - 1) as u32,
                is_swa: 0, n_swa: 0, n_splits: 4, scale, _pad: 4,
            };
            let ap = UAttnParams {
                kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32, head_dim: hd as u32,
                q_head_stride: hd as u32, has_q_gate: 0, kv_cap: t_seq as u32, pos_start: 0,
                is_swa: 0, n_swa: 0, scale,
            };

            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso_pq_f16);
            enc.set_buffer(&bkn, 0, 0); enc.set_buffer(&bkn, 0, 1); enc.set_buffer(&bkn, 0, 2);
            enc.set_buffer(&bq_f16, 0, 3); enc.set_buffer(&bk_in, 0, 4); enc.set_buffer(&bv_in, 0, 5);
            enc.set_buffer(&kv_f16_k, 0, 6); enc.set_buffer(&kv_f16_v, 0, 7); enc.set_bytes(&pq, 8);
            enc.dispatch_threadgroups(MtlSize::new(n_head + n_head_kv, t_seq, 1), MtlSize::new(128, 1, 1));

            enc.set_pipeline(&pso_pq_q8);
            enc.set_buffer(&bkn, 0, 0); enc.set_buffer(&bkn, 0, 1); enc.set_buffer(&bkn, 0, 2);
            enc.set_buffer(&bq_q8, 0, 3); enc.set_buffer(&bk_in, 0, 4); enc.set_buffer(&bv_in, 0, 5);
            enc.set_buffer(&kv_q8_k, 0, 6); enc.set_buffer(&kv_q8_v, 0, 7); enc.set_bytes(&pq, 8);
            enc.dispatch_threadgroups(MtlSize::new(n_head + n_head_kv, t_seq, 1), MtlSize::new(128, 1, 1));

            let last_q_off = (t_seq - 1) * n_head * hd * 4;
            enc.set_pipeline(&pso_fd_f16);
            enc.set_buffer(&bq_f16, last_q_off, 0); enc.set_buffer(&kv_f16_k, 0, 1); enc.set_buffer(&kv_f16_v, 0, 2);
            enc.set_buffer(&bpo, 0, 3); enc.set_buffer(&bpml, 0, 4); enc.set_buffer(&bo_dec_f16, 0, 5); enc.set_bytes(&sp, 6);
            enc.dispatch_threadgroups(MtlSize::new(2, 4, 1), MtlSize::new(32, 4, 1));
            enc.set_pipeline(&pso_fd_red);
            enc.set_buffer(&bq_f16, last_q_off, 0); enc.set_buffer(&bpo, 0, 1); enc.set_buffer(&bpml, 0, 2);
            enc.set_buffer(&bo_dec_f16, 0, 3); enc.set_bytes(&sp, 4);
            enc.dispatch_threadgroups(MtlSize::new(2, 1, 1), MtlSize::new(32, 4, 1));

            enc.set_pipeline(&pso_fd_q8);
            enc.set_buffer(&bq_q8, last_q_off, 0); enc.set_buffer(&kv_q8_k, 0, 1); enc.set_buffer(&kv_q8_v, 0, 2);
            enc.set_buffer(&bpo, 0, 3); enc.set_buffer(&bpml, 0, 4); enc.set_buffer(&bo_dec_q8, 0, 5); enc.set_bytes(&sp, 6);
            enc.dispatch_threadgroups(MtlSize::new(2, 4, 1), MtlSize::new(32, 4, 1));
            enc.set_pipeline(&pso_fd_red);
            enc.set_buffer(&bq_q8, last_q_off, 0); enc.set_buffer(&bpo, 0, 1); enc.set_buffer(&bpml, 0, 2);
            enc.set_buffer(&bo_dec_q8, 0, 3); enc.set_bytes(&sp, 4);
            enc.dispatch_threadgroups(MtlSize::new(2, 1, 1), MtlSize::new(32, 4, 1));

            enc.set_pipeline(&pso_fa_f16);
            enc.set_buffer(&bq_f16, 0, 0); enc.set_buffer(&kv_f16_k, 0, 1); enc.set_buffer(&kv_f16_v, 0, 2);
            enc.set_buffer(&bo_fa_f16, 0, 3); enc.set_bytes(&ap, 4);
            enc.dispatch_threadgroups(MtlSize::new(n_head, t_seq, 1), MtlSize::new(32, 4, 1));

            enc.set_pipeline(&pso_fa_q8);
            enc.set_buffer(&bq_q8, 0, 0); enc.set_buffer(&kv_q8_k, 0, 1); enc.set_buffer(&kv_q8_v, 0, 2);
            enc.set_buffer(&bo_fa_q8, 0, 3); enc.set_bytes(&ap, 4);
            enc.dispatch_threadgroups(MtlSize::new(n_head, t_seq, 1), MtlSize::new(32, 4, 1));

            let bo_m4_q8 = if let Some(ref l4) = lib4 {
                let pso_m4 = device.new_pipeline(l4, &format!("u_flash_prefill_m4_q8_{hd}")).unwrap();
                let out_h = device.new_buffer_shared(t_seq * n_head * hd * 2).unwrap();
                let fp = UFlashPrefillM4Params {
                    kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32, head_dim: hd as u32,
                    q_head_stride: hd as u32, has_q_gate: 0, kv_cap: t_seq as u32, pos_start: 0,
                    is_swa: 0, n_swa: 0, t_len: t_seq as u32, scale,
                };
                enc.set_pipeline(&pso_m4);
                enc.set_buffer(&bq_q8, 0, 0); enc.set_buffer(&kv_q8_k, 0, 1); enc.set_buffer(&kv_q8_v, 0, 2);
                enc.set_buffer(&out_h, 0, 3); enc.set_bytes(&fp, 4);
                enc.dispatch_threadgroups(MtlSize::new(n_head, (t_seq + 15) / 16, 1), MtlSize::new(32, 4, 1));
                Some(out_h)
            } else {
                None
            };
            enc.end();
            cb.commit();
            cb.wait_until_completed();

            let s_df16 = unsafe { bo_dec_f16.as_slice::<f32>(n_head * hd) };
            let s_dq8 = unsafe { bo_dec_q8.as_slice::<f32>(n_head * hd) };
            let err_dec = s_df16.iter().zip(s_dq8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err_dec < 2e-2, "Q8_0 KV decode hd={hd} err={err_dec}");

            let s_ff16 = unsafe { bo_fa_f16.as_slice::<f32>(t_seq * n_head * hd) };
            let s_fq8 = unsafe { bo_fa_q8.as_slice::<f32>(t_seq * n_head * hd) };
            let err_fa = s_ff16.iter().zip(s_fq8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err_fa < 2e-2, "Q8_0 KV flash_attn hd={hd} err={err_fa}");

            if let Some(ref out_h) = bo_m4_q8 {
                let s_m4 = unsafe { out_h.as_slice::<u16>(t_seq * n_head * hd) };
                let err_m4 = s_fq8
                    .iter()
                    .zip(s_m4)
                    .map(|(a, &h)| (a - crate::quant::f16_to_f32(h)).abs())
                    .fold(0.0f32, f32::max);
                assert!(err_m4 < 2e-2, "Q8_0 KV M4 prefill hd={hd} err={err_m4}");
            }
        }
    }

    #[test]
    fn test_loop9_mtp_stoch_draw_mode() {
        let device = MetalDevice::system_default().expect("Metal device");
        let queue = device.new_queue().expect("queue");
        let lib = device.compile_library(UNIVERSAL_MSL).expect("compile");

        let pso_am1 = device.new_pipeline(&lib, "u_argmax_s1").unwrap();
        let pso_prep = device.new_pipeline(&lib, "u_sample_prep").unwrap();
        let pso_hist = device.new_pipeline(&lib, "u_sample_hist").unwrap();
        let pso_cut = device.new_pipeline(&lib, "u_sample_cutoff").unwrap();
        let pso_col = device.new_pipeline(&lib, "u_sample_collect").unwrap();
        let pso_draw = device.new_pipeline(&lib, "u_sample_draw").unwrap();

        let vocab = 16384usize;
        let n_blocks = ((vocab + 1023) / 1024) as u32;
        let b_log = device.new_buffer_shared(vocab * 4).unwrap();
        let b_vals = device.new_buffer_private(n_blocks as usize * 4).unwrap();
        let b_idxs = device.new_buffer_private(n_blocks as usize * 4).unwrap();
        let b_meta = device.new_buffer_shared(4 * 4).unwrap();
        let b_hist = device.new_buffer_shared(128 * 4).unwrap();
        let b_cid = device.new_buffer_shared(1024 * 4).unwrap();
        let b_cval = device.new_buffer_shared(1024 * 4).unwrap();
        let b_out = device.new_buffer_shared(8 * 4).unwrap();
        let b_ring = device.new_buffer_shared(68 * 4).unwrap();

        unsafe {
            let lg = b_log.as_mut_slice::<f32>(vocab);
            for (i, v) in lg.iter_mut().enumerate() {
                *v = -12.0 + (((i as u32).wrapping_mul(2654435761) >> 24) as f32) * 0.01;
            }
            lg[1234] = 8.0;
            lg[5678] = 7.8;
            lg[9012] = 7.5;
            b_hist.as_mut_slice::<u32>(128).fill(0);
            let out = b_out.as_mut_slice::<u32>(8);
            out.fill(0xDEAD_BEEF);
            out[0] = 42;
            let ring = b_ring.as_mut_slice::<u32>(68);
            ring.fill(0);
            ring[0] = 7;
            ring[1] = 7;
        }

        let sp = GpuSampleParams {
            vocab_size: vocab as u32,
            n_blocks,
            out_slot: 4, // Must write out[4], NOT wrap to out[0]!
            top_k: 40,
            temperature: 0.7,
            top_p: 0.9,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            rng_lo: 0x1234_5678,
            rng_hi: 0x9ABC_DEF0,
            _pad: 1, // MTP stochastic draft mode
        };

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        let v_u32 = vocab as u32;
        enc.set_pipeline(&pso_am1);
        enc.set_buffer(&b_log, 0, 0); enc.set_buffer(&b_vals, 0, 1); enc.set_buffer(&b_idxs, 0, 2);
        enc.set_bytes(&v_u32, 3);
        enc.dispatch_threadgroups(MtlSize::new(n_blocks as usize, 1, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_prep);
        enc.set_buffer(&b_vals, 0, 0); enc.set_buffer(&b_idxs, 0, 1); enc.set_buffer(&b_meta, 0, 2);
        enc.set_buffer(&b_cid, 0, 3); enc.set_buffer(&b_cval, 0, 4); enc.set_buffer(&b_out, 0, 5);
        enc.set_buffer(&b_ring, 0, 6); enc.set_bytes(&sp, 7);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_hist);
        enc.set_buffer(&b_log, 0, 0); enc.set_buffer(&b_meta, 0, 1); enc.set_buffer(&b_hist, 0, 2);
        enc.set_bytes(&sp, 3);
        enc.dispatch_threadgroups(MtlSize::new(n_blocks as usize, 1, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_cut);
        enc.set_buffer(&b_meta, 0, 0); enc.set_buffer(&b_hist, 0, 1); enc.set_bytes(&sp, 2);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));

        enc.set_pipeline(&pso_col);
        enc.set_buffer(&b_log, 0, 0); enc.set_buffer(&b_meta, 0, 1); enc.set_buffer(&b_cid, 0, 2);
        enc.set_buffer(&b_cval, 0, 3); enc.set_bytes(&sp, 4);
        enc.dispatch_threadgroups(MtlSize::new(n_blocks as usize, 1, 1), MtlSize::new(256, 1, 1));

        enc.set_pipeline(&pso_draw);
        enc.set_buffer(&b_meta, 0, 0); enc.set_buffer(&b_cid, 0, 1); enc.set_buffer(&b_cval, 0, 2);
        enc.set_buffer(&b_out, 0, 3); enc.set_buffer(&b_ring, 0, 4); enc.set_bytes(&sp, 5);
        enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(512, 1, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let out = unsafe { b_out.as_slice::<u32>(8) };
        let ring = unsafe { b_ring.as_slice::<u32>(68) };
        assert_eq!(out[0], 42, "out_slot=4 with _pad=1 must NOT alias out[0]");
        assert!(
            matches!(out[4], 1234 | 5678 | 9012),
            "out[4] should draw from top-3 tokens, got {}",
            out[4]
        );
        assert_eq!(ring[0], 7, "MTP draft mode must NOT mutate recent_ring[0]");
        assert_eq!(ring[1], 7, "MTP draft mode must NOT mutate recent_ring[1]");
    }

    #[test]
    fn test_loop10_gqa_qpg_and_32splits_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        let queue = device.new_queue().expect("queue");
        let lib = device.compile_library(UNIVERSAL_MSL).expect("compile");

        let pso_qpg2 = device.new_pipeline(&lib, "u_fdec_split_qpg2_128").unwrap();
        let pso_qpg4 = device.new_pipeline(&lib, "u_fdec_split_qpg4_128").unwrap();
        let pso_ref128 = device.new_pipeline(&lib, "u_fdec_split_128").unwrap();
        let pso_red128 = device.new_pipeline(&lib, "u_fdec_reduce_128").unwrap();
        let pso_ref256 = device.new_pipeline(&lib, "u_fdec_split_256").unwrap();
        let pso_red256 = device.new_pipeline(&lib, "u_fdec_reduce_256").unwrap();

        // 1. MiniCPM5 geometry: n_head=32, n_head_kv=2 (gqa_ratio=16), HD=128, pos=520, n_splits=32
        let t_seq = 521usize;
        let n_head = 32usize;
        let n_head_kv = 2usize;
        let hd = 128usize;
        let bq = device.new_buffer_shared(n_head * hd * 4).unwrap();
        let bk = device.new_buffer_shared(t_seq * n_head_kv * hd * 2).unwrap();
        let bv = device.new_buffer_shared(t_seq * n_head_kv * hd * 2).unwrap();
        let bpo = device.new_buffer_private(n_head * 32 * hd * 4).unwrap();
        let bpml = device.new_buffer_private(n_head * 32 * 2 * 4).unwrap();
        let bo_ref = device.new_buffer_shared(n_head * hd * 4).unwrap();
        let bo_qpg2 = device.new_buffer_shared(n_head * hd * 4).unwrap();
        let bo_qpg4 = device.new_buffer_shared(n_head * hd * 4).unwrap();

        unsafe {
            for (i, v) in bq.as_mut_slice::<f32>(n_head * hd).iter_mut().enumerate() {
                *v = (((i as u32).wrapping_mul(1664525).wrapping_add(1013904223) >> 16) as f32 / 32768.0) - 1.0;
            }
            for (i, v) in bk.as_mut_slice::<u16>(t_seq * n_head_kv * hd).iter_mut().enumerate() {
                let f = ((((i as u32).wrapping_mul(22695477).wrapping_add(1) >> 16) as f32 / 32768.0) - 1.0) * 0.5;
                *v = crate::quant::f32_to_f16(f);
            }
            for (i, v) in bv.as_mut_slice::<u16>(t_seq * n_head_kv * hd).iter_mut().enumerate() {
                let f = ((((i as u32).wrapping_mul(1103515245).wrapping_add(12345) >> 16) as f32 / 32768.0) - 1.0) * 0.5;
                *v = crate::quant::f32_to_f16(f);
            }
        }
        let scale = 1.0f32 / (hd as f32).sqrt();
        let sp_ref = UAttnSplitParams {
            kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32, head_dim: hd as u32,
            q_head_stride: hd as u32, has_q_gate: 0, kv_cap: t_seq as u32, pos: (t_seq - 1) as u32,
            is_swa: 0, n_swa: 0, n_splits: 16, scale, _pad: 4,
        };
        let sp_qpg2 = UAttnSplitParams { n_splits: 32, _pad: 8, ..sp_ref };
        let sp_qpg4 = UAttnSplitParams { n_splits: 32, _pad: 16, ..sp_ref };

        let pool = AutoreleasePool::new();
        let cb = queue.command_buffer(&pool);
        let enc = cb.compute_encoder();
        // Ref: 4 SGs/TG, 16 splits
        enc.set_pipeline(&pso_ref128);
        enc.set_buffer(&bq, 0, 0); enc.set_buffer(&bk, 0, 1); enc.set_buffer(&bv, 0, 2);
        enc.set_buffer(&bpo, 0, 3); enc.set_buffer(&bpml, 0, 4); enc.set_buffer(&bo_ref, 0, 5);
        enc.set_bytes(&sp_ref, 6);
        enc.dispatch_threadgroups(MtlSize::new(n_head_kv * 4, 16, 1), MtlSize::new(32, 4, 1));
        enc.set_pipeline(&pso_red128);
        enc.set_buffer(&bq, 0, 0); enc.set_buffer(&bpo, 0, 1); enc.set_buffer(&bpml, 0, 2);
        enc.set_buffer(&bo_ref, 0, 3); enc.set_bytes(&sp_ref, 4);
        enc.dispatch_threadgroups(MtlSize::new(n_head / 4, 1, 1), MtlSize::new(32, 4, 1));

        // QPG=2: 4 SGs/TG (8 Q/TG), 32 splits
        enc.set_pipeline(&pso_qpg2);
        enc.set_buffer(&bq, 0, 0); enc.set_buffer(&bk, 0, 1); enc.set_buffer(&bv, 0, 2);
        enc.set_buffer(&bpo, 0, 3); enc.set_buffer(&bpml, 0, 4); enc.set_buffer(&bo_qpg2, 0, 5);
        enc.set_bytes(&sp_qpg2, 6);
        enc.dispatch_threadgroups(MtlSize::new(n_head_kv * 2, 32, 1), MtlSize::new(32, 4, 1));
        enc.set_pipeline(&pso_red128);
        enc.set_buffer(&bq, 0, 0); enc.set_buffer(&bpo, 0, 1); enc.set_buffer(&bpml, 0, 2);
        enc.set_buffer(&bo_qpg2, 0, 3); enc.set_bytes(&sp_qpg2, 4);
        enc.dispatch_threadgroups(MtlSize::new(n_head / 4, 1, 1), MtlSize::new(32, 4, 1));

        // QPG=4: 4 SGs/TG (16 Q/TG = ALL 16 Q heads in ONE TG!), 32 splits
        enc.set_pipeline(&pso_qpg4);
        enc.set_buffer(&bq, 0, 0); enc.set_buffer(&bk, 0, 1); enc.set_buffer(&bv, 0, 2);
        enc.set_buffer(&bpo, 0, 3); enc.set_buffer(&bpml, 0, 4); enc.set_buffer(&bo_qpg4, 0, 5);
        enc.set_bytes(&sp_qpg4, 6);
        enc.dispatch_threadgroups(MtlSize::new(n_head_kv, 32, 1), MtlSize::new(32, 4, 1));
        enc.set_pipeline(&pso_red128);
        enc.set_buffer(&bq, 0, 0); enc.set_buffer(&bpo, 0, 1); enc.set_buffer(&bpml, 0, 2);
        enc.set_buffer(&bo_qpg4, 0, 3); enc.set_bytes(&sp_qpg4, 4);
        enc.dispatch_threadgroups(MtlSize::new(n_head / 4, 1, 1), MtlSize::new(32, 4, 1));
        enc.end();
        cb.commit();
        cb.wait_until_completed();

        let s_ref = unsafe { bo_ref.as_slice::<f32>(n_head * hd) };
        let s_q2 = unsafe { bo_qpg2.as_slice::<f32>(n_head * hd) };
        let s_q4 = unsafe { bo_qpg4.as_slice::<f32>(n_head * hd) };
        let e2 = s_ref.iter().zip(s_q2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let e4 = s_ref.iter().zip(s_q4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(e2 < 1e-4, "QPG=2 HD=128 32-split mismatch: {e2}");
        assert!(e4 < 1e-4, "QPG=4 HD=128 32-split mismatch: {e4}");

        // 2. Verify HD=256 with 8 SGs/TG + 32 splits vs 4 SGs/TG + 16 splits
        let nh2 = 16usize;
        let nkv2 = 2usize;
        let hd2 = 256usize;
        let bq2 = device.new_buffer_shared(nh2 * hd2 * 4).unwrap();
        let bk2 = device.new_buffer_shared(t_seq * nkv2 * hd2 * 2).unwrap();
        let bv2 = device.new_buffer_shared(t_seq * nkv2 * hd2 * 2).unwrap();
        let bpo2 = device.new_buffer_private(nh2 * 32 * hd2 * 4).unwrap();
        let bpml2 = device.new_buffer_private(nh2 * 32 * 2 * 4).unwrap();
        let bo2_ref = device.new_buffer_shared(nh2 * hd2 * 4).unwrap();
        let bo2_8sg = device.new_buffer_shared(nh2 * hd2 * 4).unwrap();
        unsafe {
            for (i, v) in bq2.as_mut_slice::<f32>(nh2 * hd2).iter_mut().enumerate() {
                *v = (((i as u32).wrapping_mul(1664525).wrapping_add(17) >> 16) as f32 / 32768.0) - 1.0;
            }
            for (i, v) in bk2.as_mut_slice::<u16>(t_seq * nkv2 * hd2).iter_mut().enumerate() {
                *v = crate::quant::f32_to_f16((((i as u32).wrapping_mul(22695477) >> 16) as f32 / 32768.0 - 1.0) * 0.5);
            }
            for (i, v) in bv2.as_mut_slice::<u16>(t_seq * nkv2 * hd2).iter_mut().enumerate() {
                *v = crate::quant::f32_to_f16((((i as u32).wrapping_mul(1103515245) >> 16) as f32 / 32768.0 - 1.0) * 0.5);
            }
        }
        let scale2 = 1.0f32 / (hd2 as f32).sqrt();
        let sp2_ref = UAttnSplitParams {
            kv_layer_off: 0, n_head: nh2 as u32, n_head_kv: nkv2 as u32, head_dim: hd2 as u32,
            q_head_stride: hd2 as u32, has_q_gate: 0, kv_cap: t_seq as u32, pos: (t_seq - 1) as u32,
            is_swa: 0, n_swa: 0, n_splits: 16, scale: scale2, _pad: 4,
        };
        let sp2_8sg = UAttnSplitParams { n_splits: 32, _pad: 8, ..sp2_ref };
        let cb2 = queue.command_buffer(&pool);
        let enc2 = cb2.compute_encoder();
        enc2.set_pipeline(&pso_ref256);
        enc2.set_buffer(&bq2, 0, 0); enc2.set_buffer(&bk2, 0, 1); enc2.set_buffer(&bv2, 0, 2);
        enc2.set_buffer(&bpo2, 0, 3); enc2.set_buffer(&bpml2, 0, 4); enc2.set_buffer(&bo2_ref, 0, 5);
        enc2.set_bytes(&sp2_ref, 6);
        enc2.dispatch_threadgroups(MtlSize::new(nkv2 * 2, 16, 1), MtlSize::new(32, 4, 1));
        enc2.set_pipeline(&pso_red256);
        enc2.set_buffer(&bq2, 0, 0); enc2.set_buffer(&bpo2, 0, 1); enc2.set_buffer(&bpml2, 0, 2);
        enc2.set_buffer(&bo2_ref, 0, 3); enc2.set_bytes(&sp2_ref, 4);
        enc2.dispatch_threadgroups(MtlSize::new(nh2 / 4, 1, 1), MtlSize::new(32, 4, 1));

        enc2.set_pipeline(&pso_ref256);
        enc2.set_buffer(&bq2, 0, 0); enc2.set_buffer(&bk2, 0, 1); enc2.set_buffer(&bv2, 0, 2);
        enc2.set_buffer(&bpo2, 0, 3); enc2.set_buffer(&bpml2, 0, 4); enc2.set_buffer(&bo2_8sg, 0, 5);
        enc2.set_bytes(&sp2_8sg, 6);
        enc2.dispatch_threadgroups(MtlSize::new(nkv2, 32, 1), MtlSize::new(32, 8, 1));
        enc2.set_pipeline(&pso_red256);
        enc2.set_buffer(&bq2, 0, 0); enc2.set_buffer(&bpo2, 0, 1); enc2.set_buffer(&bpml2, 0, 2);
        enc2.set_buffer(&bo2_8sg, 0, 3); enc2.set_bytes(&sp2_8sg, 4);
        enc2.dispatch_threadgroups(MtlSize::new(nh2 / 4, 1, 1), MtlSize::new(32, 4, 1));
        enc2.end();
        cb2.commit();
        cb2.wait_until_completed();

        let s2_r = unsafe { bo2_ref.as_slice::<f32>(nh2 * hd2) };
        let s2_8 = unsafe { bo2_8sg.as_slice::<f32>(nh2 * hd2) };
        let e256 = s2_r.iter().zip(s2_8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(e256 < 1e-4, "8-SG HD=256 32-split mismatch: {e256}");
    }

    #[test]
    fn test_loop11_dh16_dh128_and_qsa_parallel_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        let queue = device.new_queue().expect("queue");
        let lib = device.compile_library(UNIVERSAL_MSL).expect("compile universal.metal");

        // 1. u_qsa_score_blocks (1-SG/block coalesced) exact parity vs CPU reference
        let t_len = 5usize;
        let pos0 = 640usize; // n_full = 10..10 (and crosses 11 at pos 703)
        let kpool = 64usize;
        let idx_dim = 128usize;
        let n_idx_h = 4usize;
        let max_blocks = 16usize;
        let q_idx: Vec<f32> = (0..(t_len * n_idx_h * idx_dim))
            .map(|i| ((i as f32) * 0.037).sin() * 0.6)
            .collect();
        let k_pool: Vec<u16> = (0..(max_blocks * idx_dim))
            .map(|i| crate::quant::f32_to_f16(((i as f32) * 0.053).cos() * 0.5))
            .collect();
        let bq_idx = device.new_buffer_from_slice(&q_idx).unwrap();
        let bk_pool = device.new_buffer_from_slice(&k_pool).unwrap();
        let bscores = device.new_buffer_shared(t_len * max_blocks * 4).unwrap();
        unsafe { bscores.as_mut_slice::<f32>(t_len * max_blocks).fill(-999.0); }
        let pso_score = device.new_pipeline(&lib, "u_qsa_score_blocks").unwrap();
        {
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            let sp = UQsaScoreParams {
                pool_layer_off: 0,
                idx_dim: idx_dim as u32,
                n_idx_h: n_idx_h as u32,
                pos_start: pos0 as u32,
                kpool: kpool as u32,
                t_len: t_len as u32,
                max_blocks: max_blocks as u32,
                top_blocks: 8,
                _pad: 0,
            };
            let max_n_full = (pos0 + t_len) / kpool;
            enc.set_pipeline(&pso_score);
            enc.set_buffer(&bq_idx, 0, 0);
            enc.set_buffer(&bk_pool, 0, 1);
            enc.set_buffer(&bscores, 0, 2);
            enc.set_bytes(&sp, 3);
            enc.dispatch_threadgroups(
                MtlSize::new(max_n_full.div_ceil(4).max(1), t_len, 1),
                MtlSize::new(32, 4, 1),
            );
            enc.end();
            cb.commit();
            cb.wait_until_completed();
        }
        let got_scores = unsafe { bscores.as_slice::<f32>(t_len * max_blocks) };
        let inv_sqrt = 1.0f32 / (idx_dim as f32).sqrt();
        for t in 0..t_len {
            let n_full = (pos0 + t + 1) / kpool;
            for b in 0..n_full {
                let mut total = 0.0f32;
                for h in 0..n_idx_h {
                    let mut dot = 0.0f32;
                    for d in 0..idx_dim {
                        let qv = q_idx[(t * n_idx_h + h) * idx_dim + d];
                        let kv = crate::quant::f16_to_f32(k_pool[b * idx_dim + d]);
                        dot += qv * kv;
                    }
                    total += dot.max(0.0);
                }
                let expected = total * inv_sqrt;
                let got = got_scores[t * max_blocks + b];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "u_qsa_score_blocks mismatch t={t} b={b}: got={got} expected={expected}"
                );
            }
        }

        // 2. Parallel 64-thread u_qsa_dedup_t2 bit-exact parity across 3 cases (overlap, disjoint, 64-block full!)
        let pso_ded = device.new_pipeline(&lib, "u_qsa_dedup_t2").unwrap();
        let cases: &[(&str, usize, usize, Vec<u32>)] = &[
            (
                "overlap_boundary",
                638, // n_full0=9, n_full1=10
                8,
                vec![0, 1, 2, 3, 5, 6, 7, 8, 0, 2, 3, 4, 5, 6, 8, 9],
            ),
            (
                "disjoint_16",
                4096,
                16,
                (0..16u32).chain(16..32u32).collect(),
            ),
            (
                "full_64_mixed",
                8192,
                64,
                (0..64u32)
                    .map(|i| i * 2)
                    .chain((0..64u32).map(|i| if i % 3 == 0 { i * 2 } else { i * 2 + 1 }))
                    .collect(),
            ),
        ];
        for (label, pos, top_blocks, top_vec) in cases {
            let btop = device.new_buffer_from_slice(top_vec).unwrap();
            let bplan = device.new_buffer_shared(1040).unwrap();
            let ssp = UQsaSparseSplitParams {
                kv_layer_off: 0,
                n_head: 16,
                n_head_kv: 2,
                q_head_stride: 512,
                has_q_gate: 1,
                pos: *pos as u32,
                kpool: 64,
                top_blocks: *top_blocks as u32,
                n_splits: 16,
                gqa_per_tg: 4,
                scale: 1.0 / 16.0,
            };
            {
                let pool = AutoreleasePool::new();
                let cb = queue.command_buffer(&pool);
                let enc = cb.compute_encoder();
                enc.set_pipeline(&pso_ded);
                enc.set_buffer(&btop, 0, 0);
                enc.set_buffer(&bplan, 0, 1);
                enc.set_bytes(&ssp, 2);
                enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(32, 2, 1));
                enc.end();
                cb.commit();
                cb.wait_until_completed();
            }
            let nt0 = ((pos + 1) / 64).min(*top_blocks);
            let nt1 = ((pos + 2) / 64).min(*top_blocks);
            let mut exp_blk = vec![0u32; 128];
            let mut exp_mask = vec![0u32; 128];
            for i in 0..nt0 {
                exp_blk[i] = top_vec[i];
                exp_mask[i] = 1;
            }
            let mut n_uniq = nt0;
            for j in 0..nt1 {
                let b1 = top_vec[*top_blocks + j];
                if let Some(k) = (0..nt0).find(|&k| exp_blk[k] == b1) {
                    exp_mask[k] |= 2;
                } else if n_uniq < 128 {
                    exp_blk[n_uniq] = b1;
                    exp_mask[n_uniq] = 2;
                    n_uniq += 1;
                }
            }
            let plan = unsafe { bplan.as_slice::<u32>(260) };
            assert_eq!(plan[0] as usize, n_uniq, "{label}: n_uniq mismatch");
            assert_eq!(plan[1] as usize, nt0, "{label}: n_top0 mismatch");
            assert_eq!(plan[2] as usize, nt1, "{label}: n_top1 mismatch");
            for i in 0..n_uniq {
                assert_eq!(plan[4 + i], exp_blk[i], "{label}: blk[{i}] mismatch");
                assert_eq!(plan[4 + 128 + i], exp_mask[i], "{label}: mask[{i}] mismatch");
            }
        }

        // 3. Fused 2D u_fdec_reduce_t2_256 exact parity vs 2x u_fdec_reduce_256
        let pso_red1 = device.new_pipeline(&lib, "u_fdec_reduce_256").unwrap();
        let pso_red2 = device.new_pipeline(&lib, "u_fdec_reduce_t2_256").unwrap();
        let nh = 16usize;
        let n_splits = 16usize;
        let hd = 256usize;
        let q_stride = 512usize;
        let q2: Vec<f32> = (0..(2 * nh * q_stride)).map(|i| ((i as f32) * 0.041).sin() * 0.5).collect();
        let po: Vec<f32> = (0..(2 * nh * n_splits * hd)).map(|i| ((i as f32) * 0.029).cos() * 0.4).collect();
        let mut pml = vec![0.0f32; 2 * nh * n_splits * 2];
        for i in 0..(2 * nh * n_splits) {
            pml[i * 2] = ((i as f32) * 0.13).sin() * 2.0;
            pml[i * 2 + 1] = if i % 7 == 0 { 0.0 } else { 0.5 + ((i as f32) * 0.07).cos().abs() };
        }
        let bq2 = device.new_buffer_from_slice(&q2).unwrap();
        let bpo = device.new_buffer_from_slice(&po).unwrap();
        let bpml = device.new_buffer_from_slice(&pml).unwrap();
        let bo_ref = device.new_buffer_shared(2 * nh * hd * 4).unwrap();
        let bo_new = device.new_buffer_shared(2 * nh * hd * 4).unwrap();
        {
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            for t in 0..2usize {
                let rp = UAttnSplitParams {
                    kv_layer_off: 0, n_head: nh as u32, n_head_kv: 2, head_dim: hd as u32,
                    q_head_stride: q_stride as u32, has_q_gate: 1, kv_cap: 1024, pos: 700 + t as u32,
                    is_swa: 0, n_swa: 0, n_splits: n_splits as u32, scale: 1.0 / 16.0, _pad: 4,
                };
                enc.set_pipeline(&pso_red1);
                enc.set_buffer(&bq2, t * nh * q_stride * 4, 0);
                enc.set_buffer(&bpo, t * nh * n_splits * hd * 4, 1);
                enc.set_buffer(&bpml, t * nh * n_splits * 2 * 4, 2);
                enc.set_buffer(&bo_ref, t * nh * hd * 4, 3);
                enc.set_bytes(&rp, 4);
                enc.dispatch_threadgroups(MtlSize::new(nh / 4, 1, 1), MtlSize::new(32, 4, 1));
            }
            let rp2 = UAttnSplitParams {
                kv_layer_off: 0, n_head: nh as u32, n_head_kv: 2, head_dim: hd as u32,
                q_head_stride: q_stride as u32, has_q_gate: 1, kv_cap: 1024, pos: 700,
                is_swa: 0, n_swa: 0, n_splits: n_splits as u32, scale: 1.0 / 16.0, _pad: 4,
            };
            enc.set_pipeline(&pso_red2);
            enc.set_buffer(&bq2, 0, 0);
            enc.set_buffer(&bpo, 0, 1);
            enc.set_buffer(&bpml, 0, 2);
            enc.set_buffer(&bo_new, 0, 3);
            enc.set_bytes(&rp2, 4);
            enc.dispatch_threadgroups(MtlSize::new(nh, 2, 1), MtlSize::new(32, 1, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();
        }
        let sr = unsafe { bo_ref.as_slice::<f32>(2 * nh * hd) };
        let sn = unsafe { bo_new.as_slice::<f32>(2 * nh * hd) };
        let max_red_err = sr.iter().zip(sn).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_red_err < 1e-6, "u_fdec_reduce_t2_256 mismatch: {max_red_err}");

        // 4. Metal 4 u_mm_dh16_2sg_q8_0 & u_mm_dh128_db parity + GPU microbenchmark on real shapes!
        if device.supports_metal4() {
            let lib4 = device.compile_library_metal4(UNIVERSAL_M4_MSL).expect("compile universal_m4.metal");
            let pso_dh16_q8 = device.new_pipeline(&lib4, "u_mm_dh16_2sg_q8_0").unwrap();
            let pso_dh32_q8 = device.new_pipeline(&lib4, "u_mm_dh32_2sg_q8_0").unwrap();
            let pso_dh64_q8 = device.new_pipeline(&lib4, "u_mm_dh64_2sg_db_q8_0").unwrap();
            let pso_dh128_q8 = device.new_pipeline(&lib4, "u_mm_dh128_q8_0").unwrap();
            let pso_dh32_q4k = device.new_pipeline(&lib4, "u_mm_dh32_2sg_q4_k").unwrap();
            let pso_dh64_q4k = device.new_pipeline(&lib4, "u_mm_dh64_2sg_db_q4_k").unwrap();
            let pso_dh128_q4k = device.new_pipeline(&lib4, "u_mm_dh128_q4_k").unwrap();

            // Helper to build deterministic valid Q8_0 / Q4_K weights
            let make_weights = |ty: GgmlType, n: usize, k: usize| -> MetalBuffer {
                let rb = ty.row_bytes(k);
                let mut raw = vec![0u8; n * rb];
                let mut seed = 0xCAFE_BABEu64 ^ (ty as u64) ^ (n as u64);
                let mut next_u8 = || -> u8 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 33) as u8
                };
                match ty {
                    GgmlType::Q8_0 => {
                        for r in 0..n {
                            for b in 0..(k / 32) {
                                let o = r * rb + b * 34;
                                let d = crate::quant::f32_to_f16(0.015 + ((r + b) % 7) as f32 * 0.004);
                                raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
                                for j in 0..32 {
                                    raw[o + 2 + j] = ((next_u8() as i8) / 2) as u8;
                                }
                            }
                        }
                    }
                    GgmlType::Q4K => {
                        for r in 0..n {
                            for b in 0..(k / 256) {
                                let o = r * rb + b * 144;
                                let d = crate::quant::f32_to_f16(0.02);
                                let dmin = crate::quant::f32_to_f16(0.005);
                                raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
                                raw[o + 2..o + 4].copy_from_slice(&dmin.to_le_bytes());
                                for j in 4..144 {
                                    raw[o + j] = next_u8() & 0x3F;
                                }
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                device.new_buffer_from_slice(&raw).unwrap()
            };

            // 4a. Parity: u_mm_dh16_2sg_q8_0 (T=13 & T=16, add_res=0 & 1) vs u_mm_dh32_2sg_q8_0
            let (n_p, k_p) = (512usize, 512usize);
            let bw_q8 = make_weights(GgmlType::Q8_0, n_p, k_p);
            for &t_test in &[13usize, 16usize] {
                let x_h: Vec<u16> = (0..(t_test * k_p))
                    .map(|i| crate::quant::f32_to_f16(((i as f32) * 0.023).sin() * 0.4))
                    .collect();
                let bx = device.new_buffer_from_slice(&x_h).unwrap();
                for add_res in [0u32, 1u32] {
                    let init_y: Vec<f32> = (0..(t_test * n_p)).map(|i| ((i as f32) * 0.011).cos()).collect();
                    let by_ref = device.new_buffer_from_slice(&init_y).unwrap();
                    let by_new = device.new_buffer_from_slice(&init_y).unwrap();
                    let p = UMmDhParams { w_off: 0, ty: 8, k: k_p as u32, n: n_p as u32, t_len: t_test as u32, add_res, _pad: 0 };
                    let pool = AutoreleasePool::new();
                    let cb = queue.command_buffer(&pool);
                    let enc = cb.compute_encoder();
                    enc.set_pipeline(&pso_dh32_q8);
                    enc.set_buffer(&bw_q8, 0, 0); enc.set_buffer(&bx, 0, 1); enc.set_buffer(&by_ref, 0, 2); enc.set_bytes(&p, 3);
                    enc.dispatch_threadgroups(MtlSize::new(t_test.div_ceil(64), n_p.div_ceil(32), 1), MtlSize::new(32, 2, 1));
                    enc.set_pipeline(&pso_dh16_q8);
                    enc.set_buffer(&bw_q8, 0, 0); enc.set_buffer(&bx, 0, 1); enc.set_buffer(&by_new, 0, 2); enc.set_bytes(&p, 3);
                    enc.dispatch_threadgroups(MtlSize::new(t_test.div_ceil(16), n_p.div_ceil(32), 1), MtlSize::new(32, 2, 1));
                    enc.end();
                    cb.commit();
                    cb.wait_until_completed();
                    let r = unsafe { by_ref.as_slice::<f32>(t_test * n_p) };
                    let v = unsafe { by_new.as_slice::<f32>(t_test * n_p) };
                    let err = r.iter().zip(v).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(err < 2e-3, "u_mm_dh16_2sg_q8_0 T={t_test} add_res={add_res} mismatch: {err}");
                }
            }

            // 4b. Parity: u_mm_dh128_q8_0 & u_mm_dh128_q4_k (T=300 non-multiple of 128, add_res=0 & 1)
            let bw_q4k = make_weights(GgmlType::Q4K, n_p, k_p);
            for (label, ty, bw, pso_ref, pso_128) in [
                ("q8_0", 8u32, &bw_q8, &pso_dh32_q8, &pso_dh128_q8),
                ("q4_k", 12u32, &bw_q4k, &pso_dh32_q4k, &pso_dh128_q4k),
            ] {
                let t_test = 300usize;
                let x_h: Vec<u16> = (0..(t_test * k_p))
                    .map(|i| crate::quant::f32_to_f16(((i as f32) * 0.019).sin() * 0.35))
                    .collect();
                let bx = device.new_buffer_from_slice(&x_h).unwrap();
                for add_res in [0u32, 1u32] {
                    let init_y: Vec<f32> = (0..(t_test * n_p)).map(|i| ((i as f32) * 0.017).cos()).collect();
                    let by_ref = device.new_buffer_from_slice(&init_y).unwrap();
                    let by_128 = device.new_buffer_from_slice(&init_y).unwrap();
                    let p = UMmDhParams { w_off: 0, ty, k: k_p as u32, n: n_p as u32, t_len: t_test as u32, add_res, _pad: 0 };
                    let pool = AutoreleasePool::new();
                    let cb = queue.command_buffer(&pool);
                    let enc = cb.compute_encoder();
                    enc.set_pipeline(pso_ref);
                    enc.set_buffer(bw, 0, 0); enc.set_buffer(&bx, 0, 1); enc.set_buffer(&by_ref, 0, 2); enc.set_bytes(&p, 3);
                    enc.dispatch_threadgroups(MtlSize::new(t_test.div_ceil(64), n_p.div_ceil(32), 1), MtlSize::new(32, 2, 1));
                    enc.set_pipeline(pso_128);
                    enc.set_buffer(bw, 0, 0); enc.set_buffer(&bx, 0, 1); enc.set_buffer(&by_128, 0, 2); enc.set_bytes(&p, 3);
                    enc.dispatch_threadgroups(MtlSize::new(t_test.div_ceil(128), n_p.div_ceil(32), 1), MtlSize::new(32, 4, 1));
                    enc.end();
                    cb.commit();
                    cb.wait_until_completed();
                    let r = unsafe { by_ref.as_slice::<f32>(t_test * n_p) };
                    let v = unsafe { by_128.as_slice::<f32>(t_test * n_p) };
                    let err = r.iter().zip(v).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(err < 2e-3, "u_mm_dh128_{label} T={t_test} add_res={add_res} mismatch: {err}");
                }
            }

            // 4c. Microbenchmark on real Gemma-4-31B Q8_0 shapes & Qwen Q4_K shapes!
            let bench_gemm = |pso: &MetalPipeline, bw: &MetalBuffer, bx: &MetalBuffer, by: &MetalBuffer,
                              ty: u32, n: usize, k: usize, t: usize, nrb: usize, nsg: usize| -> f64 {
                let p = UMmDhParams { w_off: 0, ty, k: k as u32, n: n as u32, t_len: t as u32, add_res: 0, _pad: 0 };
                let mut best = f64::INFINITY;
                for it in 0..6 {
                    let pool = AutoreleasePool::new();
                    let cb = queue.command_buffer(&pool);
                    let enc = cb.compute_encoder();
                    enc.set_pipeline(pso);
                    enc.set_buffer(bw, 0, 0); enc.set_buffer(bx, 0, 1); enc.set_buffer(by, 0, 2); enc.set_bytes(&p, 3);
                    enc.dispatch_threadgroups(MtlSize::new(t.div_ceil(nrb), n.div_ceil(32), 1), MtlSize::new(32, nsg, 1));
                    enc.end();
                    cb.commit();
                    cb.wait_until_completed();
                    if it > 1 {
                        best = best.min(cb.gpu_duration_ms());
                    }
                }
                best
            };

            // Gemma-4-31B Q8_0 FFN Gate/Up: N=21504, K=5376
            let (ng, kg) = (21504usize, 5376usize);
            let bw_g = make_weights(GgmlType::Q8_0, ng, kg);
            let bx_g = device.new_buffer_private(1024 * kg * 2).unwrap();
            let by_g = device.new_buffer_private(1024 * ng * 4).unwrap();
            for &t in &[10usize, 12usize, 16usize] {
                let t16 = bench_gemm(&pso_dh16_q8, &bw_g, &bx_g, &by_g, 8, ng, kg, t, 16, 2);
                let t32 = bench_gemm(&pso_dh32_q8, &bw_g, &bx_g, &by_g, 8, ng, kg, t, 64, 2);
                eprintln!("[M4 bench Q8_0 {ng}x{kg} T={t}] dh16_2sg={t16:.3}ms vs dh32_2sg={t32:.3}ms");
            }
            for &t in &[128usize, 512usize, 1024usize] {
                let t32 = bench_gemm(&pso_dh32_q8, &bw_g, &bx_g, &by_g, 8, ng, kg, t, 64, 2);
                let t64 = bench_gemm(&pso_dh64_q8, &bw_g, &bx_g, &by_g, 8, ng, kg, t, 64, 2);
                let t128 = bench_gemm(&pso_dh128_q8, &bw_g, &bx_g, &by_g, 8, ng, kg, t, 128, 4);
                eprintln!("[M4 bench Q8_0 {ng}x{kg} T={t}] dh32_2sg={t32:.3}ms  dh64_2sg_db={t64:.3}ms  dh128_db={t128:.3}ms");
            }
            // Gemma-4-31B Q8_0 FFN Down: N=5376, K=21504
            let (nd, kd) = (5376usize, 21504usize);
            let bw_d = make_weights(GgmlType::Q8_0, nd, kd);
            let bx_d = device.new_buffer_private(1024 * kd * 2).unwrap();
            let by_d = device.new_buffer_private(1024 * nd * 4).unwrap();
            for &t in &[12usize, 16usize] {
                let t16 = bench_gemm(&pso_dh16_q8, &bw_d, &bx_d, &by_d, 8, nd, kd, t, 16, 2);
                let t64 = bench_gemm(&pso_dh64_q8, &bw_d, &bx_d, &by_d, 8, nd, kd, t, 64, 2);
                eprintln!("[M4 bench Q8_0 {nd}x{kd} T={t}] dh16_2sg={t16:.3}ms vs dh64_2sg_db={t64:.3}ms");
            }
            for &t in &[512usize, 1024usize] {
                let t32 = bench_gemm(&pso_dh32_q8, &bw_d, &bx_d, &by_d, 8, nd, kd, t, 64, 2);
                let t64 = bench_gemm(&pso_dh64_q8, &bw_d, &bx_d, &by_d, 8, nd, kd, t, 64, 2);
                let t128 = bench_gemm(&pso_dh128_q8, &bw_d, &bx_d, &by_d, 8, nd, kd, t, 128, 4);
                eprintln!("[M4 bench Q8_0 {nd}x{kd} T={t}] dh32_2sg={t32:.3}ms  dh64_2sg_db={t64:.3}ms  dh128_db={t128:.3}ms");
            }

            // Q4_K dense projection shape: N=8192, K=2048
            let (nq, kq) = (8192usize, 2048usize);
            let bw_q = make_weights(GgmlType::Q4K, nq, kq);
            let bx_q = device.new_buffer_private(1024 * kq * 2).unwrap();
            let by_q = device.new_buffer_private(1024 * nq * 4).unwrap();
            for &t in &[128usize, 512usize, 1024usize] {
                let t32 = bench_gemm(&pso_dh32_q4k, &bw_q, &bx_q, &by_q, 12, nq, kq, t, 64, 2);
                let t64 = bench_gemm(&pso_dh64_q4k, &bw_q, &bx_q, &by_q, 12, nq, kq, t, 64, 2);
                let t128 = bench_gemm(&pso_dh128_q4k, &bw_q, &bx_q, &by_q, 12, nq, kq, t, 128, 4);
                eprintln!("[M4 bench Q4_K {nq}x{kq} T={t}] dh32_2sg={t32:.3}ms  dh64_2sg_db={t64:.3}ms  dh128_db={t128:.3}ms");
            }
        }
    }

    #[test]
    fn test_loop12_2d_sampling_and_m4_small_t_attn_parity() {
        let device = MetalDevice::system_default().expect("Metal device");
        let queue = device.new_queue().expect("queue");
        let lib = device.compile_library(UNIVERSAL_MSL).expect("compile universal.metal");

        let pso_s1 = device.new_pipeline(&lib, "u_argmax_s1").unwrap();
        let pso_s2 = device.new_pipeline(&lib, "u_argmax_s2").unwrap();
        let pso_prep = device.new_pipeline(&lib, "u_sample_prep").unwrap();
        let pso_hist = device.new_pipeline(&lib, "u_sample_hist").unwrap();
        let pso_cut = device.new_pipeline(&lib, "u_sample_cutoff").unwrap();
        let pso_col = device.new_pipeline(&lib, "u_sample_collect").unwrap();

        // 1. 2D-batched GPU Greedy & Stochastic Candidate Extraction (T=16, Gemma-4 vocab=262144!)
        let t_len = 16usize;
        let vocab = 262_144usize;
        let n_blocks = (vocab + 1023) / 1024;
        let mut logits = vec![-12.0f32; t_len * vocab];
        let mut expected_argmax = vec![0u32; t_len];
        for t in 0..t_len {
            let base = t * vocab;
            let peak = (t * 15_431 + 777) % vocab;
            expected_argmax[t] = peak as u32;
            logits[base + peak] = 14.5 + (t as f32) * 0.1;
            // Sprinkle 40 runner-up candidates per row
            for j in 1..=40usize {
                let idx = (peak + j * 131) % vocab;
                logits[base + idx] = 14.5 + (t as f32) * 0.1 - (j as f32) * 0.08;
            }
        }
        // Ties within a SIMD group and across blocks must select the lowest ID.
        logits[11] = logits[777];
        logits[256] = logits[777];
        logits[2048] = logits[777];
        expected_argmax[0] = 11;
        let blog = device.new_buffer_from_slice(&logits).unwrap();
        let bvals = device.new_buffer_private(t_len * n_blocks * 4).unwrap();
        let bidxs = device.new_buffer_private(t_len * n_blocks * 4).unwrap();
        let bout_g = device.new_buffer_shared(t_len * 4).unwrap();
        let bmeta_2d = device.new_buffer_shared(t_len * 4 * 4).unwrap();
        let bcid_2d = device.new_buffer_shared(t_len * 1024 * 4).unwrap();
        let bcval_2d = device.new_buffer_shared(t_len * 1024 * 4).unwrap();
        let bmeta_ref = device.new_buffer_shared(t_len * 4 * 4).unwrap();
        let bcid_ref = device.new_buffer_shared(t_len * 1024 * 4).unwrap();
        let bcval_ref = device.new_buffer_shared(t_len * 1024 * 4).unwrap();
        let bhist = device.new_buffer_shared(t_len * 128 * 4).unwrap();
        let bring = device.new_buffer_shared(68 * 4).unwrap();
        let bout_dummy = device.new_buffer_shared(4 * 4).unwrap();
        unsafe {
            bhist.as_mut_slice::<u32>(t_len * 128).fill(0);
            bring.as_mut_slice::<u32>(68).fill(7);
        }
        let vocab_u32 = vocab as u32;
        let nb_u32 = n_blocks as u32;
        let slot0 = 0u32;
        let sp = crate::metal::GpuSampleParams {
            vocab_size: vocab_u32,
            n_blocks: nb_u32,
            out_slot: 0,
            top_k: 64,
            temperature: 1.0,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            rng_lo: 1,
            rng_hi: 2,
            _pad: 2,
        };

        // 1a. Greedy 2D parity
        {
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso_s1);
            enc.set_buffer(&blog, 0, 0); enc.set_buffer(&bvals, 0, 1); enc.set_buffer(&bidxs, 0, 2);
            enc.set_bytes(&vocab_u32, 3);
            enc.dispatch_threadgroups(MtlSize::new(n_blocks, t_len, 1), MtlSize::new(256, 1, 1));
            enc.set_pipeline(&pso_s2);
            enc.set_buffer(&bvals, 0, 0); enc.set_buffer(&bidxs, 0, 1); enc.set_buffer(&bout_g, 0, 2);
            enc.set_bytes(&nb_u32, 3); enc.set_bytes(&slot0, 4);
            enc.dispatch_threadgroups(MtlSize::new(1, t_len, 1), MtlSize::new(256, 1, 1));
            enc.end();
            cb.commit();
            cb.wait_until_completed();
        }
        let got_g = unsafe { bout_g.as_slice::<u32>(t_len) };
        assert_eq!(got_g, &expected_argmax[..], "2D argmax mismatch");

        // 1b. Stochastic 2D (5 dispatches) vs Serial (80 dispatches) parity + timing
        let mut ms_serial = f64::INFINITY;
        let mut ms_2d = f64::INFINITY;
        for it in 0..4 {
            let pool = AutoreleasePool::new();
            let cb_s = queue.command_buffer(&pool);
            let enc = cb_s.compute_encoder();
            for t in 0..t_len {
                let lo = t * vocab * 4;
                let mo = t * 4 * 4;
                let co = t * 1024 * 4;
                enc.set_pipeline(&pso_s1);
                enc.set_buffer(&blog, lo, 0); enc.set_buffer(&bvals, 0, 1); enc.set_buffer(&bidxs, 0, 2);
                enc.set_bytes(&vocab_u32, 3);
                enc.dispatch_threadgroups(MtlSize::new(n_blocks, 1, 1), MtlSize::new(256, 1, 1));
                enc.set_pipeline(&pso_prep);
                enc.set_buffer(&bvals, 0, 0); enc.set_buffer(&bidxs, 0, 1); enc.set_buffer(&bmeta_ref, mo, 2);
                enc.set_buffer(&bcid_ref, co, 3); enc.set_buffer(&bcval_ref, co, 4);
                enc.set_buffer(&bout_dummy, 0, 5); enc.set_buffer(&bring, 0, 6); enc.set_bytes(&sp, 7);
                enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(256, 1, 1));
                enc.set_pipeline(&pso_hist);
                enc.set_buffer(&blog, lo, 0); enc.set_buffer(&bmeta_ref, mo, 1); enc.set_buffer(&bhist, 0, 2);
                enc.set_bytes(&sp, 3);
                enc.dispatch_threadgroups(MtlSize::new(n_blocks, 1, 1), MtlSize::new(256, 1, 1));
                enc.set_pipeline(&pso_cut);
                enc.set_buffer(&bmeta_ref, mo, 0); enc.set_buffer(&bhist, 0, 1); enc.set_bytes(&sp, 2);
                enc.dispatch_threadgroups(MtlSize::new(1, 1, 1), MtlSize::new(128, 1, 1));
                enc.set_pipeline(&pso_col);
                enc.set_buffer(&blog, lo, 0); enc.set_buffer(&bmeta_ref, mo, 1);
                enc.set_buffer(&bcid_ref, co, 2); enc.set_buffer(&bcval_ref, co, 3); enc.set_bytes(&sp, 4);
                enc.dispatch_threadgroups(MtlSize::new(n_blocks, 1, 1), MtlSize::new(256, 1, 1));
            }
            enc.end();
            cb_s.commit();
            cb_s.wait_until_completed();
            if it > 0 { ms_serial = ms_serial.min(cb_s.gpu_duration_ms()); }

            let cb_2d = queue.command_buffer(&pool);
            let enc2 = cb_2d.compute_encoder();
            enc2.set_pipeline(&pso_s1);
            enc2.set_buffer(&blog, 0, 0); enc2.set_buffer(&bvals, 0, 1); enc2.set_buffer(&bidxs, 0, 2);
            enc2.set_bytes(&vocab_u32, 3);
            enc2.dispatch_threadgroups(MtlSize::new(n_blocks, t_len, 1), MtlSize::new(256, 1, 1));
            enc2.set_pipeline(&pso_prep);
            enc2.set_buffer(&bvals, 0, 0); enc2.set_buffer(&bidxs, 0, 1); enc2.set_buffer(&bmeta_2d, 0, 2);
            enc2.set_buffer(&bcid_2d, 0, 3); enc2.set_buffer(&bcval_2d, 0, 4);
            enc2.set_buffer(&bout_dummy, 0, 5); enc2.set_buffer(&bring, 0, 6); enc2.set_bytes(&sp, 7);
            enc2.dispatch_threadgroups(MtlSize::new(1, t_len, 1), MtlSize::new(256, 1, 1));
            enc2.set_pipeline(&pso_hist);
            enc2.set_buffer(&blog, 0, 0); enc2.set_buffer(&bmeta_2d, 0, 1); enc2.set_buffer(&bhist, 0, 2);
            enc2.set_bytes(&sp, 3);
            enc2.dispatch_threadgroups(MtlSize::new(n_blocks, t_len, 1), MtlSize::new(256, 1, 1));
            enc2.set_pipeline(&pso_cut);
            enc2.set_buffer(&bmeta_2d, 0, 0); enc2.set_buffer(&bhist, 0, 1); enc2.set_bytes(&sp, 2);
            enc2.dispatch_threadgroups(MtlSize::new(1, t_len, 1), MtlSize::new(128, 1, 1));
            enc2.set_pipeline(&pso_col);
            enc2.set_buffer(&blog, 0, 0); enc2.set_buffer(&bmeta_2d, 0, 1);
            enc2.set_buffer(&bcid_2d, 0, 2); enc2.set_buffer(&bcval_2d, 0, 3); enc2.set_bytes(&sp, 4);
            enc2.dispatch_threadgroups(MtlSize::new(n_blocks, t_len, 1), MtlSize::new(256, 1, 1));
            enc2.end();
            cb_2d.commit();
            cb_2d.wait_until_completed();
            if it > 0 { ms_2d = ms_2d.min(cb_2d.gpu_duration_ms()); }
        }
        eprintln!("[Loop12 2D sample T=16 V=262144] serial_80={ms_serial:.3}ms vs batched_5={ms_2d:.3}ms");
        let mr = unsafe { bmeta_ref.as_slice::<u32>(t_len * 4) };
        let m2 = unsafe { bmeta_2d.as_slice::<u32>(t_len * 4) };
        let cr = unsafe { bcid_ref.as_slice::<u32>(t_len * 1024) };
        let c2 = unsafe { bcid_2d.as_slice::<u32>(t_len * 1024) };
        let hist_after = unsafe { bhist.as_slice::<u32>(t_len * 128) };
        assert!(hist_after.iter().all(|&x| x == 0), "sample_hist not zeroed across all 16 rows!");
        assert_eq!(unsafe { bring.as_slice::<u32>(2) }, &[7, 7], "recent_ring mutated in multi-row mode!");
        for t in 0..t_len {
            assert_eq!(m2[t * 4], mr[t * 4], "row {t} max_l mismatch");
            assert_eq!(m2[t * 4 + 1], expected_argmax[t], "row {t} argmax mismatch");
            assert_eq!(m2[t * 4 + 2], mr[t * 4 + 2], "row {t} cand_cnt mismatch");
            assert_eq!(m2[t * 4 + 3], mr[t * 4 + 3], "row {t} cutoff mismatch");
            let cnt = (m2[t * 4 + 2] as usize).min(1024);
            let mut s_r: Vec<u32> = cr[t * 1024..t * 1024 + cnt].to_vec();
            let mut s_2: Vec<u32> = c2[t * 1024..t * 1024 + cnt].to_vec();
            s_r.sort_unstable();
            s_2.sort_unstable();
            assert_eq!(s_2, s_r, "row {t} candidate set mismatch");
        }

        // 2. Metal 4 flash_prefill_m4_{256,512} at T=6,8,12,15 parity + GPU bench vs flash_attn_f16
        if device.supports_metal4() {
            let lib4 = device.compile_library_metal4(UNIVERSAL_M4_MSL).expect("compile M4");
            let pso_fa = device.new_pipeline(&lib, "u_flash_attn_f16").unwrap();
            let pso_m4_256 = device.new_pipeline(&lib4, "u_flash_prefill_m4_256").unwrap();
            let pso_m4_512 = device.new_pipeline(&lib4, "u_flash_prefill_m4_512").unwrap();
            for &(hd, n_head, n_head_kv, pos0, is_swa, n_swa, pso_m4) in &[
                (256usize, 32usize, 16usize, 1024usize, 1u32, 1024usize, &pso_m4_256),
                (512usize, 32usize, 4usize, 4096usize, 0u32, 0usize, &pso_m4_512),
            ] {
                let kv_cap = if is_swa != 0 { 2048 } else { 4200 };
                let scale = 1.0f32 / (hd as f32).sqrt();
                let bk = device.new_buffer_shared(kv_cap * n_head_kv * hd * 2).unwrap();
                let bv = device.new_buffer_shared(kv_cap * n_head_kv * hd * 2).unwrap();
                unsafe {
                    for (i, v) in bk.as_mut_slice::<u16>(kv_cap * n_head_kv * hd).iter_mut().enumerate() {
                        *v = crate::quant::f32_to_f16((((i as u32).wrapping_mul(22695477) >> 16) as f32 / 32768.0 - 1.0) * 0.25);
                    }
                    for (i, v) in bv.as_mut_slice::<u16>(kv_cap * n_head_kv * hd).iter_mut().enumerate() {
                        *v = crate::quant::f32_to_f16((((i as u32).wrapping_mul(1103515245) >> 16) as f32 / 32768.0 - 1.0) * 0.25);
                    }
                }
                for &tl in &[6usize, 8, 12, 15] {
                    let bq = device.new_buffer_shared(tl * n_head * hd * 4).unwrap();
                    unsafe {
                        for (i, v) in bq.as_mut_slice::<f32>(tl * n_head * hd).iter_mut().enumerate() {
                            *v = (((i as u32).wrapping_mul(1664525) >> 16) as f32 / 32768.0 - 1.0) * 0.4;
                        }
                    }
                    let bo_fa = device.new_buffer_shared(tl * n_head * hd * 4).unwrap();
                    let bo_m4 = device.new_buffer_shared(tl * n_head * hd * 2).unwrap();
                    let ap = UAttnParams {
                        kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32,
                        head_dim: hd as u32, q_head_stride: hd as u32, has_q_gate: 0,
                        kv_cap: kv_cap as u32, pos_start: pos0 as u32, is_swa, n_swa: n_swa as u32, scale,
                    };
                    let fp = UFlashPrefillM4Params {
                        kv_layer_off: 0, n_head: n_head as u32, n_head_kv: n_head_kv as u32,
                        head_dim: hd as u32, q_head_stride: hd as u32, has_q_gate: 0,
                        kv_cap: kv_cap as u32, pos_start: pos0 as u32, is_swa, n_swa: n_swa as u32,
                        t_len: tl as u32, scale,
                    };
                    let mut ms_fa = f64::INFINITY;
                    let mut ms_m4 = f64::INFINITY;
                    for it in 0..4 {
                        let pool = AutoreleasePool::new();
                        let cb1 = queue.command_buffer(&pool);
                        let e1 = cb1.compute_encoder();
                        e1.set_pipeline(&pso_fa);
                        e1.set_buffer(&bq, 0, 0); e1.set_buffer(&bk, 0, 1); e1.set_buffer(&bv, 0, 2);
                        e1.set_buffer(&bo_fa, 0, 3); e1.set_bytes(&ap, 4);
                        e1.dispatch_threadgroups(MtlSize::new(n_head, tl, 1), MtlSize::new(32, 4, 1));
                        e1.end(); cb1.commit(); cb1.wait_until_completed();
                        if it > 0 { ms_fa = ms_fa.min(cb1.gpu_duration_ms()); }

                        let cb2 = queue.command_buffer(&pool);
                        let e2 = cb2.compute_encoder();
                        e2.set_pipeline(pso_m4);
                        e2.set_buffer(&bq, 0, 0); e2.set_buffer(&bk, 0, 1); e2.set_buffer(&bv, 0, 2);
                        e2.set_buffer(&bo_m4, 0, 3); e2.set_bytes(&fp, 4);
                        e2.dispatch_threadgroups(MtlSize::new(n_head, (tl + 15) / 16, 1), MtlSize::new(32, 4, 1));
                        e2.end(); cb2.commit(); cb2.wait_until_completed();
                        if it > 0 { ms_m4 = ms_m4.min(cb2.gpu_duration_ms()); }
                    }
                    let s_fa = unsafe { bo_fa.as_slice::<f32>(tl * n_head * hd) };
                    let s_m4 = unsafe { bo_m4.as_slice::<u16>(tl * n_head * hd) };
                    let max_err = s_fa.iter().zip(s_m4).map(|(a, &b)| (a - crate::quant::f16_to_f32(b)).abs()).fold(0.0f32, f32::max);
                    eprintln!("[Loop12 Attn HD={hd} pos={pos0} T={tl}] flash_attn_f16={ms_fa:.3}ms vs m4_prefill={ms_m4:.3}ms (err={max_err:.5})");
                    assert!(max_err < 2e-3, "HD={hd} T={tl} M4 prefill mismatch: {max_err}");
                }
            }
        }
    }

    #[test]
    fn test_loop13_moe_k64_64_128_and_dh16_verify_bench() {
        let device = MetalDevice::system_default().expect("Metal device");
        if !device.supports_metal4() {
            return;
        }
        let queue = device.new_queue().expect("queue");
        let lib = device.compile_library(UNIVERSAL_MSL).expect("compile MSL3");
        let lib4 = device.compile_library_metal4(UNIVERSAL_M4_MSL).expect("compile M4");

        // 1. Parity + GPU bench: k64_32x64 (NSG=2 DB) & k64_32x128 (NSG=4 DB) vs db_32x64 (NK=32) across Q4_0, Q8_0, Q4_K, Q5_K!
        let make_moe_w = |ty: GgmlType, n_exp: usize, rows: usize, k: usize| -> MetalBuffer {
            let rb = ty.row_bytes(k);
            let mut raw = vec![0u8; n_exp * rows * rb];
            let mut seed = 0xDEAD_BEEFu64 ^ (ty as u64) ^ (rows as u64);
            let mut next_u8 = || -> u8 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as u8
            };
            for r in 0..(n_exp * rows) {
                match ty {
                    GgmlType::Q4_0 => {
                        for b in 0..(k / 32) {
                            let o = r * rb + b * 18;
                            let d = crate::quant::f32_to_f16(0.03);
                            raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
                            for j in 2..18 { raw[o + j] = next_u8(); }
                        }
                    }
                    GgmlType::Q8_0 => {
                        for b in 0..(k / 32) {
                            let o = r * rb + b * 34;
                            let d = crate::quant::f32_to_f16(0.015);
                            raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
                            for j in 2..34 { raw[o + j] = ((next_u8() as i8) / 2) as u8; }
                        }
                    }
                    GgmlType::Q4K => {
                        for b in 0..(k / 256) {
                            let o = r * rb + b * 144;
                            let d = crate::quant::f32_to_f16(0.02);
                            let dm = crate::quant::f32_to_f16(0.005);
                            raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
                            raw[o + 2..o + 4].copy_from_slice(&dm.to_le_bytes());
                            for j in 4..144 { raw[o + j] = next_u8() & 0x3F; }
                        }
                    }
                    GgmlType::Q5K => {
                        for b in 0..(k / 256) {
                            let o = r * rb + b * 176;
                            let d = crate::quant::f32_to_f16(0.02);
                            let dm = crate::quant::f32_to_f16(0.005);
                            raw[o..o + 2].copy_from_slice(&d.to_le_bytes());
                            raw[o + 2..o + 4].copy_from_slice(&dm.to_le_bytes());
                            for j in 4..176 { raw[o + j] = next_u8() & 0x3F; }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            device.new_buffer_from_slice(&raw).unwrap()
        };

        // Parity across Q4_0, Q8_0, Q4_K, Q5_K with ragged counts (37, 63, 100)!
        let n_exp = 4usize;
        let k_embd = 512usize;
        let n_ff = 256usize;
        let cnts = [37u32, 63u32, 100u32]; // total = 200 tokens
        let total = 200usize;
        let x_h: Vec<u16> = (0..(total * k_embd))
            .map(|i| crate::quant::f32_to_f16(((i as f32) * 0.021).sin() * 0.35))
            .collect();
        let act_h: Vec<u16> = (0..(total * n_ff))
            .map(|i| crate::quant::f32_to_f16(((i as f32) * 0.031).cos() * 0.35))
            .collect();
        let hids: Vec<u32> = (0..total as u32).collect();
        let ws: Vec<f32> = (0..total).map(|i| 0.25 + (i % 5) as f32 * 0.1).collect();
        let bx = device.new_buffer_from_slice(&x_h).unwrap();
        let bact = device.new_buffer_from_slice(&act_h).unwrap();
        let bhids = device.new_buffer_from_slice(&hids).unwrap();
        let bws = device.new_buffer_from_slice(&ws).unwrap();
        let bsc = device.new_buffer_from_slice(&[1.0f32; 4]).unwrap();

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct TileDesc { exp_id: u32, base_idx: u32, count: u32, _pad: u32 }
        // Tiles for tile_b=64 (splits 100 into 64+36) vs tile_b=128 (keeps 100 in 1 tile!)
        let tiles64 = vec![
            TileDesc { exp_id: 0, base_idx: 0, count: 37, _pad: 0 },
            TileDesc { exp_id: 1, base_idx: 37, count: 63, _pad: 0 },
            TileDesc { exp_id: 2, base_idx: 100, count: 64, _pad: 0 },
            TileDesc { exp_id: 2, base_idx: 164, count: 36, _pad: 0 },
        ];
        let tiles128 = vec![
            TileDesc { exp_id: 0, base_idx: 0, count: 37, _pad: 0 },
            TileDesc { exp_id: 1, base_idx: 37, count: 63, _pad: 0 },
            TileDesc { exp_id: 2, base_idx: 100, count: 100, _pad: 0 },
        ];
        let bt64 = device.new_buffer_from_slice(&tiles64).unwrap();
        let bt128 = device.new_buffer_from_slice(&tiles128).unwrap();
        let bnt64 = device.new_buffer_from_slice(&[4u32]).unwrap();
        let bnt128 = device.new_buffer_from_slice(&[3u32]).unwrap();

        for (suf, ty) in [("q4_0", GgmlType::Q4_0), ("q8_0", GgmlType::Q8_0), ("q4_k", GgmlType::Q4K), ("q5_k", GgmlType::Q5K)] {
            let p_gu_ref = device.new_pipeline(&lib4, &format!("u_moe_gu_1ct_32x64_{suf}")).unwrap();
            let p_gu_64  = device.new_pipeline(&lib4, &format!("u_moe_gu_1ct_k64_32x64_{suf}")).unwrap();
            let p_gu_128 = device.new_pipeline(&lib4, &format!("u_moe_gu_1ct_k64_32x128_{suf}")).unwrap();
            let p_dn_ref = device.new_pipeline(&lib4, &format!("u_moe_down_db_32x64_{suf}")).unwrap();
            let p_dn_64  = device.new_pipeline(&lib4, &format!("u_moe_down_k64_32x64_{suf}")).unwrap();
            let p_dn_128 = device.new_pipeline(&lib4, &format!("u_moe_down_k64_32x128_{suf}")).unwrap();

            let bwg = make_moe_w(ty, n_exp, n_ff, k_embd);
            let bwu = make_moe_w(ty, n_exp, n_ff, k_embd);
            let bwd = make_moe_w(ty, n_exp, k_embd, n_ff);
            let g_ref = device.new_buffer_shared(total * n_ff * 4).unwrap();
            let u_ref = device.new_buffer_shared(total * n_ff * 4).unwrap();
            let g_64  = device.new_buffer_shared(total * n_ff * 4).unwrap();
            let u_64  = device.new_buffer_shared(total * n_ff * 4).unwrap();
            let g_128 = device.new_buffer_shared(total * n_ff * 4).unwrap();
            let u_128 = device.new_buffer_shared(total * n_ff * 4).unwrap();
            let y_ref = device.new_buffer_shared(total * k_embd * 2).unwrap();
            let y_64  = device.new_buffer_shared(total * k_embd * 2).unwrap();
            let y_128 = device.new_buffer_shared(total * k_embd * 2).unwrap();

            let gup = UMoeGuM4Params {
                gate_off: 0, up_off: 0, gate_ty: ty as u32, up_ty: ty as u32,
                k: k_embd as u32, n_ff: n_ff as u32, is_fused: 0, act_type: 0,
            };
            let dp = UMoeDownM4Params {
                down_off: 0, scale_off: 0, ty: ty as u32, n: k_embd as u32, k: n_ff as u32, has_scale: 0,
            };
            let pool = AutoreleasePool::new();
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            let run_gu = |enc: &MetalComputeEncoder<'_>, pso: &MetalPipeline, bt: &MetalBuffer, bnt: &MetalBuffer, nt: usize, nsg: usize, go: &MetalBuffer, uo: &MetalBuffer| {
                enc.set_pipeline(pso);
                enc.set_buffer(&bwg, 0, 0); enc.set_buffer(&bwu, 0, 1); enc.set_buffer(&bx, 0, 2);
                enc.set_buffer(go, 0, 3); enc.set_buffer(uo, 0, 4); enc.set_buffer(bt, 0, 5);
                enc.set_buffer(bnt, 0, 6); enc.set_bytes(&gup, 7);
                enc.dispatch_threadgroups(MtlSize::new(nt, 2 * (n_ff / 32), 1), MtlSize::new(32, nsg, 1));
            };
            let run_dn = |enc: &MetalComputeEncoder<'_>, pso: &MetalPipeline, bt: &MetalBuffer, bnt: &MetalBuffer, nt: usize, nsg: usize, yo: &MetalBuffer| {
                enc.set_pipeline(pso);
                enc.set_buffer(&bwd, 0, 0); enc.set_buffer(&bsc, 0, 1); enc.set_buffer(&bact, 0, 2);
                enc.set_buffer(yo, 0, 3); enc.set_buffer(bt, 0, 4); enc.set_buffer(&bhids, 0, 5);
                enc.set_buffer(bnt, 0, 6); enc.set_buffer(&bws, 0, 7); enc.set_bytes(&dp, 8);
                enc.dispatch_threadgroups(MtlSize::new(nt, k_embd / 32, 1), MtlSize::new(32, nsg, 1));
            };
            run_gu(&enc, &p_gu_ref, &bt64, &bnt64, 4, 2, &g_ref, &u_ref);
            run_gu(&enc, &p_gu_64,  &bt64, &bnt64, 4, 2, &g_64,  &u_64);
            run_gu(&enc, &p_gu_128, &bt128, &bnt128, 3, 4, &g_128, &u_128);
            run_dn(&enc, &p_dn_ref, &bt64, &bnt64, 4, 2, &y_ref);
            run_dn(&enc, &p_dn_64,  &bt64, &bnt64, 4, 2, &y_64);
            run_dn(&enc, &p_dn_128, &bt128, &bnt128, 3, 4, &y_128);
            enc.end(); cb.commit(); cb.wait_until_completed();

            let check_f = |a: &MetalBuffer, b: &MetalBuffer, len: usize, tag: &str| {
                let sa = unsafe { a.as_slice::<f32>(len) };
                let sb = unsafe { b.as_slice::<f32>(len) };
                let err = sa.iter().zip(sb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(err < 2e-3, "{tag} mismatch: {err}");
            };
            let check_h = |a: &MetalBuffer, b: &MetalBuffer, len: usize, tag: &str| {
                let sa = unsafe { a.as_slice::<u16>(len) };
                let sb = unsafe { b.as_slice::<u16>(len) };
                let err = sa.iter().zip(sb).map(|(&x, &y)| (crate::quant::f16_to_f32(x) - crate::quant::f16_to_f32(y)).abs()).fold(0.0f32, f32::max);
                assert!(err < 5e-3, "{tag} mismatch: {err}");
            };
            let _ = cnts;
            check_f(&g_ref, &g_64, total * n_ff, &format!("gu_k64_64_{suf}"));
            check_f(&u_ref, &u_64, total * n_ff, &format!("up_k64_64_{suf}"));
            check_f(&g_ref, &g_128, total * n_ff, &format!("gu_k64_128_{suf}"));
            check_f(&u_ref, &u_128, total * n_ff, &format!("up_k64_128_{suf}"));
            check_h(&y_ref, &y_64, total * k_embd, &format!("dn_k64_64_{suf}"));
            check_h(&y_ref, &y_128, total * k_embd, &format!("dn_k64_128_{suf}"));
        }

        // 2. Microbenchmark Gemma-4-31B PLD verify: u_mm_dh16_2sg_q8_0 vs u_mm_t{5,6,7,8}_q8_0_h!
        let pso_dh16 = device.new_pipeline(&lib4, "u_mm_dh16_2sg_q8_0").unwrap();
        let (ng, kg) = (21504usize, 5376usize);
        let bw_g = make_moe_w(GgmlType::Q8_0, 1, ng, kg);
        let bx_g = device.new_buffer_private(16 * kg * 2).unwrap();
        let by_g = device.new_buffer_private(16 * ng * 4).unwrap();
        for t in 5..=8usize {
            let pso_st = device.new_pipeline(&lib, &format!("u_mm_t{t}_q8_0_h")).unwrap();
            let p = UMmDhParams { w_off: 0, ty: 8, k: kg as u32, n: ng as u32, t_len: t as u32, add_res: 0, _pad: 0 };
            let mut ms_st = f64::INFINITY;
            let mut ms_m4 = f64::INFINITY;
            for it in 0..5 {
                let pool = AutoreleasePool::new();
                let cb1 = queue.command_buffer(&pool);
                let e1 = cb1.compute_encoder();
                e1.set_pipeline(&pso_st);
                e1.set_buffer(&bw_g, 0, 0); e1.set_buffer(&bx_g, 0, 1); e1.set_buffer(&by_g, 0, 2); e1.set_bytes(&p, 3);
                e1.dispatch_threadgroups(MtlSize::new((ng + 3) / 4, 1, 1), MtlSize::new(32, 4, 1));
                e1.end(); cb1.commit(); cb1.wait_until_completed();
                if it > 0 { ms_st = ms_st.min(cb1.gpu_duration_ms()); }

                let cb2 = queue.command_buffer(&pool);
                let e2 = cb2.compute_encoder();
                e2.set_pipeline(&pso_dh16);
                e2.set_buffer(&bw_g, 0, 0); e2.set_buffer(&bx_g, 0, 1); e2.set_buffer(&by_g, 0, 2); e2.set_bytes(&p, 3);
                e2.dispatch_threadgroups(MtlSize::new((t + 15) / 16, (ng + 31) / 32, 1), MtlSize::new(32, 2, 1));
                e2.end(); cb2.commit(); cb2.wait_until_completed();
                if it > 0 { ms_m4 = ms_m4.min(cb2.gpu_duration_ms()); }
            }
            eprintln!("[Loop13 Gemma31B Q8_0 {ng}x{kg} T={t}] simt_small_t={ms_st:.3}ms vs m4_dh16={ms_m4:.3}ms");
        }
    }
}
