//! Muse Glimmer GGUF graph. CPU reference uses F32. Metal uses F16 ring and linear KV.
use crate::gguf::{GgmlType, GgufFile, TensorInfo};
#[cfg(target_os = "macos")]
use crate::glimmer_metal::{MetalEngine, MetalState};
use crate::model::{Activation, KvQuant, ModelConfig, RopeStyle};
use crate::pool::ThreadPool;
use crate::quant::dequantize_row;

pub const POST_EPS: f32 = 1e-8;

pub const RING_SPARE: usize = 64;
pub fn kv_slots(ctx: usize, window: usize) -> usize {
    if window == 0 {
        ctx
    } else {
        ctx.min(window + RING_SPARE)
    }
}

pub fn metal_kv_bytes(g: &GgufFile, ctx: usize) -> Result<u64, String> {
    let w = Weights::load(g, Some(ctx), KvQuant::F16)?;
    let slots: usize = w.layers.iter().map(|l| kv_slots(ctx, l.window)).sum();
    Ok((slots * w.cfg.n_head_kv * w.cfg.head_dim * 4) as u64)
}

pub struct Layer {
    pub window: usize, // zero means global NoPE
    pub pre_attn: TensorInfo,
    pub post_attn: TensorInfo,
    pub q: TensorInfo,
    pub k: TensorInfo,
    pub v: TensorInfo,
    pub gate: TensorInfo,
    pub o: TensorInfo,
    pub q_norm: TensorInfo,
    pub k_norm: TensorInfo,
    pub pre_ff: TensorInfo,
    pub post_ff: TensorInfo,
    pub up: TensorInfo,
    pub ff_gate: TensorInfo,
    pub down: TensorInfo,
}

pub struct Weights {
    pub cfg: ModelConfig,
    pub scale: f32,
    pub embedding: TensorInfo,
    pub norm: TensorInfo,
    pub head: TensorInfo,
    pub layers: Vec<Layer>,
}
pub struct Engine {
    pub w: Weights,
    #[cfg(target_os = "macos")]
    pub gpu: Option<MetalEngine>,
}
pub enum State {
    Cpu(CpuState),
    #[cfg(target_os = "macos")]
    Metal(Box<MetalState>),
}
impl State {
    pub fn bytes(&self) -> (usize, usize) {
        match self {
            State::Cpu(s) => (
                s.kv.iter()
                    .map(|(k, v)| 4 * (k.capacity() + v.capacity()))
                    .sum(),
                0,
            ),
            #[cfg(target_os = "macos")]
            State::Metal(s) => s.bytes(),
        }
    }
}
impl Engine {
    pub fn load(
        g: &GgufFile,
        ctx: Option<usize>,
        kv_quant: KvQuant,
        _use_gpu: bool,
    ) -> Result<Self, String> {
        let w = Weights::load(g, ctx, kv_quant)?;
        #[cfg(target_os = "macos")]
        let gpu = if _use_gpu {
            match MetalEngine::new(g) {
                Ok(m) => Some(m),
                Err(e) => {
                    eprintln!("[muse-glimmer] Metal init failed ({e}), using CPU");
                    None
                }
            }
        } else {
            None
        };
        Ok(Self {
            w,
            #[cfg(target_os = "macos")]
            gpu,
        })
    }
    pub fn state(&self) -> Result<State, String> {
        #[cfg(target_os = "macos")]
        if let Some(m) = &self.gpu {
            return Ok(State::Metal(Box::new(m.state(&self.w)?)));
        }
        Ok(State::Cpu(CpuState {
            kv: vec![(vec![], vec![]); self.w.cfg.n_layer],
            capture: vec![],
            #[cfg(test)]
            round_kv: false,
        }))
    }
    pub fn forward(
        &self,
        g: &GgufFile,
        pool: &ThreadPool,
        s: &mut State,
        tokens: &[u32],
        pos: usize,
        logits: Option<&mut [f32]>,
        hidden: &mut [f32],
    ) -> Result<(), String> {
        let c = &self.w.cfg;
        if tokens.is_empty()
            || pos.saturating_add(tokens.len()) > c.max_seq_len
            || tokens.iter().any(|&t| t as usize >= c.vocab_size)
        {
            return Err("invalid Muse Glimmer position or token".into());
        }
        match s {
            #[cfg(target_os = "macos")]
            State::Metal(st) => self
                .gpu
                .as_ref()
                .ok_or("missing Glimmer GPU")?
                .forward(&self.w, st, tokens, pos, logits, hidden),
            State::Cpu(st) => {
                for (i, &tok) in tokens.iter().enumerate() {
                    self.w.step(g, pool, st, tok as usize, pos + i, hidden)?;
                }
                if let Some(out) = logits {
                    matvec(g, pool, &self.w.head, hidden, out);
                    for y in out {
                        *y *= self.w.scale;
                        if let Some(cap) = c.final_softcap {
                            *y = cap * (*y / cap).tanh()
                        }
                    }
                }
                Ok(())
            }
        }
    }
}
impl Weights {
    fn load(g: &GgufFile, ctx: Option<usize>, kv_quant: KvQuant) -> Result<Self, String> {
        let key = |k: &str| format!("muse-glimmer.{k}");
        let dim = |k: &str| {
            g.meta_usize(&key(k))
                .filter(|&x| x > 0 && x <= u32::MAX as usize)
                .ok_or_else(|| format!("invalid {}", key(k)))
        };
        let float = |k: &str| g.meta_f32(&key(k));
        let n_layer = dim("block_count")?;
        let n = dim("embedding_length")?;
        let h = dim("attention.head_count")?;
        let hk = dim("attention.head_count_kv")?;
        let d = dim("attention.key_length")?;
        let f = dim("feed_forward_length")?;
        let v = dim("vocab_size")?;
        let train = dim("context_length")?;
        let window = dim("attention.sliding_window")?;
        let pattern = g
            .meta_bool_array(&key("attention.sliding_window_pattern"))
            .unwrap_or_else(|| vec![true, true, true, false]);
        let rope_dim = g.meta_usize(&key("rope.dimension_count")).unwrap_or(d);
        if pattern.is_empty()
            || h % hk != 0
            || d % 2 != 0
            || rope_dim > d
            || rope_dim % 2 != 0
            || g.meta_usize(&key("attention.value_length")).unwrap_or(d) != d
        {
            return Err("invalid Glimmer attention dimensions or window pattern".into());
        }
        let cfg = ModelConfig {
            arch: g.architecture().into(),
            name: g.meta_str("general.name").unwrap_or("Muse Glimmer").into(),
            vocab_size: v,
            n_embd: n,
            n_layer,
            n_head: h,
            n_head_kv: hk,
            head_dim: d,
            ffn_dim: f,
            max_seq_len: ctx.unwrap_or(4096).clamp(1, train),
            train_ctx_len: train,
            rms_eps: float("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            rope_theta: float("rope.freq_base_swa")
                .or_else(|| float("rope.freq_base"))
                .unwrap_or(500000.),
            rope_dim,
            rope_style: RopeStyle::Norm,
            activation: Activation::SiLU,
            embd_scale: 1.,
            attn_softcap: None,
            final_softcap: float("final_logit_softcapping").filter(|x| *x > 0.),
            kv_quant,
        };
        let tensor = |name: &str, shape: &[usize]| {
            let t = g
                .get_tensor(name)
                .ok_or_else(|| format!("missing {name}"))?;
            if &t.dims[..t.n_dims] != shape
                || !matches!(
                    t.ggml_type,
                    GgmlType::F32
                        | GgmlType::F16
                        | GgmlType::Q4K
                        | GgmlType::Q6K
                        | GgmlType::Q8_0
                        | GgmlType::Q4_0
                )
                || shape[0] % t.ggml_type.block_size() != 0
                || (shape.len() == 1 && t.ggml_type != GgmlType::F32)
            {
                return Err(format!(
                    "invalid Glimmer tensor {name}, expected {shape:?}, got {t:?}"
                ));
            }
            Ok(t.clone())
        };
        let mut layers = Vec::new();
        for i in 0..n_layer {
            let get = |s: &str, shape: &[usize]| tensor(&format!("blk.{i}.{s}.weight"), shape);
            layers.push(Layer {
                window: if pattern[i % pattern.len()] {
                    window
                } else {
                    0
                },
                pre_attn: get("attn_norm", &[n])?,
                post_attn: get("post_attention_norm", &[n])?,
                q: get("attn_q", &[n, h * d])?,
                k: get("attn_k", &[n, hk * d])?,
                v: get("attn_v", &[n, hk * d])?,
                gate: get("attn_gate", &[n, h * d])?,
                o: get("attn_output", &[h * d, n])?,
                q_norm: get("attn_q_norm", &[d])?,
                k_norm: get("attn_k_norm", &[d])?,
                pre_ff: get("ffn_norm", &[n])?,
                post_ff: get("post_ffw_norm", &[n])?,
                up: get("ffn_up", &[n, f])?,
                ff_gate: get("ffn_gate", &[n, f])?,
                down: get("ffn_down", &[f, n])?,
            });
        }
        Ok(Self {
            cfg,
            scale: float("logit_scale").ok_or("missing logit_scale")?,
            layers,
            embedding: tensor("token_embd.weight", &[n, v])?,
            norm: tensor("output_norm.weight", &[n])?,
            head: tensor("output.weight", &[n, v])?,
        })
    }
}

pub struct CpuState {
    #[cfg(test)]
    pub round_kv: bool,
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    // Opt-in pre-layer residuals, indexed by physical layer number.
    pub capture: Vec<(usize, Vec<f32>)>,
}

fn matvec(g: &GgufFile, pool: &ThreadPool, w: &TensorInfo, x: &[f32], y: &mut [f32]) {
    let data = g.tensor_bytes(w);
    let stride = w.ggml_type.row_bytes(x.len());
    let dst = y.as_mut_ptr() as usize;
    pool.parallel_for(y.len(), |a, b| {
        let mut row = vec![0.; x.len()];
        for i in a..b {
            dequantize_row(w.ggml_type, &data[i * stride..(i + 1) * stride], &mut row)
                .expect("validated matrix");
            let dot = row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
            // parallel_for assigns disjoint rows and joins before returning.
            unsafe {
                *(dst as *mut f32).add(i) = dot;
            }
        }
    });
}
fn rms(x: &mut [f32], weight: Option<&[u8]>, eps: f32) {
    let inv = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps)
        .sqrt()
        .recip();
    for (i, a) in x.iter_mut().enumerate() {
        *a *= inv;
        if let Some(w) = weight {
            *a *= f32::from_le_bytes(w[4 * i..4 * i + 4].try_into().unwrap())
        }
    }
}
fn rotate(x: &mut [f32], theta: f32, pos: usize) {
    // llama_model_rope_type(LLM_ARCH_MUSE_GLIMMER) == LLAMA_ROPE_TYPE_NORM.
    let d = x.len() as f32;
    for (i, p) in x.chunks_exact_mut(2).enumerate() {
        let (sin, cos) = (pos as f32 * theta.powf(-2. * i as f32 / d)).sin_cos();
        (p[0], p[1]) = (p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos);
    }
}
impl Weights {
    fn step(
        &self,
        g: &GgufFile,
        pool: &ThreadPool,
        s: &mut CpuState,
        tok: usize,
        pos: usize,
        x: &mut [f32],
    ) -> Result<(), String> {
        let c = &self.cfg;
        let d = c.head_dim;
        let kv = d * c.n_head_kv;
        let stride = self.embedding.ggml_type.row_bytes(c.n_embd);
        dequantize_row(
            self.embedding.ggml_type,
            &g.tensor_bytes(&self.embedding)[tok * stride..(tok + 1) * stride],
            x,
        )?;
        rms(x, None, c.rms_eps);
        let mut z = x.to_vec();
        let mut q = vec![0.; d * c.n_head];
        let mut gate = q.clone();
        let mut up = vec![0.; c.ffn_dim];
        let mut ff = up.clone();
        let mut scores = Vec::with_capacity(pos + 1);
        let mv = |w: &TensorInfo, a: &[f32], b: &mut [f32]| matvec(g, pool, w, a, b);
        let norm = |a: &mut [f32], w: &TensorInfo, eps| rms(a, Some(g.tensor_bytes(w)), eps);
        for (il, l) in self.layers.iter().enumerate() {
            for (_, out) in s.capture.iter_mut().filter(|(i, _)| *i == il) {
                out.resize(pos * c.n_embd, 0.);
                out.extend_from_slice(x)
            }
            let (keys, values) = &mut s.kv[il];
            let off = pos * kv;
            keys.resize(off + kv, 0.);
            values.resize(off + kv, 0.);
            z.copy_from_slice(x);
            norm(&mut z, &l.pre_attn, c.rms_eps);
            mv(&l.q, &z, &mut q);
            mv(&l.k, &z, &mut keys[off..]);
            mv(&l.v, &z, &mut values[off..]);
            mv(&l.gate, &z, &mut gate);
            for (rows, w) in [(&mut q[..], &l.q_norm), (&mut keys[off..], &l.k_norm)] {
                for head in rows.chunks_exact_mut(d) {
                    norm(head, w, c.rms_eps);
                    if l.window != 0 {
                        rotate(&mut head[..c.rope_dim], c.rope_theta, pos)
                    }
                }
            }
            #[cfg(test)]
            if s.round_kv {
                for x in keys[off..].iter_mut().chain(&mut values[off..]) {
                    *x = crate::quant::f16_to_f32(crate::quant::f32_to_f16(*x));
                }
            }
            let start = if l.window == 0 {
                0
            } else {
                (pos + 1).saturating_sub(l.window)
            };
            for (h, head) in q.chunks_exact_mut(d).enumerate() {
                let base = h / (c.n_head / c.n_head_kv) * d;
                scores.clear();
                for t in start..=pos {
                    let a = t * kv + base;
                    scores.push(
                        head.iter()
                            .zip(&keys[a..a + d])
                            .map(|(v, k)| v * k)
                            .sum::<f32>()
                            / (d as f32).sqrt(),
                    );
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                head.fill(0.);
                let mut sum = 0.;
                for (t, score) in (start..).zip(&scores) {
                    let p = (score - max).exp();
                    sum += p;
                    for (j, v) in head.iter_mut().enumerate() {
                        *v += p * values[t * kv + base + j]
                    }
                }
                for (j, v) in head.iter_mut().enumerate() {
                    *v = *v / sum / (1. + (-gate[h * d + j]).exp())
                }
            }
            mv(&l.o, &q, &mut z);
            norm(&mut z, &l.post_attn, POST_EPS);
            for (a, b) in x.iter_mut().zip(&z) {
                *a += b
            }
            z.copy_from_slice(x);
            norm(&mut z, &l.pre_ff, c.rms_eps);
            mv(&l.up, &z, &mut up);
            mv(&l.ff_gate, &z, &mut ff);
            for (a, b) in ff.iter_mut().zip(&up) {
                *a = *a / (1. + (-*a).exp()) * b
            }
            mv(&l.down, &ff, &mut z);
            norm(&mut z, &l.post_ff, POST_EPS);
            for (a, b) in x.iter_mut().zip(&z) {
                *a += b
            }
        }
        norm(x, &self.norm, c.rms_eps);
        Ok(())
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::quant::f32_to_f16;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Real, aligned GGUF v3 file. Short window forces eviction during prefill.
    pub fn tiny(ty: GgmlType) -> GgufFile {
        fn string(b: &mut Vec<u8>, s: &str) {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes())
        }
        fn align(b: &mut Vec<u8>) {
            b.resize(b.len().next_multiple_of(32), 0)
        }
        let (n, d, h, hk, f) = if ty == GgmlType::F32 {
            (24, 8, 4, 2, 40)
        } else {
            (256, 128, 2, 1, 256)
        };
        let mut meta = vec![];
        let mut count = 0u64;
        let mut key = |k: &str, t: u32, v: Vec<u8>| {
            string(&mut meta, k);
            meta.extend(t.to_le_bytes());
            meta.extend(v);
            count += 1;
        };
        for (k, v) in [
            ("general.architecture", "muse-glimmer"),
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "inkling2"),
        ] {
            let mut b = vec![];
            string(&mut b, v);
            key(k, 8, b);
        }
        for (k, v) in [
            ("block_count", 4),
            ("embedding_length", n),
            ("feed_forward_length", f),
            ("attention.head_count", h),
            ("attention.head_count_kv", hk),
            ("attention.key_length", d),
            ("attention.value_length", d),
            ("attention.sliding_window", 3),
            ("vocab_size", 32),
            ("context_length", 512),
        ] {
            key(
                &format!("muse-glimmer.{k}"),
                4,
                (v as u32).to_le_bytes().to_vec(),
            )
        }
        for (k, v) in [
            ("attention.layer_norm_rms_epsilon", 1e-5f32),
            ("logit_scale", 0.19611613),
            ("final_logit_softcapping", 0.65),
            ("rope.freq_base_swa", 500000.),
        ] {
            key(&format!("muse-glimmer.{k}"), 6, v.to_le_bytes().to_vec())
        }
        let mut pattern = 7u32.to_le_bytes().to_vec();
        pattern.extend(4u64.to_le_bytes());
        pattern.extend([1, 1, 1, 0]);
        key("muse-glimmer.attention.sliding_window_pattern", 9, pattern);
        let mut vocab = 8u32.to_le_bytes().to_vec();
        vocab.extend(32u64.to_le_bytes());
        let mut types = 5u32.to_le_bytes().to_vec();
        types.extend(32u64.to_le_bytes());
        let controls = [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|eot|>",
            "<|eom|>",
            "<|message|>",
            "<|start|>",
        ];
        for i in 0..32 {
            string(
                &mut vocab,
                controls.get(i).copied().unwrap_or(&format!("tok{i}")),
            );
            types.extend(if i < 6 { 3u32 } else { 1u32 }.to_le_bytes());
        }
        key("tokenizer.ggml.tokens", 9, vocab);
        key("tokenizer.ggml.token_type", 9, types);
        for (k, i) in [("bos", 0u32), ("eos", 1), ("eot", 2)] {
            key(
                &format!("tokenizer.ggml.{k}_token_id"),
                4,
                i.to_le_bytes().to_vec(),
            )
        }
        let mut data = vec![];
        let mut desc = vec![];
        let mut tensors = 0u64;
        let mut seed = 123u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut add = |name: &str, dims: &[usize]| {
            let qt = if dims.len() == 1 { GgmlType::F32 } else { ty };
            tensors += 1;
            align(&mut data);
            string(&mut desc, &format!("{name}.weight"));
            desc.extend((dims.len() as u32).to_le_bytes());
            for &d in dims {
                desc.extend((d as u64).to_le_bytes())
            }
            desc.extend((qt as u32).to_le_bytes());
            desc.extend((data.len() as u64).to_le_bytes());
            for _ in 0..dims.iter().product::<usize>() / qt.block_size() {
                let r = rand() as f32 / 128. - 1.;
                let a = if dims.len() == 1 {
                    if name.ends_with("q_norm") {
                        3.87
                    } else {
                        1. + 0.2 * r
                    }
                } else {
                    r * 0.12
                };
                let half = |x| f32_to_f16(x).to_le_bytes();
                match qt {
                    GgmlType::F32 => data.extend(a.to_le_bytes()),
                    GgmlType::F16 => data.extend(half(a)),
                    GgmlType::Q4K => {
                        data.extend(half(0.012));
                        data.extend(half(0.09));
                        data.extend([1, 1, 1, 1, 1, 1, 1, 1, 17, 17, 17, 17]);
                        data.extend((0..128).map(|_| rand()));
                    }
                    GgmlType::Q6K => {
                        data.extend((0..192).map(|_| rand()));
                        data.extend([1; 16]);
                        data.extend(half(0.003));
                    }
                    GgmlType::Q4_0 => {
                        data.extend(half(0.014));
                        data.extend((0..16).map(|_| rand()))
                    }
                    GgmlType::Q8_0 => {
                        data.extend(half(0.0008));
                        data.extend((0..32).map(|_| rand()))
                    }
                    _ => unreachable!(),
                }
            }
        };
        add("token_embd", &[n, 32]);
        add("output", &[n, 32]);
        add("output_norm", &[n]);
        for i in 0..4 {
            for (name, a, b) in [
                ("attn_q", n, h * d),
                ("attn_gate", n, h * d),
                ("attn_k", n, hk * d),
                ("attn_v", n, hk * d),
                ("attn_output", h * d, n),
                ("ffn_up", n, f),
                ("ffn_gate", n, f),
                ("ffn_down", f, n),
            ] {
                add(&format!("blk.{i}.{name}"), &[a, b]);
            }
            for name in [
                "attn_norm",
                "post_attention_norm",
                "ffn_norm",
                "post_ffw_norm",
                "attn_q_norm",
                "attn_k_norm",
            ] {
                add(
                    &format!("blk.{i}.{name}"),
                    &[if name.contains("_q_") || name.contains("_k_") {
                        d
                    } else {
                        n
                    }],
                )
            }
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(tensors.to_le_bytes());
        b.extend(count.to_le_bytes());
        b.extend(meta);
        b.extend(desc);
        align(&mut b);
        static ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "glimmer-{}-{}.gguf",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = std::fs::File::create_new(&path).unwrap();
        file.write_all(&b).unwrap();
        file.write_all(&data).unwrap();
        let g = GgufFile::open(&path, false).unwrap();
        std::fs::remove_file(path).unwrap();
        g
    }

    #[test]
    fn glimmer_interleaved_and_post_norm() {
        let mut q = [1., 0., 0., 1.];
        rotate(&mut q, 100., 1);
        assert!((q[1] - 1f32.sin()).abs() < 1e-6 && (q[2] + 0.1f32.sin()).abs() < 1e-6);
        let mut y = [1e-4f32; 4];
        rms(&mut y, None, POST_EPS);
        assert!((y[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }
    #[test]
    fn glimmer_cpu_prefix_and_stops() {
        use crate::model::Model;
        let m = Model::from_gguf_opts(tiny(GgmlType::F32), None, KvQuant::F16, false).unwrap();
        let mut s = m.new_state();
        let pool = ThreadPool::new(1);
        assert!(
            m.tokenizer.is_stop_token(1)
                && m.tokenizer.is_stop_token(2)
                && !m.tokenizer.is_stop_token(3)
        );
        let prompt = [1, 4, 5, 10, 7, 9, 11, 2];
        m.prefill(&mut s, &pool, &prompt).unwrap();
        let reference = s.logits.clone();
        assert!(
            reference.iter().all(|v| v.abs() <= 0.65) && reference.iter().any(|v| v.abs() > 0.02)
        );
        m.prefill(&mut s, &pool, &[1, 4, 5, 6, 7]).unwrap();
        assert_eq!(m.prefill(&mut s, &pool, &prompt).unwrap(), (8, 5, 8));
        assert_eq!(reference, s.logits);
    }
}

// Text-only renderer for Meta's Muse Glimmer 1.5 template. The original request
// provides optional namespace, deferral, schema and message metadata which are
// outside the shared ChatMessage/ChatToolSpec representation.
pub mod chat {
    use crate::json::JsonValue as J;
    use crate::tokenizer::{ChatFormatOptions, ChatMessage, FormattedChat};
    use std::fmt::Write;

    const TOOL_INTRO: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
"#;
    const TOOL_EXAMPLES: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;
    const RECIPIENTS: &str = r#"Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
"#;
    const USER: &str = r#"- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "#;

    fn esc(s: &str) -> String {
        s.replace("<|", "< |")
            .replace("<image>", "< image>")
            .replace("<video>", "< video>")
    }
    fn header(s: &str) -> String {
        esc(s).replace(['\n', '\r'], " ")
    }
    fn attr(s: &str) -> String {
        header(s)
            .replace('&', "&amp;")
            .replace('"', "&quot;")
            .replace('\'', "&#39;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    }
    fn json(v: &J) -> String {
        let mut s = String::new();
        v.write_json_spaced(&mut s, false);
        esc(&s)
    }
    fn quote(s: &str) -> String {
        json(&J::Str(s.into()))
    }
    fn function(s: &mut String, name: &str, desc: &str, schema: Option<&J>, defer: bool) {
        let _ = write!(s, "\n{{\"name\": {}, \"description\": ", quote(name));
        if defer {
            s.push_str(&quote(&format!(
                "{desc} [deferred: use tool_search to load full schema]"
            )));
            s.push_str(", \"defer_loading\": true}");
            return;
        }
        let params = match schema {
            None | Some(J::Null) => None,
            Some(J::Object(p)) if p.is_empty() => None,
            Some(v) => Some(v),
        };
        let p = if let Some(p) = params {
            let mut text = json(p);
            if matches!(p, J::Object(_)) && p.get("additionalProperties").is_none() {
                text.pop();
                text.push_str(", \"additionalProperties\": false}");
            }
            text
        } else {
            r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.into()
        };
        let _ = write!(s, "{}, \"parameters\": {p}}}", quote(desc));
    }
    fn spec(t: &J) -> &J {
        t.get("function").unwrap_or(t)
    }
    fn tools(opts: &ChatFormatOptions, body: Option<&J>) -> (String, Vec<String>) {
        let mut names = vec![];
        let mut meta = String::new();
        let mut fns = String::new();
        let mut loose = false;
        let raw = body.and_then(|b| b.get_array("tools")).unwrap_or_default();
        for t in opts.tools {
            let source = raw
                .iter()
                .find(|v| spec(v).get_str("name") == Some(&t.name));
            if t.tool_type == "namespace" {
                names.push(format!("{}.*", header(&t.name)));
                let deferred = source.and_then(|v| v.get_bool("defer_loading")) == Some(true);
                let mut desc = t.description.clone();
                if deferred {
                    if !desc.is_empty() {
                        desc.push(' ')
                    }
                    desc.push_str("[deferred: use tool_search to discover functions]");
                }
                let _ = write!(
                    meta,
                    "\n{{\"name\": {}, \"description\": {}",
                    quote(&t.name),
                    quote(&desc)
                );
                if deferred {
                    meta.push_str(", \"has_deferred_functions\": true")
                }
                meta.push('}');
                let members = source
                    .and_then(|v| v.get_array("tools"))
                    .unwrap_or_default();
                let mixed = members
                    .iter()
                    .any(|v| spec(v).get_bool("defer_loading") != Some(false));
                for m in members.iter().map(spec) {
                    let flag = m.get_bool("defer_loading");
                    if deferred && !(mixed && flag == Some(false)) {
                        continue;
                    }
                    let name = format!("{}.{}", t.name, m.get_str("name").unwrap_or(""));
                    function(
                        &mut fns,
                        &name,
                        m.get_str("description").unwrap_or(""),
                        m.get("parameters"),
                        flag == Some(true),
                    );
                }
            } else {
                if !loose {
                    meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                    names.push(format!("[func_name] (e.g., {})", header(&t.name)));
                    loose = true;
                }
                function(
                    &mut fns,
                    &t.name,
                    &t.description,
                    Some(&t.parameters),
                    source.and_then(|v| spec(v).get_bool("defer_loading")) == Some(true),
                );
            }
        }
        names.sort();
        names.dedup();
        (
            format!("{TOOL_INTRO}// Tool metadata{meta}\n// Function schemas{fns}{TOOL_EXAMPLES}"),
            names,
        )
    }

    pub fn render(
        bos: &str,
        messages: &[ChatMessage],
        opts: &ChatFormatOptions,
        body: Option<&J>,
    ) -> FormattedChat {
        let effort = opts
            .reasoning_effort
            .unwrap_or("medium")
            .to_ascii_lowercase();
        let direct = matches!(effort.as_str(), "none" | "off");
        let strength = match effort.as_str() {
            "none" | "off" | "low" => 8,
            "high" => 256,
            "max" | "xhigh" => 512,
            _ => 32,
        };
        let mut s=format!("{bos}<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: {}.",&crate::sys::iso8601_now()[..10]);
        let first = messages
            .first()
            .filter(|m| matches!(m.role.as_str(), "system" | "developer"));
        let instructions = first
            .map(|m| {
                esc(&m.content)
                    .replace("Reasoning effort", "Reasoning strength")
                    .replace("Reasoning Effort", "Reasoning Strength")
                    .replace("reasoning effort", "reasoning strength")
                    .replace("REASONING EFFORT", "REASONING STRENGTH")
            })
            .unwrap_or_default();
        if !instructions.is_empty() {
            s.push_str("\n\n");
            s.push_str(&instructions)
        }
        let mut recipients = vec!["self".to_string(), "commentary".to_string()];
        if !opts.tools.is_empty() {
            let (defs, names) = tools(opts, body);
            s.push_str("\n\n");
            s.push_str(&defs);
            recipients.extend(names);
        }
        if let Some(schema) = body
            .and_then(|b| b.get("response_format"))
            .filter(|v| v.get_str("type") == Some("json_schema"))
            .and_then(|v| v.get("json_schema"))
            .and_then(|v| v.get("schema"))
            .filter(|v| matches!(v, J::Object(_)))
        {
            s.push_str("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
            s.push_str(&json(schema));
        }
        if direct || !instructions.to_lowercase().contains("reasoning strength:") {
            let _ = write!(s, "\n\nReasoning strength: {strength}.");
        }
        s.push_str("\n\n");
        s.push_str(RECIPIENTS);
        if !opts.tools.is_empty() {
            s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n")
        }
        s.push_str(USER);
        recipients.push("user".into());
        let _ = write!(s, "\"{}\".<|eot|>", recipients.join("\", \""));
        let sys_prefix_bytes = s.len();
        for (i, m) in messages.iter().enumerate().skip(first.is_some() as usize) {
            let raw = body
                .and_then(|v| v.get_array("messages"))
                .and_then(|v| v.get(i));
            let text = esc(&m.content);
            match m.role.as_str() {
                "user" | "system" | "developer" => {
                    let _ = write!(s, "<|start|>{}<|message|>", m.role);
                    if m.role == "user" {
                        if let Some(ts) = raw
                            .filter(|v| v.get_bool("render_timestamp") == Some(true))
                            .and_then(|v| v.get_str("timestamp"))
                        {
                            let _ = write!(s, "[{}] ", header(ts));
                        }
                    }
                    s.push_str(&text);
                    s.push_str("<|eot|>");
                }
                "tool" => {
                    let id = m.tool_call_id.as_deref().unwrap_or("");
                    let name = m
                        .name
                        .as_deref()
                        .filter(|v| !v.is_empty())
                        .or_else(|| {
                            messages
                                .iter()
                                .flat_map(|v| &v.tool_calls)
                                .find(|tc| !id.is_empty() && tc.id == id)
                                .map(|tc| tc.name.as_str())
                        })
                        .unwrap_or(id);
                    let _=write!(s,"<|start|>tool {}<|message|><tool_output name=\"{}\">\n{text}\n</tool_output><|eot|>",header(name),attr(name));
                }
                "assistant" => {
                    let thought = m.reasoning_content.as_deref().filter(|v| !v.is_empty());
                    if let Some(r) = thought {
                        let _ = write!(s, "<|start|>assistant to=self<|message|>{}<|eom|>", esc(r));
                    }
                    if m.tool_calls.is_empty() {
                        if !text.is_empty() || thought.is_none() {
                            let to = raw.and_then(|v| v.get_str("recipient")).unwrap_or("user");
                            let end = match to {
                                "user" => true,
                                "self" | "commentary" => false,
                                _ => raw.and_then(|v| v.get_bool("end_turn")).unwrap_or(false),
                            };
                            let _ = write!(
                                s,
                                "<|start|>assistant to={}<|message|>{text}{}",
                                header(to),
                                if end { "<|eot|>" } else { "<|eom|>" }
                            );
                        }
                    } else {
                        if !text.is_empty() {
                            let _ = write!(
                                s,
                                "<|start|>assistant to=commentary<|message|>{text}<|eom|>"
                            );
                        }
                        for (j, tc) in m.tool_calls.iter().enumerate() {
                            let _=write!(s,"<|start|>assistant to={}<|message|><atem:function_calls>\n<atem:invoke name=\"{}\">\n",header(&tc.name),attr(&tc.name));
                            if let Ok(J::Object(args)) = J::parse(&tc.arguments_json) {
                                for (k, v) in args {
                                    let val = if let J::Str(a) = v { esc(&a) } else { json(&v) };
                                    let _ = writeln!(
                                        s,
                                        "<atem:parameter name=\"{}\">{val}</atem:parameter>",
                                        attr(&k)
                                    );
                                }
                            }
                            s.push_str("</atem:invoke>\n</atem:function_calls>");
                            s.push_str(
                                if j + 1 < m.tool_calls.len()
                                    || messages.get(i + 1).is_some_and(|v| v.role == "assistant")
                                {
                                    "<|eom|>"
                                } else {
                                    "<|eot|>"
                                },
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        let turn_prefix_bytes = s.len();
        s.push_str("<|start|>assistant");
        if direct {
            s.push_str(" to=user<|message|>")
        }
        FormattedChat {
            prompt: s,
            sys_prefix_bytes,
            turn_prefix_bytes,
        }
    }
}

// ATEM deliberately allows unescaped text, including shell syntax, in a
// parameter. Only the names are XML attributes. Never trim string contents.
pub fn parse_atem(
    block: &str,
    recipient: &str,
    tools: &[crate::tokenizer::ChatToolSpec],
) -> Option<(String, String)> {
    use crate::json::JsonValue as J;
    fn name_value(s: &str) -> Option<(String, &str)> {
        let (name, rest) = s.trim_start().strip_prefix("name=\"")?.split_once('"')?;
        let name = name
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&");
        Some((name, rest.trim_start().strip_prefix('>')?))
    }
    let (name, mut params) = if let Some((_, invoke)) = block.split_once("<atem:invoke ") {
        let (name, rest) = name_value(invoke)?;
        (name, rest.split_once("</atem:invoke>")?.0)
    } else if !recipient.is_empty() && block.trim_start().starts_with("<atem:parameter ") {
        // The released Q4_K model also emits just the parameters after to=<function>.
        (recipient.to_owned(), block)
    } else {
        return None;
    };
    let schema = tools
        .iter()
        .find(|t| t.name == name)
        .and_then(|t| t.parameters.get("properties"));
    let mut args = vec![];
    while !params.trim().is_empty() {
        let (key, body) = name_value(params.trim_start().strip_prefix("<atem:parameter ")?)?;
        let (v, next) = body.split_once("</atem:parameter>")?;
        let string = schema
            .and_then(|s| s.get(&key))
            .and_then(|s| s.get_str("type"))
            == Some("string");
        let value = if string {
            J::Str(v.into())
        } else {
            J::parse(v).unwrap_or_else(|_| J::Str(v.into()))
        };
        args.push((key, value));
        params = next;
    }
    Some((name, J::Object(args).to_canonical_json(false)))
}
