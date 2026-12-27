//! Muse's five-layer DFlash-2 graph. Draft and target share Metal pipelines,
//! scratch activations, token embeddings and Q4_K vocabulary projection.
use super::*;
use crate::sampler::{Sampler, SamplingParams};
use std::path::{Path, PathBuf};
use std::time::Instant;

const H: usize = 6656;
const F: usize = 19968;
const V: usize = 202048;
const B: usize = 16;
pub(super) const KV: usize = 1024;
const CAP: usize = 2048 + RING_SPARE;
const MASK: u32 = 201818;
const TAPS: [usize; 5] = [2, 14, 26, 38, 50];
const RUNS: usize = V.div_ceil(512);
const LIMIT: usize = 512;
type Distribution = Vec<(u32, f32)>;
const EPS: f32 = 1e-5;

struct Conv {
    norm: TensorInfo,
    base: TensorInfo,
    proj: TensorInfo,
}
struct Layer {
    attn: Conv,
    ff: Conv,
    q: TensorInfo,
    k: TensorInfo,
    v: TensorInfo,
    o: TensorInfo,
    qn: TensorInfo,
    kn: TensorInfo,
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
}
pub(super) struct Draft {
    fc: TensorInfo,
    enc: TensorInfo,
    norm: TensorInfo,
    layers: Vec<Layer>,
    hidden: TensorInfo,
    pred: TensorInfo,
    succ: TensorInfo,
    capture: Pipe,
    conv: Pipe,
    local: Pipe,
    merge: Pipe,
    select: Pipe,
    max: Pipe,
    cut: Pipe,
    compact: Pipe,
    // MetalEngine.weights (including the draft buffer) drops before this mapping.
    _file: GgufFile,
}

pub(super) struct Cache {
    pub kv: Vec<(Buf, Buf)>,
    features: Buf,
    k: Buf,
    v: Buf,
    coeff: Buf,
    gate: Buf,
    lists: Buf,
    top: Buf,
    cut: Buf,
    count: Buf,
    compact: Buf,
    pub stats: Stats,
    pub pending: Pending,
}

#[derive(Default)]
pub(super) struct Stats {
    passes: usize,
    hits: usize,
    draft: f64,
    verify: f64,
}
impl Stats {
    pub fn report(&self) {
        if self.passes > 0 {
            let n = self.passes as f64;
            eprintln!("[muse-glimmer] DFlash-2 {} steps, {:.2} matched drafts/step, {:.2} tokens/step, draft {:.2} ms, verify {:.2} ms",self.passes,self.hits as f64/n,1.+self.hits as f64/n,self.draft*1000./n,self.verify*1000./n);
        }
    }
}

// Only a matching committed input can expose the next verified row.
// Proposal distributions are conditional on all earlier proposed ids.
#[derive(Default)]
pub(super) struct Pending {
    start: usize,
    inputs: Vec<u32>,
    q: Vec<Distribution>,
}
impl Pending {
    fn row(&self, pos: usize, tok: u32) -> Option<usize> {
        let row = pos.checked_sub(self.start)?;
        (self.inputs.get(row) == Some(&tok)).then_some(row)
    }
}

impl MetalEngine {
    pub fn discover(&mut self, path: &Path, w: &Weights) -> Result<(), String> {
        if std::env::var("NANOLLAMA_NO_DFLASH").as_deref() == Ok("1") {
            return Ok(());
        }
        let explicit = std::env::var_os("NANOLLAMA_DRAFT").map(PathBuf::from);
        let mut paths = if let Some(p) = &explicit {
            vec![p.clone()]
        } else {
            let resolved = path.canonicalize().unwrap_or_else(|_| path.to_owned());
            let Some(dir) = resolved.parent() else {
                return Ok(());
            };
            let Ok(files) = std::fs::read_dir(dir) else {
                return Ok(());
            };
            files
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.starts_with("dflash-") && s.ends_with(".gguf"))
                })
                .collect::<Vec<_>>()
        };
        paths.sort();
        for file in paths {
            match self.load_draft(&file, w) {
                Ok(d) => {
                    eprintln!("[muse-glimmer] DFlash-2 {}", file.display());
                    self.draft = Some(d);
                    break;
                }
                Err(e) if explicit.is_none() => {
                    eprintln!("[muse-glimmer] skipping {} ({e})", file.display())
                }
                Err(e) => return Err(format!("{}: {e}", file.display())),
            }
        }
        Ok(())
    }
    fn load_draft(&mut self, path: &Path, w: &Weights) -> Result<Draft, String> {
        if self.small.is_none()
            || w.cfg.n_embd != H
            || w.cfg.vocab_size != V
            || w.cfg.n_layer != 52
            || w.cfg.ffn_dim != F
            || w.cfg.n_head != 32
            || w.cfg.head_dim != 128
            || w.cfg.max_seq_len < B
            || w.head.ggml_type != GgmlType::Q4K
        {
            return Err("DFlash-2 needs Muse Glimmer 1.5 Q4_K and Metal 4".into());
        }
        let g = GgufFile::open(path, false)?;
        if g.meta_f32("dflash.logit_scale").is_some()
            || g.meta_f32("dflash.final_logit_softcapping").is_some()
            || g.architecture() != "dflash"
            || g.shard_count() != 1
            || g.meta_u64_array("dflash.target_layers").as_deref() != Some(&[2, 14, 26, 38, 50])
            || g.meta_usize("tokenizer.ggml.mask_token_id") != Some(MASK as usize)
            || g.meta_bool("dflash.attention.causal") != Some(false)
            || g.meta_bool_array("dflash.attention.sliding_window_pattern")
                .as_deref()
                != Some(&[true; 5])
            || g.meta_f32("dflash.rope.freq_base") != Some(500000.)
            || g.meta_f32("dflash.attention.layer_norm_rms_epsilon") != Some(EPS)
        {
            return Err("incompatible Muse DFlash-2 metadata".into());
        }
        for (name, n) in [
            ("block_count", 5),
            ("embedding_length", H),
            ("block_size", B),
            ("feed_forward_length", F),
            ("selector_rank", 256),
            ("selector_top_k", 16),
            ("conv_kernel_size", 2),
            ("conv_group_size", 16),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 8),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("attention.sliding_window", 2048),
        ] {
            if g.meta_usize(&format!("dflash.{name}")) != Some(n) {
                return Err(format!("unsupported dflash.{name}"));
            }
        }
        let tensor = |name: &str, dims: &[usize], ty: GgmlType| -> Result<TensorInfo, String> {
            let mut t = g
                .get_tensor(name)
                .filter(|t| t.ggml_type == ty && &t.dims[..t.n_dims] == dims)
                .ok_or_else(|| format!("incompatible draft tensor {name}"))?
                .clone();
            t.shard_idx = self.weights.len();
            Ok(t)
        };
        use GgmlType::{BF16, F32, Q4K};
        let mut layers = vec![];
        for i in 0..5 {
            let get = |s: &str, d: &[usize], ty| tensor(&format!("blk.{i}.{s}.weight"), d, ty);
            let conv = |s: &str| -> Result<Conv, String> {
                Ok(Conv {
                    norm: get(&format!("{s}_norm"), &[H], F32)?,
                    proj: get(&format!("{s}_conv_proj"), &[H, H / 4], BF16)?,
                    base: tensor(&format!("blk.{i}.{s}_conv_base"), &[H, 2, 2], F32)?,
                })
            };
            layers.push(Layer {
                attn: conv("attn")?,
                ff: conv("ffn")?,
                q: get("attn_q", &[H, 4096], Q4K)?,
                k: get("attn_k", &[H, KV], Q4K)?,
                v: get("attn_v", &[H, KV], Q4K)?,
                o: get("attn_output", &[4096, H], Q4K)?,
                qn: get("attn_q_norm", &[128], F32)?,
                kn: get("attn_k_norm", &[128], F32)?,
                gate: get("ffn_gate", &[H, F], Q4K)?,
                up: get("ffn_up", &[H, F], Q4K)?,
                down: get("ffn_down", &[F, H], Q4K)?,
            });
        }
        let lib = self
            .device
            .compile_library(include_str!("glimmer_dflash.metal"))?;
        let pipe = |s| self.device.new_pipeline(&lib, s);
        let draft = Draft {
            layers,
            fc: tensor("fc.weight", &[5 * H, H], Q4K)?,
            enc: tensor("enc.output_norm.weight", &[H], F32)?,
            norm: tensor("output_norm.weight", &[H], F32)?,
            hidden: tensor("selector_hidden.weight", &[H, 256], BF16)?,
            pred: tensor("selector_predecessor.weight", &[256, V], BF16)?,
            succ: tensor("selector_successor.weight", &[256, V], BF16)?,
            capture: pipe("df_capture")?,
            conv: pipe("df_conv")?,
            local: pipe("df_local")?,
            merge: pipe("df_merge")?,
            select: pipe("df_select")?,
            max: pipe("df_max")?,
            cut: pipe("df_cut")?,
            compact: pipe("df_compact")?,
            _file: g,
        };
        let m = draft._file.shard_mmap(0);
        self.weights
            .push(unsafe { self.device.new_buffer_no_copy(m.as_ptr(), m.len())? });
        Ok(draft)
    }

    pub fn decode_step(
        &self,
        w: &Weights,
        s: &mut MetalState,
        tok: u32,
        pos: usize,
        remaining: usize,
        sampler: &mut Sampler,
        recent: &[u32],
        params: &SamplingParams,
        out: &mut [f32],
    ) -> Result<u32, String> {
        if pos >= w.cfg.max_seq_len || tok as usize >= V {
            return Err("invalid Glimmer decode position or token".into());
        }
        let greedy = params.temperature <= 1e-5 || params.top_k == 1;
        // Penalties depend on the actual accepted prefix. Use the ordinary
        // dense sampler for these and unbounded k, one visited row at a time.
        let k = if (params.repeat_penalty > 1. && params.repeat_last_n > 0)
            || params.presence_penalty != 0.
            || params.frequency_penalty != 0.
        {
            0
        } else if greedy {
            1
        } else if params.top_k <= 128 {
            params.top_k
        } else {
            0
        };
        let c = s.draft.as_mut().unwrap();
        let row = if let Some(row) = c.pending.row(pos, tok).filter(|_| pos == s.end) {
            s.end += 1;
            c.stats.hits += 1;
            row
        } else if remaining <= 2 || params.max_tokens <= 4 {
            self.evaluate(w, s, &[tok], pos, Some(out), &mut [], None)?;
            return Ok(sampler.sample(out, recent, params));
        } else {
            s.rollback(pos)?;
            let now = Instant::now();
            let (mut inputs, q) = self.draft.as_ref().unwrap().propose(
                self,
                w,
                s,
                tok,
                pos,
                if greedy {
                    None
                } else {
                    Some((sampler, params))
                },
            )?;
            if pos + B > CAP {
                s.floor = s.floor.max(pos + B - RING_SPARE);
            }
            inputs.truncate(w.cfg.max_seq_len - pos);
            if inputs.iter().any(|&id| id as usize >= V) {
                return Err("invalid DFlash candidate".into());
            }
            let draft = now.elapsed();
            let now = Instant::now();
            self.evaluate(w, s, &inputs, pos, None, &mut [], Some(k))?;
            s.end = pos + 1;
            let c = s.draft.as_mut().unwrap();
            c.pending = Pending {
                start: pos,
                inputs,
                q,
            };
            c.stats.passes += 1;
            c.stats.draft += draft.as_secs_f64();
            c.stats.verify += now.elapsed().as_secs_f64();
            0
        };
        let c = s.draft.as_ref().unwrap();
        if k == 1 {
            return Ok(unsafe { s.ids.as_slice::<u32>(B)[row] });
        }
        let count = if k > 1 {
            unsafe { c.count.as_slice::<u32>(B)[row] as usize }
        } else {
            0
        };
        if (k..=LIMIT).contains(&count) && count > 0 {
            let pairs = unsafe { c.compact.as_slice::<[u32; 2]>(B * LIMIT) };
            let scores = pairs[row * LIMIT..][..count]
                .iter()
                .map(|&[bits, id]| (id, f32::from_bits(bits)))
                .collect::<Vec<_>>();
            sampler.sparse_probs(&scores, params);
        } else {
            // Overflow (including a tie at the cutoff) must never truncate p.
            let logits = unsafe { s.logits.as_mut_slice::<f32>(B * V) };
            sampler.dense_probs(&mut logits[row * V..][..V], recent, params);
        }
        let proposal = c
            .pending
            .inputs
            .get(row + 1)
            .filter(|_| !greedy)
            .map(|&id| (id, c.pending.q[row].as_slice()));
        Ok(sampler.reject_sample(proposal))
    }
}

impl Cache {
    pub fn new(dev: &MetalDevice, t: usize) -> Result<Self, String> {
        let f = |n| dev.new_buffer_shared(4 * n);
        let mut kv = vec![];
        for _ in 0..5 {
            kv.push((f(CAP * KV / 2)?, f(CAP * KV / 2)?));
        }
        Ok(Self {
            kv,
            features: f(5 * H * t)?,
            k: f(t * KV)?,
            v: f(t * KV)?,
            coeff: f(B * H / 4)?,
            gate: f(B * 256)?,
            lists: f(2 * 15 * RUNS * 16)?,
            top: f(2 * 15 * 16)?,
            cut: f(B)?,
            count: f(B)?,
            compact: f(B * LIMIT * 2)?,
            stats: Stats::default(),
            pending: Pending::default(),
        })
    }
    pub fn scratch(&self) -> usize {
        [
            &self.features,
            &self.k,
            &self.v,
            &self.coeff,
            &self.gate,
            &self.lists,
            &self.top,
            &self.cut,
            &self.count,
            &self.compact,
        ]
        .iter()
        .map(|b| b.len())
        .sum()
    }
}
impl Draft {
    pub(super) fn reduce(&self, e: &Enc, s: &MetalState, rows: usize, k: usize) {
        let c = s.draft.as_ref().unwrap();
        let blocks = V.div_ceil(1024);
        e.set_pipeline(&self.max);
        e.set_buffer(&s.logits, 0, 0);
        e.set_buffer(&c.lists, 0, 1);
        e.set_bytes(&(V as u32), 2);
        groups(e, blocks, rows, 32);
        e.set_pipeline(&self.cut);
        for (i, b) in [&c.lists, &s.ids, &c.cut, &c.count].iter().enumerate() {
            e.set_buffer(b, 0, i);
        }
        e.set_bytes(&[blocks as u32, k as u32], 4);
        groups(e, rows, 1, 32);
        if k > 1 {
            e.set_pipeline(&self.compact);
            for (i, b) in [&s.logits, &c.cut, &c.count, &c.compact].iter().enumerate() {
                e.set_buffer(b, 0, i);
            }
            e.set_bytes(&[V as u32, LIMIT as u32], 4);
            threads(e, V, rows);
        }
    }

    // Walk the selector on the CPU for sampling so each correction uses
    // the sampled predecessor. Only the top 16 and rank-256 gates cross
    // the device boundary. The BF16 codebooks are shared, mapped weights.
    fn sample_path(
        &self,
        m: &MetalEngine,
        c: &Cache,
        tok: u32,
        sampler: &mut Sampler,
        params: &SamplingParams,
    ) -> Result<(Vec<u32>, Vec<Distribution>), String> {
        let book = |w: &TensorInfo| unsafe {
            m.weights[w.shard_idx].as_slice::<u16>(w.data_offset / 2 + 256 * V)[w.data_offset / 2..]
                .chunks_exact(256)
        };

        let bf = |v: u16| f32::from_bits((v as u32) << 16);
        let gate = unsafe { c.gate.as_slice::<f32>(B * 256) };
        let top = unsafe { c.top.as_slice::<[u32; 2]>((B - 1) * 16) };
        let mut inputs = vec![tok];
        let mut q = Vec::with_capacity(B - 1);
        for (t, row) in top.chunks_exact(16).enumerate() {
            let prev = inputs[t] as usize;
            let pred = book(&self.pred).nth(prev).unwrap();
            let mut ctx = [0.; 256];
            for j in 0..256 {
                ctx[j] = bf(pred[j]) * gate[(t + 1) * 256 + j];
            }
            let mut scores = [(0, 0.); 16];
            for (slot, &[bits, id]) in scores.iter_mut().zip(row) {
                let Some(succ) = book(&self.succ).nth(id as usize) else {
                    return Err("invalid DFlash selector id".into());
                };
                let mut dot = [0.; 8];
                for j in 0..256 {
                    dot[j % 8] += ctx[j] * bf(succ[j]);
                }
                *slot = (id, f32::from_bits(bits) + dot.iter().sum::<f32>());
            }
            let (id, dist) = sampler.propose(&scores, params);
            inputs.push(id);
            q.push(dist);
        }
        Ok((inputs, q))
    }

    pub fn tap(&self, e: &Enc, s: &MetalState, i: usize, t: usize) {
        if let Some(id) = TAPS.iter().position(|&l| l == i) {
            e.set_pipeline(&self.capture);
            e.set_buffer(&s.x, 0, 0);
            e.set_buffer(&s.draft.as_ref().unwrap().features, 0, 1);
            e.set_bytes(&(id as u32), 2);
            threads(e, H, t);
        }
    }
    fn qk(
        &self,
        m: &MetalEngine,
        e: &Enc,
        b: &Buf,
        norm: &TensorInfo,
        heads: usize,
        pos: usize,
        t: usize,
    ) {
        e.set_pipeline(&m.qk);
        e.set_buffer(b, 0, 0);
        m.bind(e, norm, 1);
        // LLM_ARCH_DFLASH base backbone uses half-split NeoX RoPE.
        e.set_bytes(
            &[
                128,
                heads as u32,
                EPS.to_bits(),
                128,
                pos as u32,
                500000f32.to_bits(),
                1,
            ],
            2,
        );
        groups(e, heads, t, 32);
    }
    pub fn inject(&self, m: &MetalEngine, e: &Enc, s: &MetalState, pos: usize, t: usize) {
        let c = s.draft.as_ref().unwrap();
        m.project(e, s, &c.features, t, &[(&self.fc, &s.x, 0)]);
        m.norm(e, &s.x, 0, Some(&self.enc), &s.x, H, t, false, EPS);
        for (l, cache) in self.layers.iter().zip(&c.kv) {
            m.project(e, s, &s.x, t, &[(&l.k, &c.k, 0), (&l.v, &c.v, 0)]);
            self.qk(m, e, &c.k, &l.kn, 8, pos, t);
            m.store_kv(e, &c.k, &c.v, cache, pos, t, KV, 0);
        }
    }
    fn convolve(&self, m: &MetalEngine, e: &Enc, s: &MetalState, l: &Conv, side: u32) {
        let c = s.draft.as_ref().unwrap();
        if side == 0 {
            m.norm(e, &s.x, 0, Some(&l.norm), &s.z, H, B, false, EPS);
            m.project(e, s, &s.z, B, &[(&l.proj, &c.coeff, 0)]);
        }
        e.set_pipeline(&self.conv);
        e.set_buffer(&s.z, 0, 0);
        m.bind(e, &l.base, 1);
        e.set_buffer(&c.coeff, 0, 2);
        e.set_buffer(if side == 0 { &s.up } else { &s.x }, 0, 3);
        e.set_bytes(&[H as u32, side], 4);
        threads(e, H, B);
    }
    fn propose(
        &self,
        m: &MetalEngine,
        w: &Weights,
        s: &MetalState,
        tok: u32,
        pos: usize,
        sample: Option<(&mut Sampler, &SamplingParams)>,
    ) -> Result<(Vec<u32>, Vec<Distribution>), String> {
        let c = s.draft.as_ref().unwrap();
        let pool = AutoreleasePool::new();
        let mut times = std::env::var_os("NANOLLAMA_GLIMMER_PROFILE").map(|_| Vec::new());
        let mut cmd = m.queue.command_buffer(&pool);
        let mut e = cmd.compute_encoder();
        // No token_embd_norm tensor in the bundled draft. Use raw target rows.
        let ids = unsafe { s.ids.as_mut_slice::<u32>(B) };
        ids.fill(MASK);
        ids[0] = tok;
        e.set_pipeline(&m.embed);
        m.bind(&e, &w.embedding, 0);
        e.set_buffer(&s.ids, 0, 1);
        e.set_buffer(&s.x, 0, 2);
        e.set_bytes(&matrix(&w.embedding), 3);
        threads(&e, H, B);
        for (l, cache) in self.layers.iter().zip(&c.kv) {
            self.convolve(m, &e, s, &l.attn, 0);
            m.project(
                &e,
                s,
                &s.up,
                B,
                &[(&l.q, &s.q, 0), (&l.k, &c.k, 0), (&l.v, &c.v, 0)],
            );
            self.qk(m, &e, &s.q, &l.qn, 32, pos, B);
            self.qk(m, &e, &c.k, &l.kn, 8, pos, B);
            m.store_kv(&e, &c.k, &c.v, cache, pos, B, KV, 0);
            e.set_pipeline(&m.attn);
            for (i, b) in [&s.q, &cache.0, &cache.1, &s.gate].iter().enumerate() {
                e.set_buffer(b, 0, i);
            }
            let splits = (pos + B).min(2048).div_ceil(256);
            e.set_bytes(
                &[
                    128,
                    32,
                    8,
                    pos as u32,
                    2048,
                    splits as u32,
                    CAP as u32,
                    B as u32,
                ],
                4,
            );
            e.set_buffer(&s.partial, 0, 5);
            groups(&e, 32, B * splits, 32);
            if splits > 1 {
                e.set_pipeline(&m.merge);
                e.set_buffer(&s.partial, 0, 0);
                e.set_buffer(&s.gate, 0, 1);
                e.set_buffer(&s.q, 0, 2);
                // Drafter attention is noncausal within the block and ungated.
                e.set_bytes(&[splits as u32, 1], 3);
                groups(&e, 32 * B, 1, 32);
            }
            m.project(&e, s, &s.q, B, &[(&l.o, &s.z, 0)]);
            self.convolve(m, &e, s, &l.attn, 1);
            self.convolve(m, &e, s, &l.ff, 0);
            m.project(&e, s, &s.up, B, &[(&l.gate, &s.ff, 0), (&l.up, &s.z, 0)]);
            let active = m.activation(&e, s, &s.z, F * B, true);
            m.project(&e, s, active, B, &[(&l.down, &s.z, 0)]);
            self.convolve(m, &e, s, &l.ff, 1);
        }
        profile!(m.queue, pool, cmd, e, times, "layers");
        m.norm(&e, &s.x, 0, Some(&self.norm), &s.z, H, B, false, EPS);
        // Shortlist only the proposal. Fall back to the full vocabulary
        // for high-id anchors or low acceptance. Target p is always dense
        // before its own sampling filters, including for omitted draft ids.
        const SHORT: usize = 98304;
        let n = if (tok as usize) < SHORT
            && (c.stats.passes < 3 || c.stats.hits >= 4 * c.stats.passes)
        {
            SHORT
        } else {
            V
        };
        let mut head = w.head.clone();
        head.dims[1] = n;
        let runs = n.div_ceil(512);
        // Upstream top_k operates on the shared head BEFORE correction.
        m.project(
            &e,
            s,
            &s.z,
            B,
            &[(&head, &s.logits, 0), (&self.hidden, &c.gate, 0)],
        );
        // build_logits reads the draft's hparams. This GGUF has neither
        // logit_scale nor softcap. Only the target applies those transforms.
        profile!(m.queue, pool, cmd, e, times, "head");
        e.set_pipeline(&self.local);
        e.set_buffer(&s.logits, 0, 0);
        e.set_buffer(&c.lists, 0, 1);
        e.set_bytes(&(n as u32), 2);
        groups(&e, runs, B - 1, 32);
        e.set_pipeline(&self.merge);
        e.set_buffer(&c.lists, 0, 0);
        e.set_buffer(&c.top, 0, 1);
        e.set_bytes(&(runs as u32), 2);
        groups(&e, B - 1, 1, 32);
        if sample.is_none() {
            e.set_pipeline(&self.select);
            e.set_buffer(&c.top, 0, 0);
            e.set_buffer(&c.gate, 0, 1);
            m.bind(&e, &self.pred, 2);
            m.bind(&e, &self.succ, 3);
            e.set_buffer(&s.ids, 0, 4);
            groups(&e, 1, 1, 512);
        }
        e.end();
        cmd.commit();
        cmd.wait_until_completed();
        if let Some(stages) = times {
            let mut times = gpu_times(stages);
            times.insert("selector", cmd.gpu_duration_ms());
            eprintln!("Draft GPU ms {times:.3?}");
        }
        if let Some((sampler, params)) = sample {
            self.sample_path(m, c, tok, sampler, params)
        } else {
            Ok((unsafe { s.ids.as_slice::<u32>(B).to_vec() }, vec![]))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gpu_argmax_and_compact_match_cpu_with_ties() {
        let dev = MetalDevice::system_default().unwrap();
        let lib = dev
            .compile_library(include_str!("glimmer_dflash.metal"))
            .unwrap();
        let queue = dev.new_queue().unwrap();
        let pipe = |s| dev.new_pipeline(&lib, s).unwrap();
        let (max, cut, compact) = (pipe("df_max"), pipe("df_cut"), pipe("df_compact"));
        let buf = |n| dev.new_buffer_shared(4 * n).unwrap();
        let blocks = V.div_ceil(1024);
        let (x, winners, ids, threshold, counts, out) = (
            buf(B * V),
            buf(2 * blocks * B),
            buf(B),
            buf(B),
            buf(B),
            buf(B * LIMIT * 2),
        );
        let logits = unsafe { x.as_mut_slice::<f32>(V * B) };
        for (t, row) in logits.chunks_exact_mut(V).enumerate() {
            for (i, x) in row.iter_mut().enumerate() {
                *x = ((i * 7919 + t * 97) % V) as f32;
            }
            row[1024 * t + 42] = V as f32;
            row[V - 1] = V as f32;
        }
        let mut sampler = Sampler::new(Some(1));
        for k in [1, 64] {
            let pool = AutoreleasePool::new();
            let cmd = queue.command_buffer(&pool);
            let e = cmd.compute_encoder();
            e.set_pipeline(&max);
            e.set_buffer(&x, 0, 0);
            e.set_buffer(&winners, 0, 1);
            e.set_bytes(&(V as u32), 2);
            groups(&e, blocks, B, 32);
            e.set_pipeline(&cut);
            for (i, b) in [&winners, &ids, &threshold, &counts].iter().enumerate() {
                e.set_buffer(b, 0, i);
            }
            e.set_bytes(&[blocks as u32, k as u32], 4);
            groups(&e, B, 1, 32);
            e.set_pipeline(&compact);
            for (i, b) in [&x, &threshold, &counts, &out].iter().enumerate() {
                e.set_buffer(b, 0, i);
            }
            e.set_bytes(&[V as u32, LIMIT as u32], 4);
            threads(&e, V, B);
            e.end();
            cmd.commit();
            cmd.wait_until_completed();
            for (t, row) in logits.chunks_exact_mut(V).enumerate() {
                let params = SamplingParams {
                    temperature: 0.,
                    ..Default::default()
                };
                assert_eq!(
                    unsafe { ids.as_slice::<u32>(B)[t] },
                    sampler.sample(row, &[], &params)
                );
                let n = unsafe { counts.as_slice::<u32>(B)[t] } as usize;
                assert!((k..=LIMIT).contains(&n));
                let pairs = unsafe { out.as_slice::<[u32; 2]>(B * LIMIT) };
                let mut actual = pairs[t * LIMIT..][..n]
                    .iter()
                    .map(|&[bits, id]| (bits, id))
                    .collect::<Vec<_>>();
                actual.sort_by_key(|&(bits, id)| (std::cmp::Reverse(bits), id));
                let mut want = row
                    .iter()
                    .enumerate()
                    .map(|(id, v)| (v.to_bits(), id as u32))
                    .collect::<Vec<_>>();
                want.select_nth_unstable_by_key(k, |&(bits, id)| (std::cmp::Reverse(bits), id));
                want[..k].sort_by_key(|&(bits, id)| (std::cmp::Reverse(bits), id));
                assert_eq!(actual[..k], want[..k]);
            }
        }
    }

    #[test]
    fn verified_prefix_stops_at_mismatch() {
        let pending = Pending {
            start: 2039,
            inputs: vec![40, 41, 42, 43],
            q: vec![],
        };
        for (i, (target, expected)) in [(41, Some(1)), (42, Some(2)), (99, None)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(pending.row(2040 + i, target), expected);
        }
        assert_eq!(pending.row(2043, 43), None);
        assert_eq!(pending.row(2038, 40), None);
    }

    #[test]
    fn dynamic_conv_matches_scalar_both_sides() {
        let device = MetalDevice::system_default().unwrap();
        let lib = device
            .compile_library(include_str!("glimmer_dflash.metal"))
            .unwrap();
        let pipe = device.new_pipeline(&lib, "df_conv").unwrap();
        let queue = device.new_queue().unwrap();
        let make = |n| {
            let b = device.new_buffer_shared(4 * n).unwrap();
            for (i, v) in unsafe { b.as_mut_slice::<f32>(n) }.iter_mut().enumerate() {
                *v = (i % 19) as f32 / 8. - 1.;
            }
            b
        };
        let (x, base, coeff, y) = (make(96), make(128), make(24), make(96));
        for side in 0..2 {
            let pool = AutoreleasePool::new();
            let cmd = queue.command_buffer(&pool);
            let e = cmd.compute_encoder();
            e.set_pipeline(&pipe);
            for (i, b) in [&x, &base, &coeff, &y].iter().enumerate() {
                e.set_buffer(b, 0, i);
            }
            e.set_bytes(&[32u32, side as u32], 4);
            threads(&e, 32, 3);
            e.end();
            cmd.commit();
            cmd.wait_until_completed();
            let src = unsafe { x.as_slice::<f32>(96) };
            let weights = unsafe { base.as_slice::<f32>(128) };
            let dyns = unsafe { coeff.as_slice::<f32>(24) };
            for (i, &v) in unsafe { y.as_slice::<f32>(96) }.iter().enumerate() {
                let (t, c) = (i / 32, i % 32);
                let mut expected = 0.;
                for branch in 0..=side {
                    for tap in 0..=t.min(1) {
                        let idx = 2 * branch + tap;
                        expected += src[i - tap * 32]
                            * (weights[32 * idx + c] + dyns[t * 8 + idx * 2 + c / 16]);
                    }
                }
                assert_eq!(v, expected);
            }
        }
    }

    #[test]
    fn selector_exact_top16_and_bf16_transitions() {
        let device = MetalDevice::system_default().unwrap();
        let lib = device
            .compile_library(include_str!("glimmer_dflash.metal"))
            .unwrap();
        let pipe = |name| device.new_pipeline(&lib, name).unwrap();
        let (local, merge, select) = (pipe("df_local"), pipe("df_merge"), pipe("df_select"));
        let queue = device.new_queue().unwrap();
        let buf = |n| device.new_buffer_shared(4 * n).unwrap();
        const N: usize = 1088;
        let logits = buf(N * B);
        let lists = buf(15 * 3 * 16 * 2);
        let top = buf(15 * 16 * 2);
        let gate = buf(256 * 16);
        let pred = buf(128 * N);
        let succ = buf(128 * N);
        let ids = buf(B);
        unsafe {
            for (i, v) in logits.as_mut_slice::<f32>(N * B).iter_mut().enumerate() {
                *v = ((i % N) * 37 % N) as f32;
            }
            gate.as_mut_slice::<f32>(256 * B).fill(1.);
            pred.as_mut_slice::<u16>(N * 256).fill(0x3f80);
            succ.as_mut_slice::<u16>(N * 256).fill(0);
            ids.as_mut_slice::<u32>(B).fill(0);
        }
        let mut order = (0..N).collect::<Vec<_>>();
        order.sort_by_key(|&i| N - i * 37 % N);
        let winner = order[15];
        unsafe {
            succ.as_mut_slice::<u16>(N * 256)[winner * 256..(winner + 1) * 256].fill(0x3f80);
            pred.as_mut_slice::<u16>(N * 256)[winner * 256..(winner + 1) * 256].fill(0);
        }
        let pool = AutoreleasePool::new();
        let cmd = queue.command_buffer(&pool);
        let e = cmd.compute_encoder();
        e.set_pipeline(&local);
        e.set_buffer(&logits, 0, 0);
        e.set_buffer(&lists, 0, 1);
        e.set_bytes(&(N as u32), 2);
        groups(&e, 3, 15, 32);
        e.set_pipeline(&merge);
        e.set_buffer(&lists, 0, 0);
        e.set_buffer(&top, 0, 1);
        e.set_bytes(&3u32, 2);
        groups(&e, 15, 1, 32);
        e.set_pipeline(&select);
        for (i, b) in [&top, &gate, &pred, &succ, &ids].iter().enumerate() {
            e.set_buffer(b, 0, i);
        }
        groups(&e, 1, 1, 512);
        e.end();
        cmd.commit();
        cmd.wait_until_completed();
        for (i, pair) in unsafe { top.as_slice::<u32>(15 * 16 * 2) }
            .chunks_exact(2)
            .enumerate()
        {
            assert_eq!(pair[1] as usize, order[i % 16]);
            assert_eq!(f32::from_bits(pair[0]), (N - 1 - i % 16) as f32);
        }
        for (i, &id) in unsafe { ids.as_slice::<u32>(B) }.iter().enumerate().skip(1) {
            assert_eq!(id as usize, if i % 2 == 1 { winner } else { order[0] });
        }
    }
}
