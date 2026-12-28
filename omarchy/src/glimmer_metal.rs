//! Dedicated Muse Glimmer engine. A decode or prefill tile is one serial
//! compute encoder, including the final vocabulary projection and softcap.
use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::glimmer::{kv_slots, Weights, POST_EPS, RING_SPARE};
use crate::metal::{
    AutoreleasePool, MetalBuffer as Buf, MetalComputeEncoder as Enc, MetalDevice,
    MetalPipeline as Pipe, MetalQueue, MetalResidencySet, MtlSize,
};

// Opt-in profiling splits the serial graph at operation boundaries.
// GPUStartTime/GPUEndTime include command-buffer overhead. Use normal
// unsplit runs for end-to-end timings.
macro_rules! profile {
    ($queue:expr,$pool:ident,$cmd:ident,$e:ident,$times:ident,$label:expr) => {
        if let Some(times) = &mut $times {
            $e.end();
            $cmd.commit();
            times.push(($label, $cmd));
            $cmd = $queue.command_buffer(&$pool);
            $e = $cmd.compute_encoder();
        }
    };
}

fn gpu_times(
    stages: Vec<(&'static str, crate::metal::MetalCmdBuf<'_>)>,
) -> std::collections::BTreeMap<&'static str, f64> {
    // The final command buffer in this queue has already completed.
    let mut totals = std::collections::BTreeMap::new();
    for (label, cmd) in stages {
        *totals.entry(label).or_insert(0.) += cmd.gpu_duration_ms();
    }
    totals
}

#[path = "glimmer_dflash.rs"]
mod dflash;
const TILE: usize = 256;
pub struct MetalEngine {
    pub device: MetalDevice,
    queue: MetalQueue,
    _residency: Option<MetalResidencySet>,
    weights: Vec<Buf>,
    pub gemm: Option<Pipe>,
    small: Option<Pipe>,
    batch: Option<Pipe>,
    wide: Option<Pipe>,
    bf: Option<Pipe>,
    sum_k: Pipe,
    store: Pipe,
    embed: Pipe,
    norm: Pipe,
    qk: Pipe,
    attn: Pipe,
    decode: Pipe,
    merge: Pipe,
    general: Pipe,
    mv: Pipe,
    multi: Pipe,
    act: Pipe,
    act_half: Pipe,
    pack: Pipe,
    cap: Pipe,
    capture: Pipe,
    draft: Option<dflash::Draft>,
}

pub struct MetalState {
    kv: Vec<(Buf, Buf)>,
    stride: usize,
    // Earliest cursor with its entire causal history still resident.
    floor: usize,
    context: usize,
    ring_limit: usize,
    k: Buf,
    v: Buf,
    end: usize,
    ids: Buf,
    x: Buf,
    z: Buf,
    q: Buf,
    gate: Buf,
    up: Buf,
    ff: Buf,
    work: Buf,
    packed: Buf,
    partial: Buf,
    logits: Buf,
    draft: Option<dflash::Cache>,
    // Optional target residuals. Indexed by absolute position, like KV.
    pub image_rows: Option<(usize, Buf)>,
    pub targets: Vec<(usize, Buf)>,
}

pub struct Snapshot {
    end: usize,
    floor: usize,
    stride: usize,
    ring_limit: usize,
    kv: Vec<(Vec<u16>, Vec<u16>)>,
}
impl MetalState {
    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }
    pub fn report(&self) {
        if let Some(c) = &self.draft {
            c.stats.report();
        }
    }
    fn caches(&self) -> impl Iterator<Item = &(Buf, Buf)> {
        self.kv
            .iter()
            .chain(self.draft.iter().flat_map(|c| c.kv.iter()))
    }
    pub fn bytes(&self) -> (usize, usize) {
        let kv = self.caches().map(|(k, v)| k.len() + v.len()).sum();
        let scratch: usize = [
            &self.k,
            &self.v,
            &self.ids,
            &self.x,
            &self.z,
            &self.q,
            &self.gate,
            &self.up,
            &self.ff,
            &self.work,
            &self.packed,
            &self.partial,
            &self.logits,
        ]
        .iter()
        .map(|b| b.len())
        .sum();
        (kv, scratch + self.draft.as_ref().map_or(0, |c| c.scratch()))
    }
    // Ordinary rollback only changes the write cursor. A deep snapshot can
    // also be restored after overwriting the original prefix on another branch.
    pub fn reusable(&self, pos: usize) -> bool {
        pos == 0 || (pos >= self.floor && pos <= self.end)
    }
    pub fn rollback(&mut self, pos: usize) -> Result<(), String> {
        if !self.reusable(pos) {
            return Err("Glimmer KV gap or evicted prefix".into());
        }
        if pos == 0 {
            self.floor = 0;
        }
        if let Some(c) = &mut self.draft {
            c.pending = Default::default();
        }
        self.end = pos;
        Ok(())
    }
    #[allow(dead_code)]
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            end: self.end,
            floor: self.floor,
            stride: self.stride,
            ring_limit: self.ring_limit,
            kv: self
                .caches()
                .enumerate()
                .map(|(i, (k, v))| {
                    let len = self.snapshot_len(i, k, self.end);
                    unsafe {
                        (
                            k.as_slice::<u16>(len).to_vec(),
                            v.as_slice::<u16>(len).to_vec(),
                        )
                    }
                })
                .collect(),
        }
    }
    fn snapshot_len(&self, i: usize, b: &Buf, end: usize) -> usize {
        let stride = if i < self.kv.len() {
            self.stride
        } else {
            dflash::KV
        };
        end.saturating_mul(stride).min(b.len() / 2)
    }
    #[allow(dead_code)]
    pub fn restore(&mut self, s: &Snapshot) -> Result<(), String> {
        if self.ring_limit != s.ring_limit
            || self.stride != s.stride
            || self.caches().count() != s.kv.len()
            || s.end > self.context
            || s.floor > s.end
            || self
                .caches()
                .zip(&s.kv)
                .enumerate()
                .any(|(i, ((k, v), (a, b)))| {
                    a.len() != self.snapshot_len(i, k, s.end)
                        || a.len() != b.len()
                        || b.len() * 2 > v.len()
                })
        {
            return Err("incompatible Glimmer KV snapshot".into());
        }
        for ((k, v), (a, b)) in self.caches().zip(&s.kv) {
            unsafe {
                k.as_mut_slice(a.len()).copy_from_slice(a);
                v.as_mut_slice(b.len()).copy_from_slice(b);
            }
        }
        if let Some(c) = &mut self.draft {
            c.pending = Default::default();
        }
        self.floor = s.floor;
        self.end = s.end;
        Ok(())
    }
}

fn groups(e: &Enc, x: usize, y: usize, n: usize) {
    e.dispatch_threadgroups(MtlSize::new(x, y, 1), MtlSize::new(n, 1, 1))
}
fn threads(e: &Enc, x: usize, y: usize) {
    e.dispatch_threads(MtlSize::new(x, y, 1), MtlSize::new(256, 1, 1))
}
fn matrix(w: &TensorInfo) -> [u32; 4] {
    [
        w.dims[1] as u32,
        w.dims[0] as u32,
        w.ggml_type.row_bytes(w.dims[0]) as u32,
        w.ggml_type as u32,
    ]
}
impl MetalEngine {
    pub fn new(g: &GgufFile) -> Result<Self, String> {
        let device = MetalDevice::system_default()?;
        let queue = device.new_queue()?;
        let mut weights = Vec::new();
        for i in 0..g.shard_count() {
            let m = g.shard_mmap(i);
            // Model owns the mappings and drops this engine before its GgufFile.
            weights.push(unsafe { device.new_buffer_no_copy(m.as_ptr(), m.len())? });
        }
        let residency = device.new_residency_set(&weights.iter().collect::<Vec<_>>());
        if let Some(r) = &residency {
            queue.add_residency_set(r)
        }
        let lib = device.compile_library(include_str!("glimmer.metal"))?;
        let p = |name| device.new_pipeline(&lib, name);
        let (gemm, small, bf, batch, wide) =
            if device.supports_metal4() && std::env::var_os("NANOLLAMA_NO_M4").is_none() {
                let m4 = device.compile_library_metal4(include_str!("glimmer_m4.metal"))?;
                (
                    Some(device.new_pipeline(&m4, "gemm_prefill")?),
                    Some(device.new_pipeline(&m4, "gemm_verify")?),
                    Some(device.new_pipeline(&m4, "gemm_bf16")?),
                    Some(device.new_pipeline(&m4, "gemm_multi")?),
                    Some(device.new_pipeline(&m4, "gemm_wide")?),
                )
            } else {
                (None, None, None, None, None)
            };
        Ok(Self {
            queue,
            weights,
            _residency: residency,
            gemm,
            small,
            batch,
            wide,
            bf,
            sum_k: p("sum_k")?,
            store: p("store_kv")?,
            embed: p("embed")?,
            norm: p("norm")?,
            qk: p("qk_norm")?,
            attn: p("attn_four")?,
            decode: p("attn128_decode")?,
            merge: p("merge_attention")?,
            general: p("attn_general")?,
            mv: p("linear_mv")?,
            multi: p("multi_q4")?,
            act: p("swiglu")?,
            act_half: p("swiglu_half")?,
            pack: p("pack_half")?,
            cap: p("softcap")?,
            capture: p("capture")?,
            draft: None,
            device,
        })
    }
    pub fn state(&self, w: &Weights) -> Result<MetalState, String> {
        let c = &w.cfg;
        let n = c.n_embd;
        let q = c.n_head * c.head_dim;
        let stride = c.n_head_kv * c.head_dim;
        let f = c.ffn_dim;
        let t = TILE.min(c.max_seq_len);
        if c.head_dim > 256 || c.max_seq_len * stride > u32::MAX as usize {
            return Err("unsupported Glimmer Metal head or KV dimensions".into());
        }
        let alloc = |len: usize| self.device.new_buffer_shared(len * 4);
        let mut kv = Vec::new();
        let mut ring_limit = usize::MAX;
        for l in &w.layers {
            let cap = kv_slots(c.max_seq_len, l.window);
            if cap < c.max_seq_len {
                ring_limit = ring_limit.min(cap);
            }
            let make = || self.device.new_buffer_shared(2 * cap * stride);
            kv.push((make()?, make()?));
        }
        let df = self.draft.is_some();
        Ok(MetalState {
            kv,
            stride,
            context: c.max_seq_len,
            ring_limit,
            floor: 0,
            k: alloc(t * stride)?,
            v: alloc(t * stride)?,
            end: 0,
            ids: alloc(t)?,
            partial: alloc(c.n_head * 16 * 16 * 130)?,
            x: alloc(t * n)?,
            z: alloc((t * n).max(if df { 16 * f } else { 0 }))?,
            q: alloc(t * q)?,
            gate: alloc(t * q)?,
            up: alloc(t * f)?,
            ff: alloc(t * f)?,
            work: alloc(16 * t.min(16) * f)?,
            packed: self
                .device
                .new_buffer_shared(2 * t * n.max(q).max(f).max(if df { 5 * n } else { 0 }))?,
            logits: alloc(c.vocab_size * if df { 16 } else { 1 })?,
            draft: if df {
                Some(dflash::Cache::new(&self.device, t)?)
            } else {
                None
            },
            image_rows: None,
            targets: vec![],
        })
    }
    fn bind(&self, e: &Enc, w: &TensorInfo, index: usize) {
        e.set_buffer(&self.weights[w.shard_idx], w.data_offset, index)
    }
    fn norm(
        &self,
        e: &Enc,
        x: &Buf,
        off: usize,
        w: Option<&TensorInfo>,
        y: &Buf,
        n: usize,
        t: usize,
        add: bool,
        eps: f32,
    ) {
        self.norm_to(e, x, off, w, y, n, t, add, eps, false)
    }
    fn norm_to(
        &self,
        e: &Enc,
        x: &Buf,
        off: usize,
        w: Option<&TensorInfo>,
        y: &Buf,
        n: usize,
        t: usize,
        add: bool,
        eps: f32,
        half: bool,
    ) {
        e.set_pipeline(&self.norm);
        e.set_buffer(x, off, 0);
        if let Some(w) = w {
            self.bind(e, w, 1)
        } else {
            e.set_buffer(x, 0, 1)
        }
        e.set_buffer(y, 0, 2);
        e.set_bytes(
            &[
                n as u32,
                eps.to_bits(),
                if half {
                    3
                } else {
                    w.is_some() as u32 + add as u32
                },
            ],
            3,
        );
        groups(e, t, 1, 256);
    }
    fn activation<'a>(
        &self,
        e: &Enc,
        s: &'a MetalState,
        up: &Buf,
        len: usize,
        half: bool,
    ) -> &'a Buf {
        e.set_pipeline(if half { &self.act_half } else { &self.act });
        e.set_buffer(&s.ff, 0, 0);
        e.set_buffer(up, 0, 1);
        if half {
            e.set_buffer(&s.packed, 0, 2);
        }
        threads(e, len, 1);
        if half {
            &s.packed
        } else {
            &s.ff
        }
    }
    // All projections in one call share their source and its single half conversion.
    fn project(
        &self,
        e: &Enc,
        s: &MetalState,
        x: &Buf,
        t: usize,
        ops: &[(&TensorInfo, &Buf, usize)],
    ) {
        let first = ops[0].0;
        let k = first.dims[0];
        if t == 1 && ops.len() > 1 && ops.iter().all(|(w, _, _)| w.ggml_type == GgmlType::Q4K) {
            e.set_pipeline(&self.multi);
            e.set_buffer(x, 0, 0);
            let mut p = [0, 0, 0, 0, k as u32, matrix(first)[2]];
            for i in 0..4 {
                let (w, y, off) = ops.get(i).unwrap_or(&ops[0]);
                self.bind(e, w, 1 + i);
                e.set_buffer(y, *off, 5 + i);
                if i < ops.len() {
                    p[i] = w.dims[1] as u32
                }
            }
            e.set_bytes(&p, 9);
            groups(e, (p[..4].iter().sum::<u32>() as usize).div_ceil(4), 1, 128);
            return;
        }
        let pack = || {
            e.set_pipeline(&self.pack);
            e.set_buffer(x, 0, 0);
            e.set_buffer(&s.packed, 0, 1);
            threads(e, t * k, 1);
        };
        let mut packed = std::ptr::eq(x, &s.packed);
        if let Some(batch) = self.batch.as_ref().filter(|_| {
            (2..=16).contains(&t)
                && k >= 1024
                && ops.len() > 1
                && ops
                    .iter()
                    .all(|(w, _, _)| w.ggml_type == GgmlType::Q4K && w.dims[1] % 16 == 0)
        }) {
            let n = ops.iter().map(|(w, _, _)| w.dims[1]).sum::<usize>();
            // Smaller projections need more independent workgroups.
            // Size for a full block even on short tails, so the reduction
            // order doesn't change when a prefix is replayed.
            let splits = if n > 12000 { 4 } else { 16 };
            if 4 * 16 * n * splits <= s.work.len() {
                if !packed {
                    pack();
                }
                let mut p = [0, 0, 0, 0, k as u32, t as u32, splits as u32];
                e.set_pipeline(batch);
                for i in 0..4 {
                    let (w, _, _) = ops.get(i).unwrap_or(&ops[0]);
                    self.bind(e, w, i);
                    if i < ops.len() {
                        p[i] = w.dims[1] as u32;
                    }
                }
                e.set_buffer(&s.packed, 0, 4);
                e.set_buffer(&s.work, 0, 5);
                e.set_bytes(&p, 6);
                groups(e, splits, n / 16, 32);
                let mut base = 0;
                e.set_pipeline(&self.sum_k);
                for &(w, y, off) in ops {
                    let len = t * w.dims[1];
                    e.set_buffer(&s.work, base, 0);
                    e.set_buffer(y, off, 1);
                    e.set_bytes(&[len as u32, splits as u32], 2);
                    threads(e, len, 1);
                    base += 4 * len * splits;
                }
                return;
            }
        }
        for &(w, y, off) in ops {
            let n = w.dims[1];
            if let Some(pipe) = (if w.ggml_type == GgmlType::BF16 {
                &self.bf
            } else if t <= 16 {
                &self.small
            } else if t % 128 == 0 {
                &self.wide
            } else {
                &self.gemm
            })
            .as_ref()
            .filter(|_| (t > 1 && w.ggml_type == GgmlType::Q4K) || w.ggml_type == GgmlType::BF16)
            {
                if !packed {
                    pack();
                    packed = true;
                }
                e.set_pipeline(pipe);
                self.bind(e, w, 0);
                e.set_buffer(&s.packed, 0, 1);
                // Split long K reductions to occupy more cores on short batches.
                // The vocabulary projection already has ample row parallelism.
                let parts = if k > 12000 { 13 } else { 16 };
                let splits = if t <= 16 && k >= 1024 && 16 * n * parts * 4 <= s.work.len() {
                    parts
                } else {
                    1
                };
                if splits > 1 {
                    e.set_buffer(&s.work, 0, 2);
                } else {
                    e.set_buffer(y, off, 2);
                }
                e.set_bytes(&[n as u32, k as u32, t as u32, splits as u32], 3);
                groups(
                    e,
                    splits
                        * t.div_ceil(if t <= 16 {
                            16
                        } else if t % 128 == 0 {
                            128
                        } else {
                            64
                        }),
                    n.div_ceil(if t <= 16 { 16 } else { 32 }),
                    if t <= 16 { 32 } else { 64 },
                );
                if splits > 1 {
                    e.set_pipeline(&self.sum_k);
                    e.set_buffer(&s.work, 0, 0);
                    e.set_buffer(y, off, 1);
                    e.set_bytes(&[(t * n) as u32, splits as u32], 2);
                    threads(e, t * n, 1);
                }
            } else {
                e.set_pipeline(&self.mv);
                self.bind(e, w, 0);
                e.set_buffer(x, 0, 1);
                e.set_buffer(y, off, 2);
                e.set_bytes(&matrix(w), 3);
                groups(e, n.div_ceil(4), t, 128);
            }
        }
    }
    fn store_kv(
        &self,
        e: &Enc,
        k: &Buf,
        v: &Buf,
        cache: &(Buf, Buf),
        start: usize,
        t: usize,
        stride: usize,
        offset: usize,
    ) {
        e.set_pipeline(&self.store);
        for (i, b) in [k, v, &cache.0, &cache.1].iter().enumerate() {
            e.set_buffer(b, if i < 2 { offset * stride * 4 } else { 0 }, i);
        }
        e.set_bytes(
            &[
                start as u32,
                (cache.0.len() / 2 / stride) as u32,
                stride as u32,
            ],
            4,
        );
        threads(e, stride, t);
    }
    pub fn forward(
        &self,
        w: &Weights,
        s: &mut MetalState,
        tokens: &[u32],
        pos: usize,
        logits: Option<&mut [f32]>,
        hidden: &mut [f32],
    ) -> Result<(), String> {
        if let Some(c) = &mut s.draft {
            c.stats = Default::default();
        }
        self.evaluate(w, s, tokens, pos, logits, hidden, None)
    }
    fn evaluate(
        &self,
        w: &Weights,
        s: &mut MetalState,
        tokens: &[u32],
        pos: usize,
        logits: Option<&mut [f32]>,
        hidden: &mut [f32],
        verify: Option<usize>,
    ) -> Result<(), String> {
        let c = &w.cfg;
        let n = c.n_embd;
        let d = c.head_dim as u32;
        let h = c.n_head as u32;
        let hk = c.n_head_kv as u32;
        if s.targets
            .iter()
            .any(|(layer, buf)| *layer >= c.n_layer || buf.len() < (pos + tokens.len()) * n * 4)
        {
            return Err("invalid Glimmer capture layer or buffer length".into());
        }
        s.rollback(pos)?;
        let mut rest = tokens;
        while !rest.is_empty() {
            let (batch, suffix) = rest.split_at(rest.len().min(TILE));
            rest = suffix;
            let t = batch.len();
            let start = s.end;

            let last = start + t == pos + tokens.len();
            unsafe { s.ids.as_mut_slice(t).copy_from_slice(batch) }
            let pool = AutoreleasePool::new();
            let mut times = std::env::var_os("NANOLLAMA_GLIMMER_PROFILE").map(|_| Vec::new());
            let mut cmd = self.queue.command_buffer(&pool);
            let mut e = cmd.compute_encoder();
            e.set_pipeline(&self.embed);
            self.bind(&e, &w.embedding, 0);
            e.set_buffer(&s.ids, 0, 1);
            e.set_buffer(&s.x, 0, 2);
            e.set_bytes(&matrix(&w.embedding), 3);
            threads(&e, n, t);
            // Overwrite only the image span intersecting this prefill tile.
            if let Some((first, rows)) = &s.image_rows {
                let lo = start.max(*first);
                let hi = (start + t).min(first + rows.len() / (4 * n));
                if lo < hi {
                    e.set_pipeline(&self.capture);
                    e.set_buffer(rows, (lo - first) * n * 4, 0);
                    e.set_buffer(&s.x, (lo - start) * n * 4, 1);
                    threads(&e, (hi - lo) * n, 1);
                }
            }
            self.norm(&e, &s.x, 0, None, &s.x, n, t, false, c.rms_eps);
            for (i, l) in w.layers.iter().enumerate() {
                if let Some(df) = &self.draft {
                    df.tap(&e, s, i, t);
                }
                for (_, dst) in s.targets.iter().filter(|(id, _)| *id == i) {
                    e.set_pipeline(&self.capture);
                    e.set_buffer(&s.x, 0, 0);
                    e.set_buffer(dst, start * n * 4, 1);
                    threads(&e, n * t, 1);
                }
                let (k, v) = &s.kv[i];
                let half = t > 1
                    && self.gemm.is_some()
                    && [&l.q, &l.k, &l.v, &l.gate]
                        .iter()
                        .all(|w| w.ggml_type == GgmlType::Q4K);
                let normalized = if half { &s.packed } else { &s.z };
                self.norm_to(
                    &e,
                    &s.x,
                    0,
                    Some(&l.pre_attn),
                    normalized,
                    n,
                    t,
                    false,
                    c.rms_eps,
                    half,
                );
                profile!(self.queue, pool, cmd, e, times, "norm+embed");
                self.project(
                    &e,
                    s,
                    normalized,
                    t,
                    &[
                        (&l.q, &s.q, 0),
                        (&l.k, &s.k, 0),
                        (&l.v, &s.v, 0),
                        (&l.gate, &s.gate, 0),
                    ],
                );
                profile!(self.queue, pool, cmd, e, times, "qkvg");
                let rot = if l.window > 0 { c.rope_dim as u32 } else { 0 };
                for (buf, offset, weight, heads) in
                    [(&s.q, 0, &l.q_norm, h), (&s.k, 0, &l.k_norm, hk)]
                {
                    e.set_pipeline(&self.qk);
                    e.set_buffer(buf, offset, 0);
                    self.bind(&e, weight, 1);
                    e.set_bytes(
                        &[
                            d,
                            heads,
                            c.rms_eps.to_bits(),
                            rot,
                            start as u32,
                            c.rope_theta.to_bits(),
                            0,
                        ],
                        2,
                    );
                    groups(&e, heads as usize, t, 32);
                }
                // Keep large GEMM tiles across ring wraps. Only staging
                // and attention need to respect the spare KV slots.
                let chunk = if l.window != 0 && start + t > k.len() / 2 / s.stride {
                    RING_SPARE
                } else {
                    t
                };
                for offset in (0..t).step_by(chunk) {
                    let rows = (t - offset).min(chunk);
                    let base = start + offset;
                    let bytes = offset * c.n_head * c.head_dim * 4;
                    self.store_kv(&e, &s.k, &s.v, &s.kv[i], base, rows, s.stride, offset);
                    let split = t == 1 && d == 128;
                    e.set_pipeline(if split {
                        &self.decode
                    } else if d == 128 {
                        &self.attn
                    } else {
                        &self.general
                    });
                    e.set_buffer(&s.q, bytes, 0);
                    e.set_buffer(k, 0, 1);
                    e.set_buffer(v, 0, 2);
                    e.set_buffer(&s.gate, bytes, 3);
                    let span = if l.window == 0 {
                        base + 1
                    } else {
                        (base + 1).min(l.window)
                    };
                    let splits = if split {
                        span.div_ceil(96).min(32)
                    } else if d == 128 && t <= 16 {
                        span.div_ceil(256).min(16)
                    } else {
                        1
                    };
                    e.set_bytes(
                        &[
                            d,
                            h,
                            hk,
                            base as u32,
                            l.window as u32,
                            splits as u32,
                            (k.len() / 2 / s.stride) as u32,
                            0,
                        ],
                        4,
                    );
                    e.set_buffer(&s.partial, 0, 5);
                    groups(&e, c.n_head, rows * splits, if split { 256 } else { 32 });
                    if splits > 1 {
                        e.set_pipeline(&self.merge);
                        e.set_buffer(&s.partial, 0, 0);
                        e.set_buffer(&s.gate, bytes, 1);
                        e.set_buffer(&s.q, bytes, 2);
                        e.set_bytes(&[splits as u32, 0], 3);
                        groups(&e, c.n_head * rows, 1, 32);
                    }
                }
                profile!(self.queue, pool, cmd, e, times, "attention+rope");
                self.project(&e, s, &s.q, t, &[(&l.o, &s.z, 0)]);
                profile!(self.queue, pool, cmd, e, times, "o");
                self.norm(&e, &s.z, 0, Some(&l.post_attn), &s.x, n, t, true, POST_EPS);
                let half = t > 1
                    && self.gemm.is_some()
                    && [&l.ff_gate, &l.up]
                        .iter()
                        .all(|w| w.ggml_type == GgmlType::Q4K);
                let normalized = if half { &s.packed } else { &s.z };
                self.norm_to(
                    &e,
                    &s.x,
                    0,
                    Some(&l.pre_ff),
                    normalized,
                    n,
                    t,
                    false,
                    c.rms_eps,
                    half,
                );
                profile!(self.queue, pool, cmd, e, times, "norm+embed");
                self.project(
                    &e,
                    s,
                    normalized,
                    t,
                    &[(&l.ff_gate, &s.ff, 0), (&l.up, &s.up, 0)],
                );
                profile!(self.queue, pool, cmd, e, times, "gate+up");
                let active = self.activation(
                    &e,
                    s,
                    &s.up,
                    c.ffn_dim * t,
                    t > 1 && self.gemm.is_some() && l.down.ggml_type == GgmlType::Q4K,
                );
                profile!(self.queue, pool, cmd, e, times, "act");
                self.project(&e, s, active, t, &[(&l.down, &s.z, 0)]);
                profile!(self.queue, pool, cmd, e, times, "down");
                self.norm(&e, &s.z, 0, Some(&l.post_ff), &s.x, n, t, true, POST_EPS);
            }
            profile!(self.queue, pool, cmd, e, times, "norm+embed");
            if last {
                let rows = if verify.is_some() { t } else { 1 };
                self.norm(
                    &e,
                    &s.x,
                    (t - rows) * n * 4,
                    Some(&w.norm),
                    &s.z,
                    n,
                    rows,
                    false,
                    c.rms_eps,
                );
                if logits.is_some() || verify.is_some() {
                    self.project(&e, s, &s.z, rows, &[(&w.head, &s.logits, 0)]);
                    e.set_pipeline(&self.cap);
                    e.set_buffer(&s.logits, 0, 0);
                    e.set_bytes(&[w.scale, c.final_softcap.unwrap_or(0.)], 1);
                    threads(&e, c.vocab_size * rows, 1);
                    if let Some(k) = verify.filter(|&k| k > 0) {
                        self.draft.as_ref().unwrap().reduce(&e, s, rows, k);
                    }
                }
            }
            profile!(self.queue, pool, cmd, e, times, "head");
            if let Some(df) = &self.draft {
                df.inject(self, &e, s, start, t);
            }
            e.end();
            cmd.commit();
            cmd.wait_until_completed();
            if let Some(stages) = times {
                let mut times = gpu_times(stages);
                times.insert("inject", cmd.gpu_duration_ms());
                eprintln!("Glimmer GPU ms T={t} pos={start} {times:.3?}");
            }
            s.end += t;
            if s.end > s.ring_limit {
                s.floor = s.floor.max(s.end - RING_SPARE);
            }
        }
        unsafe {
            if let Some(out) = logits {
                out.copy_from_slice(s.logits.as_slice(c.vocab_size))
            } else if verify.is_none() {
                hidden.copy_from_slice(s.z.as_slice(n))
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::{tests::tiny, State};
    use crate::model::{KvQuant, Model};
    use crate::pool::ThreadPool;

    fn parity(ty: GgmlType) {
        let cpu = Model::from_gguf_opts(tiny(ty), None, KvQuant::F16, false).unwrap();
        let gpu = Model::from_gguf_opts(tiny(ty), None, KvQuant::F16, true).unwrap();
        assert!(gpu.backend_label().contains("GPU"));
        let pool = ThreadPool::new(2);
        let mut a = cpu.new_state();
        let mut b = gpu.new_state();
        let prompt = [9, 8, 7, 6, 18, 24, 25, 28];
        cpu.prefill(&mut a, &pool, &prompt).unwrap();
        gpu.prefill(&mut b, &pool, &prompt).unwrap();
        let compare = |x: &[f32], y: &[f32]| {
            let diff = x
                .iter()
                .zip(y)
                .map(|(a, b)| (a - b).abs())
                .reduce(f32::max)
                .unwrap();
            eprintln!("{ty:?} max error {diff}");
            assert!(x.iter().zip(y).all(|(a, b)| (a - b).abs() < 1e-3));
        };
        compare(&a.logits, &b.logits);
        for pos in 8..11 {
            let tok = a
                .logits
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .unwrap()
                .0 as u32;
            cpu.forward(&mut a, &pool, tok, pos, true).unwrap();
            gpu.forward(&mut b, &pool, tok, pos, true).unwrap();
            compare(&a.logits, &b.logits);
        }
    }

    #[test]
    fn long_split_k_matches_unsplit_global_attention() {
        let dev = MetalDevice::system_default().unwrap();
        let lib = dev.compile_library(include_str!("glimmer.metal")).unwrap();
        let queue = dev.new_queue().unwrap();
        let pipe = |s| dev.new_pipeline(&lib, s).unwrap();
        let (four, decode, merge) = (
            pipe("attn_four"),
            pipe("attn128_decode"),
            pipe("merge_attention"),
        );
        let buf = |n| dev.new_buffer_shared(4 * n).unwrap();
        const N: usize = 32768;
        const D: usize = 128;
        let (q, k, v, gate, tmp) = (
            buf(D * 16),
            buf(N * D / 2),
            buf(N * D / 2),
            buf(D * 16),
            buf(16 * 32 * 130),
        );
        let pattern = (0..1021)
            .map(|j| crate::quant::f32_to_f16(((j * 73) % 1021) as f32 / 512. - 1.))
            .collect::<Vec<_>>();
        for (i, b) in [&k, &v].iter().enumerate() {
            for (j, x) in unsafe { b.as_mut_slice::<u16>(N * D) }
                .iter_mut()
                .enumerate()
            {
                *x = pattern[(j * (2 * i + 1)) % 1021];
            }
        }
        unsafe {
            gate.as_mut_slice::<f32>(D * 16).fill(0.7);
        }
        for span in [8192, 16384, N] {
            for rows in [1, 16] {
                let run = |splits: usize| {
                    let input = unsafe { q.as_mut_slice::<f32>(rows * D) };
                    for (j, x) in input.iter_mut().enumerate() {
                        *x = (j % 23) as f32 / 11. - 1.;
                    }
                    let pool = AutoreleasePool::new();
                    let cmd = queue.command_buffer(&pool);
                    let e = cmd.compute_encoder();
                    let single = rows == 1 && splits > 1;
                    e.set_pipeline(if single { &decode } else { &four });
                    for (i, b) in [&q, &k, &v, &gate].iter().enumerate() {
                        e.set_buffer(b, 0, i);
                    }
                    e.set_bytes(
                        &[
                            128,
                            1,
                            1,
                            (span - rows) as u32,
                            0,
                            splits as u32,
                            N as u32,
                            0,
                        ],
                        4,
                    );
                    e.set_buffer(&tmp, 0, 5);
                    groups(&e, 1, rows * splits, if single { 256 } else { 32 });
                    if splits > 1 {
                        e.set_pipeline(&merge);
                        for (i, b) in [&tmp, &gate, &q].iter().enumerate() {
                            e.set_buffer(b, 0, i);
                        }
                        e.set_bytes(&[splits as u32, 0], 3);
                        groups(&e, rows, 1, 32);
                    }
                    e.end();
                    cmd.commit();
                    cmd.wait_until_completed();
                    input.to_vec()
                };
                let reference = run(1);
                let actual = run(if rows == 1 { 32 } else { 16 });
                for (a, b) in reference.iter().zip(actual) {
                    assert!((a - b).abs() < 2e-5, "{span} T={rows}: {a} vs {b}");
                }
            }
        }
    }
    #[test]
    fn glimmer_metal_prefill_decode() {
        parity(GgmlType::F32);
        parity(GgmlType::Q4K)
    }
    #[test]
    fn glimmer_metal_other_quants() {
        for t in [GgmlType::F16, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q6K] {
            parity(t)
        }
    }
    #[test]
    fn glimmer_image_rows_cross_prefill_tiles() {
        let model = Model::from_gguf_opts(tiny(GgmlType::F32), None, KvQuant::F16, true).unwrap();
        let mut state = model.new_state();
        let pool = ThreadPool::new(1);
        let mut tokens = vec![1; TILE + 4];
        tokens[TILE - 1..TILE + 2].copy_from_slice(&[3, 4, 5]);
        model.prefill(&mut state, &pool, &tokens).unwrap();
        let expected = state.logits.clone();
        let emb = model.gguf.get_tensor("token_embd.weight").unwrap();
        let n = model.cfg.n_embd;
        let mut rows = vec![0.; 3 * n];
        crate::quant::dequantize_row(GgmlType::F32,
            &model.gguf.tensor_bytes(emb)[3 * n * 4..6 * n * 4], &mut rows).unwrap();
        tokens[TILE - 1..TILE + 2].fill(0);
        model.prefill_image(&mut state, &tokens, TILE - 1, &rows).unwrap();
        assert_eq!(expected, state.logits);
        model.prefill(&mut state, &pool, &tokens).unwrap();
        assert_ne!(expected, state.logits);
    }

    #[test]
    fn glimmer_metal_rollback() {
        let g = tiny(GgmlType::F32);
        let m = crate::glimmer::Engine::load(&g, None, KvQuant::F16, true).unwrap();
        let mut s = m.state().unwrap();
        let pool = ThreadPool::new(1);
        let step = |s: &mut State, tokens: &[u32], pos| {
            let mut out = vec![0.; 32];
            m.forward(&g, &pool, s, tokens, pos, Some(&mut out), &mut [])
                .unwrap();
            out
        };
        step(&mut s, &[1, 2, 3, 4], 0);
        let State::Metal(st) = &s else { panic!() };
        let snapshot = st.snapshot();
        let reference = step(&mut s, &[12], 4);
        step(&mut s, &[5, 7, 10, 15], 0);
        let State::Metal(st) = &mut s else { panic!() };
        st.restore(&snapshot).unwrap();
        assert_eq!(reference, step(&mut s, &[12], 4));
    }
    #[test]
    fn glimmer_split_decode_matches_batched_attention() {
        // Cross the 256-token tile boundary, then compare split-KV decode
        // against a replay with a causal prefill mask and single-group SDPA.
        let gpu = Model::from_gguf_opts(tiny(GgmlType::F16), None, KvQuant::F16, true).unwrap();
        assert!(gpu.backend_label().contains("GPU"));
        let mut s = gpu.new_state();
        let pool = ThreadPool::new(1);
        let tokens: Vec<_> = (0..260).map(|i| (i * 17) % 32).collect();
        gpu.prefill(&mut s, &pool, &tokens[..259]).unwrap();
        gpu.forward(&mut s, &pool, tokens[259], 259, true).unwrap();
        let decoded = s.logits.clone();
        s.cached_tokens.truncate(258);
        gpu.prefill(&mut s, &pool, &tokens).unwrap();
        for (a, b) in decoded.iter().zip(&s.logits) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn glimmer_residual_capture() {
        let g = tiny(GgmlType::F32);
        let gpu = crate::glimmer::Engine::load(&g, None, KvQuant::F16, true).unwrap();
        let cpu = crate::glimmer::Engine::load(&g, None, KvQuant::F16, false).unwrap();
        let mut a = cpu.state().unwrap();
        let mut b = gpu.state().unwrap();
        let pool = ThreadPool::new(1);
        let n = cpu.w.cfg.n_embd;
        let mut hidden = vec![0.; n];
        let State::Cpu(c) = &mut a else { panic!() };
        let State::Metal(m) = &mut b else { panic!() };
        c.round_kv = true;
        for layer in [0, 2, 3] {
            c.capture.push((layer, vec![]));
            m.targets.push((
                layer,
                gpu.gpu
                    .as_ref()
                    .unwrap()
                    .device
                    .new_buffer_shared(n * 4 * 8)
                    .unwrap(),
            ));
        }
        let prompt = [1, 2, 3, 5, 7, 8, 9, 11];
        cpu.forward(&g, &pool, &mut a, &prompt, 0, None, &mut hidden)
            .unwrap();
        gpu.forward(&g, &pool, &mut b, &prompt, 0, None, &mut hidden)
            .unwrap();
        let State::Cpu(c) = &a else { panic!() };
        let State::Metal(m) = &b else { panic!() };
        for ((layer, x), (_, y)) in c.capture.iter().zip(&m.targets) {
            assert_eq!(x.len(), 8 * n);
            let data = unsafe { y.as_slice::<f32>(x.len()) };
            // F32 reduction order can cross a half-ULP boundary in stored K/V.
            let tolerance = if *layer == 0 { 1e-4 } else { 1e-3 };
            assert!(x.iter().zip(data).all(|(a, b)| (a - b).abs() < tolerance));
        }
    }

    #[test]
    fn f16_ring_wrap_snapshot_and_eviction() {
        let g = tiny(GgmlType::F32);
        let cpu = crate::glimmer::Engine::load(&g, None, KvQuant::F16, false).unwrap();
        let gpu = crate::glimmer::Engine::load(&g, None, KvQuant::F16, true).unwrap();
        let mut a = cpu.state().unwrap();
        let mut b = gpu.state().unwrap();
        let State::Cpu(c) = &mut a else { panic!() };
        c.round_kv = true;
        let pool = ThreadPool::new(1);
        let prompt = (0..180).map(|i| (17 * i + 3) % 32).collect::<Vec<_>>();
        let run = |m: &crate::glimmer::Engine, s: &mut State, t: &[u32], pos| {
            let mut y = vec![0.; 32];
            m.forward(&g, &pool, s, t, pos, Some(&mut y), &mut [0.; 24])
                .unwrap();
            y
        };
        let x = run(&cpu, &mut a, &prompt, 0);
        let y = run(&gpu, &mut b, &prompt, 0);
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-3));
        let State::Metal(st) = &mut b else { panic!() };
        assert_eq!(st.bytes().0, (3 * 67 + 512) * 16 * 4);
        let mut snap = st.snapshot();
        assert!(st.rollback(115).is_err());
        st.rollback(148).unwrap();
        assert!(st.rollback(115).is_err());
        assert_eq!(run(&gpu, &mut b, &prompt[148..], 148), y);
        run(&gpu, &mut b, &[7; 80], 0);
        let State::Metal(st) = &mut b else { panic!() };
        st.restore(&snap).unwrap();
        snap.kv[2].1.pop();
        assert!(st.restore(&snap).is_err());
        assert_eq!(run(&gpu, &mut b, &prompt[148..], 148), y);
    }
    #[test]
    fn evicted_prefix_replays_from_zero() {
        let gpu = Model::from_gguf_opts(tiny(GgmlType::F32), None, KvQuant::F16, true).unwrap();
        let pool = ThreadPool::new(1);
        let mut state = gpu.new_state();
        let mut prompt = vec![1; 150];
        gpu.prefill(&mut state, &pool, &prompt).unwrap();
        prompt[26] = 7;
        let (_, evaluated, _) = gpu.prefill(&mut state, &pool, &prompt).unwrap();
        assert_eq!(evaluated, prompt.len());
        let mut fresh = gpu.new_state();
        gpu.prefill(&mut fresh, &pool, &prompt).unwrap();
        assert_eq!(state.logits, fresh.logits);
    }
    #[test]
    fn verify_all_rows_and_reject_suffix() {
        let g = tiny(GgmlType::Q4K);
        let engine = crate::glimmer::Engine::load(&g, None, KvQuant::F16, true).unwrap();
        let w = &engine.w;
        let gpu = engine.gpu.as_ref().unwrap();
        let mut s = gpu.state(w).unwrap();
        let mut fresh = gpu.state(w).unwrap();
        let ids = (0..16).map(|i| i * 11 % 32).collect::<Vec<_>>();
        s.logits = gpu.device.new_buffer_shared(16 * 32 * 4).unwrap();
        let mut y = [0.; 32];
        gpu.evaluate(w, &mut s, &ids, 0, Some(&mut y), &mut [], Some(0))
            .unwrap();
        let rows = unsafe { s.logits.as_slice::<f32>(16 * 32).to_vec() };
        assert_eq!(y, rows[..32]);
        for i in 0..16 {
            gpu.forward(w, &mut fresh, &ids[..=i], 0, Some(&mut y), &mut [])
                .unwrap();
            let row = &rows[i * 32..][..32];
            for (&a, &b) in row.iter().zip(&y) {
                assert!((a - b).abs() < 0.002, "row {i}: {a} vs {b}");
            }
        }
        // Commit just the first six inputs, then take a different branch.
        s.rollback(6).unwrap();
        gpu.forward(w, &mut s, &[30, 13], 6, Some(&mut y), &mut [])
            .unwrap();
        let mut other = [0.; 32];
        gpu.forward(w, &mut fresh, &ids[..6], 0, Some(&mut other), &mut [])
            .unwrap();
        gpu.forward(w, &mut fresh, &[30, 13], 6, Some(&mut other), &mut [])
            .unwrap();
        assert_eq!(y, other);
    }
}
