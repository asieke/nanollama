//! Muse Glimmer 1.5 ViT-G/14. The input fits one learned position grid,
//! so local and global layers attend to the same set of patches.
use super::{attention, matmul, patches, Result, Tower};
use crate::gguf::GgufFile;
use std::path::Path;

const D: usize = 1536;
const HEAD: usize = 96;
const FF: usize = 8960;
pub const OUTPUT: usize = 6656;

impl Tower {
    fn linear(
        &self,
        name: &str,
        x: &[f32],
        from: usize,
        to: usize,
        bias: bool,
    ) -> Result<Vec<f32>> {
        let key = format!("{name}.weight");
        let t = self
            .0
            .get_tensor(&key)
            .ok_or_else(|| format!("Missing {key}"))?;
        let data = self.tensor(&key, &[from, to], t.ggml_type)?;
        let mut weights = vec![0.; from * to];
        crate::quant::dequantize_row(t.ggml_type, data, &mut weights)?;
        let n = x.len() / from;
        let mut y = vec![0.; n * to];
        matmul(x, &weights, &mut y, n, to, from, from, from, to, true);
        if bias {
            let b = self.vector(&format!("{name}.bias"), &[to])?;
            for row in y.chunks_exact_mut(to) {
                for (z, v) in row.iter_mut().zip(b) {
                    *z += v;
                }
            }
        }
        Ok(y)
    }

    fn layer_norm(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let w = self.vector(&format!("{name}.weight"), &[D])?;
        let b = self.vector(&format!("{name}.bias"), &[D])?;
        let mut out = x.to_vec();
        for r in out.chunks_exact_mut(D) {
            let mean = r.iter().sum::<f32>() / D as f32;
            let inv = (r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / D as f32 + 1e-5)
                .sqrt()
                .recip();
            for i in 0..D {
                r[i] = (r[i] - mean) * inv * w[i] + b[i];
            }
        }
        Ok(out)
    }
}

fn positions(x: &mut [f32], pos: &[f32], nx: usize, ny: usize) {
    let axis = |i: usize, n: usize| {
        let a = ((i as f32 + 0.5) * 32. / n as f32 - 0.5).clamp(0., 31.);
        (a as usize, (a as usize + 1).min(31), a.fract())
    };
    for (i, row) in x.chunks_exact_mut(D).enumerate() {
        let (l, r, u) = axis(i % nx, nx);
        let (t, b, v) = axis(i / nx, ny);
        for j in 0..D {
            let interp =
                |y: usize| pos[(y * 32 + l) * D + j] * (1. - u) + pos[(y * 32 + r) * D + j] * u;
            row[j] += interp(t) * (1. - v) + interp(b) * v;
        }
    }
}

fn rotate(x: &mut [f32], nx: usize) {
    for (i, row) in x.chunks_exact_mut(D).enumerate() {
        for (j, pair) in row.chunks_exact_mut(2).enumerate() {
            let k = j % (HEAD / 2);
            let p = if k < HEAD / 4 { i % nx } else { i / nx };
            let (s, c) = ((p + 1) as f32
                * 10000f32.powf(-((k % (HEAD / 4)) as f32) / (HEAD / 4) as f32))
            .sin_cos();
            (pair[0], pair[1]) = (pair[0] * c - pair[1] * s, pair[0] * s + pair[1] * c);
        }
    }
}

fn gelu(x: &mut [f32]) {
    extern "C" {
        fn erff(x: f32) -> f32;
    }
    for z in x {
        *z *= 0.5 * (1. + unsafe { erff(*z * std::f32::consts::FRAC_1_SQRT_2) });
    }
}

pub fn encode(path: &Path, bytes: &[u8], cancelled: impl Fn() -> bool) -> Result<Vec<f32>> {
    let (pixels, nx, ny) = patches::<14, 2>(bytes)?;
    let t = Tower(GgufFile::open(path, false)?);
    if t.0.meta_str("clip.vision.projector_type") != Some("muse-glimmer-1.5")
        || t.0.meta_usize("clip.vision.block_count") != Some(50)
    {
        return Err("Expected Muse Glimmer 1.5 vision projector".into());
    }
    // A still image duplicates the frame across the two temporal kernels.
    let shape = [14, 14, 3, D];
    let a = t.vector("v.patch_embd.weight", &shape)?;
    let b = t.vector("v.patch_embd.weight.1", &shape)?;
    let w: Vec<_> = a.iter().zip(b).map(|(a, b)| a + b).collect();
    let mut x = vec![0.; nx * ny * D];
    matmul(&pixels, &w, &mut x, nx * ny, D, 588, 588, 588, D, true);
    positions(
        &mut x,
        t.vector("v.position_embd.weight", &[D, 1024])?,
        nx,
        ny,
    );
    x = t.layer_norm("v.pre_ln", &x)?;
    for l in 0..50 {
        if cancelled() {
            return Err("Vision cancelled".into());
        }
        let key = |s: &str| format!("v.blk.{l}.{s}");
        let a = t.layer_norm(&key("ln1"), &x)?;
        let mut q = t.linear(&key("attn_q"), &a, D, D, true)?;
        let mut k = t.linear(&key("attn_k"), &a, D, D, true)?;
        let v = t.linear(&key("attn_v"), &a, D, D, true)?;
        rotate(&mut q, nx);
        rotate(&mut k, nx);
        let scale = (HEAD as f32).sqrt().recip();
        for z in &mut q {
            *z *= scale;
        }
        let attn = attention::<D, HEAD>(&q, &k, &v);
        for (z, r) in x
            .iter_mut()
            .zip(t.linear(&key("attn_out"), &attn, D, D, true)?)
        {
            *z += r;
        }
        let a = t.layer_norm(&key("ln2"), &x)?;
        let mut up = t.linear(&key("ffn_up"), &a, D, FF, true)?;
        gelu(&mut up);
        for (z, r) in x
            .iter_mut()
            .zip(t.linear(&key("ffn_down"), &up, FF, D, true)?)
        {
            *z += r;
        }
    }
    let x = t.layer_norm("v.post_ln", &x)?;
    // Channel-major pixel shuffle, with 2x2 neighbours in raster order.
    let mut merged = vec![0.; x.len()];
    for (i, row) in x.chunks_exact(D).enumerate() {
        let (y, col) = (i / nx, i % nx);
        let base = (y / 2 * (nx / 2) + col / 2) * 4 * D + (y % 2) * 2 + col % 2;
        for j in 0..D {
            merged[base + 4 * j] = row[j];
        }
    }
    let mut a = t.linear("mm.0", &merged, 4 * D, 4096, false)?;
    gelu(&mut a);
    let mut b = t.linear("mm.1", &a, 4096, 4096, false)?;
    gelu(&mut b);
    t.linear("mm.2", &b, 4096, OUTPUT, false)
}
