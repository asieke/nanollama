//! Gemma 4 and Muse Glimmer 1.5 vision towers. Only invoked for inline OpenAI images.
//! Apple ImageIO does decoding, Accelerate supplies matrix products. No external runtime.
use crate::gguf::{GgmlType, GgufFile};
use std::{ffi::c_void, path::Path, ptr};
type Result<T> = std::result::Result<T, String>;
const D: usize = 1152;
const HEAD: usize = 72;
const FF: usize = 4304;
pub const OUTPUT: usize = 2816;
const PATCH: usize = 16;
const POOL: usize = 3;
const POS: usize = 10240;

type Ref = *mut c_void;
#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFDataCreate(a: Ref, b: *const u8, n: isize) -> Ref;
    fn CFRelease(a: Ref);
}
#[link(name = "ImageIO", kind = "framework")]
extern "C" {
    fn CGImageSourceCreateWithData(data: Ref, options: Ref) -> Ref;
    fn CGImageSourceCreateImageAtIndex(src: Ref, index: usize, options: Ref) -> Ref;
    fn CGImageSourceGetStatusAtIndex(src: Ref, index: usize) -> i32;
}
#[repr(C)]
struct Rect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGImageGetWidth(image: Ref) -> usize;
    fn CGImageGetHeight(image: Ref) -> usize;
    fn CGColorSpaceCreateDeviceRGB() -> Ref;
    fn CGBitmapContextCreate(
        data: *mut u8,
        w: usize,
        h: usize,
        bits: usize,
        stride: usize,
        space: Ref,
        flags: u32,
    ) -> Ref;
    fn CGContextSetInterpolationQuality(ctx: Ref, quality: i32);
    fn CGContextDrawImage(ctx: Ref, rect: Rect, image: Ref);
}
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn vvexpf(out: *mut f32, x: *const f32, n: *const i32);
    fn vvtanhf(out: *mut f32, x: *const f32, n: *const i32);
}

struct Owned(Ref);
impl Owned {
    fn new(p: Ref) -> Result<Self> {
        if p.is_null() {
            Err("Cannot decode image".into())
        } else {
            Ok(Self(p))
        }
    }
}
impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { CFRelease(self.0) }
    }
}

pub fn decode(url: &str) -> Result<Vec<u8>> {
    let (mime, encoded) = url
        .split_once(',')
        .ok_or("Expected inline image data URL")?;
    let magic: &[u8] = match mime {
        "data:image/jpeg;base64" => b"\xff\xd8\xff",
        "data:image/png;base64" => b"\x89PNG\r\n\x1a\n",
        _ => return Err("Only inline base64 JPEG or PNG is supported".into()),
    };
    let mut out = Vec::with_capacity(encoded.len() / 4 * 3);
    let mut bits = 0u32;
    let mut count = 0;
    let raw = encoded.trim_end_matches('=');
    let padding = encoded.len() - raw.len();
    if encoded.len() % 4 != 0 || padding > 2 {
        return Err("Invalid image padding".into());
    }
    for c in raw.bytes() {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err("Invalid image base64".into()),
        };
        bits = (bits << 6) | value as u32;
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    if bits & ((1 << count) - 1) != 0 || !out.starts_with(magic) {
        return Err("Invalid image data".into());
    }
    Ok(out)
}

// Resize once to a whole grid of pooled patches, then emit channel-first RGB.
fn patches<const PATCH: usize, const POOL: usize>(
    bytes: &[u8],
) -> Result<(Vec<f32>, usize, usize)> {
    let null = ptr::null_mut();
    // All Create calls return owned CF objects; the bitmap stays alive through drawing.
    unsafe {
        let data = Owned::new(CFDataCreate(null, bytes.as_ptr(), bytes.len() as isize))?;
        let src = Owned::new(CGImageSourceCreateWithData(data.0, null))?;
        let img = Owned::new(CGImageSourceCreateImageAtIndex(src.0, 0, null))?;
        let (w, h) = (CGImageGetWidth(img.0), CGImageGetHeight(img.0));
        if w == 0
            || h == 0
            || w.saturating_mul(h) > 40_000_000
            || CGImageSourceGetStatusAtIndex(src.0, 0) != 0
        {
            return Err("Incomplete or oversized image".into());
        }
        let ratio = w as f64 / h as f64;
        // Glimmer uses a single 32x32 attention window to bound CPU time.
        let (gx, gy) = if POOL == 2 {
            let scale = (448. / w.max(h) as f64).min(1.);
            let grid = |n| ((n as f64 * scale / 28.).round() as usize).clamp(1, 16);
            (grid(w), grid(h))
        } else {
            let budget = ((w * h) as f64 / 2304.).clamp(70., 140.);
            let gx = ((budget * ratio).sqrt().floor() as usize).clamp(1, 140);
            let gy = ((budget / ratio).sqrt().floor() as usize).clamp(1, 140 / gx);
            (gx, gy)
        };
        let (nx, ny) = (gx * POOL, gy * POOL);
        let (width, height) = (nx * PATCH, ny * PATCH);
        let mut rgba = vec![255u8; width * height * 4];
        let space = Owned::new(CGColorSpaceCreateDeviceRGB())?;
        let ctx = Owned::new(CGBitmapContextCreate(
            rgba.as_mut_ptr(),
            width,
            height,
            8,
            width * 4,
            space.0,
            1,
        ))?;
        CGContextSetInterpolationQuality(ctx.0, 3);
        CGContextDrawImage(
            ctx.0,
            Rect {
                x: 0.,
                y: 0.,
                width: width as f64,
                height: height as f64,
            },
            img.0,
        );
        drop(ctx);
        if CGImageSourceGetStatusAtIndex(src.0, 0) != 0 {
            return Err("Image decoding failed".into());
        }
        let mut p = Vec::with_capacity(width * height * 3);
        for y in 0..ny {
            for x in 0..nx {
                for c in 0..3 {
                    for row in 0..PATCH {
                        for col in 0..PATCH {
                            let i = (y * PATCH + row) * width + x * PATCH + col;
                            p.push(rgba[i * 4 + c] as f32 * (2. / 255.) - 1.);
                        }
                    }
                }
            }
        }
        Ok((p, nx, ny))
    }
}

struct Tower(GgufFile);
impl Tower {
    fn tensor(&self, name: &str, shape: &[usize], ty: GgmlType) -> Result<&[u8]> {
        let t = self
            .0
            .get_tensor(name)
            .ok_or_else(|| format!("Missing vision tensor {name}"))?;
        if t.ggml_type != ty || &t.dims[..t.n_dims] != shape {
            return Err(format!("Unsupported vision tensor {name}"));
        }
        Ok(self.0.tensor_bytes(t))
    }
    fn vector(&self, name: &str, shape: &[usize]) -> Result<&[f32]> {
        let data = self.tensor(name, shape, GgmlType::F32)?;
        // GGUF tensors are aligned and little-endian on Apple Silicon.
        let (prefix, f, suffix) = unsafe { data.align_to::<f32>() };
        if !prefix.is_empty() || !suffix.is_empty() {
            return Err("Misaligned vision tensor".into());
        }
        Ok(f)
    }
    fn project(&self, name: &str, x: &[f32], from: usize, to: usize) -> Result<Vec<f32>> {
        let data = if name == "v.patch_embd.weight" {
            self.tensor(name, &[PATCH, PATCH, 3, D], GgmlType::F16)?
        } else {
            self.tensor(name, &[from, to], GgmlType::F16)?
        };
        let w: Vec<f32> = data
            .chunks_exact(2)
            .map(crate::quant::read_f16_le)
            .collect();
        let rows = x.len() / from;
        let mut y = vec![0.; rows * to];
        matmul(x, &w, &mut y, rows, to, from, from, from, to, true);
        Ok(y)
    }
    fn norm(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = x.to_vec();
        rms(&mut out, D, Some(self.vector(name, &[D])?));
        Ok(out)
    }
}

#[allow(clippy::too_many_arguments)]
fn matmul(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    lda: usize,
    ldb: usize,
    ldc: usize,
    transpose: bool,
) {
    let (br, bc) = if transpose { (n, k) } else { (k, n) };
    assert!(
        a.len() >= (m - 1) * lda + k
            && b.len() >= (br - 1) * ldb + bc
            && out.len() >= (m - 1) * ldc + n
    );
    unsafe {
        cblas_sgemm(
            101,
            111,
            if transpose { 112 } else { 111 },
            m as i32,
            n as i32,
            k as i32,
            1.,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            0.,
            out.as_mut_ptr(),
            ldc as i32,
        )
    }
}

fn rms(x: &mut [f32], d: usize, weight: Option<&[f32]>) {
    for row in x.chunks_exact_mut(d) {
        let scale = (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6)
            .sqrt()
            .recip();
        if let Some(w) = weight {
            for (v, s) in row.iter_mut().zip(w) {
                *v *= scale * s
            }
        } else {
            for v in row {
                *v *= scale
            }
        }
    }
}

fn rotary(x: &mut [f32], nx: usize, ny: usize) {
    const Q: usize = HEAD / 4;
    let angles: Vec<_> = (0..nx.max(ny))
        .flat_map(|pos| {
            (0..Q).map(move |i| (pos as f32 * 100f32.powf(-(i as f32) / Q as f32)).sin_cos())
        })
        .collect();
    for (p, row) in x.chunks_exact_mut(D).enumerate() {
        for head in row.chunks_exact_mut(HEAD) {
            for (axis, pos) in [p % nx, p / nx].into_iter().enumerate() {
                for j in 0..Q {
                    let (s, c) = angles[pos * Q + j];
                    let i = axis * 2 * Q + j;
                    let (a, b) = (head[i], head[i + Q]);
                    head[i] = a * c - b * s;
                    head[i + Q] = a * s + b * c;
                }
            }
        }
    }
}

fn attention<const D: usize, const HEAD: usize>(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let n = q.len() / D;
    let mut out = vec![0.; q.len()];
    let mut scores = vec![0.; n * n];
    for off in (0..D).step_by(HEAD) {
        matmul(&q[off..], &k[off..], &mut scores, n, n, HEAD, D, D, n, true);
        for row in scores.chunks_exact_mut(n) {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for s in row.iter_mut() {
                *s -= max
            }
        }
        unsafe { vvexpf(scores.as_mut_ptr(), scores.as_ptr(), &(scores.len() as i32)) };
        for row in scores.chunks_exact_mut(n) {
            let scale = row.iter().sum::<f32>().recip();
            for s in row {
                *s *= scale
            }
        }
        matmul(
            &scores,
            &v[off..],
            &mut out[off..],
            n,
            HEAD,
            n,
            n,
            D,
            D,
            false,
        );
    }
    out
}

pub fn encode(path: &Path, bytes: &[u8], cancelled: impl Fn() -> bool) -> Result<Vec<f32>> {
    let (patches, nx, ny) = patches::<PATCH, POOL>(bytes)?;
    let t = Tower(GgufFile::open(path, false)?);
    if t.0.meta_str("clip.vision.projector_type") != Some("gemma4v")
        || t.0.meta_usize("clip.vision.block_count") != Some(27)
    {
        return Err("Expected Gemma 4 26B vision projector".into());
    }
    let mut x = t.project("v.patch_embd.weight", &patches, 768, D)?;
    let pos = t.vector("v.position_embd.weight", &[D, POS, 2])?;
    for (i, row) in x.chunks_exact_mut(D).enumerate() {
        for j in 0..D {
            row[j] += pos[(i % nx) * D + j] + pos[(POS + i / nx) * D + j]
        }
    }
    for l in 0..27 {
        if cancelled() {
            return Err("Vision cancelled".into());
        }
        let name = |s: &str| format!("v.blk.{l}.{s}.weight");
        let a = t.norm(&name("ln1"), &x)?;
        let qk = |kind: &str| -> Result<Vec<f32>> {
            let mut y = t.project(&name(kind), &a, D, D)?;
            rms(
                &mut y,
                HEAD,
                Some(t.vector(&name(&format!("{kind}_norm")), &[HEAD])?),
            );
            rotary(&mut y, nx, ny);
            Ok(y)
        };
        let q = qk("attn_q")?;
        let k = qk("attn_k")?;
        let mut v = t.project(&name("attn_v"), &a, D, D)?;
        rms(&mut v, HEAD, None);
        let mut y = t.project(&name("attn_out"), &attention::<D, HEAD>(&q, &k, &v), D, D)?;
        rms(&mut y, D, Some(t.vector(&name("attn_post_norm"), &[D])?));
        for (z, r) in x.iter_mut().zip(y) {
            *z += r
        }
        let a = t.norm(&name("ln2"), &x)?;
        let mut up = t.project(&name("ffn_up"), &a, D, FF)?;
        let gate = t.project(&name("ffn_gate"), &a, D, FF)?;
        let mut gelu: Vec<_> = gate
            .iter()
            .map(|g| 0.79788456 * g * (1. + 0.044715 * g * g))
            .collect();
        unsafe { vvtanhf(gelu.as_mut_ptr(), gelu.as_ptr(), &(gelu.len() as i32)) }
        for ((u, g), tanh) in up.iter_mut().zip(gate).zip(gelu) {
            *u *= 0.5 * g * (1. + tanh)
        }
        let mut y = t.project(&name("ffn_down"), &up, FF, D)?;
        rms(&mut y, D, Some(t.vector(&name("ffn_post_norm"), &[D])?));
        for (z, r) in x.iter_mut().zip(y) {
            *z += r
        }
    }
    let mut pooled = vec![0.; nx * ny / 9 * D];
    for (i, row) in x.chunks_exact(D).enumerate() {
        let dest = (i / nx / POOL * (nx / POOL) + i % nx / POOL) * D;
        for (a, b) in pooled[dest..dest + D].iter_mut().zip(row) {
            *a += b
        }
    }
    let bias = t.vector("v.std_bias", &[D])?;
    let scale = t.vector("v.std_scale", &[D])?;
    for row in pooled.chunks_exact_mut(D) {
        for i in 0..D {
            row[i] = (row[i] * ((D as f32).sqrt() / 9.) - bias[i]) * scale[i]
        }
    }
    rms(&mut pooled, D, None);
    let output = t.project("mm.input_projection.weight", &pooled, D, OUTPUT)?;
    if output.iter().any(|v| !v.is_finite()) {
        return Err("Invalid vision embeddings".into());
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_non_images() {
        for url in [
            "https://example.org/a.png",
            "data:image/png;base64,ABCD",
            "data:image/jpeg;base64,?===",
            "data:image/jpeg;base64,/9j/",
        ] {
            assert!(decode(url)
                .and_then(|b| patches::<PATCH, POOL>(&b))
                .is_err());
        }
    }
}

pub mod glimmer;
