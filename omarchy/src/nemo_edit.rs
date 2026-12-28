//! OpenUncensored NemoChonk Nano v2 residual writer edit (not a PEFT checkpoint).
use crate::json::JsonValue as J;
use crate::metal::{MetalBuffer, MetalComputeEncoder, MetalDevice, MetalPipeline, MtlSize};
use std::{io::Read, path::Path, sync::Arc};

const DIM: usize = 3072;
const BLOCKS: std::ops::RangeInclusive<usize> = 8..=35;
const MAX_FILE: u64 = 2 << 20;

pub(super) struct Edit {
    kernel: Arc<MetalPipeline>,
    basis: MetalBuffer,
    strengths: [f32; 3],
}

impl Edit {
    pub(super) fn encode(
        &self,
        enc: &MetalComputeEncoder,
        update: &MetalBuffer,
        extra: Option<&MetalBuffer>,
        tokens: usize,
    ) {
        let [a, b, c] = self.strengths;
        enc.set_pipeline(&self.kernel);
        enc.set_buffer(update, 0, 0);
        enc.set_buffer(extra.unwrap_or(&self.basis), 0, 1);
        enc.set_buffer(&self.basis, 0, 2);
        enc.set_bytes(&[a, b, c, if extra.is_some() { 1.0 } else { 0.0 }], 3);
        enc.dispatch_threadgroups(MtlSize::new(tokens, 1, 1), MtlSize::new(256, 1, 1));
    }
}

fn tensor(header: &J, data: &[u8], name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    let meta = header
        .get(name)
        .ok_or_else(|| format!("missing edit tensor {name}"))?;
    let dims = meta.get_array("shape").ok_or("missing edit shape")?;
    if meta.get_str("dtype") != Some("F32")
        || dims.len() != shape.len()
        || dims
            .iter()
            .zip(shape)
            .any(|(d, n)| d.as_f64() != Some(*n as f64))
    {
        return Err(format!("expected F32 {shape:?} for {name}"));
    }
    let Some([start, end]) = meta.get_array("data_offsets") else {
        return Err("invalid edit offsets".into());
    };
    let offset = |v: &J| {
        v.as_f64()
            .filter(|n| n.fract() == 0. && *n >= 0. && *n <= data.len() as f64)
            .map(|n| n as usize)
            .ok_or("invalid edit offset")
    };
    let bytes = data
        .get(offset(start)?..offset(end)?)
        .ok_or("invalid edit range")?;
    if bytes.len() != 4 * shape.iter().product::<usize>() {
        return Err(format!("invalid size for {name}"));
    }
    bytes
        .chunks_exact(4)
        .map(|x| {
            let f = f32::from_le_bytes(x.try_into().unwrap());
            f.is_finite()
                .then_some(f)
                .ok_or_else(|| format!("non-finite value in {name}"))
        })
        .collect()
}

fn parse(bytes: &[u8], scale: f32) -> Result<Vec<(Vec<f32>, [f32; 3])>, String> {
    if bytes.len() < 8 || bytes.len() > MAX_FILE as usize || !scale.is_finite() {
        return Err("invalid NemoChonk v2 edit size or multiplier".into());
    }
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if len > (bytes.len() - 8) as u64 {
        return Err("truncated edit header".into());
    }
    let (hdr, data) = bytes[8..].split_at(len as usize);
    let header = J::parse(std::str::from_utf8(hdr).map_err(|_| "invalid edit header")?)?;
    if header.get("__metadata__").and_then(|m| m.get_str("basis")) != Some("pl2pcasub") {
        return Err(
            "expected OpenUncensored NemoChonk Nano v2 abliteration_edit.safetensors".into(),
        );
    }
    BLOCKS
        .map(|i| {
            let b = tensor(&header, data, &format!("B.{i}"), &[DIM, 3])?;
            let s = tensor(&header, data, &format!("s.{i}"), &[3])?;
            let scaled = [s[0] * scale, s[1] * scale, s[2] * scale];
            if !scaled.iter().all(|x| x.is_finite()) {
                return Err("invalid scaled edit strength".into());
            }
            for j in 0..3 {
                for k in 0..=j {
                    let dot: f32 = b.chunks_exact(3).map(|v| v[j] * v[k]).sum();
                    if !dot.is_finite() || (dot - if j == k { 1. } else { 0. }).abs() > 0.001 {
                        return Err(format!("invalid orthonormal basis in block {i}"));
                    }
                }
            }
            Ok((b, scaled))
        })
        .collect()
}

pub(super) fn load(
    device: &MetalDevice,
    path: &Path,
    scale: f32,
) -> Result<Vec<(usize, Arc<Edit>)>, String> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(MAX_FILE + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("reading {}: {e}", path.display()))?;
    let edits = parse(&bytes, scale)?;
    if scale == 0. {
        return Ok(Vec::new());
    }
    let lib = device.compile_library(include_str!("nemo_edit.metal"))?;
    let kernel = Arc::new(device.new_pipeline(&lib, "nc_edit_writer")?);
    BLOCKS
        .zip(edits)
        .map(|(i, (b, strengths))| {
            let basis = device.new_buffer_from_slice(&b)?;
            Ok((
                i,
                Arc::new(Edit {
                    kernel: kernel.clone(),
                    basis,
                    strengths,
                }),
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_corrupt_edit() {
        assert!(parse(&[0xff; 8], 1.).is_err());
        assert!(parse(&[0; 7], 1.).is_err());
        let j = J::parse(r#"{"v":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#).unwrap();
        assert!(tensor(&j, &[0; 3], "v", &[1]).is_err());
        assert!(tensor(&j, &[0; 4], "v", &[2]).is_err());
        assert!(tensor(&j, &f32::NAN.to_le_bytes(), "v", &[1]).is_err());
    }

    #[test]
    fn metal_projection_matches_reference() -> Result<(), String> {
        let Some(path) = std::env::var_os("NEMO_EDIT_TEST") else {
            return Ok(());
        };
        let path = Path::new(&path);
        let scale = 0.87;
        let pool = crate::metal::AutoreleasePool::new();
        let device = MetalDevice::system_default()?;
        let queue = device.new_queue()?;
        let edits = load(&device, path, scale)?;
        let parsed = parse(&std::fs::read(path).unwrap(), scale)?;
        assert_eq!(edits.len(), 28);
        assert!(load(&device, path, 0.)?.is_empty());
        for (n, extra) in [(1, false), (1, true), (9, false), (9, true)] {
            let (b, s) = &parsed[n];
            let x: Vec<_> = (0..DIM * n)
                .map(|i| (i as f32 * 0.317).sin() + b[(i % DIM) * 3] * 9.)
                .collect();
            let y: Vec<_> = (0..DIM * n).map(|i| (i as f32 * 0.109).cos()).collect();
            let value = device.new_buffer_from_slice(&x)?;
            let other = device.new_buffer_from_slice(&y)?;
            let cb = queue.command_buffer(&pool);
            let enc = cb.compute_encoder();
            edits[n].1.encode(&enc, &value, extra.then_some(&other), n);
            enc.end();
            cb.commit();
            cb.wait_until_completed();
            let actual = unsafe { value.as_slice::<f32>(n * DIM) };
            for row in 0..n {
                let input = |i: usize| {
                    (x[row * DIM + i] + if extra { y[row * DIM + i] } else { 0. }) as f64
                };
                let mut dots = [0.; 3];
                for k in 0..3 {
                    dots[k] = (0..DIM)
                        .map(|i| input(i) * b[i * 3 + k] as f64)
                        .sum::<f64>()
                        * s[k] as f64;
                }
                for i in 0..DIM {
                    let expected =
                        input(i) - (0..3).map(|k| dots[k] * b[3 * i + k] as f64).sum::<f64>();
                    assert!((actual[row * DIM + i] as f64 - expected).abs() < 1e-5);
                }
            }
        }
        Ok(())
    }
}
