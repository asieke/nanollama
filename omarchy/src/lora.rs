//! PEFT inference on the Qwen4 text trunk. No changes to the mmap or KV layout.
use super::{FfnKind, UniversalMetalEngine};
use crate::gguf::GgufFile;
use crate::json::JsonValue as J;
use crate::metal::{MetalBuffer, MetalComputeEncoder, MetalPipeline, MtlSize};
use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

#[derive(Default)]
pub(super) struct Layer {
    pub mixer: Option<Projection>,
    pub shared: Option<Projection>,
    pub routed: Option<Projection>,
}

pub(super) struct Projection {
    pso: Arc<MetalPipeline>,
    a: MetalBuffer,
    b: MetalBuffer,
    rank: u32,
    width: u32,
    rows: u32,
    scale: f32,
}

pub(super) enum Inputs<'a> {
    Dense,
    Gated(&'a MetalBuffer),
    Routed(usize, &'a MetalBuffer, &'a MetalBuffer),
    Grouped(&'a MetalBuffer, &'a MetalBuffer, &'a MetalBuffer),
}

impl Projection {
    pub fn add(
        &self,
        enc: &MetalComputeEncoder<'_>,
        src: &MetalBuffer,
        half: bool,
        dst: &MetalBuffer,
        n: usize,
        mode: Inputs<'_>,
    ) {
        // Unused arguments still need a valid Metal buffer binding.
        let (routes, ids, w, hids) = match mode {
            Inputs::Dense => (1, &self.a, &self.a, &self.a),
            Inputs::Gated(w) => (1, &self.a, w, &self.a),
            Inputs::Routed(k, ids, w) => (k, ids, w, &self.a),
            Inputs::Grouped(ids, w, hids) => (1, ids, w, hids),
        };
        let params = [
            self.width,
            self.rows,
            self.rank,
            routes as u32,
            half as u32,
            matches!(mode, Inputs::Grouped(..)) as u32,
            matches!(mode, Inputs::Gated(..)) as u32,
            matches!(mode, Inputs::Grouped(..) | Inputs::Routed(..)) as u32,
            self.scale.to_bits(),
        ];
        enc.set_pipeline(&self.pso);
        for (i, buf) in [&self.a, &self.b, src, dst, ids, w, hids]
            .iter()
            .enumerate()
        {
            enc.set_buffer(buf, 0, i);
        }
        enc.set_bytes(&params, 7);
        enc.dispatch_threadgroups(MtlSize::new(n, 1, 1), MtlSize::new(256, 1, 1));
    }
}

fn number(v: &J) -> Result<usize, String> {
    v.as_f64()
        .filter(|x| *x >= 0. && x.fract() == 0. && *x <= u32::MAX as f64)
        .map(|x| x as usize)
        .ok_or_else(|| "invalid LoRA integer".into())
}
fn pair(v: Option<&[J]>) -> Result<[usize; 2], String> {
    let Some([a, b]) = v else {
        return Err("expected LoRA matrix or offset pair".into());
    };
    Ok([number(a)?, number(b)?])
}
fn tensor_values(meta: &J, data: &[u8], expected: [usize; 2]) -> Result<Vec<f32>, String> {
    if pair(meta.get_array("shape"))? != expected {
        return Err(format!("expected LoRA shape {expected:?}"));
    }
    let [lo, hi] = pair(meta.get_array("data_offsets"))?;
    let bytes = data.get(lo..hi).ok_or("invalid LoRA data offsets")?;
    let ty = meta.get_str("dtype").ok_or("missing LoRA dtype")?;
    let stride = match ty {
        "F32" => 4,
        "F16" | "BF16" => 2,
        _ => return Err(format!("unsupported LoRA dtype {ty}")),
    };
    if bytes.len() != expected[0] * expected[1] * stride {
        return Err("wrong LoRA tensor size".into());
    }
    let values: Vec<_> = bytes
        .chunks_exact(stride)
        .map(|x| match ty {
            "F32" => f32::from_le_bytes(x.try_into().unwrap()),
            "F16" => crate::quant::read_f16_le(x),
            _ => crate::quant::bf16_to_f32(u16::from_le_bytes(x.try_into().unwrap())),
        })
        .collect();
    if !values.iter().all(|x| x.is_finite()) {
        return Err("nonfinite LoRA tensor".into());
    }
    Ok(values)
}

fn factors(file: &[u8]) -> Result<(BTreeMap<String, [J; 2]>, &[u8]), String> {
    let len = u64::from_le_bytes(
        file.get(..8)
            .ok_or("short safetensors")?
            .try_into()
            .unwrap(),
    ) as usize;
    if len > 16 << 20 || len > file.len() - 8 {
        return Err("invalid safetensors header length".into());
    }
    let (header, data) = file[8..].split_at(len);
    let J::Object(items) =
        J::parse(std::str::from_utf8(header).map_err(|_| "invalid safetensors UTF-8")?)?
    else {
        return Err("bad safetensors header".into());
    };
    let mut pairs = BTreeMap::new();
    let mut spans = Vec::new();
    for (name, v) in items {
        if name == "__metadata__" {
            continue;
        }
        let (key, idx) = if let Some(k) = name.strip_suffix(".lora_A.weight") {
            (k, 0)
        } else if let Some(k) = name.strip_suffix(".lora_B.weight") {
            (k, 1)
        } else {
            return Err(format!("unsupported LoRA tensor {name}"));
        };
        let p = pairs.entry(key.to_owned()).or_insert([J::Null, J::Null]);
        if p[idx] != J::Null {
            return Err(format!("duplicate LoRA entry {name}"));
        }
        spans.push(pair(v.get_array("data_offsets"))?);
        p[idx] = v;
    }
    spans.sort_unstable();
    let mut end = 0;
    for [lo, hi] in spans {
        if lo != end || hi <= lo {
            return Err("overlap or gap in LoRA data".into());
        }
        end = hi;
    }
    if end != data.len() || pairs.is_empty() || pairs.values().any(|v| v.contains(&J::Null)) {
        return Err("empty, truncated or incomplete LoRA pairs".into());
    }
    Ok((pairs, data))
}

// PEFT ParamWrapper: A[e,r,i] is already expert-major, B[o,r,e] is not.
fn pack_b(b: Vec<f32>, experts: usize) -> Vec<f32> {
    if experts == 1 {
        return b;
    }
    let stride = b.len() / experts;
    let mut out = vec![0.; b.len()];
    for (i, v) in b.into_iter().enumerate() {
        out[(i % experts) * stride + i / experts] = v
    }
    out
}

// HF orders value heads [key_head, copy, channel]. GGUF groups the
// copies together so the GDN kernel can use key_head = value_head % 16.
fn pack_gdn(a: &mut [f32]) {
    for row in a.chunks_exact_mut(4096) {
        let hf = row.to_vec();
        for (head, dst) in row.chunks_exact_mut(128).enumerate() {
            let start = (head % 16 * 2 + head / 16) * 128;
            dst.copy_from_slice(&hf[start..start + 128]);
        }
    }
}

fn config(c: &J, strength: f32) -> Result<(usize, f32), String> {
    if c.get_str("peft_type") != Some("LORA")
        || c.get_str("base_model_name_or_path") != Some("Qwen/Qwen4-35B-A3B")
    {
        return Err("expected a PEFT LoRA for Qwen/Qwen4-35B-A3B".into());
    }
    for key in [
        "use_dora",
        "use_rslora",
        "fan_in_fan_out",
        "lora_bias",
        "use_bdlora",
        "use_qalora",
    ] {
        if c.get_bool(key) == Some(true) {
            return Err(format!("unsupported LoRA option {key}"));
        }
    }
    for key in [
        "rank_pattern",
        "alpha_pattern",
        "layer_replication",
        "modules_to_save",
        "alora_invocation_tokens",
    ] {
        match c.get(key) {
            None | Some(J::Null) => (),
            Some(J::Object(v)) if v.is_empty() => (),
            _ => return Err(format!("unsupported LoRA option {key}")),
        }
    }
    if c.get_str("bias").unwrap_or("none") != "none" {
        return Err("LoRA bias not supported".into());
    }
    let rank = number(c.get("r").ok_or("missing LoRA rank")?)?;
    let alpha = c.get_f64("lora_alpha").ok_or("missing lora_alpha")? as f32;
    let scale = strength * alpha / rank as f32;
    if !(1..=32).contains(&rank) || !scale.is_finite() || alpha <= 0. {
        return Err("expected LoRA rank 1..32 and finite scaling".into());
    }
    Ok((rank, scale))
}

impl UniversalMetalEngine {
    pub(crate) fn attach_lora(
        &mut self,
        gguf: &GgufFile,
        path: &Path,
        strength: f32,
    ) -> Result<(), String> {
        if gguf.architecture() != "qwen4exp"
            || self.n_embd != 2048
            || self.layers.len() != 40
            || self.layers.iter().any(|l| {
                l.split.is_some()
                    || l.adapter.is_some()
                    || !matches!(
                        l.ffn,
                        FfnKind::QwenMoeShared {
                            n_expert: 256,
                            k_used: 1..=16,
                            ..
                        }
                    )
            })
        {
            return Err(
                "LoRA requires a standard 40-layer Qwen4-35B-A3B GGUF with unsplit experts".into(),
            );
        }
        let (dir, weights) = if path.is_dir() {
            (path, path.join("adapter_model.safetensors"))
        } else {
            (path.parent().ok_or("invalid LoRA path")?, path.to_owned())
        };
        let cfg = J::parse(
            &fs::read_to_string(dir.join("adapter_config.json"))
                .map_err(|e| format!("adapter_config.json: {e}"))?,
        )?;
        let (rank, scale) = config(&cfg, strength)?;
        let bytes = fs::read(&weights).map_err(|e| format!("{}: {e}", weights.display()))?;
        let (pairs, data) = factors(&bytes)?;
        let count = pairs.len();
        let lib = self.device.compile_library(include_str!("lora.metal"))?;
        let pso = Arc::new(self.device.new_pipeline(&lib, "lora_add")?);
        let mut layers: BTreeMap<usize, Layer> = BTreeMap::new();
        for (name, [a, b]) in pairs {
            let (number, target) = name
                .strip_prefix("base_model.model.model.language_model.layers.")
                .and_then(|s| s.split_once('.'))
                .ok_or_else(|| format!("unsupported LoRA path {name}"))?;
            let il = number.parse::<usize>().map_err(|_| "invalid LoRA layer")?;
            if il >= self.layers.len() {
                return Err(format!("invalid LoRA layer {il}"));
            }
            let slot = layers.entry(il).or_default();
            let (field, key, width, experts) = match target {
                "linear_attn.out_proj" => (&mut slot.mixer, "ssm_out", 4096, 1),
                "self_attn.o_proj" => (&mut slot.mixer, "attn_output", 4096, 1),
                "mlp.shared_expert.down_proj" => (&mut slot.shared, "ffn_down_shexp", 512, 1),
                "mlp.experts" | "mlp.experts.down_proj" => {
                    (&mut slot.routed, "ffn_down_exps", 512, 256)
                }
                _ => return Err(format!("unsupported LoRA projection {name}")),
            };
            let tensor = format!("blk.{il}.{key}.weight");
            let w = gguf
                .get_tensor(&tensor)
                .ok_or_else(|| format!("missing {tensor}"))?;
            if field.is_some()
                || w.dims[..2] != [width, 2048]
                || (experts == 1 && w.n_dims != 2)
                || (experts > 1 && (w.n_dims != 3 || w.dims[2] != experts))
            {
                return Err(format!("incompatible or duplicate LoRA target {tensor}"));
            }
            let mut a = tensor_values(&a, data, [rank * experts, width])
                .map_err(|e| format!("{name} A: {e}"))?;
            if key == "ssm_out" {
                if !matches!(
                    self.layers[il].mixer,
                    super::MixerKind::GatedDeltaNet {
                        num_k_heads: 16,
                        num_v_heads: 32,
                        s_v: 128,
                        ..
                    }
                ) {
                    return Err("unexpected Qwen4 GDN head layout".into());
                }
                pack_gdn(&mut a);
            }
            let b = tensor_values(&b, data, [2048, rank * experts])
                .map_err(|e| format!("{name} B: {e}"))?;
            *field = Some(Projection {
                pso: Arc::clone(&pso),
                a: self.device.new_buffer_from_slice(&a)?,
                b: self.device.new_buffer_from_slice(&pack_b(b, experts))?,
                rank: rank as u32,
                width: width as u32,
                rows: 2048,
                scale,
            });
        }
        eprintln!(
            "[lora] {}: {} projections on {} layers, rank {}, scale {}",
            weights.display(),
            count,
            layers.len(),
            rank,
            strength
        );
        for (i, layer) in layers {
            self.layers[i].adapter = Some(Box::new(layer))
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::{AutoreleasePool, MetalDevice};
    use crate::quant::{f16_to_f32, f32_to_f16};

    #[test]
    fn layout_and_validation() {
        let mut a: Vec<_> = (0..8192).map(|i| i as f32).collect();
        pack_gdn(&mut a);
        for r in 0..2 {
            for h in 0..32 {
                assert_eq!(
                    a[r * 4096 + (h % 2 * 16 + h / 2) * 128],
                    (r * 4096 + h * 128) as f32
                );
            }
        }
        assert_eq!(
            pack_b(vec![0., 1., 2., 3., 4., 5.], 3),
            vec![0., 3., 1., 4., 2., 5.]
        );
        let cfg=J::parse(r#"{"base_model_name_or_path":"Qwen/Qwen4-35B-A3B","peft_type":"LORA","r":4,"lora_alpha":8}"#).unwrap();
        assert_eq!(config(&cfg, 0.25).unwrap(), (4, 0.5));
        assert!(config(&cfg, f32::INFINITY).is_err());
        assert!(config(&J::Null, 1.).is_err());
        assert!(factors(&[0; 5]).is_err());
        let h = br#"{"p.lora_A.weight":{"data_offsets":[0,4]}}"#;
        let file = [(h.len() as u64).to_le_bytes().as_slice(), h, &[0; 4]].concat();
        assert!(factors(&file).is_err());
        let entry = J::parse(r#"{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}"#).unwrap();
        assert!(tensor_values(&entry, &[0; 3], [1, 1]).is_err());
        assert!(tensor_values(&entry, &[0; 4], [2, 1]).is_err());
        assert!(tensor_values(&entry, &f32::NAN.to_le_bytes(), [1, 1]).is_err());
    }

    #[test]
    fn metal_matches_reference() {
        let pool = AutoreleasePool::new();
        let Ok(d) = MetalDevice::system_default() else {
            return;
        };
        let q = d.new_queue().unwrap();
        let lib = d.compile_library(include_str!("lora.metal")).unwrap();
        let pso = Arc::new(d.new_pipeline(&lib, "lora_add").unwrap());
        // Two experts, two output channels, rank two, one token with nonuniform weights.
        let a = [1., 2., 3., 4., -2., 1., 1., -3.];
        let b = [1., -1., 2., 0., 0., 3., 1., 2.];
        let mk = |v: &[f32]| d.new_buffer_from_slice(v).unwrap();
        let proj = Projection {
            pso,
            a: mk(&a),
            b: mk(&b),
            rank: 2,
            width: 2,
            rows: 2,
            scale: 0.5,
        };
        let ids = d.new_buffer_from_slice(&[1u32, 0]).unwrap();
        let hids = d.new_buffer_from_slice(&[1u32, 0]).unwrap();
        let w = mk(&[0.25, 0.75]);
        let x = mk(&[1., 2., 3., 4.]);
        let xh = d
            .new_buffer_from_slice(&[3., 4., 1., 2.].map(f32_to_f16))
            .unwrap();
        let routed = mk(&[3., 4.]);
        let grouped = d.new_buffer_from_slice(&[0u16; 4]).unwrap();
        let dense = mk(&[0., 0., 0., 0.]);
        let gated = mk(&[0., 0., 0., 0.]);
        let cb = q.command_buffer(&pool);
        let enc = cb.compute_encoder();
        proj.add(&enc, &x, false, &routed, 1, Inputs::Routed(2, &ids, &w));
        proj.add(
            &enc,
            &xh,
            true,
            &grouped,
            2,
            Inputs::Grouped(&ids, &w, &hids),
        );
        proj.add(&enc, &x, false, &dense, 2, Inputs::Dense);
        proj.add(&enc, &x, false, &gated, 2, Inputs::Gated(&w));
        enc.end();
        cb.commit();
        cb.wait_until_completed();
        let cpu = |e: usize, v: f32, z: f32, i: usize| {
            let off = e * 4;
            let row = off + i * 2;
            0.5 * (b[row] * (a[off] * v + a[off + 1] * z)
                + b[row + 1] * (a[off + 2] * v + a[off + 3] * z))
        };
        for i in 0..2 {
            let p = 0.25 * cpu(1, 1., 2., i);
            let s = 0.75 * cpu(0, 3., 4., i);
            unsafe {
                assert_eq!(routed.as_slice::<f32>(2)[i], 3. + i as f32 + p + s);
                assert_eq!(f16_to_f32(grouped.as_slice::<u16>(4)[i]), p);
                assert_eq!(f16_to_f32(grouped.as_slice::<u16>(4)[i + 2]), s);
                assert_eq!(dense.as_slice::<f32>(4)[i], cpu(0, 1., 2., i));
                assert_eq!(gated.as_slice::<f32>(4)[i + 2], s);
            }
        }
    }
}
