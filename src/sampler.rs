//! Fast zero-dependency token sampler (greedy, temperature, top-k, top-p, min-p,
//! repetition penalty) and streaming stop-sequence detector.

use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
    pub max_tokens: usize,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
            max_tokens: 512,
            stop: Vec::new(),
        }
    }
}

// Independent lanes allow vectorization without changing how NaNs are ignored.
fn max_logit_value(logits: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; 16];
    let mut blocks = logits.chunks_exact(16);
    for block in &mut blocks {
        for j in 0..16 {
            if block[j] > lanes[j] {
                lanes[j] = block[j];
            }
        }
    }
    lanes.iter().chain(blocks.remainder()).copied().fold(f32::NEG_INFINITY, f32::max)
}

pub struct Sampler {
    rng_state: u64,
    candidates: Vec<(u32, f32)>,
}

impl Sampler {
    pub fn new(seed: Option<u64>) -> Self {
        let s = seed.unwrap_or_else(|| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15);
            nanos ^ 0xA076_1D64_78BD_642F
        });
        Self {
            rng_state: if s == 0 { 0x9E37_79B9_7F4A_7C15 } else { s },
            candidates: Vec::with_capacity(256),
        }
    }

    /// xorshift64* -> uniform f32 in `[0, 1)`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Generate an independent non-zero 64-bit seed for GPU-side stochastic sampling.
    #[inline]
    pub fn next_gpu_seed(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        if v == 0 { 0x9E37_79B9_7F4A_7C15 } else { v }
    }

    /// Build exact filtered target probabilities into `self.candidates` (normalized to sum == 1.0).
    /// Returns `Some(argmax_id)` if greedy or degenerate fallback should be used directly.
    fn prepare_target_probs(
        &mut self,
        logits: &mut [f32],
        recent_tokens: &[u32],
        params: &SamplingParams,
    ) -> Option<u32> {
        if logits.is_empty() {
            return Some(0);
        }

        // Apply repetition / presence / frequency penalties over the recent token window
        let has_repeat = params.repeat_penalty > 1.0 && params.repeat_last_n > 0;
        let has_pf = params.presence_penalty != 0.0 || params.frequency_penalty != 0.0;
        if (has_repeat || has_pf) && !recent_tokens.is_empty() {
            let win_len = if params.repeat_last_n > 0 {
                params.repeat_last_n
            } else {
                256
            };
            let start = recent_tokens.len().saturating_sub(win_len);
            let window = &recent_tokens[start..];
            let pen = params.repeat_penalty;
            let pres = params.presence_penalty;
            let freq = params.frequency_penalty;
            for (idx, &tok) in window.iter().enumerate() {
                if window[..idx].contains(&tok) {
                    continue;
                }
                let t = tok as usize;
                if t < logits.len() {
                    if has_repeat {
                        if logits[t] > 0.0 {
                            logits[t] /= pen;
                        } else {
                            logits[t] *= pen;
                        }
                    }
                    if has_pf {
                        let count = if freq != 0.0 {
                            window[idx..].iter().filter(|&&x| x == tok).count() as f32
                        } else {
                            1.0
                        };
                        logits[t] -= pres + freq * count;
                    }
                }
            }
        }

        let max_logit = max_logit_value(logits);
        if params.temperature <= 1e-5 || params.top_k == 1 {
            // Preserve the first index for ties and zero for all NaN/-inf.
            if max_logit == f32::NEG_INFINITY {
                return Some(0);
            }
            return Some(logits.iter().position(|&v| v == max_logit).unwrap_or(0) as u32);
        }

        let logit_cutoff = if params.min_p > 0.0 && params.min_p < 1.0 {
            max_logit + params.min_p.ln() * params.temperature
        } else {
            f32::NEG_INFINITY
        };

        self.candidates.clear();
        for (i, &v) in logits.iter().enumerate() {
            if v >= logit_cutoff && v.is_finite() {
                self.candidates.push((i as u32, v));
            }
        }
        if self.candidates.is_empty() {
            for (i, &v) in logits.iter().enumerate() {
                if v == max_logit {
                    return Some(i as u32);
                }
            }
            return Some(0);
        }

        self.filter_candidates(max_logit, params);
        None
    }

    fn filter_candidates(&mut self, max_logit: f32, params: &SamplingParams) {
        let inv_temp = 1.0 / params.temperature;
        let top_k = if params.top_k > 0 {
            params.top_k.min(self.candidates.len())
        } else {
            self.candidates.len()
        };
        let cmp_desc = |a: &(u32, f32), b: &(u32, f32)| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };
        if top_k < self.candidates.len() {
            self.candidates.select_nth_unstable_by(top_k - 1, cmp_desc);
            self.candidates.truncate(top_k);
        }
        self.candidates.sort_unstable_by(cmp_desc);

        let mut sum = 0.0f32;
        for c in self.candidates.iter_mut() {
            let p = ((c.1 - max_logit) * inv_temp).exp();
            c.1 = p;
            sum += p;
        }
        let inv_sum = 1.0 / sum;
        for c in self.candidates.iter_mut() {
            c.1 *= inv_sum;
        }

        // Top-p (nucleus) truncation
        let mut keep = self.candidates.len();
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let mut cum = 0.0f32;
            for (i, c) in self.candidates.iter().enumerate() {
                cum += c.1;
                if cum >= params.top_p {
                    keep = i + 1;
                    break;
                }
            }
        }
        self.candidates.truncate(keep);

        let mut total_p = 0.0f32;
        for c in &self.candidates {
            total_p += c.1;
        }
        if total_p > 0.0 {
            let inv_tot = 1.0 / total_p;
            for c in self.candidates.iter_mut() {
                c.1 *= inv_tot;
            }
        }
    }

    // The GPU supplies a superset of the exact top k. Apply the identical
    // f32 cutoff, tie order, softmax and nucleus filter as the dense path.
    #[cfg(target_os = "macos")]
    pub(crate) fn sparse_probs(&mut self, scores: &[(u32, f32)], params: &SamplingParams) {
        let max = scores.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
        let cutoff = if params.min_p > 0.0 && params.min_p < 1.0 {
            max + params.min_p.ln() * params.temperature
        } else {
            f32::NEG_INFINITY
        };
        self.candidates.clear();
        self.candidates.extend(
            scores
                .iter()
                .copied()
                .filter(|x| x.1 >= cutoff && x.1.is_finite()),
        );
        if self.candidates.is_empty() {
            self.candidates
                .push((scores.iter().find(|x| x.1 == max).map_or(0, |x| x.0), 1.));
        } else {
            self.filter_candidates(max, params);
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn dense_probs(&mut self, row: &mut [f32], recent: &[u32], params: &SamplingParams) {
        if let Some(id) = self.prepare_target_probs(row, recent, params) {
            self.candidates.clear();
            self.candidates.push((id, 1.));
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn propose(
        &mut self,
        scores: &[(u32, f32)],
        params: &SamplingParams,
    ) -> (u32, Vec<(u32, f32)>) {
        self.sparse_probs(scores, params);
        (self.draw_mass(), self.candidates.clone())
    }

    #[cfg(target_os = "macos")]
    fn draw_mass(&mut self) -> u32 {
        let total = self.candidates.iter().map(|x| x.1 as f64).sum::<f64>();
        let mut r = self.next_f32() as f64 * total;
        for &(id, mass) in &self.candidates {
            r -= mass as f64;
            if r < 0.0 {
                return id;
            }
        }
        self.candidates
            .iter()
            .rev()
            .find(|x| x.1 > 0.)
            .map_or(0, |x| x.0)
    }

    /// Couple a sampled sparse proposal to the filtered target. The final
    /// row has no proposal and supplies the bonus. A strict comparison keeps
    /// zero target mass impossible even when the RNG returns exactly zero.
    #[cfg(target_os = "macos")]
    pub(crate) fn reject_sample(&mut self, proposal: Option<(u32, &[(u32, f32)])>) -> u32 {
        if let Some((draft, q)) = proposal {
            let prob = |row: &[(u32, f32)], id| row.iter().find(|x| x.0 == id).map_or(0., |x| x.1);
            // draw_mass uses the actual sum of the filtered f32 weights.
            // Scale q to the same total as p before comparing/subtracting.
            let total = |row: &[(u32, f32)]| row.iter().map(|x| x.1 as f64).sum::<f64>();
            let scale = total(&self.candidates) / total(q);
            let pd = prob(&self.candidates, draft) as f64;
            let qd = prob(q, draft) as f64 * scale;
            debug_assert!(qd > 0.);
            if (self.next_f32() as f64) * qd < pd {
                return draft;
            }
            for (id, p) in &mut self.candidates {
                *p = (*p as f64 - prob(q, *id) as f64 * scale).max(0.) as f32;
            }
        }
        self.draw_mass()
    }

    pub fn sample(
        &mut self,
        logits: &mut [f32],
        recent_tokens: &[u32],
        params: &SamplingParams,
    ) -> u32 {
        if let Some(id) = self.prepare_target_probs(logits, recent_tokens, params) {
            return id;
        }
        let r = self.next_f32();
        let mut acc = 0.0f32;
        for &(id, p) in &self.candidates {
            acc += p;
            if r <= acc {
                return id;
            }
        }
        self.candidates.last().map(|c| c.0).unwrap_or(0)
    }

    /// Exact lossless rejection sampling for a deterministic draft sequence `draft[0..K]`.
    /// `logits_batch` must hold `(K + 1) * vocab_size` floats where slice `j` is the model's
    /// logits predicting `draft[j]` (`j < K`) and slice `K` predicts the bonus token after `draft[K-1]`.
    /// Returns `(n_accepted, next_token)` where `0 <= n_accepted <= K`:
    /// - The verified newly emitted tokens are `[draft[0..n_accepted], next_token]` (`n_accepted + 1` tokens!).
    /// - `recent_tokens` is updated with every accepted draft token (caller pushes `next_token`).
    pub fn verify_draft(
        &mut self,
        logits_batch: &mut [f32],
        vocab_size: usize,
        draft: &[u32],
        recent_tokens: &mut Vec<u32>,
        params: &SamplingParams,
    ) -> (usize, u32) {
        let k = draft.len();
        debug_assert!(logits_batch.len() >= (k + 1) * vocab_size);
        for (j, &d_tok) in draft.iter().enumerate() {
            let row = &mut logits_batch[j * vocab_size..(j + 1) * vocab_size];
            if let Some(greedy_id) = self.prepare_target_probs(row, recent_tokens, params) {
                if greedy_id == d_tok {
                    recent_tokens.push(d_tok);
                    continue;
                }
                return (j, greedy_id);
            }
            // Stochastic exact lossless rejection sampling for point-mass draft q(x) = 1_{x == d_tok}:
            // Accept d_tok with prob p(d_tok); otherwise resample from p'(x) = p(x)*1_{x != d_tok} / (1 - p(d_tok)).
            let mut p_d = 0.0f32;
            for &(id, p) in &self.candidates {
                if id == d_tok {
                    p_d = p;
                    break;
                }
            }
            let u = self.next_f32();
            if u < p_d {
                recent_tokens.push(d_tok);
                continue;
            }
            let rem = 1.0 - p_d;
            if rem <= 1e-7 {
                recent_tokens.push(d_tok);
                continue;
            }
            let target = self.next_f32() * rem;
            let mut acc = 0.0f32;
            let mut fallback = self.candidates[0].0;
            for &(id, p) in &self.candidates {
                if id == d_tok {
                    continue;
                }
                fallback = id;
                acc += p;
                if target <= acc {
                    return (j, id);
                }
            }
            return (j, fallback);
        }
        // All K draft tokens accepted! Sample bonus token K+1 from logits_batch[k].
        let bonus_row = &mut logits_batch[k * vocab_size..(k + 1) * vocab_size];
        let bonus = self.sample(bonus_row, recent_tokens, params);
        (k, bonus)
    }

    /// Build exact filtered target probabilities directly from GPU-collected candidates
    /// (`cand_ids[0..cnt]`, `cand_vals[0..cnt]`) without scanning `vocab_size` floats on CPU!
    /// Assumes `repeat_penalty == 1.0`, `presence_penalty == 0.0`, `frequency_penalty == 0.0`, `temperature > 1e-5`.
    fn prepare_target_probs_from_cands(
        &mut self,
        max_logit: f32,
        cand_ids: &[u32],
        cand_vals: &[f32],
        params: &SamplingParams,
    ) -> Option<u32> {
        if cand_ids.is_empty() {
            return Some(0);
        }
        self.candidates.clear();
        let logit_cutoff = if params.min_p > 0.0 && params.min_p < 1.0 {
            max_logit + params.min_p.ln() * params.temperature
        } else {
            f32::NEG_INFINITY
        };
        for (&id, &v) in cand_ids.iter().zip(cand_vals.iter()) {
            if v >= logit_cutoff && v.is_finite() {
                self.candidates.push((id, v));
            }
        }
        if self.candidates.is_empty() {
            return Some(cand_ids[0]);
        }
        let top_k = if params.top_k > 0 {
            params.top_k.min(self.candidates.len())
        } else {
            self.candidates.len()
        };
        let cmp_desc = |a: &(u32, f32), b: &(u32, f32)| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };
        if top_k < self.candidates.len() {
            self.candidates.select_nth_unstable_by(top_k - 1, cmp_desc);
            self.candidates.truncate(top_k);
        }
        self.candidates.sort_unstable_by(cmp_desc);

        let inv_temp = 1.0 / params.temperature;
        let mut sum = 0.0f32;
        for c in self.candidates.iter_mut() {
            let p = ((c.1 - max_logit) * inv_temp).exp();
            c.1 = p;
            sum += p;
        }
        let inv_sum = 1.0 / sum;
        for c in self.candidates.iter_mut() {
            c.1 *= inv_sum;
        }

        let mut keep = self.candidates.len();
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let mut cum = 0.0f32;
            for (i, c) in self.candidates.iter().enumerate() {
                cum += c.1;
                if cum >= params.top_p {
                    keep = i + 1;
                    break;
                }
            }
        }
        self.candidates.truncate(keep);

        let mut total_p = 0.0f32;
        for c in &self.candidates {
            total_p += c.1;
        }
        if total_p > 0.0 {
            let inv_tot = 1.0 / total_p;
            for c in self.candidates.iter_mut() {
                c.1 *= inv_tot;
            }
        }
        None
    }

    /// Exact lossless stochastic rejection sampling using GPU-collected compact candidate lists
    /// (`meta[t*4 + 0..3]`, `cands_id[t*1024..]`, `cands_val[t*1024..]`), seamlessly falling back
    /// to `logits_batch[t]` only if a row's candidate count overflowed 1024!
    #[allow(clippy::too_many_arguments)]
    pub fn verify_draft_from_gpu_cands(
        &mut self,
        meta: &[u32],
        cands_id: &[u32],
        cands_val: &[f32],
        logits_batch: &mut [f32],
        vocab_size: usize,
        draft: &[u32],
        recent_tokens: &mut Vec<u32>,
        params: &SamplingParams,
    ) -> (usize, u32) {
        let k = draft.len();
        for (j, &d_tok) in draft.iter().enumerate() {
            let raw_cnt = meta[j * 4 + 2] as usize;
            let greedy_opt = if raw_cnt > 0 && raw_cnt <= 1024 {
                let max_l = f32::from_bits(meta[j * 4]);
                let ids = &cands_id[j * 1024..j * 1024 + raw_cnt];
                let vals = &cands_val[j * 1024..j * 1024 + raw_cnt];
                self.prepare_target_probs_from_cands(max_l, ids, vals, params)
            } else {
                let row = &mut logits_batch[j * vocab_size..(j + 1) * vocab_size];
                self.prepare_target_probs(row, recent_tokens, params)
            };
            if let Some(greedy_id) = greedy_opt {
                if greedy_id == d_tok {
                    recent_tokens.push(d_tok);
                    continue;
                }
                return (j, greedy_id);
            }
            let mut p_d = 0.0f32;
            for &(id, p) in &self.candidates {
                if id == d_tok {
                    p_d = p;
                    break;
                }
            }
            let u = self.next_f32();
            if u < p_d {
                recent_tokens.push(d_tok);
                continue;
            }
            let rem = 1.0 - p_d;
            if rem <= 1e-7 {
                recent_tokens.push(d_tok);
                continue;
            }
            let target = self.next_f32() * rem;
            let mut acc = 0.0f32;
            let mut fallback = self.candidates[0].0;
            for &(id, p) in &self.candidates {
                if id == d_tok {
                    continue;
                }
                fallback = id;
                acc += p;
                if target <= acc {
                    return (j, id);
                }
            }
            return (j, fallback);
        }
        // All K accepted -> draw bonus token from row K
        let raw_cnt = meta[k * 4 + 2] as usize;
        if raw_cnt > 0 && raw_cnt <= 1024 {
            let max_l = f32::from_bits(meta[k * 4]);
            let ids = &cands_id[k * 1024..k * 1024 + raw_cnt];
            let vals = &cands_val[k * 1024..k * 1024 + raw_cnt];
            if let Some(id) = self.prepare_target_probs_from_cands(max_l, ids, vals, params) {
                return (k, id);
            }
            let r = self.next_f32();
            let mut acc = 0.0f32;
            for &(id, p) in &self.candidates {
                acc += p;
                if r <= acc {
                    return (k, id);
                }
            }
            return (k, self.candidates.last().map(|c| c.0).unwrap_or(0));
        }
        let bonus_row = &mut logits_batch[k * vocab_size..(k + 1) * vocab_size];
        let bonus = self.sample(bonus_row, recent_tokens, params);
        (k, bonus)
    }

    /// Reconstruct the exact probability table used by GPU `u_sample_draw` over `cand_ids[..raw_cnt]`.
    fn build_gpu_draw_probs(
        out: &mut Vec<(u32, f32)>,
        max_logit: f32,
        cand_ids: &[u32],
        cand_vals: &[f32],
        params: &SamplingParams,
    ) {
        out.clear();
        for (&id, &v) in cand_ids.iter().zip(cand_vals.iter()) {
            if v.is_finite() {
                out.push((id, v));
            }
        }
        if out.is_empty() {
            return;
        }
        let cmp_desc = |a: &(u32, f32), b: &(u32, f32)| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };
        out.sort_unstable_by(cmp_desc);
        if params.top_k > 0 && params.top_k < out.len() {
            out.truncate(params.top_k);
        }
        let inv_temp = 1.0 / params.temperature;
        let mut sum = 0.0f32;
        for c in out.iter_mut() {
            let ex = ((c.1 - max_logit) * inv_temp).exp();
            c.1 = ex;
            sum += ex;
        }
        let inv_sum = 1.0 / sum.max(1e-30);
        for c in out.iter_mut() {
            c.1 *= inv_sum;
        }
        let mut keep = out.len();
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let mut cum = 0.0f32;
            for (i, c) in out.iter().enumerate() {
                cum += c.1;
                if cum >= params.top_p {
                    keep = i + 1;
                    break;
                }
            }
        }
        out.truncate(keep);
        let tot_p: f32 = out.iter().map(|c| c.1).sum();
        if tot_p > 0.0 {
            let inv_tot = 1.0 / tot_p;
            for c in out.iter_mut() {
                c.1 *= inv_tot;
            }
        }
    }

    /// Exact Leviathan et al. lossless speculative rejection sampling for stochastic drafts
    /// `d_j ~ q_j` drawn on GPU via `u_sample_draw`:
    ///   - Accept `d_j` with probability `min(1, p_j(d_j) / q_j(d_j))`.
    ///   - On rejection, draw from normalized residual `max(0, p_j(x) - q_j(x))`.
    /// Marginal emitted distribution equals `p_j(x)` identically (`min(p, q) + max(0, p - q) = p`).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_draft_stochastic_from_gpu_cands(
        &mut self,
        draft_meta: &[u32],
        draft_cids: &[u32],
        draft_cvals: &[f32],
        target_meta: &[u32],
        target_cids: &[u32],
        target_cvals: &[f32],
        logits_batch: &mut [f32],
        vocab_size: usize,
        draft: &[u32],
        recent_tokens: &mut Vec<u32>,
        params: &SamplingParams,
    ) -> (usize, u32) {
        let k = draft.len();
        let mut q_probs: Vec<(u32, f32)> = Vec::with_capacity(64);
        for (j, &d_tok) in draft.iter().enumerate() {
            let raw_p = target_meta[j * 4 + 2] as usize;
            let greedy_opt = if raw_p > 0 && raw_p <= 1024 {
                let max_l = f32::from_bits(target_meta[j * 4]);
                let ids = &target_cids[j * 1024..j * 1024 + raw_p];
                let vals = &target_cvals[j * 1024..j * 1024 + raw_p];
                self.prepare_target_probs_from_cands(max_l, ids, vals, params)
            } else {
                let row = &mut logits_batch[j * vocab_size..(j + 1) * vocab_size];
                self.prepare_target_probs(row, recent_tokens, params)
            };
            if let Some(greedy_id) = greedy_opt {
                if greedy_id == d_tok {
                    recent_tokens.push(d_tok);
                    continue;
                }
                return (j, greedy_id);
            }

            let raw_q = (draft_meta[j * 4 + 2] as usize).min(1024);
            let max_q = f32::from_bits(draft_meta[j * 4]);
            Self::build_gpu_draw_probs(
                &mut q_probs,
                max_q,
                &draft_cids[j * 1024..j * 1024 + raw_q],
                &draft_cvals[j * 1024..j * 1024 + raw_q],
                params,
            );

            let p_d = self
                .candidates
                .iter()
                .find(|&&(id, _)| id == d_tok)
                .map_or(0.0f32, |&(_, p)| p);
            let q_d = q_probs
                .iter()
                .find(|&&(id, _)| id == d_tok)
                .map_or(0.0f32, |&(_, q)| q);

            if q_d > 0.0 {
                let acc_prob = (p_d / q_d).min(1.0);
                if self.next_f32() < acc_prob {
                    recent_tokens.push(d_tok);
                    continue;
                }
                // Sample from normalized residual max(0, p(x) - q(x)) over support of p
                let mut res_sum = 0.0f32;
                for &(id, p) in &self.candidates {
                    let q = q_probs
                        .iter()
                        .find(|&&(qid, _)| qid == id)
                        .map_or(0.0f32, |&(_, qv)| qv);
                    if p > q {
                        res_sum += p - q;
                    }
                }
                if res_sum <= 1e-7 {
                    recent_tokens.push(d_tok);
                    continue;
                }
                let target = self.next_f32() * res_sum;
                let mut acc = 0.0f32;
                let mut fallback = self.candidates[0].0;
                for &(id, p) in &self.candidates {
                    let q = q_probs
                        .iter()
                        .find(|&&(qid, _)| qid == id)
                        .map_or(0.0f32, |&(_, qv)| qv);
                    let diff = p - q;
                    if diff > 0.0 {
                        fallback = id;
                        acc += diff;
                        if target <= acc {
                            return (j, id);
                        }
                    }
                }
                return (j, fallback);
            } else {
                // Defensive fallback if draft candidate list was empty: exact point-mass verify
                if self.next_f32() < p_d {
                    recent_tokens.push(d_tok);
                    continue;
                }
                let rem = 1.0 - p_d;
                if rem <= 1e-7 {
                    recent_tokens.push(d_tok);
                    continue;
                }
                let target = self.next_f32() * rem;
                let mut acc = 0.0f32;
                let mut fallback = self.candidates[0].0;
                for &(id, p) in &self.candidates {
                    if id == d_tok {
                        continue;
                    }
                    fallback = id;
                    acc += p;
                    if target <= acc {
                        return (j, id);
                    }
                }
                return (j, fallback);
            }
        }
        // All K drafts accepted -> draw bonus token from row K
        let raw_cnt = target_meta[k * 4 + 2] as usize;
        if raw_cnt > 0 && raw_cnt <= 1024 {
            let max_l = f32::from_bits(target_meta[k * 4]);
            let ids = &target_cids[k * 1024..k * 1024 + raw_cnt];
            let vals = &target_cvals[k * 1024..k * 1024 + raw_cnt];
            if let Some(id) = self.prepare_target_probs_from_cands(max_l, ids, vals, params) {
                return (k, id);
            }
            let r = self.next_f32();
            let mut acc = 0.0f32;
            for &(id, p) in &self.candidates {
                acc += p;
                if r <= acc {
                    return (k, id);
                }
            }
            return (k, self.candidates.last().map(|c| c.0).unwrap_or(0));
        }
        let bonus_row = &mut logits_batch[k * vocab_size..(k + 1) * vocab_size];
        let bonus = self.sample(bonus_row, recent_tokens, params);
        (k, bonus)
    }
}

/// Fast O(1) 4-way associative Prompt-Lookup n-gram drafter (4-gram -> 3-gram -> 2-gram fallback).
/// Uses fixed L1/L2-cache-friendly 4-slot recency buckets so repeated code/JSON patterns don't
/// evict each other on hash collisions, with zero per-token allocation.
pub struct PromptLookup {
    history: Vec<u32>,
    tbl4: Vec<[u32; 4]>, // hash(4-gram) -> 4 most-recent end_idx positions (newest in slot 0)
    tbl3: Vec<[u32; 4]>, // hash(3-gram) -> 4 most-recent end_idx positions
    tbl2: Vec<[u32; 4]>, // hash(2-gram) -> 4 most-recent end_idx positions
    cooldown: usize,
    zero_streak: usize,
    cur_max_k: usize,
    extend_cycles: bool,
    long_matches: bool,
}

impl PromptLookup {
    const MASK: usize = 8192 - 1;

    pub fn new(prompt_tokens: &[u32]) -> Self {
        let mut pl = Self {
            history: Vec::with_capacity(prompt_tokens.len() + 256),
            tbl4: vec![[0u32; 4]; Self::MASK + 1],
            tbl3: vec![[0u32; 4]; Self::MASK + 1],
            tbl2: vec![[0u32; 4]; Self::MASK + 1],
            cooldown: 0,
            zero_streak: 0,
            cur_max_k: 7,
            extend_cycles: false,
            long_matches: false,
        };
        for &t in prompt_tokens {
            pl.push(t);
        }
        pl
    }

    pub fn with_long_matches(mut self, enabled: bool) -> Self {
        self.long_matches = enabled;
        self
    }

    pub fn with_cycles(mut self, enabled: bool) -> Self {
        self.extend_cycles = enabled;
        self
    }

    #[inline]
    pub fn max_k(&self) -> usize {
        self.cur_max_k
    }

    #[inline]
    fn insert_bucket(bucket: &mut [u32; 4], pos: u32) {
        bucket[3] = bucket[2];
        bucket[2] = bucket[1];
        bucket[1] = bucket[0];
        bucket[0] = pos;
    }

    #[inline]
    fn hash2(a: u32, b: u32) -> usize {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 30;
        (h as usize) & Self::MASK
    }

    #[inline]
    fn hash3(a: u32, b: u32, c: u32) -> usize {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 30;
        (h as usize) & Self::MASK
    }

    #[inline]
    fn hash4(a: u32, b: u32, c: u32, d: u32) -> usize {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= (d as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        h ^= h >> 30;
        (h as usize) & Self::MASK
    }

    /// Record a newly observed token, indexing the n-gram that ended at the PREVIOUS token
    /// (so lookup never matches the current tail itself!).
    #[inline]
    pub fn push(&mut self, tok: u32) {
        let n = self.history.len();
        if n >= 2 {
            let h2 = Self::hash2(self.history[n - 2], self.history[n - 1]);
            Self::insert_bucket(&mut self.tbl2[h2], n as u32);
        }
        if n >= 3 {
            let h3 = Self::hash3(self.history[n - 3], self.history[n - 2], self.history[n - 1]);
            Self::insert_bucket(&mut self.tbl3[h3], n as u32);
        }
        if n >= 4 {
            let h4 = Self::hash4(
                self.history[n - 4],
                self.history[n - 3],
                self.history[n - 2],
                self.history[n - 1],
            );
            Self::insert_bucket(&mut self.tbl4[h4], n as u32);
        }
        self.history.push(tok);
        if self.cooldown > 0 {
            self.cooldown -= 1;
        }
    }

    /// Propose up to `max_k` continuation tokens matching the current tail (min `min_k` tokens).
    #[cfg(test)]
    pub fn propose(&self, max_k: usize, min_k: usize, out: &mut Vec<u32>) -> bool {
        self.propose_with_2gram(max_k, min_k, true, out)
    }

    /// Propose continuation tokens with optional 2-gram fallback.
    /// Under high-temperature stochastic sampling (`temp > 0.3`), setting `allow_2gram = false`
    /// prevents noisy 2-gram false positives from draining the 2-deep GPU decode pipeline while
    /// preserving full 4-gram/3-gram adaptive bursts on genuine code/JSON copy spans.
    pub fn propose_with_2gram(
        &self,
        max_k: usize,
        min_k: usize,
        allow_2gram: bool,
        out: &mut Vec<u32>,
    ) -> bool {
        out.clear();
        if self.cooldown > 0 {
            return false;
        }
        let n = self.history.len();
        if n < 5 {
            return false;
        }
        // A short cycle can overlap the end of the known continuation.
        // Require two complete periods and at least four matching tokens.
        // As with ordinary lookup, every proposed token is target-verified.
        if self.extend_cycles && max_k >= min_k {
            for period in 1..=8.min(n / 2) {
                let matched = period.max(4);
                if n >= matched + period
                    && self.history[n - matched..] == self.history[n - matched - period..n - period]
                {
                    out.extend(self.history[n - period..].iter().copied().cycle().take(max_k));
                    return true;
                }
            }
        }
        let a = self.history[n - 4];
        let b = self.history[n - 3];
        let c = self.history[n - 2];
        let d = self.history[n - 1];

        // Try 4-gram first (highest precision; scan 4-way bucket newest-first!)
        for &p_u32 in &self.tbl4[Self::hash4(a, b, c, d)] {
            let pos4 = p_u32 as usize;
            if pos4 >= 4
                && pos4 + min_k <= n
                && (!self.long_matches
                    || (pos4 >= 6 && self.history[pos4 - 6..pos4 - 4] == self.history[n - 6..n - 4]))
                && self.history[pos4 - 4] == a
                && self.history[pos4 - 3] == b
                && self.history[pos4 - 2] == c
                && self.history[pos4 - 1] == d
            {
                let avail = (n - pos4).min(max_k);
                out.extend_from_slice(&self.history[pos4..pos4 + avail]);
                return true;
            }
        }
        if self.long_matches {
            return false;
        }
        // Fallback to 3-gram (cap draft length at 7 so only high-confidence 4-grams extend up to 15)
        for &p_u32 in &self.tbl3[Self::hash3(b, c, d)] {
            let pos3 = p_u32 as usize;
            if pos3 >= 3
                && pos3 + min_k <= n
                && self.history[pos3 - 3] == b
                && self.history[pos3 - 2] == c
                && self.history[pos3 - 1] == d
            {
                let avail = (n - pos3).min(max_k.min(7));
                out.extend_from_slice(&self.history[pos3..pos3 + avail]);
                return true;
            }
        }
        if !allow_2gram {
            return false;
        }
        // Fallback to 2-gram (cap draft length at 4 so low-confidence 2-gram matches stay cheap!)
        for &p_u32 in &self.tbl2[Self::hash2(c, d)] {
            let pos2 = p_u32 as usize;
            if pos2 >= 2
                && pos2 + min_k <= n
                && self.history[pos2 - 2] == c
                && self.history[pos2 - 1] == d
            {
                let avail = (n - pos2).min(max_k.min(4));
                out.extend_from_slice(&self.history[pos2..pos2 + avail]);
                return true;
            }
        }
        false
    }

    /// Adaptive gate: back off gently on consecutive zero accepts, and grow `cur_max_k` (7 -> 11 -> 15)
    /// on sustained high-acceptance copy spans!
    #[inline]
    pub fn record_outcome(&mut self, n_accepted: usize) {
        if n_accepted == 0 {
            self.zero_streak += 1;
            self.cur_max_k = 7;
            if self.zero_streak >= 3 {
                self.cooldown = self.zero_streak.min(4);
            }
        } else {
            self.zero_streak = 0;
            self.cooldown = 0;
            if n_accepted >= 6 {
                self.cur_max_k = (self.cur_max_k + 4).min(15);
            } else if n_accepted <= 2 {
                self.cur_max_k = 7;
            }
        }
    }
}

/// Streaming stop-sequence detector that buffers the minimum tail needed so
/// stop sequences are never partially emitted to the caller.
pub struct StopDetector {
    stops: Vec<String>,
    max_len: usize,
    buf: String,
}

impl StopDetector {
    pub fn new(stops: &[String]) -> Self {
        let stops: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        let max_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            buf: String::new(),
        }
    }

    /// Push new text. Returns `(safe_chunk_to_emit, matched_stop)`.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        self.buf.push_str(piece);

        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = self.buf.find(s.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }

        if let Some(pos) = earliest {
            let emit = self.buf[..pos].to_string();
            self.buf.clear();
            return (emit, true);
        }

        // Hold back up to `max_len - 1` bytes on a UTF-8 char boundary
        let hold = self.max_len.saturating_sub(1);
        if self.buf.len() > hold {
            let mut split = self.buf.len() - hold;
            while split > 0 && !self.buf.is_char_boundary(split) {
                split -= 1;
            }
            if split > 0 {
                let emit = self.buf[..split].to_string();
                self.buf.drain(..split);
                return (emit, false);
            }
        }

        (String::new(), false)
    }

    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn sparse_target_matches_dense_filters() {
        let mut rng = Sampler::new(Some(1));
        let raw = (0..1000)
            .map(|i| ((i * 73) % 89) as f32 / 8.0)
            .collect::<Vec<_>>();
        let mut scores = raw
            .iter()
            .enumerate()
            .map(|(id, &v)| (id as u32, v))
            .collect::<Vec<_>>();
        scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scores.truncate(94);
        scores.reverse();
        for min_p in [0., 0.05, 0.8] {
            for temperature in [0.6, 1.] {
                let params = SamplingParams {
                    temperature,
                    top_k: 64,
                    top_p: 0.95,
                    min_p,
                    repeat_penalty: 1.,
                    ..Default::default()
                };
                rng.dense_probs(&mut raw.clone(), &[], &params);
                let expected = rng.candidates.clone();
                rng.sparse_probs(&scores, &params);
                assert_eq!(rng.candidates, expected);
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn leviathan_matches_filtered_target_and_bonus() {
        let mut rng = Sampler::new(Some(731));
        let params = SamplingParams {
            temperature: 0.8,
            top_k: 4,
            top_p: 0.94,
            min_p: 0.1,
            repeat_penalty: 1.2,
            presence_penalty: 0.1,
            frequency_penalty: 0.15,
            ..Default::default()
        };
        let raw = [1.0, 0.8, 0.5, 0.7, -5.0, -2.0];
        rng.dense_probs(&mut raw.clone(), &[0, 0, 3], &params);
        let target = rng.candidates.clone();
        let mut observed = [[0usize; 6]; 2];
        // Overlapping support, a proposal-only id, and target-only ids.
        for _ in 0..100_000 {
            let (d, q) = rng.propose(&[(0, 1.2), (1, 0.3), (4, 0.6)], &params);
            rng.candidates.clone_from(&target);
            observed[0][rng.reject_sample(Some((d, &q))) as usize] += 1;
            rng.candidates.clone_from(&target);
            observed[1][rng.reject_sample(None) as usize] += 1;
        }
        for row in observed {
            for (id, n) in row.into_iter().enumerate() {
                let expected = target.iter().find(|x| x.0 == id as u32).map_or(0., |x| x.1);
                assert!(
                    (n as f32 / 100_000. - expected).abs() < 0.006,
                    "{id}: {n} vs {expected}"
                );
                if expected == 0. {
                    assert_eq!(n, 0);
                }
            }
        }
        rng.candidates = vec![(1, 1.)];
        assert_eq!(rng.reject_sample(Some((0, &[(0, 1.)]))), 1);
        rng.candidates = vec![(1, 1.)];
        assert_eq!(rng.reject_sample(Some((1, &[(1, 1.)]))), 1);
    }

    #[test]
    fn greedy_matches_scalar_for_ties_nan_and_partial_blocks() {
        let mut sampler = Sampler::new(Some(42));
        let params = SamplingParams { temperature: 0.0, ..Default::default() };
        for len in 0..100 {
            let mut scores: Vec<_> = (0..len).map(|i| match i % 37 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                33 => f32::INFINITY,
                _ => (i % 9) as f32,
            }).collect();
            let mut best = (0, f32::NEG_INFINITY);
            for (i, &v) in scores.iter().enumerate() {
                if v > best.1 {
                    best = (i as u32, v);
                }
            }
            assert_eq!(sampler.sample(&mut scores, &[], &params), best.0);
            assert_eq!(max_logit_value(&scores), best.1);
        }
    }

    #[test]
    fn prompt_lookup_prefers_4gram_and_recent_occurrence() {
        let prompt = [10, 20, 30, 40, 100, 101, 102, 103, 99, 10, 20, 30, 40, 200, 201, 202, 203];
        let mut pl = PromptLookup::new(&prompt);
        let mut draft = Vec::new();
        // Feed 10, 20, 30, 40 -> should propose most recent continuation [200, 201, 202, 203]
        for &t in &[10, 20, 30, 40] {
            pl.push(t);
        }
        assert!(pl.propose(4, 2, &mut draft));
        assert_eq!(draft, vec![200, 201, 202, 203]);
    }

    #[test]
    fn prompt_lookup_4way_recovers_earlier_matching_ngram_and_pf_penalties() {
        // Test 4-way bucket: insert multiple different 4-grams into same table and ensure
        // an earlier 4-gram still matches even if another 4-gram collided in the bucket!
        let prompt = [
            1, 2, 3, 4, 50, 51, 52, 53, // target 4-gram
            9, 8, 7, 6, 70, 71, 72, 73,
        ];
        let mut pl = PromptLookup::new(&prompt);
        let mut draft = Vec::new();
        for &t in &[1, 2, 3, 4] {
            pl.push(t);
        }
        assert!(pl.propose(4, 2, &mut draft));
        assert_eq!(draft, vec![50, 51, 52, 53]);

        // Test presence & frequency penalties shift greedy argmax cleanly
        let mut s = Sampler::new(Some(7));
        let params = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            presence_penalty: 0.5,
            frequency_penalty: 0.5,
            ..SamplingParams::default()
        };
        let mut logits = [3.0f32, 2.2, 1.0, 0.0];
        // Token 0 appeared twice -> penalty = 0.5 + 2*0.5 = 1.5 -> 3.0 - 1.5 = 1.5 < 2.2
        let tok = s.sample(&mut logits, &[0, 3, 0], &params);
        assert_eq!(tok, 1);
    }

    #[test]
    fn verify_draft_greedy_exact_and_stochastic_lossless() {
        let params_g = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..SamplingParams::default()
        };
        let mut s = Sampler::new(Some(42));
        // 3 rows of 4 logits: argmaxes are [2, 1, 3]
        let mut batch = vec![
            0.0, 1.0, 5.0, 2.0, // predicts 2
            1.0, 6.0, 0.0, 2.0, // predicts 1
            0.0, 0.0, 0.0, 9.0, // predicts 3
        ];
        let mut recent = vec![0];
        let (acc, next) = s.verify_draft(&mut batch, 4, &[2, 0], &mut recent, &params_g);
        assert_eq!(acc, 1); // 2 accepted, 0 rejected -> replaced by 1
        assert_eq!(next, 1);

        // Stochastic distribution invariance test:
        // Verify P(emit x) via verify_draft with arbitrary draft d=1 equals exact softmax p(x)!
        let params_s = SamplingParams {
            temperature: 1.0,
            top_k: 40,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            ..SamplingParams::default()
        };
        let base_logits = [0.2f32, 1.0, 2.0, 0.5];
        let max_l = 2.0f32;
        let exps: Vec<f32> = base_logits.iter().map(|&v| (v - max_l).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let exact_p: Vec<f64> = exps.iter().map(|&e| (e / sum_e) as f64).collect();

        let mut counts = [0u64; 4];
        let n_trials = 60_000u64;
        let mut s2 = Sampler::new(Some(123456789));
        for _ in 0..n_trials {
            let mut b = [
                base_logits[0], base_logits[1], base_logits[2], base_logits[3],
                0.0, 0.0, 0.0, 0.0,
            ];
            let mut rec = Vec::new();
            let (a, tok) = s2.verify_draft(&mut b, 4, &[1], &mut rec, &params_s);
            let emitted = if a == 1 { 1 } else { tok };
            counts[emitted as usize] += 1;
        }
        for i in 0..4 {
            let emp = (counts[i] as f64) / (n_trials as f64);
            assert!(
                (emp - exact_p[i]).abs() < 0.01,
                "token {i}: empirical {emp:.4} vs exact {:.4}",
                exact_p[i]
            );
        }
    }

    #[test]
    fn verify_draft_stochastic_from_gpu_cands_exact_distribution() {
        let params = SamplingParams {
            temperature: 0.8,
            top_k: 4,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            ..SamplingParams::default()
        };
        // Deliberately mismatched draft (q) and target (p) logits across 4 tokens
        let q_logits = [1.8f32, 0.4, 1.2, -0.3];
        let p_logits = [0.6f32, 1.7, 1.1, 0.2];
        let q_max = 1.8f32;
        let p_max = 1.7f32;
        let q_exps: Vec<f32> = q_logits.iter().map(|&v| ((v - q_max) / params.temperature).exp()).collect();
        let q_sum: f32 = q_exps.iter().sum();
        let q_probs: Vec<f32> = q_exps.iter().map(|&e| e / q_sum).collect();
        let p_exps: Vec<f32> = p_logits.iter().map(|&v| ((v - p_max) / params.temperature).exp()).collect();
        let p_sum: f32 = p_exps.iter().sum();
        let exact_p: Vec<f64> = p_exps.iter().map(|&e| (e / p_sum) as f64).collect();
        let expected_accept: f64 = q_probs
            .iter()
            .zip(exact_p.iter())
            .map(|(&q, &p)| (q as f64).min(p))
            .sum();

        let mut d_meta = [0u32; 8];
        d_meta[0] = q_max.to_bits();
        d_meta[2] = 4;
        let mut d_cids = vec![0u32; 2048];
        let mut d_cvals = vec![0.0f32; 2048];
        let mut t_meta = [0u32; 8];
        t_meta[0] = p_max.to_bits();
        t_meta[2] = 4;
        t_meta[4] = p_max.to_bits();
        t_meta[6] = 4;
        let mut t_cids = vec![0u32; 2048];
        let mut t_cvals = vec![0.0f32; 2048];
        for i in 0..4 {
            d_cids[i] = i as u32;
            d_cvals[i] = q_logits[i];
            t_cids[i] = i as u32;
            t_cvals[i] = p_logits[i];
            t_cids[1024 + i] = i as u32;
            t_cvals[1024 + i] = p_logits[i];
        }

        let mut s_draft = Sampler::new(Some(999111));
        let mut s_ver = Sampler::new(Some(777333));
        let mut counts = [0u64; 4];
        let mut n_accepted = 0u64;
        let n_trials = 120_000u64;
        let mut dummy_logits = [0.0f32; 8];
        for _ in 0..n_trials {
            // Draw d ~ q_probs
            let r = s_draft.next_f32();
            let mut acc = 0.0f32;
            let mut d_tok = 3u32;
            for (i, &qv) in q_probs.iter().enumerate() {
                acc += qv;
                if r <= acc {
                    d_tok = i as u32;
                    break;
                }
            }
            let mut rec = Vec::new();
            let (a, next_tok) = s_ver.verify_draft_stochastic_from_gpu_cands(
                &d_meta,
                &d_cids,
                &d_cvals,
                &t_meta,
                &t_cids,
                &t_cvals,
                &mut dummy_logits,
                4,
                &[d_tok],
                &mut rec,
                &params,
            );
            if a == 1 {
                n_accepted += 1;
                counts[d_tok as usize] += 1;
            } else {
                counts[next_tok as usize] += 1;
            }
        }
        let emp_accept = (n_accepted as f64) / (n_trials as f64);
        assert!(
            (emp_accept - expected_accept).abs() < 0.008,
            "acceptance rate {emp_accept:.4} vs theoretical sum min(p,q) {expected_accept:.4}"
        );
        for i in 0..4 {
            let emp = (counts[i] as f64) / (n_trials as f64);
            assert!(
                (emp - exact_p[i]).abs() < 0.006,
                "token {i}: empirical {emp:.4} vs exact {:.4}",
                exact_p[i]
            );
        }
    }

    #[test]
    fn test_prompt_lookup_adaptive_max_k() {
        // Long prompt with a 24-token sequence, then repeat first 4 tokens at tail
        let mut prompt: Vec<u32> = (100..130).collect();
        prompt.extend_from_slice(&[100, 101, 102, 103]);
        let mut pl = PromptLookup::new(&prompt);
        assert_eq!(pl.max_k(), 7);
        let mut out = Vec::new();
        assert!(pl.propose(pl.max_k(), 2, &mut out));
        assert_eq!(out.len(), 7);
        assert_eq!(&out[..4], &[104, 105, 106, 107]);

        // High acceptance expands 7 -> 11 -> 15
        pl.record_outcome(7);
        assert_eq!(pl.max_k(), 11);
        assert!(pl.propose(pl.max_k(), 2, &mut out));
        assert_eq!(out.len(), 11);

        pl.record_outcome(9);
        assert_eq!(pl.max_k(), 15);
        assert!(pl.propose(pl.max_k(), 2, &mut out));
        assert_eq!(out.len(), 15);

        // Low acceptance shrinks back to 7
        pl.record_outcome(2);
        assert_eq!(pl.max_k(), 7);

        // Stochastic allow_2gram=false rejects 2-gram-only tails while preserving 3-gram/4-gram
        let p2 = vec![10u32, 20, 30, 40, 50, 60, 70, 80, 99, 98, 20, 30];
        let pl2 = PromptLookup::new(&p2);
        assert!(pl2.propose_with_2gram(7, 2, true, &mut out));
        assert_eq!(&out[..4], &[40, 50, 60, 70]);
        assert!(!pl2.propose_with_2gram(7, 2, false, &mut out));
    }
}

#[test]
fn lookup_overlapping_suffix() {
    let mut out = vec![];
    let mut pl = PromptLookup::new(&[7, 8, 7, 8, 7, 8]).with_cycles(true);
    assert!(pl.propose(5, 2, &mut out));
    assert_eq!(out, [7, 8, 7, 8, 7]);
    for _ in 0..3 {
        pl.record_outcome(0);
    }
    assert!(!pl.propose(5, 2, &mut out));
    assert!(out.is_empty());
    assert!(PromptLookup::new(&[4; 5]).with_cycles(true).propose(15, 2, &mut out));
    assert_eq!(out, [4; 15]);
    assert!(!PromptLookup::new(&[1, 2, 3, 3, 3]).with_cycles(true).propose(5, 2, &mut out));
}

#[test]
fn lookup_prefers_long_spans_when_verification_is_expensive() {
    let mut out = Vec::new();
    let mut pl = PromptLookup::new(&[1, 2, 3, 4, 5, 6, 7, 8, 3, 4, 5, 6]).with_long_matches(true);
    assert!(!pl.propose(5, 2, &mut out));
    for t in 1..=6 {
        pl.push(t);
    }
    assert!(pl.propose(5, 2, &mut out));
    assert_eq!(&out[..2], &[7, 8]);
}
