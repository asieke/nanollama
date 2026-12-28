//! Zero-dependency GGUF tokenizer supporting both:
//! - Byte-level BPE (`gpt2`: Llama 3/3.2, Qwen2/2.5/3, SmolLM/SmolLM2)
//! - SentencePiece BPE (`llama`: Llama 1/2, Mistral, TinyLlama, Gemma, Phi-3)
//!
//! Includes a streaming UTF-8 byte decoder and automatic chat template formatting.

use crate::gguf::GgufFile;
use crate::json::{push_json_str, JsonValue};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    SentencePiece,
    ByteBpe,
    Gemma4Bpe,
    TekkenV15,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    ChatML,
    Llama3,
    Gemma,
    Gemma4,
    Phi3,
    Llama2,
    Inkling2,
    Glimmer,
    Mistral5,
}

#[derive(Debug, Clone)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone)]
pub struct ChatToolSpec {
    pub tool_type: String,
    pub name: String,
    pub description: String,
    pub parameters: JsonValue,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub name: Option<String>,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn simple(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            name: None,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ChatFormatOptions<'a> {
    pub tools: &'a [ChatToolSpec],
    pub reasoning_effort: Option<&'a str>,
    /// For Inkling2: when `false`, leaves the assistant header open so the model can emit
    /// `<|message_model|><|content_thinking|>`, `<|content_text|>`, or `<|content_invoke_tool_json|>`.
    pub open_assistant_turn: bool,
}

#[derive(Debug, Clone)]
pub struct FormattedChat {
    pub prompt: String,
    /// Byte offset right after the system+tools prefix turn (0 if none).
    pub sys_prefix_bytes: usize,
    /// Byte offset right before the final assistant generation suffix (0 if none).
    pub turn_prefix_bytes: usize,
}

#[allow(dead_code)]
pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    /// `(left_id, right_id) -> (rank, merged_id)` for fast allocation-free GPT-2 BPE.
    bpe_merges: HashMap<(u32, u32), (u32, u32)>,
    /// Sorted longest-first special/control token literals.
    special_tokens: Vec<(String, u32)>,
    byte_ids: [Option<u32>; 256],
    char_to_byte: HashMap<char, u8>,
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub stop_ids: Vec<u32>,
    pub add_bos: bool,
    pub add_space_prefix: bool,
    pub max_digit_chunk: usize,
    pub attach_non_alnum_prefix: bool,
    pub chat_format: ChatFormat,
    pub chat_template_raw: Option<String>,
    /// Dense `qwen35` GGUF (Qwen3.8-27B, Sophon-Realtime v2 DuplexJev) whose embedded template is the
    /// Qwen3.5-family "Reasoning effort is set to xhigh. Please think carefully..." Jinja: rendered
    /// byte-exactly by `format_qwen35_native` instead of the qwen4exp short-effort layout.
    pub qwen35_native: bool,
    pub tekken_pre: bool,
    tekken: Option<Box<crate::tekken::TekkenV15>>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let model_type = gguf.meta_str("tokenizer.ggml.model").unwrap_or("llama");
        let kind = match model_type {
            "gpt2" | "bpe" => TokenizerKind::ByteBpe,
            "gemma4" => TokenizerKind::Gemma4Bpe,
            _ => TokenizerKind::SentencePiece,
        };

        let vocab = gguf
            .meta_string_array("tokenizer.ggml.tokens")
            .ok_or("missing 'tokenizer.ggml.tokens' in GGUF metadata")?;
        let vocab_len = vocab.len();
        let scores = gguf
            .meta_f32_array("tokenizer.ggml.scores")
            .unwrap_or_else(|| vec![0.0f32; vocab_len]);
        let token_types = gguf
            .meta_i32_array("tokenizer.ggml.token_type")
            .unwrap_or_else(|| vec![1i32; vocab_len]);

        let mut token_to_id = HashMap::with_capacity(vocab_len);
        let mut special_tokens = Vec::new();
        for (idx, tok) in vocab.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            let tt = token_types.get(idx).copied().unwrap_or(1);
            if (tt == 3 || tt == 4) && tok.len() >= 2 {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Sort longest special token first for greedy prefix matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut bpe_merges = HashMap::new();
        if kind == TokenizerKind::ByteBpe || kind == TokenizerKind::Gemma4Bpe {
            if let Some(merges) = gguf.meta_string_array("tokenizer.ggml.merges") {
                bpe_merges.reserve(merges.len());
                let mut joined = String::with_capacity(64);
                for (rank, line) in merges.into_iter().enumerate() {
                    if let Some((a, b)) = line.split_once(' ') {
                        if let (Some(&ia), Some(&ib)) = (token_to_id.get(a), token_to_id.get(b)) {
                            joined.clear();
                            joined.push_str(a);
                            joined.push_str(b);
                            if let Some(&im) = token_to_id.get(&joined) {
                                bpe_merges.insert((ia, ib), (rank as u32, im));
                            }
                        }
                    }
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let byte_ids = byte_to_char.map(|ch| {
            let mut buf = [0; 4];
            token_to_id.get(&*ch.encode_utf8(&mut buf)).copied()
        });

        let bos_id = gguf.meta_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        let eos_id = gguf
            .meta_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32)
            .unwrap_or(2);

        let arch = gguf.architecture();
        let pre = gguf.meta_str("tokenizer.ggml.pre").unwrap_or("");
        let add_bos = if kind == TokenizerKind::Gemma4Bpe {
            true
        } else {
            gguf.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or_else(|| {
                match arch {
                    "qwen2" | "qwen3" | "qwen35" | "qwen35moe" | "qwen3next" | "qwen4exp" => false,
                    "lfm2" | "lfm2moe" => true,
                    _ => kind == TokenizerKind::SentencePiece || token_to_id.contains_key("<|begin_of_text|>"),
                }
            })
        };
        let add_space_prefix = gguf
            .meta_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(kind == TokenizerKind::SentencePiece);

        let tekken_pre = matches!(pre, "tekken" | "pixtral");
        let max_digit_chunk = if tekken_pre
            || pre.contains("qwen")
            || arch == "qwen2"
            || arch == "qwen3"
            || arch == "qwen35"
            || arch == "qwen35moe"
            || arch == "qwen3next"
            || arch == "qwen4exp"
        {
            1
        } else {
            3
        };
        let attach_non_alnum_prefix = tekken_pre
            || pre.contains("qwen")
            || pre == "lfm2"
            || pre == "minicpm5"
            || pre.contains("llama-bpe")
            || pre.contains("llama3")
            || matches!(
                arch,
                "qwen2"
                    | "qwen3"
                    | "qwen35"
                    | "qwen35moe"
                    | "qwen3next"
                    | "qwen4exp"
                    | "lfm2"
                    | "lfm2moe"
                    | "minicpm5_moe"
            );

        // Collect all end-of-turn / EOS stop token IDs
        let mut stop_ids = vec![eos_id];
        if let Some(eot) = gguf.meta_u64("tokenizer.ggml.eot_token_id") {
            let id = eot as u32;
            if !stop_ids.contains(&id) {
                stop_ids.push(id);
            }
        }
        for lit in [
            "<|eot_id|>",
            "<|im_end|>",
            "<|end|>",
            "<end_of_turn>",
            "<turn|>",
            "<eos>",
            "<|endoftext|>",
            "<|content_model_end_sampling|>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(lit) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }

        if arch == "muse-glimmer" {
            stop_ids.clear();
            stop_ids.push(eos_id);
            if let Some(id) = gguf.meta_u64("tokenizer.ggml.eot_token_id").map(|v| v as u32)
                .or_else(|| token_to_id.get("<|eot|>").copied())
            {
                stop_ids.push(id);
            }
        }

        let chat_template_raw = gguf
            .meta_str("tokenizer.chat_template")
            .map(|s| s.to_string());
        let chat_format = detect_chat_format(&token_to_id, chat_template_raw.as_deref(), arch);
        let qwen35_native = arch == "qwen35"
            && chat_format == ChatFormat::ChatML
            && chat_template_raw
                .as_deref()
                .is_some_and(|t| t.contains(QWEN35_XHIGH_INSTR) && t.contains("<function="));

        Ok(Self {
            kind,
            vocab,
            token_to_id,
            scores,
            token_types,
            bpe_merges,
            special_tokens,
            byte_ids,
            char_to_byte,
            bos_id,
            eos_id,
            stop_ids,
            add_bos,
            add_space_prefix,
            max_digit_chunk,
            attach_non_alnum_prefix,
            chat_format,
            chat_template_raw,
            qwen35_native,
            tekken_pre,
            tekken: None,
        })
    }

    /// Load Mistral Tekken v15 (`n4-v6`) tokenizer directly from `tekken.json`.
    pub fn from_tekken_json(path: &std::path::Path) -> Result<Self, String> {
        let tk = crate::tekken::TekkenV15::from_file(path)?;
        let vocab_size = tk.vocab_size;
        let num_special = tk.num_special_tokens;

        let mut vocab = vec![String::new(); vocab_size];
        let mut token_to_id = HashMap::with_capacity(num_special * 2);
        let mut token_types = vec![1i32; vocab_size];
        let mut special_tokens: Vec<(String, u32)> = Vec::new();

        for st in &tk.special_tokens {
            let id = st.rank as usize;
            if id < vocab_size {
                vocab[id] = st.token_str.clone();
                token_types[id] = if st.is_control { 3 } else { 4 };
                token_to_id.insert(st.token_str.clone(), st.rank);
                if !st.token_str.is_empty() && !st.token_str.starts_with("<SPECIAL_") {
                    special_tokens.push((st.token_str.clone(), st.rank));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let bos_id = token_to_id.get("<s>").copied().or(Some(1));
        let eos_id = token_to_id.get("</s>").copied().unwrap_or(2);
        let stop_ids = vec![eos_id];

        Ok(Self {
            kind: TokenizerKind::TekkenV15,
            vocab,
            token_to_id,
            scores: Vec::new(),
            token_types,
            bpe_merges: HashMap::new(),
            special_tokens,
            byte_ids: [None; 256],
            char_to_byte: HashMap::new(),
            bos_id,
            eos_id,
            stop_ids,
            add_bos: true,
            add_space_prefix: false,
            max_digit_chunk: 3,
            attach_non_alnum_prefix: true,
            chat_format: ChatFormat::Mistral5,
            chat_template_raw: None,
            qwen35_native: false,
            tekken_pre: true,
            tekken: Some(Box::new(tk)),
        })
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }

    pub fn is_control_token(&self, id: u32) -> bool {
        self.token_types.get(id as usize).copied().unwrap_or(1) == 3
    }

    /// Encode text into token IDs (splitting around special tokens cleanly).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.encode_segment(text, add_bos, true)
    }

    /// Encode raw text without BOS and without matching control/special tokens.
    pub fn encode_plain_no_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if !text.is_empty() {
            self.encode_plain(text, false, &mut out);
        }
        out
    }

    /// Encode untrusted text matching Hugging Face `apply_chat_template(..., sanitize_control_tokens=True)`:
    /// splits around any literal control/special token so it is encoded as plain text rather than
    /// emitting a special token ID or merging across its boundaries.
    pub fn encode_sanitized_no_special(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if text.is_empty() {
            return out;
        }
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched_len: Option<usize> = None;
            let first = rest.as_bytes()[0];
            if matches!(first, b'<' | b'[' | b'|') {
                for (tok_str, _) in &self.special_tokens {
                    if rest.starts_with(tok_str.as_str()) {
                        matched_len = Some(tok_str.len());
                        break;
                    }
                }
            }
            if let Some(mlen) = matched_len {
                if pos > plain_start {
                    self.encode_plain(&text[plain_start..pos], false, &mut out);
                }
                self.encode_plain(&text[pos..pos + mlen], false, &mut out);
                pos += mlen;
                plain_start = pos;
            } else {
                let ch_len = rest.chars().next().map(char::len_utf8).unwrap_or(1);
                pos += ch_len;
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], false, &mut out);
        }
        out
    }

    /// Encode a text segment, explicitly controlling whether SentencePiece may prepend `▁`.
    pub fn encode_segment(&self, text: &str, add_bos: bool, first_plain: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if add_bos && self.add_bos {
            if let Some(bos) = self.bos_id {
                // Avoid duplicating BOS if the prompt already begins with the BOS literal
                let bos_str = self.vocab.get(bos as usize).map(String::as_str).unwrap_or("");
                if bos_str.is_empty() || !text.starts_with(bos_str) {
                    out.push(bos);
                }
            }
        }

        if text.is_empty() {
            return out;
        }

        // Split around special tokens (e.g. <|im_start|>, <|eot_id|>, <s>)
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        let mut is_first_plain = first_plain;

        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            // Quick pre-filter: special tokens nearly always begin with '<', '[', or '|'
            let first = rest.as_bytes()[0];
            if matches!(first, b'<' | b'[' | b'|') {
                for (tok_str, tok_id) in &self.special_tokens {
                    if rest.starts_with(tok_str.as_str()) {
                        matched = Some((tok_str.len(), *tok_id));
                        break;
                    }
                }
            }

            if let Some((mlen, mid)) = matched {
                if pos > plain_start {
                    self.encode_plain(&text[plain_start..pos], is_first_plain, &mut out);
                }
                out.push(mid);
                pos += mlen;
                plain_start = pos;
                is_first_plain = false;
            } else {
                let ch_len = rest.chars().next().map(char::len_utf8).unwrap_or(1);
                pos += ch_len;
            }
        }

        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], is_first_plain, &mut out);
        }

        out
    }

    fn encode_plain(&self, text: &str, first_segment: bool, out: &mut Vec<u32>) {
        match self.kind {
            TokenizerKind::SentencePiece => {
                self.encode_sentencepiece(text, first_segment, out);
            }
            TokenizerKind::ByteBpe => {
                self.encode_byte_bpe(text, out);
            }
            TokenizerKind::Gemma4Bpe => {
                self.encode_gemma4_bpe(text, out);
            }
            TokenizerKind::TekkenV15 => {
                if let Some(ref tk) = self.tekken {
                    tk.encode_plain(text, out);
                }
            }
        }
    }

    fn merge_bpe(&self, ids: &mut Vec<u32>) {
        // Tiny GPT-2 pieces are cheaper to scan directly.
        if ids.len() >= 24 {
            self.merge_long_bpe(ids);
            return;
        }
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pos = None;
            let mut best_merged = 0u32;

            for i in 0..ids.len() - 1 {
                if let Some(&(rank, merged_id)) = self.bpe_merges.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = Some(i);
                        best_merged = merged_id;
                    }
                }
            }

            if let Some(pos) = best_pos {
                ids[pos] = best_merged;
                ids.remove(pos + 1);
            } else {
                break;
            }
        }
    }

    fn merge_long_bpe(&self, ids: &mut Vec<u32>) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        // Keep stable positions for leftmost tie-breaking. Only the two edges
        // touching a merged pair can acquire a new rank.
        let n = ids.len();
        let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut heap = BinaryHeap::with_capacity(n);
        let candidate = |ids: &[u32], i: usize, j: usize| {
            let pair = (ids[i], ids[j]);
            let &(rank, merged) = self.bpe_merges.get(&pair)?;
            Some(Reverse((rank, i, j, pair, merged)))
        };
        for i in 0..n - 1 {
            if let Some(edge) = candidate(ids, i, i + 1) {
                heap.push(edge);
            }
        }
        while let Some(Reverse((_, i, j, pair, merged))) = heap.pop() {
            if next[i] != j || (ids[i], ids[j]) != pair {
                continue; // stale edge
            }
            ids[i] = merged;
            let right = next[j];
            next[i] = right;
            next[j] = n;
            if right < n {
                prev[right] = i;
                if let Some(edge) = candidate(ids, i, right) {
                    heap.push(edge);
                }
            }
            if prev[i] < n {
                if let Some(edge) = candidate(ids, prev[i], i) {
                    heap.push(edge);
                }
            }
        }
        let mut i = 0;
        let mut len = 0;
        while i < n {
            ids[len] = ids[i];
            len += 1;
            i = next[i];
        }
        ids.truncate(len);
    }

    fn encode_gemma4_bpe(&self, text: &str, out: &mut Vec<u32>) {
        // Gemma 4 uses SPM-style BPE: spaces -> '▁' (U+2581), split only on newline runs [^\n]+|[\n]+,
        // raw UTF-8 chars (not GPT-2 byte map), merged by bpe_merges ranks.
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut ids: Vec<u32> = Vec::with_capacity(64);
        let mut char_buf = [0u8; 4];

        while pos < bytes.len() {
            let is_nl = bytes[pos] == b'\n';
            let start = pos;
            while pos < bytes.len() && (bytes[pos] == b'\n') == is_nl {
                pos += 1;
            }
            let chunk = &text[start..pos];

            if is_nl {
                if let Some(&id) = self.token_to_id.get(chunk) {
                    out.push(id);
                    continue;
                }
            }

            ids.clear();
            for ch in chunk.chars() {
                let mapped = if ch == ' ' { '▁' } else { ch };
                let s = mapped.encode_utf8(&mut char_buf);
                if let Some(&id) = self.token_to_id.get(s) {
                    ids.push(id);
                } else {
                    for &b in s.as_bytes() {
                        let key = format!("<0x{b:02X}>");
                        if let Some(&id) = self.token_to_id.get(&key) {
                            ids.push(id);
                        }
                    }
                }
            }

            self.merge_bpe(&mut ids);
            out.extend_from_slice(&ids);
        }
    }

    fn encode_sentencepiece(&self, text: &str, first_segment: bool, out: &mut Vec<u32>) {
        let mut normalized = String::with_capacity(text.len() + 8);
        if self.add_space_prefix && first_segment && !text.starts_with(' ') {
            normalized.push('▁');
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('▁');
            } else {
                normalized.push(ch);
            }
        }

        let mut tokens: Vec<u32> = Vec::with_capacity(normalized.len());
        let mut char_buf = [0u8; 4];
        for ch in normalized.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                tokens.push(id);
            } else {
                // Byte fallback `<0xXX>`
                for &b in s.as_bytes() {
                    let key = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&key) {
                        tokens.push(id);
                    }
                }
            }
        }

        // Greedy BPE merge by highest SentencePiece score
        let mut merged = String::with_capacity(64);
        loop {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = None;
            let mut best_id = 0u32;

            for i in 0..tokens.len().saturating_sub(1) {
                merged.clear();
                merged.push_str(&self.vocab[tokens[i] as usize]);
                merged.push_str(&self.vocab[tokens[i + 1] as usize]);
                if let Some(&id) = self.token_to_id.get(&merged) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if sc > best_score {
                        best_score = sc;
                        best_idx = Some(i);
                        best_id = id;
                    }
                }
            }

            if let Some(idx) = best_idx {
                tokens[idx] = best_id;
                tokens.remove(idx + 1);
            } else {
                break;
            }
        }

        out.extend_from_slice(&tokens);
    }

    fn encode_byte_bpe(&self, text: &str, out: &mut Vec<u32>) {
        let mut ids: Vec<u32> = Vec::with_capacity(32);
        let glimmer = self.chat_format == ChatFormat::Glimmer;
        let pieces = if glimmer {
            split_case_bpe::<true>(text)
        } else if self.tekken_pre {
            split_tekken_pretokens(text)
        } else {
            split_bpe_pretokens(text, self.max_digit_chunk, self.attach_non_alnum_prefix)
        };
        let mut encoded = String::new();
        for piece in pieces {
            ids.clear();
            for &b in piece.as_bytes() {
                if let Some(id) = self.byte_ids[b as usize] {
                    ids.push(id);
                }
            }

            // inkling2 uses o200k pre-tokens with ignore_merges. Prefer
            // a complete vocabulary entry before falling back to BPE.
            if glimmer && ids.len() > 1 {
                encoded.clear();
                for &id in &ids {
                    encoded.push_str(&self.vocab[id as usize]);
                }
                if let Some(id) = self.token_id(&encoded) {
                    out.push(id);
                    continue;
                }
            }
            self.merge_bpe(&mut ids);
            out.extend_from_slice(&ids);
        }
    }

    /// Decode a single token ID into raw UTF-8 bytes, including literal control token strings.
    pub fn decode_token_raw_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let idx = id as usize;
        if idx >= self.vocab.len() {
            return;
        }
        if self.is_control_token(id) {
            out.extend_from_slice(self.vocab[idx].as_bytes());
        } else {
            self.decode_token_bytes(id, out);
        }
    }

    /// Decode a single token ID into raw UTF-8 bytes (skipping control tokens).
    pub fn decode_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let idx = id as usize;
        if idx >= self.vocab.len() || self.is_control_token(id) {
            return;
        }
        let piece = &self.vocab[idx];
        match self.kind {
            TokenizerKind::SentencePiece | TokenizerKind::Gemma4Bpe => {
                if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                    if let Ok(byte) = u8::from_str_radix(&piece[3..5], 16) {
                        out.push(byte);
                        return;
                    }
                }
                for ch in piece.chars() {
                    if ch == '▁' {
                        out.push(b' ');
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
            TokenizerKind::ByteBpe => {
                for ch in piece.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        out.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
            TokenizerKind::TekkenV15 => {
                if let Some(ref tk) = self.tekken {
                    tk.decode_token_bytes(id, out);
                }
            }
        }
    }

    pub fn token_id(&self, lit: &str) -> Option<u32> {
        self.token_to_id.get(lit).copied()
    }

    pub fn format_glimmer(
        &self, messages: &[ChatMessage], opts: &ChatFormatOptions<'_>, request: Option<&JsonValue>,
    ) -> FormattedChat {
        let bos = self.bos_id.and_then(|id| self.vocab.get(id as usize))
            .map(String::as_str).unwrap_or("<|begin_of_text|>");
        crate::glimmer::chat::render(bos, messages, opts, request)
    }

    /// Format multi-turn chat messages using the model's native chat template.
    pub fn format_chat(&self, messages: &[ChatMessage]) -> String {
        let opts = ChatFormatOptions {
            tools: &[],
            reasoning_effort: (self.chat_format != ChatFormat::Glimmer).then_some("none"),
            open_assistant_turn: true,
        };
        self.format_chat_with_options(messages, &opts)
    }

    /// Format multi-turn chat messages with optional tool declarations and reasoning effort.
    pub fn format_chat_with_options(
        &self,
        messages: &[ChatMessage],
        opts: &ChatFormatOptions<'_>,
    ) -> String {
        self.format_chat_with_boundaries(messages, opts).prompt
    }

    /// Format multi-turn chat messages and return exact byte offsets of the system+tools boundary
    /// and pre-assistant turn boundary for zero-recompute recurrent/SWA GPU checkpointing.
    pub fn format_chat_with_boundaries(
        &self,
        messages: &[ChatMessage],
        opts: &ChatFormatOptions<'_>,
    ) -> FormattedChat {
        let mut out = String::with_capacity(512);
        let mut sys_prefix_bytes = 0usize;
        let mut turn_prefix_bytes = 0usize;
        if self.qwen35_native && self.chat_format == ChatFormat::ChatML {
            return format_qwen35_native(messages, opts);
        }
        match self.chat_format {
            ChatFormat::ChatML => {
                let tmpl = self.chat_template_raw.as_deref().unwrap_or("");
                let qwen4_tmpl = tmpl.contains("Reasoning effort is set to ");
                let xml_tools = tmpl.contains("<function=");
                let lfm_tools = tmpl.contains("<|tool_call_start|>");
                let minicpm5_tools = tmpl.contains("<function name=");
                if qwen4_tmpl {
                    let effort = match opts.reasoning_effort {
                        Some("xhigh") => "xhigh",
                        Some("low") => "low",
                        Some("off") | Some("none") => "off",
                        _ => "high",
                    };
                    out.push_str("<|im_start|>system\nReasoning effort is set to ");
                    out.push_str(effort);
                    out.push('.');
                    if !opts.tools.is_empty() {
                        out.push_str(
                            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                        );
                        for t in opts.tools {
                            let fn_obj = JsonValue::Object(vec![
                                ("name".into(), JsonValue::Str(t.name.clone())),
                                ("description".into(), JsonValue::Str(t.description.clone())),
                                ("parameters".into(), t.parameters.clone()),
                            ]);
                            let tool_obj = JsonValue::Object(vec![
                                ("type".into(), JsonValue::Str(t.tool_type.clone())),
                                ("function".into(), fn_obj),
                            ]);
                            tool_obj.write_json_spaced(&mut out, false);
                            out.push('\n');
                        }
                        out.push_str(
                            "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
                             <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
                        );
                    }
                    out.push_str("<|im_end|>\n");
                    sys_prefix_bytes = out.len();

                    for (mi, msg) in messages.iter().enumerate() {
                        let role = if msg.role == "developer" {
                            "system"
                        } else {
                            msg.role.as_str()
                        };
                        match role {
                            "system" | "user" => {
                                out.push_str("<|im_start|>");
                                out.push_str(role);
                                out.push('\n');
                                out.push_str(&msg.content);
                                out.push_str("<|im_end|>\n");
                                if mi == 0 && role == "system" {
                                    sys_prefix_bytes = out.len();
                                }
                            }
                            "tool" => {
                                out.push_str("<|im_start|>tool\n");
                                out.push_str(&msg.content);
                                out.push_str("\n<|im_end|>\n");
                            }
                            "assistant" => {
                                out.push_str("<|im_start|>assistant\n");
                                let rc = msg
                                    .reasoning_content
                                    .as_deref()
                                    .unwrap_or("")
                                    .trim();
                                let content = msg.content.trim();
                                if rc.is_empty() && content.starts_with("<think>") {
                                    out.push_str(content);
                                } else {
                                    out.push_str("<think>");
                                    out.push_str(rc);
                                    out.push_str("</think>");
                                    out.push_str(content);
                                }
                                for tc in &msg.tool_calls {
                                    out.push_str("<tool_call>\n<function=");
                                    out.push_str(&tc.name);
                                    out.push_str(">\n");
                                    if let Ok(JsonValue::Object(pairs)) = JsonValue::parse(&tc.arguments_json) {
                                        for (k, v) in pairs {
                                            out.push_str("<parameter=");
                                            out.push_str(&k);
                                            out.push_str(">\n");
                                            match v {
                                                JsonValue::Str(s) => out.push_str(&s),
                                                other => other.write_json(&mut out, false),
                                            }
                                            out.push_str("\n</parameter>\n");
                                        }
                                    }
                                    out.push_str("</function>\n</tool_call>");
                                }
                                out.push_str("<|im_end|>\n");
                            }
                            _ => {
                                out.push_str("<|im_start|>");
                                out.push_str(role);
                                out.push('\n');
                                out.push_str(&msg.content);
                                out.push_str("<|im_end|>\n");
                            }
                        }
                    }
                    turn_prefix_bytes = out.len();
                    out.push_str("<|im_start|>assistant\n<think>");
                    if effort == "off" {
                        out.push_str("</think>");
                    }
                } else {
                let first_is_sys = messages
                    .first()
                    .is_some_and(|m| m.role == "system" || m.role == "developer");
                let mut start_idx = 0usize;
                if !opts.tools.is_empty() {
                    out.push_str("<|im_start|>system\n");
                    if first_is_sys {
                        out.push_str(&messages[0].content);
                        out.push_str(if lfm_tools { "\n" } else { "\n\n" });
                        start_idx = 1;
                    }
                    if lfm_tools {
                        let has_tls = self.token_to_id.contains_key("<|tool_list_start|>")
                            && self.token_to_id.contains_key("<|tool_list_end|>");
                        if has_tls {
                            out.push_str("List of tools: <|tool_list_start|>[");
                        } else {
                            out.push_str("List of tools: [");
                        }
                        for (ti, t) in opts.tools.iter().enumerate() {
                            if ti > 0 {
                                out.push_str(", ");
                            }
                            let fn_obj = JsonValue::Object(vec![
                                ("name".into(), JsonValue::Str(t.name.clone())),
                                ("description".into(), JsonValue::Str(t.description.clone())),
                                ("parameters".into(), t.parameters.clone()),
                            ]);
                            let tool_obj = JsonValue::Object(vec![
                                ("type".into(), JsonValue::Str(t.tool_type.clone())),
                                ("function".into(), fn_obj),
                            ]);
                            tool_obj.write_json_spaced(&mut out, false);
                        }
                        if has_tls {
                            out.push_str("]<|tool_list_end|>\nTo call a tool, respond with <|tool_call_start|>[tool_name(param='value')]<|tool_call_end|>.<|im_end|>\n");
                        } else {
                            out.push_str("]\nTo call a tool, respond with <|tool_call_start|>[tool_name(param='value')]<|tool_call_end|>.<|im_end|>\n");
                        }
                    } else if xml_tools {
                        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
                        for t in opts.tools {
                            out.push_str("\n<function>\n<name>");
                            out.push_str(&t.name);
                            out.push_str("</name>");
                            if !t.description.is_empty() {
                                out.push_str("\n<description>");
                                out.push_str(t.description.trim());
                                out.push_str("</description>");
                            }
                            out.push_str("\n<parameters>");
                            if let Some(JsonValue::Object(props)) = t.parameters.get("properties") {
                                for (pname, pval) in props {
                                    out.push_str("\n<parameter>\n<name>");
                                    out.push_str(pname);
                                    out.push_str("</name>");
                                    if let Some(pty) = pval.get_str("type") {
                                        out.push_str("\n<type>");
                                        out.push_str(pty);
                                        out.push_str("</type>");
                                    }
                                    if let Some(pdesc) = pval.get_str("description") {
                                        out.push_str("\n<description>");
                                        out.push_str(pdesc.trim());
                                        out.push_str("</description>");
                                    }
                                    // Render extra JSON schema keys (e.g. `items`, `enum`, `properties`, `default`)
                                    // matching Qwen3-Coder-Next's `render_extra_keys` Jinja macro!
                                    if let JsonValue::Object(pfields) = pval {
                                        for (fk, fv) in pfields {
                                            if matches!(fk.as_str(), "name" | "type" | "description") {
                                                continue;
                                            }
                                            out.push_str("\n<");
                                            out.push_str(fk);
                                            out.push('>');
                                            match fv {
                                                JsonValue::Str(s) => out.push_str(s),
                                                other => other.write_json(&mut out, false),
                                            }
                                            out.push_str("</");
                                            out.push_str(fk);
                                            out.push('>');
                                        }
                                    }
                                    out.push_str("\n</parameter>");
                                }
                            }
                            if let JsonValue::Object(param_fields) = &t.parameters {
                                for (fk, fv) in param_fields {
                                    if matches!(fk.as_str(), "type" | "properties") {
                                        continue;
                                    }
                                    out.push_str("\n<");
                                    out.push_str(fk);
                                    out.push('>');
                                    match fv {
                                        JsonValue::Str(s) => out.push_str(s),
                                        other => other.write_json(&mut out, false),
                                    }
                                    out.push_str("</");
                                    out.push_str(fk);
                                    out.push('>');
                                }
                            }
                            out.push_str("\n</parameters>\n</function>");
                        }
                        out.push_str(
                            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
                             <tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
                             <parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n\
                             </function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
                             - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
                             - Required parameters MUST be specified\n\
                             - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
                             - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
                             </IMPORTANT><|im_end|>\n",
                        );
                    } else if minicpm5_tools {
                        out.push_str(
                            "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>",
                        );
                        for t in opts.tools {
                            out.push('\n');
                            let fn_obj = JsonValue::Object(vec![
                                ("name".into(), JsonValue::Str(t.name.clone())),
                                ("description".into(), JsonValue::Str(t.description.clone())),
                                ("parameters".into(), t.parameters.clone()),
                            ]);
                            let tool_obj = JsonValue::Object(vec![
                                ("type".into(), JsonValue::Str(t.tool_type.clone())),
                                ("function".into(), fn_obj),
                            ]);
                            tool_obj.write_json(&mut out, false);
                        }
                        out.push_str(
                            "\n</tools>\n\nTool usage guidelines:\n\
                             - You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n\
                             - When calling a function, return an XML object within <function ... </function> using:\n\
                             <function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n\
                             - param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param><|im_end|>\n",
                        );
                    } else {
                        out.push_str(
                            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                             You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
                        );
                        for t in opts.tools {
                            out.push('\n');
                            let fn_obj = JsonValue::Object(vec![
                                ("name".into(), JsonValue::Str(t.name.clone())),
                                ("description".into(), JsonValue::Str(t.description.clone())),
                                ("parameters".into(), t.parameters.clone()),
                            ]);
                            let tool_obj = JsonValue::Object(vec![
                                ("type".into(), JsonValue::Str(t.tool_type.clone())),
                                ("function".into(), fn_obj),
                            ]);
                            tool_obj.write_json(&mut out, false);
                        }
                        out.push_str(
                            "\n</tools>\n\nFor each function call, return a json object with function name and \
                             arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
                             {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n",
                        );
                    }
                    sys_prefix_bytes = out.len();
                } else if first_is_sys {
                    out.push_str("<|im_start|>system\n");
                    out.push_str(&messages[0].content);
                    out.push_str("<|im_end|>\n");
                    start_idx = 1;
                    sys_prefix_bytes = out.len();
                }

                let mut i = start_idx;
                while i < messages.len() {
                    let msg = &messages[i];
                    let role = if msg.role == "developer" {
                        "system"
                    } else {
                        msg.role.as_str()
                    };
                    if role == "tool" {
                        if lfm_tools {
                            out.push_str("<|im_start|>tool\n");
                            out.push_str(&msg.content);
                            out.push_str("<|im_end|>\n");
                            i += 1;
                            continue;
                        }
                        out.push_str("<|im_start|>user");
                        while i < messages.len() && messages[i].role == "tool" {
                            out.push_str("\n<tool_response>\n");
                            out.push_str(&messages[i].content);
                            out.push_str("\n</tool_response>");
                            i += 1;
                        }
                        out.push_str("<|im_end|>\n");
                        continue;
                    }
                    if role == "assistant" {
                        out.push_str("<|im_start|>assistant\n");
                        let has_rc = msg
                            .reasoning_content
                            .as_deref()
                            .is_some_and(|s| !s.is_empty());
                        if has_rc {
                            if lfm_tools {
                                out.push_str("<think>");
                                out.push_str(msg.reasoning_content.as_deref().unwrap_or(""));
                                out.push_str("</think>");
                            } else {
                                out.push_str("<think>\n");
                                let rc = msg.reasoning_content.as_deref().unwrap_or("");
                                out.push_str(if minicpm5_tools { rc.trim_matches('\n') } else { rc });
                                out.push_str("\n</think>\n\n");
                            }
                        } else if minicpm5_tools
                            && !msg.content.contains("<think>")
                            && !msg.content.contains("</think>")
                        {
                            out.push_str("<think>\n\n</think>\n\n");
                        }
                        let msg_content = if minicpm5_tools {
                            msg.content.trim_start_matches('\n')
                        } else {
                            msg.content.as_str()
                        };
                        out.push_str(msg_content);
                        if lfm_tools && !msg.tool_calls.is_empty() {
                            out.push_str("<|tool_call_start|>[");
                            for (tidx, tc) in msg.tool_calls.iter().enumerate() {
                                if tidx > 0 {
                                    out.push_str(", ");
                                }
                                out.push_str(&tc.name);
                                out.push('(');
                                if let Ok(JsonValue::Object(pairs)) = JsonValue::parse(&tc.arguments_json) {
                                    for (ai, (k, v)) in pairs.iter().enumerate() {
                                        if ai > 0 {
                                            out.push_str(", ");
                                        }
                                        out.push_str(k);
                                        out.push('=');
                                        match v {
                                            JsonValue::Str(s) => {
                                                out.push('\'');
                                                for ch in s.chars() {
                                                    match ch {
                                                        '\\' => out.push_str("\\\\"),
                                                        '\'' => out.push_str("\\'"),
                                                        '\n' => out.push_str("\\n"),
                                                        '\r' => out.push_str("\\r"),
                                                        '\t' => out.push_str("\\t"),
                                                        c => out.push(c),
                                                    }
                                                }
                                                out.push('\'');
                                            }
                                            other => other.write_json(&mut out, false),
                                        }
                                    }
                                }
                                out.push(')');
                            }
                            out.push_str("]<|tool_call_end|>");
                        } else if minicpm5_tools {
                            for (tidx, tc) in msg.tool_calls.iter().enumerate() {
                                if (tidx == 0 && !msg_content.is_empty()) || tidx > 0 {
                                    out.push('\n');
                                }
                                out.push_str("<function name=\"");
                                out.push_str(&tc.name);
                                out.push_str("\">");
                                if let Ok(JsonValue::Object(pairs)) = JsonValue::parse(&tc.arguments_json) {
                                    for (k, v) in pairs {
                                        let val_str = match v {
                                            JsonValue::Str(s) => s,
                                            other => other.to_canonical_json(false),
                                        };
                                        out.push_str("<param name=\"");
                                        out.push_str(&k);
                                        out.push_str("\">");
                                        if val_str.contains('<') || val_str.contains('&') || val_str.contains('\n') {
                                            out.push_str("<![CDATA[");
                                            out.push_str(&val_str.replace("]]>", "]]]]><![CDATA[>"));
                                            out.push_str("]]>");
                                        } else {
                                            out.push_str(&val_str);
                                        }
                                        out.push_str("</param>");
                                    }
                                }
                                out.push_str("</function>");
                            }
                        } else {
                            for (tidx, tc) in msg.tool_calls.iter().enumerate() {
                                if tidx > 0 || !msg.content.is_empty() || has_rc {
                                    out.push('\n');
                                }
                                if xml_tools {
                                    out.push_str("<tool_call>\n<function=");
                                    out.push_str(&tc.name);
                                    out.push_str(">\n");
                                    if let Ok(JsonValue::Object(pairs)) = JsonValue::parse(&tc.arguments_json) {
                                        for (k, v) in pairs {
                                            out.push_str("<parameter=");
                                            out.push_str(&k);
                                            out.push_str(">\n");
                                            match v {
                                                JsonValue::Str(s) => out.push_str(&s),
                                                other => other.write_json(&mut out, false),
                                            }
                                            out.push_str("\n</parameter>\n");
                                        }
                                    }
                                    out.push_str("</function>\n</tool_call>");
                                } else {
                                    out.push_str("<tool_call>\n{\"name\": ");
                                    push_json_str(&mut out, &tc.name);
                                    out.push_str(", \"arguments\": ");
                                    let parsed_args = JsonValue::parse(&tc.arguments_json)
                                        .ok()
                                        .unwrap_or_else(|| JsonValue::Object(Vec::new()));
                                    parsed_args.write_json(&mut out, false);
                                    out.push_str("}\n</tool_call>");
                                }
                            }
                        }
                        out.push_str("<|im_end|>\n");
                        i += 1;
                        continue;
                    }
                    out.push_str("<|im_start|>");
                    out.push_str(role);
                    out.push('\n');
                    out.push_str(&msg.content);
                    out.push_str("<|im_end|>\n");
                    i += 1;
                }
                turn_prefix_bytes = out.len();
                out.push_str("<|im_start|>assistant\n");
                let has_think = self.token_id("<think>").is_some() || tmpl.contains("<think>");
                let opens_think = tmpl.contains("'<think>\\n'") || tmpl.contains("\"<think>\\n\"");
                if has_think && matches!(opts.reasoning_effort, Some("none") | Some("off")) {
                    if lfm_tools {
                        out.push_str("<think></think>\n");
                    } else {
                        out.push_str("<think>\n\n</think>\n\n");
                    }
                } else if opens_think {
                    out.push_str("<think>\n");
                }
                }
            }
            ChatFormat::Llama3 => {
                out.push_str("<|begin_of_text|>");
                for (mi, msg) in messages.iter().enumerate() {
                    out.push_str("<|start_header_id|>");
                    out.push_str(&msg.role);
                    out.push_str("<|end_header_id|>\n\n");
                    out.push_str(&msg.content);
                    out.push_str("<|eot_id|>");
                    if mi == 0 && (msg.role == "system" || msg.role == "developer") {
                        sys_prefix_bytes = out.len();
                    }
                }
                turn_prefix_bytes = out.len();
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            ChatFormat::Gemma => {
                for msg in messages {
                    let role = if msg.role == "assistant" {
                        "model"
                    } else {
                        "user"
                    };
                    out.push_str("<start_of_turn>");
                    out.push_str(role);
                    out.push('\n');
                    out.push_str(&msg.content);
                    out.push_str("<end_of_turn>\n");
                }
                turn_prefix_bytes = out.len();
                out.push_str("<start_of_turn>model\n");
            }
            ChatFormat::Gemma4 => {
                let first_is_sys = messages
                    .first()
                    .is_some_and(|m| m.role == "system" || m.role == "developer");
                let mut start_idx = 0usize;
                let enable_think = !matches!(opts.reasoning_effort, Some("none") | Some("off"));
                if first_is_sys || !opts.tools.is_empty() || enable_think {
                    out.push_str("<|turn>system\n");
                    if enable_think {
                        out.push_str("<|think|>\n");
                    }
                    if first_is_sys {
                        out.push_str(messages[0].content.trim());
                        start_idx = 1;
                    }
                    if !opts.tools.is_empty() {
                        for t in opts.tools {
                            out.push_str("<|tool>declaration:");
                            out.push_str(&t.name);
                            out.push_str("{description:<|\"|>");
                            out.push_str(&t.description);
                            out.push_str("<|\"|>");
                            if matches!(t.parameters, JsonValue::Object(ref v) if !v.is_empty()) {
                                out.push_str(",parameters:");
                                write_gemma4_schema(&mut out, &t.parameters);
                            }
                            out.push_str("}<tool|>");
                        }
                    }
                    out.push_str("<turn|>\n");
                    sys_prefix_bytes = out.len();
                }
                let mut i = start_idx;
                let mut prev_was_tool_resp = false;
                while i < messages.len() {
                    let msg = &messages[i];
                    if msg.role == "tool" {
                        let tname = msg
                            .name
                            .as_deref()
                            .filter(|s| !s.is_empty())
                            .or_else(|| {
                                msg.tool_call_id
                                    .as_deref()
                                    .and_then(|cid| find_tool_name_for_call_id(messages, cid))
                            })
                            .unwrap_or("tool");
                        out.push_str("<|tool_response>response:");
                        out.push_str(tname);
                        out.push_str("{value:<|\"|>");
                        out.push_str(&msg.content);
                        out.push_str("<|\"|>}<tool_response|>");
                        prev_was_tool_resp = true;
                        i += 1;
                        continue;
                    }
                    let role = match msg.role.as_str() {
                        "assistant" | "model" => "model",
                        "system" | "developer" => "system",
                        _ => "user",
                    };
                    let continue_same_model_turn = prev_was_tool_resp && role == "model";
                    if prev_was_tool_resp {
                        if !continue_same_model_turn {
                            out.push_str("<turn|>\n");
                        }
                        prev_was_tool_resp = false;
                    }
                    if !continue_same_model_turn {
                        out.push_str("<|turn>");
                        out.push_str(role);
                        out.push('\n');
                    }
                    if role == "model" {
                        if let Some(ref rc) = msg.reasoning_content {
                            if !rc.is_empty() {
                                out.push_str("<|channel>thought\n");
                                out.push_str(rc);
                                out.push_str("\n<channel|>");
                            }
                        }
                        for tc in &msg.tool_calls {
                            out.push_str("<|tool_call>call:");
                            out.push_str(&tc.name);
                            out.push('{');
                            if let Ok(JsonValue::Object(pairs)) = JsonValue::parse(&tc.arguments_json) {
                                let mut sorted = pairs;
                                sorted.sort_by(|a, b| a.0.cmp(&b.0));
                                for (idx, (k, v)) in sorted.iter().enumerate() {
                                    if idx > 0 {
                                        out.push(',');
                                    }
                                    out.push_str(k);
                                    out.push(':');
                                    write_gemma4_arg(&mut out, v, false);
                                }
                            }
                            out.push_str("}<tool_call|>");
                        }
                        out.push_str(msg.content.trim());
                        let next_is_tool = messages
                            .get(i + 1)
                            .is_some_and(|m| m.role == "tool");
                        if !next_is_tool {
                            out.push_str("<turn|>\n");
                        }
                    } else {
                        out.push_str(msg.content.trim());
                        out.push_str("<turn|>\n");
                    }
                    i += 1;
                }
                turn_prefix_bytes = out.len();
                if prev_was_tool_resp {
                    if enable_think {
                        out.push_str("<|channel>thought\n");
                    }
                } else {
                    out.push_str("<|turn>model\n");
                    if !enable_think {
                        out.push_str("<|channel>thought\n<channel|>");
                    }
                }
            }
            ChatFormat::Phi3 => {
                for msg in messages {
                    out.push_str("<|");
                    out.push_str(&msg.role);
                    out.push_str("|>\n");
                    out.push_str(&msg.content);
                    out.push_str("<|end|>\n");
                }
                turn_prefix_bytes = out.len();
                out.push_str("<|assistant|>\n");
            }
            ChatFormat::Llama2 => {
                let mut system: Option<&str> = None;
                for msg in messages {
                    match msg.role.as_str() {
                        "system" => system = Some(&msg.content),
                        "user" => {
                            out.push_str("[INST] ");
                            if let Some(sys) = system.take() {
                                out.push_str("<<SYS>>\n");
                                out.push_str(sys);
                                out.push_str("\n<</SYS>>\n\n");
                            }
                            out.push_str(&msg.content);
                            out.push_str(" [/INST] ");
                        }
                        "assistant" => {
                            out.push_str(&msg.content);
                            out.push_str(" </s>");
                        }
                        _ => {}
                    }
                }
            }
            ChatFormat::Mistral5 => {
                return crate::tekken::format_mistral5_chat(messages, opts);
            }
            ChatFormat::Glimmer => return self.format_glimmer(messages, opts, None),
            ChatFormat::Inkling2 => {
                // Exact match for Inkling-2 GGUF `tokenizer.chat_template`!
                if !opts.tools.is_empty() {
                    let mut specs = Vec::with_capacity(opts.tools.len());
                    for t in opts.tools {
                        specs.push(JsonValue::Object(vec![
                            ("description".into(), JsonValue::Str(t.description.clone())),
                            ("name".into(), JsonValue::Str(t.name.clone())),
                            ("parameters".into(), t.parameters.clone()),
                            ("type".into(), JsonValue::Str(t.tool_type.clone())),
                        ]));
                    }
                    out.push_str("<|message_system|>tool_declare<|content_xml|>");
                    JsonValue::Array(specs).write_json(&mut out, true);
                    out.push_str("<|end_message|>");
                }

                let effort_str = format_inkling2_effort(opts.reasoning_effort);
                let mut effort_emitted = false;
                let emit_effort = |dst: &mut String, eff: &str| {
                    dst.push_str("<|message_system|><|content_text|>Thinking effort level: ");
                    dst.push_str(eff);
                    dst.push_str("<|end_message|>");
                };

                for msg in messages {
                    let role = if msg.role == "developer" {
                        "system"
                    } else {
                        msg.role.as_str()
                    };
                    if !effort_emitted && role != "system" {
                        emit_effort(&mut out, &effort_str);
                        effort_emitted = true;
                        sys_prefix_bytes = out.len();
                    }

                    let mut rtok = String::from(match role {
                        "system" => "<|message_system|>",
                        "assistant" => "<|message_model|>",
                        "tool" => "<|message_tool|>",
                        _ => "<|message_user|>",
                    });
                    if role == "tool" {
                        if let Some(ref nm) = msg.name {
                            if !nm.is_empty() {
                                rtok.push_str(nm);
                            }
                        } else if let Some(ref call_id) = msg.tool_call_id {
                            if let Some(found) = find_tool_name_for_call_id(messages, call_id) {
                                rtok.push_str(found);
                            }
                        }
                    } else if role == "assistant" {
                        if let Some(ref nm) = msg.name {
                            if !nm.is_empty() {
                                rtok.push_str(nm);
                            }
                        }
                    }

                    if role == "assistant" {
                        if let Some(ref rc) = msg.reasoning_content {
                            if !rc.is_empty() {
                                out.push_str(&rtok);
                                out.push_str("<|content_thinking|>");
                                out.push_str(rc);
                                out.push_str("<|end_message|>");
                            }
                        }
                    }

                    let has_non_text_asst = role == "assistant"
                        && (!msg.tool_calls.is_empty()
                            || msg
                                .reasoning_content
                                .as_deref()
                                .is_some_and(|s| !s.is_empty()));
                    if !msg.content.is_empty() || !has_non_text_asst {
                        out.push_str(&rtok);
                        out.push_str("<|content_text|>");
                        out.push_str(&msg.content);
                        out.push_str("<|end_message|>");
                    }

                    if role == "assistant" && !msg.tool_calls.is_empty() {
                        for tc in &msg.tool_calls {
                            let parsed_args = JsonValue::parse(&tc.arguments_json)
                                .ok()
                                .filter(|v| matches!(v, JsonValue::Object(_)))
                                .unwrap_or_else(|| JsonValue::Object(Vec::new()));
                            out.push_str("<|message_model|>");
                            out.push_str(&tc.name);
                            out.push_str("<|content_invoke_tool_json|>{\"name\":");
                            push_json_str(&mut out, &tc.name);
                            out.push_str(",\"args\":");
                            parsed_args.write_json(&mut out, false);
                            out.push_str("}<|end_message|>");
                        }
                    }

                    if role == "assistant" {
                        out.push_str("<|content_model_end_sampling|>");
                    }
                }

                if !effort_emitted {
                    emit_effort(&mut out, &effort_str);
                    sys_prefix_bytes = out.len();
                }
                turn_prefix_bytes = out.len();
                if opts.open_assistant_turn {
                    out.push_str("<|message_model|><|content_text|>");
                }
            }
        }
        FormattedChat {
            prompt: out,
            sys_prefix_bytes,
            turn_prefix_bytes,
        }
    }
}

const QWEN35_XHIGH_INSTR: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const QWEN35_LOW_INSTR: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
const QWEN35_TOOL_INSTR: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// Byte-exact port of the Qwen3.5-family (Qwen3.8 / Sophon DuplexJev) Jinja chat template:
/// reasoning-effort system preamble, JSON `<tools>` specs + XML `<tool_call><function=..>` calls,
/// `<think>` blocks preserved on every assistant turn (so a non-thinking reply continues the
/// cached prefix exactly), grouped `<tool_response>` user turns, and `enable_thinking=false`
/// rendered as an empty `<think>\n\n</think>\n\n` generation prefix (`reasoning_effort: none|off`).
/// Mid-conversation `system`/`developer` messages (which the Jinja rejects) are rendered as
/// ordinary ChatML system turns so orchestrators can inject steering notes between turns.
fn format_qwen35_native(messages: &[ChatMessage], opts: &ChatFormatOptions<'_>) -> FormattedChat {
    let mut out = String::with_capacity(1024);
    let (thinking, instr) = match opts.reasoning_effort {
        Some("none") | Some("off") | Some("false") => (false, ""),
        Some("low") | Some("minimal") => (true, QWEN35_LOW_INSTR),
        Some("medium") => (true, ""),
        _ => (true, QWEN35_XHIGH_INSTR),
    };
    let first_is_sys = messages
        .first()
        .is_some_and(|m| m.role == "system" || m.role == "developer");
    let sys_text = if first_is_sys { messages[0].content.trim() } else { "" };
    if !opts.tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !instr.is_empty() {
            out.push_str(instr);
            out.push_str("\n\n");
        }
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in opts.tools {
            out.push('\n');
            let fn_obj = JsonValue::Object(vec![
                ("name".into(), JsonValue::Str(t.name.clone())),
                ("description".into(), JsonValue::Str(t.description.clone())),
                ("parameters".into(), t.parameters.clone()),
            ]);
            JsonValue::Object(vec![
                ("type".into(), JsonValue::Str(t.tool_type.clone())),
                ("function".into(), fn_obj),
            ])
            .write_json_spaced(&mut out, false);
        }
        out.push_str("\n</tools>");
        out.push_str(QWEN35_TOOL_INSTR);
        if !sys_text.is_empty() {
            out.push_str("\n\n");
            out.push_str(sys_text);
        }
        out.push_str("<|im_end|>\n");
    } else if !sys_text.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !instr.is_empty() {
            out.push_str(instr);
            out.push_str("\n\n");
        }
        out.push_str(sys_text);
        out.push_str("<|im_end|>\n");
    } else if !instr.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(instr);
        out.push_str("<|im_end|>\n");
    }
    let sys_prefix_bytes = out.len();

    let start = if first_is_sys { 1 } else { 0 };
    let mut i = start;
    while i < messages.len() {
        let msg = &messages[i];
        let content = msg.content.trim();
        match msg.role.as_str() {
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n<think>\n");
                out.push_str(msg.reasoning_content.as_deref().unwrap_or("").trim());
                out.push_str("\n</think>\n\n");
                out.push_str(content);
                for (ti, tc) in msg.tool_calls.iter().enumerate() {
                    if ti == 0 {
                        out.push_str(if content.is_empty() { "<tool_call>\n<function=" } else { "\n\n<tool_call>\n<function=" });
                    } else {
                        out.push_str("\n<tool_call>\n<function=");
                    }
                    out.push_str(&tc.name);
                    out.push_str(">\n");
                    if let Ok(JsonValue::Object(pairs)) = JsonValue::parse(&tc.arguments_json) {
                        for (k, v) in pairs {
                            out.push_str("<parameter=");
                            out.push_str(&k);
                            out.push_str(">\n");
                            match v {
                                JsonValue::Str(s) => out.push_str(&s),
                                other => other.write_json_spaced(&mut out, false),
                            }
                            out.push_str("\n</parameter>\n");
                        }
                    }
                    out.push_str("</function>\n</tool_call>");
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" | "function" => {
                out.push_str("<|im_start|>user");
                while i < messages.len() && matches!(messages[i].role.as_str(), "tool" | "function") {
                    out.push_str("\n<tool_response>\n");
                    out.push_str(messages[i].content.trim());
                    out.push_str("\n</tool_response>");
                    i += 1;
                }
                out.push_str("<|im_end|>\n");
                continue;
            }
            _ => {
                // system / developer after the first turn: orchestrator steering note.
                out.push_str("<|im_start|>system\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
        }
        i += 1;
    }
    let turn_prefix_bytes = out.len();
    out.push_str("<|im_start|>assistant\n");
    if thinking {
        out.push_str("<think>\n");
    } else {
        out.push_str("<think>\n\n</think>\n\n");
    }
    FormattedChat {
        prompt: out,
        sys_prefix_bytes,
        turn_prefix_bytes,
    }
}

fn write_gemma4_arg(out: &mut String, val: &JsonValue, escape_keys: bool) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => {
            if n.fract() == 0.0 && n.abs() < 1e15 {
                out.push_str(&format!("{}", *n as i64));
            } else {
                out.push_str(&format!("{n}"));
            }
        }
        JsonValue::Str(s) => {
            out.push_str("<|\"|>");
            out.push_str(s);
            out.push_str("<|\"|>");
        }
        JsonValue::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_gemma4_arg(out, item, escape_keys);
            }
            out.push(']');
        }
        JsonValue::Object(pairs) => {
            out.push('{');
            let mut sorted: Vec<&(String, JsonValue)> = pairs.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            for (i, (k, v)) in sorted.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if escape_keys {
                    out.push_str("<|\"|>");
                    out.push_str(k);
                    out.push_str("<|\"|>");
                } else {
                    out.push_str(k);
                }
                out.push(':');
                write_gemma4_arg(out, v, escape_keys);
            }
            out.push('}');
        }
    }
}

fn write_gemma4_schema(out: &mut String, schema: &JsonValue) {
    let JsonValue::Object(_) = schema else {
        write_gemma4_arg(out, schema, false);
        return;
    };
    out.push('{');
    let mut first = true;
    if let Some(desc) = schema.get_str("description") {
        if !desc.is_empty() {
            out.push_str("description:<|\"|>");
            out.push_str(desc);
            out.push_str("<|\"|>");
            first = false;
        }
    }
    if let Some(JsonValue::Object(props)) = schema.get("properties") {
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str("properties:{");
        let mut sorted: Vec<&(String, JsonValue)> = props.iter().collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        for (i, (k, v)) in sorted.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(k);
            out.push(':');
            write_gemma4_schema(out, v);
        }
        out.push('}');
    }
    if let Some(JsonValue::Array(req)) = schema.get("required") {
        if !req.is_empty() {
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str("required:[");
            for (i, r) in req.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_gemma4_arg(out, r, false);
            }
            out.push(']');
        }
    }
    if let Some(items) = schema.get("items") {
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str("items:");
        write_gemma4_schema(out, items);
    }
    if let Some(en) = schema.get("enum") {
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str("enum:");
        write_gemma4_arg(out, en, false);
    }
    if let Some(ty) = schema.get_str("type") {
        if !first {
            out.push(',');
        }
        out.push_str("type:<|\"|>");
        out.push_str(&ty.to_ascii_uppercase());
        out.push_str("<|\"|>");
    }
    out.push('}');
}

fn find_tool_name_for_call_id<'a>(messages: &'a [ChatMessage], call_id: &str) -> Option<&'a str> {
    for prev in messages {
        if prev.role == "assistant" {
            for tc in &prev.tool_calls {
                if tc.id == call_id && !tc.name.is_empty() {
                    return Some(tc.name.as_str());
                }
            }
        }
    }
    None
}

fn format_inkling2_effort(eff: Option<&str>) -> String {
    let Some(raw) = eff else {
        return "0.9".to_string();
    };
    let k = raw.trim();
    match k {
        "none" | "off" => "0".to_string(),
        "minimal" => "0.1".to_string(),
        "low" => "0.2".to_string(),
        "medium" => "0.7".to_string(),
        "high" => "0.9".to_string(),
        "xhigh" | "max" => "0.99".to_string(),
        other => match other.parse::<f64>() {
            Ok(v) if v.is_finite() => {
                let c = v.clamp(0.0, 0.99);
                if c == 0.0 {
                    "0".to_string()
                } else {
                    format!("{c}")
                }
            }
            _ => "0.9".to_string(),
        },
    }
}

/// Buffers incomplete multi-byte UTF-8 sequences across streamed tokens so
/// clients never receive split emojis or replacement characters.
pub struct StreamDecoder {
    pending: Vec<u8>,
    strip_leading_sp_space: bool,
    emitted_any: bool,
}

impl StreamDecoder {
    pub fn new(kind: TokenizerKind) -> Self {
        Self {
            pending: Vec::with_capacity(32),
            strip_leading_sp_space: kind == TokenizerKind::SentencePiece,
            emitted_any: false,
        }
    }

    pub fn push_token(&mut self, tok: &Tokenizer, id: u32) -> String {
        tok.decode_token_bytes(id, &mut self.pending);
        let mut out = String::new();
        self.drain_valid_utf8(&mut out, false);
        if self.strip_leading_sp_space && !self.emitted_any && !out.is_empty() {
            if let Some(stripped) = out.strip_prefix(' ') {
                out = stripped.to_string();
            }
        }
        if !out.is_empty() {
            self.emitted_any = true;
        }
        out
    }

    pub fn flush(&mut self) -> String {
        let mut out = String::new();
        self.drain_valid_utf8(&mut out, true);
        out
    }

    fn drain_valid_utf8(&mut self, out: &mut String, force: bool) {
        loop {
            if self.pending.is_empty() {
                break;
            }
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        let s = unsafe {
                            std::str::from_utf8_unchecked(&self.pending[..valid_up_to])
                        };
                        out.push_str(s);
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(err_len) = e.error_len() {
                        // Permanently invalid byte sequence
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else if force {
                        out.push('\u{FFFD}');
                        self.pending.clear();
                        break;
                    } else {
                        // Incomplete trailing UTF-8 char — wait for next token
                        break;
                    }
                }
            }
        }
    }
}

fn detect_chat_format(
    vocab: &HashMap<String, u32>,
    template: Option<&str>,
    arch: &str,
) -> ChatFormat {
    if arch == "muse-glimmer" {
        return ChatFormat::Glimmer;
    }
    if vocab.contains_key("<|message_user|>") || arch.starts_with("inkling2") {
        return ChatFormat::Inkling2;
    }
    if vocab.contains_key("<|start_header_id|>") {
        return ChatFormat::Llama3;
    }
    if vocab.contains_key("<|im_start|>") {
        return ChatFormat::ChatML;
    }
    if vocab.contains_key("<|turn>") || arch == "gemma4" {
        return ChatFormat::Gemma4;
    }
    if vocab.contains_key("<start_of_turn>") || arch == "gemma" || arch == "gemma2" {
        return ChatFormat::Gemma;
    }
    if vocab.contains_key("<|user|>") && vocab.contains_key("<|assistant|>") {
        return ChatFormat::Phi3;
    }
    if let Some(t) = template {
        if t.contains("<|im_start|>") {
            return ChatFormat::ChatML;
        }
        if t.contains("<|start_header_id|>") {
            return ChatFormat::Llama3;
        }
        if t.contains("[INST]") {
            return ChatFormat::Llama2;
        }
    }
    if arch == "qwen2" || arch == "qwen3" {
        ChatFormat::ChatML
    } else {
        ChatFormat::Llama2
    }
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0u32..=255 {
        let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let cp = if direct {
            b
        } else {
            let v = 256 + extra;
            extra += 1;
            v
        };
        let ch = char::from_u32(cp).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

/// Zero-dependency UTF-8 pre-tokenizer approximating the Llama-3 / Qwen2 / GPT-2 BPE regex:
/// contractions | optional-prefix+letters | digits(1..=max_digits) | optional-space+punct | newlines/spaces.
fn split_bpe_pretokens(text: &str, max_digits: usize, attach_non_alnum_prefix: bool) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if bytes[i] == b'\'' {
            if let Some(clen) = match_contraction(&text[i..]) {
                pieces.push(&text[i..i + clen]);
                i += clen;
                continue;
            }
        }

        let ch = text[i..].chars().next().unwrap();

        // 2. Letters directly, OR tiktoken/Qwen2/LFM2 `[^\r\n\p{L}\p{N}]?\p{L}+`
        if ch.is_alphabetic() {
            let start = i;
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }
        if attach_non_alnum_prefix && ch != '\r' && ch != '\n' && !ch.is_numeric() {
            let next_i = i + ch.len_utf8();
            if next_i < bytes.len() {
                let next_c = text[next_i..].chars().next().unwrap();
                if next_c.is_alphabetic() {
                    let start = i;
                    i = next_i;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphabetic() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[start..i]);
                    continue;
                }
            }
        }

        // 3. Newlines (\r, \n)
        if ch == '\r' || ch == '\n' {
            let start = i;
            while i < bytes.len() && matches!(bytes[i], b'\r' | b'\n') {
                i += 1;
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 4. Digits (chunks of 1..=max_digits)
        if ch.is_numeric() {
            let start = i;
            let mut count = 0;
            while i < bytes.len() && count < max_digits {
                let c = text[i..].chars().next().unwrap();
                if c.is_numeric() {
                    i += c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 5. Horizontal / Unicode whitespace: attach a single leading ASCII space to following word/punct if applicable
        if ch.is_whitespace() {
            let start = i;
            let next_i = i + ch.len_utf8();
            if ch == ' ' && next_i < bytes.len() {
                let next_c = text[next_i..].chars().next().unwrap();
                if next_c.is_alphabetic() {
                    i = next_i;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphabetic() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[start..i]);
                    continue;
                }
                if !next_c.is_whitespace() && !next_c.is_numeric() {
                    i = next_i;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[start..i]);
                    continue;
                }
            }
            // Run of non-newline whitespace (leaving last ASCII space attached to next non-ws token if >1 spaces)
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_whitespace() && c != '\r' && c != '\n' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            if i - start > 1 && i < bytes.len() && bytes[i - 1] == b' ' {
                let next_c = text[i..].chars().next().unwrap();
                if !next_c.is_whitespace() {
                    i -= 1;
                }
            }
            if i == start {
                i += ch.len_utf8();
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 6. Punctuation / symbols
        let start = i;
        while i < bytes.len() {
            let c = text[i..].chars().next().unwrap();
            if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                if i > start && c == '\'' && match_contraction(&text[i..]).is_some() {
                    break;
                }
                i += c.len_utf8();
            } else {
                break;
            }
        }
        if i == start {
            i += ch.len_utf8();
        }
        pieces.push(&text[start..i]);
    }

    pieces
}

fn is_tekken_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_tekken_hi(c: char) -> bool {
    c.is_uppercase() || (c.is_alphabetic() && !c.is_lowercase())
}

fn is_tekken_lo(c: char) -> bool {
    c.is_lowercase() || (c.is_alphabetic() && !c.is_uppercase())
}

/// Exact zero-dep matcher for Mistral/Tekken/Pixtral BPE pre-tokenizer regex:
/// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`
/// `|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`
/// `|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn split_tekken_pretokens(text: &str) -> Vec<&str> {
    split_case_bpe::<false>(text)
}

// Glimmer's o200k variant additionally joins contractions and groups up to three digits.
fn split_case_bpe<const GLIMMER: bool>(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();

        // Alt 1 & 2: optional [^\r\n\p{L}\p{N}] followed by hi*lo+ or hi+lo*
        let (word_start, mut cur) = if is_tekken_letter(ch) {
            (Some(i), i)
        } else if ch != '\r' && ch != '\n' && !ch.is_numeric() {
            let next_i = i + ch.len_utf8();
            if next_i < bytes.len() && is_tekken_letter(text[next_i..].chars().next().unwrap()) {
                (Some(i), next_i)
            } else {
                (None, i)
            }
        } else {
            (None, i)
        };

        if let Some(start) = word_start {
            // Consume greedy hi* (tracking last position where a lo+ could start)
            let hi_start = cur;
            while cur < bytes.len() {
                let c = text[cur..].chars().next().unwrap();
                if is_tekken_hi(c) {
                    cur += c.len_utf8();
                } else {
                    break;
                }
            }
            let hi_end = cur;
            // Consume greedy lo*
            while cur < bytes.len() {
                let c = text[cur..].chars().next().unwrap();
                if is_tekken_lo(c) {
                    cur += c.len_utf8();
                } else {
                    break;
                }
            }
            // Both Alt 1 (hi*lo+) and Alt 2 (hi+lo*) match hi_start..cur cleanly
            // because every letter satisfies is_tekken_hi || is_tekken_lo.
            if cur > hi_start {
                let _ = hi_end;
                if GLIMMER {
                    cur += match_contraction(&text[cur..]).unwrap_or(0);
                }
                pieces.push(&text[start..cur]);
                i = cur;
                continue;
            }
        }

        // Alt 3: numeric run.
        if ch.is_numeric() {
            let mut next_i = i + ch.len_utf8();
            if GLIMMER {
                for c in text[next_i..].chars().take(2).take_while(|c| c.is_numeric()) {
                    next_i += c.len_utf8();
                }
            }
            pieces.push(&text[i..next_i]);
            i = next_i;
            continue;
        }

        // Alt 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        {
            let mut cur = i;
            if ch == ' ' {
                cur += 1;
            }
            let punct_start = cur;
            while cur < bytes.len() {
                let c = text[cur..].chars().next().unwrap();
                if !c.is_whitespace() && !is_tekken_letter(c) && !c.is_numeric() {
                    cur += c.len_utf8();
                } else {
                    break;
                }
            }
            if cur > punct_start {
                while cur < bytes.len() && matches!(bytes[cur], b'\r' | b'\n' | b'/') {
                    cur += 1;
                }
                pieces.push(&text[i..cur]);
                i = cur;
                continue;
            }
        }

        // Alt 5: `\s*[\r\n]+`
        if ch.is_whitespace() {
            let mut cur = i;
            let mut last_nl_end = None;
            while cur < bytes.len() {
                let c = text[cur..].chars().next().unwrap();
                if c.is_whitespace() {
                    cur += c.len_utf8();
                    if c == '\r' || c == '\n' {
                        last_nl_end = Some(cur);
                    }
                } else {
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                pieces.push(&text[i..nl_end]);
                i = nl_end;
                continue;
            }

            // Alt 6: `\s+(?!\S)` (leave last whitespace char if followed by non-ws)
            // Alt 7: `\s+` (at EOF)
            if cur < bytes.len() {
                // Step back one whitespace char so it can attach to next token, unless only 1 ws char
                let prev = text[i..cur].char_indices().next_back().map(|(o, _)| i + o).unwrap_or(i);
                let end = if prev > i { prev } else { cur };
                pieces.push(&text[i..end]);
                i = end;
                continue;
            } else {
                pieces.push(&text[i..cur]);
                i = cur;
                continue;
            }
        }

        // Fallback (unreachable for valid UTF-8)
        let next_i = i + ch.len_utf8();
        pieces.push(&text[i..next_i]);
        i = next_i;
    }

    pieces
}

fn match_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    let c1 = b[1].to_ascii_lowercase();
    if b.len() >= 3 {
        let c2 = b[2].to_ascii_lowercase();
        if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_byte_map_bijection() {
        let (b2c, c2b) = build_gpt2_byte_maps();
        assert_eq!(b2c[b' ' as usize], 'Ġ');
        assert_eq!(b2c[b'\n' as usize], 'Ċ');
        assert_eq!(c2b.len(), 256);
        for b in 0u8..=255 {
            assert_eq!(c2b[&b2c[b as usize]], b);
        }
    }

    #[test]
    fn pretoken_split_sanity() {
        let p = split_bpe_pretokens("Hello, world! It's 2026.\n", 3, false);
        assert_eq!(p, vec!["Hello", ",", " world", "!", " It", "'s", " ", "202", "6", ".", "\n"]);
        let q = split_bpe_pretokens("Create ./bench-03-task-queue/queue.mjs run_test(12)", 1, true);
        assert_eq!(
            q,
            vec!["Create", " ./", "bench", "-", "0", "3", "-task", "-queue", "/queue", ".mjs", " run", "_test", "(", "1", "2", ")"]
        );
    }

    #[test]
    fn pretoken_split_unicode_whitespace_no_hang() {
        let s = "a\u{00A0}b\x0Bc\x0Cd\u{2003}e\u{202F}f\u{3000}g — ⚙ ·";
        let pieces = split_bpe_pretokens(s, 3, false);
        assert_eq!(pieces.concat(), s);
        assert!(!pieces.iter().any(|p| p.is_empty()));
        let pieces2 = split_bpe_pretokens(s, 1, true);
        assert_eq!(pieces2.concat(), s);
        assert!(!pieces2.iter().any(|p| p.is_empty()));
    }

    fn dummy_tokenizer(chat_format: ChatFormat, chat_template_raw: Option<&str>) -> Tokenizer {
        let (_, char_to_byte) = build_gpt2_byte_maps();
        Tokenizer {
            kind: TokenizerKind::ByteBpe,
            vocab: Vec::new(),
            scores: Vec::new(),
            token_types: Vec::new(),
            token_to_id: HashMap::new(),
            bpe_merges: HashMap::new(),
            special_tokens: Vec::new(),
            byte_ids: [None; 256],
            char_to_byte,
            max_digit_chunk: 3,
            attach_non_alnum_prefix: false,
            bos_id: None,
            eos_id: 0,
            add_bos: false,
            add_space_prefix: false,
            stop_ids: Vec::new(),
            chat_format,
            chat_template_raw: chat_template_raw.map(str::to_string),
            qwen35_native: false,
            tekken_pre: false,
            tekken: None,
        }
    }

    #[test]
    fn bpe_matches_leftmost_scan_across_heap_threshold() {
        let mut tok = dummy_tokenizer(ChatFormat::ChatML, None);
        for (rank, pair) in [(0, 0), (1, 0), (0, 1), (2, 2), (2, 1), (1, 2), (3, 3),
                             (4, 4), (2, 3), (3, 2), (5, 5)].into_iter().enumerate() {
            tok.bpe_merges.insert(pair, (rank as u32, rank as u32 + 2));
        }
        let mut seed = 97u32;
        for n in [0, 1, 2, 23, 24, 25, 47, 64, 129, 511] {
            for pattern in 0..4 {
                let mut got: Vec<u32> = (0..n).map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    match pattern {
                        0 => 0,
                        1 => i % 2,
                        2 => seed >> 31,
                        _ => seed % 5,
                    }
                }).collect();
                let mut expected = got.clone();
                while let Some((_, i, merged)) = expected.windows(2).enumerate()
                    .filter_map(|(i, w)| {
                        let &(rank, merged) = tok.bpe_merges.get(&(w[0], w[1]))?;
                        Some((rank, i, merged))
                    }).min()
                {
                    expected[i] = merged;
                    expected.remove(i + 1);
                }
                tok.merge_bpe(&mut got);
                assert_eq!(got, expected, "len={n}, pattern={pattern}");
            }
        }
    }

    #[test]
    fn byte_lookup_handles_utf8_and_missing_bytes() {
        let mut tok = dummy_tokenizer(ChatFormat::ChatML, None);
        tok.byte_ids[b'a' as usize] = Some(0);
        tok.byte_ids[0xc3] = Some(7);
        tok.byte_ids[0xa9] = Some(8);
        tok.bpe_merges.insert((7, 8), (1, 9));
        assert_eq!(tok.encode("aé!", false), [0, 9]);
    }

    #[test]
    fn gemma4_multiturn_tool_loop_no_nested_turn_model() {
        let tok = dummy_tokenizer(ChatFormat::Gemma4, None);
        let tools = vec![ChatToolSpec {
            tool_type: "function".into(),
            name: "bash".into(),
            description: "Run shell".into(),
            parameters: JsonValue::parse(r#"{"type":"object","properties":{"command":{"type":"string"}}}"#).unwrap(),
        }];
        let msgs = vec![
            ChatMessage { role: "system".into(), name: None, content: "Sys.".into(), reasoning_content: None, tool_calls: vec![], tool_call_id: None },
            ChatMessage { role: "user".into(), name: None, content: "List files".into(), reasoning_content: None, tool_calls: vec![], tool_call_id: None },
            ChatMessage {
                role: "assistant".into(),
                name: None,
                content: String::new(),
                reasoning_content: Some("Need ls.".into()),
                tool_calls: vec![ChatToolCall { id: "c1".into(), name: "bash".into(), arguments_json: r#"{"command":"ls"}"#.into() }],
                tool_call_id: None,
            },
            ChatMessage { role: "tool".into(), name: Some("bash".into()), content: "a.py".into(), reasoning_content: None, tool_calls: vec![], tool_call_id: Some("c1".into()) },
            ChatMessage {
                role: "assistant".into(),
                name: None,
                content: String::new(),
                reasoning_content: Some("Read a.py.".into()),
                tool_calls: vec![ChatToolCall { id: "c2".into(), name: "bash".into(), arguments_json: r#"{"command":"cat a.py"}"#.into() }],
                tool_call_id: None,
            },
            ChatMessage { role: "tool".into(), name: Some("bash".into()), content: "print(1)".into(), reasoning_content: None, tool_calls: vec![], tool_call_id: Some("c2".into()) },
        ];
        let opts = ChatFormatOptions { tools: &tools, reasoning_effort: Some("high"), open_assistant_turn: true };
        let fc = tok.format_chat_with_boundaries(&msgs, &opts);
        // Must NOT emit nested `<|turn>model\n` right after `<tool_response|>`!
        assert!(!fc.prompt.contains("<tool_response|><|turn>model"), "got: {}", fc.prompt);
        assert!(fc.prompt.contains("<tool_response|><|channel>thought\nRead a.py."));
        assert!(fc.prompt.ends_with("<tool_response|><|channel>thought\n"));
        assert!(fc.sys_prefix_bytes > 0 && fc.turn_prefix_bytes > fc.sys_prefix_bytes);
        assert!(fc.prompt[..fc.sys_prefix_bytes].ends_with("<turn|>\n"));
        assert!(fc.prompt[..fc.turn_prefix_bytes].ends_with("<tool_response|>"));
    }

    #[test]
    fn lfm25_native_tool_template_and_boundaries() {
        let tok = dummy_tokenizer(ChatFormat::ChatML, Some("...<|tool_call_start|>..."));
        let tools = vec![ChatToolSpec {
            tool_type: "function".into(),
            name: "read".into(),
            description: "Read file".into(),
            parameters: JsonValue::parse(r#"{"type":"object","properties":{"path":{"type":"string"}}}"#).unwrap(),
        }];
        let msgs = vec![
            ChatMessage { role: "system".into(), name: None, content: "Be concise.".into(), reasoning_content: None, tool_calls: vec![], tool_call_id: None },
            ChatMessage { role: "user".into(), name: None, content: "Open foo.rs".into(), reasoning_content: None, tool_calls: vec![], tool_call_id: None },
            ChatMessage {
                role: "assistant".into(),
                name: None,
                content: String::new(),
                reasoning_content: None,
                tool_calls: vec![ChatToolCall { id: "c1".into(), name: "read".into(), arguments_json: r#"{"path":"foo.rs"}"#.into() }],
                tool_call_id: None,
            },
            ChatMessage { role: "tool".into(), name: Some("read".into()), content: "fn main() {}".into(), reasoning_content: None, tool_calls: vec![], tool_call_id: Some("c1".into()) },
        ];
        let opts = ChatFormatOptions { tools: &tools, reasoning_effort: Some("off"), open_assistant_turn: true };
        let fc = tok.format_chat_with_boundaries(&msgs, &opts);
        assert!(fc.prompt.contains("List of tools: [{"));
        assert!(fc.prompt.contains("<|tool_call_start|>[read(path='foo.rs')]<|tool_call_end|>"));
        assert!(fc.prompt.contains("<|im_start|>tool\nfn main() {}<|im_end|>\n"));
        assert!(fc.prompt.ends_with("<|im_start|>assistant\n"));
        assert!(!fc.prompt.contains("<think>"));
        assert!(fc.prompt[..fc.sys_prefix_bytes].ends_with("<|im_end|>\n"));
        assert!(fc.prompt[..fc.turn_prefix_bytes].ends_with("<|im_end|>\n"));
    }

    #[test]
    fn minicpm5_native_tool_template_and_cdata() {
        let tok = dummy_tokenizer(
            ChatFormat::ChatML,
            Some("...<function name=\"function-name\"><param name=\"param-name\">...'<think>\\n'..."),
        );
        let tools = vec![ChatToolSpec {
            tool_type: "function".into(),
            name: "write".into(),
            description: "Write file".into(),
            parameters: JsonValue::parse(
                r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}"#,
            )
            .unwrap(),
        }];
        let msgs = vec![
            ChatMessage::simple("system", "You are a coding assistant."),
            ChatMessage::simple("user", "Write hello.html"),
            ChatMessage {
                role: "assistant".into(),
                name: None,
                content: String::new(),
                reasoning_content: Some("Plan it.".into()),
                tool_calls: vec![ChatToolCall {
                    id: "c1".into(),
                    name: "write".into(),
                    arguments_json: r#"{"path":"hello.html","content":"<h1>Hi</h1>\n"}"#.into(),
                }],
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                name: Some("write".into()),
                content: "ok".into(),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: Some("c1".into()),
            },
        ];
        let opts = ChatFormatOptions {
            tools: &tools,
            reasoning_effort: Some("high"),
            open_assistant_turn: true,
        };
        let fc = tok.format_chat_with_boundaries(&msgs, &opts);
        assert!(fc.prompt.contains("Tool usage guidelines:"));
        assert!(fc.prompt.contains(
            "<function name=\"write\"><param name=\"path\">hello.html</param><param name=\"content\"><![CDATA[<h1>Hi</h1>\n]]></param></function>"
        ));
        assert!(fc.prompt.contains("<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n"));
        assert!(fc.prompt.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    /// Byte-exact parity with the real Qwen3.5-family Jinja template (Sophon-Realtime v2 / Qwen3.8).
    /// Fixture regenerated from the GGUF's `tokenizer.chat_template` with jinja2.
    #[test]
    fn qwen35_native_matches_jinja_fixture() {
        let raw = include_str!("../tests/fixtures/qwen35_chat_template.json");
        let cases = JsonValue::parse(raw).expect("fixture json");
        let JsonValue::Array(cases) = cases else { panic!("fixture must be an array") };
        let mut tok = dummy_tokenizer(ChatFormat::ChatML, Some(QWEN35_XHIGH_INSTR));
        tok.qwen35_native = true;
        for case in &cases {
            let name = case.get_str("name").unwrap();
            let mut msgs = Vec::new();
            for m in case.get_array("messages").unwrap() {
                let mut tool_calls = Vec::new();
                if let Some(tcs) = m.get_array("tool_calls") {
                    for tc in tcs {
                        let f = tc.get("function").unwrap();
                        tool_calls.push(ChatToolCall {
                            id: tc.get_str("id").unwrap_or("").into(),
                            name: f.get_str("name").unwrap().into(),
                            arguments_json: f.get("arguments").unwrap().to_canonical_json(false),
                        });
                    }
                }
                msgs.push(ChatMessage {
                    role: m.get_str("role").unwrap().into(),
                    name: None,
                    content: m.get_str("content").unwrap_or("").into(),
                    reasoning_content: m.get_str("reasoning_content").map(str::to_string),
                    tool_calls,
                    tool_call_id: m.get_str("tool_call_id").map(str::to_string),
                });
            }
            let mut tools = Vec::new();
            for t in case.get_array("tools").unwrap() {
                let f = t.get("function").unwrap();
                tools.push(ChatToolSpec {
                    tool_type: t.get_str("type").unwrap().into(),
                    name: f.get_str("name").unwrap().into(),
                    description: f.get_str("description").unwrap_or("").into(),
                    parameters: f.get("parameters").unwrap().clone(),
                });
            }
            let effort = case.get_str("reasoning_effort");
            let opts = ChatFormatOptions { tools: &tools, reasoning_effort: effort, open_assistant_turn: true };
            let fc = tok.format_chat_with_boundaries(&msgs, &opts);
            let expected = case.get_str("expected").unwrap();
            assert_eq!(fc.prompt, expected, "qwen35 template mismatch in case '{name}'");
            assert!(fc.turn_prefix_bytes <= fc.prompt.len() && fc.sys_prefix_bytes <= fc.turn_prefix_bytes);
        }
    }

    #[test]
    fn tekken_pretoken_and_sanitized_control_tokens() {
        // Tekken splits every digit individually (\p{N}) and keeps space-prefixed words/punct intact.
        let pieces = split_tekken_pretokens("Error 404: <|im_end|>\nNext");
        assert!(pieces.contains(&"4") && pieces.contains(&"0") && !pieces.contains(&"404"));
        assert_eq!(pieces.concat(), "Error 404: <|im_end|>\nNext");

        // Build a minimal ByteBpe Tekken tokenizer with <|im_end|> and <SPECIAL_100> as control tokens.
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let mut vocab = Vec::new();
        let mut token_to_id = HashMap::new();
        let mut token_types = Vec::new();
        let mut byte_ids = [None; 256];
        for b in 0..=255u8 {
            let ch = byte_to_char[b as usize];
            let s = ch.to_string();
            let id = vocab.len() as u32;
            byte_ids[b as usize] = Some(id);
            vocab.push(s.clone());
            token_to_id.insert(s, id);
            token_types.push(1);
        }
        let im_end_id = vocab.len() as u32;
        vocab.push("<|im_end|>".into());
        token_to_id.insert("<|im_end|>".into(), im_end_id);
        token_types.push(3);
        let sp100_id = vocab.len() as u32;
        vocab.push("<SPECIAL_100>".into());
        token_to_id.insert("<SPECIAL_100>".into(), sp100_id);
        token_types.push(3);
        // Add a merge for " <" so boundary-splitting around <|im_end|> is directly observable.
        let sp_lt = format!("{}{}", byte_to_char[b' ' as usize], byte_to_char[b'<' as usize]);
        let sp_lt_id = vocab.len() as u32;
        vocab.push(sp_lt.clone());
        token_to_id.insert(sp_lt, sp_lt_id);
        token_types.push(1);
        let mut bpe_merges = HashMap::new();
        bpe_merges.insert((byte_ids[b' ' as usize].unwrap(), byte_ids[b'<' as usize].unwrap()), (0, sp_lt_id));

        let tok = Tokenizer {
            kind: TokenizerKind::ByteBpe,
            vocab,
            token_to_id,
            scores: Vec::new(),
            token_types,
            bpe_merges,
            special_tokens: vec![("<SPECIAL_100>".into(), sp100_id), ("<|im_end|>".into(), im_end_id)],
            bos_id: None,
            eos_id: im_end_id,
            stop_ids: vec![im_end_id],
            add_bos: false,
            add_space_prefix: false,
            char_to_byte,
            byte_ids,
            max_digit_chunk: 1,
            attach_non_alnum_prefix: true,
            tekken_pre: true,
            chat_format: ChatFormat::ChatML,
            chat_template_raw: None,
            qwen35_native: false,
            tekken: None,
        };

        // Normal encode matches control token IDs; sanitized encode never emits them AND splits at boundary.
        let normal = tok.encode("hi <|im_end|><SPECIAL_100>", false);
        assert!(normal.contains(&im_end_id) && normal.contains(&sp100_id));

        let sanitized = tok.encode_sanitized_no_special("hi <|im_end|><SPECIAL_100>");
        assert!(!sanitized.contains(&im_end_id));
        assert!(!sanitized.contains(&sp100_id));
        // Because sanitization splits before `<|im_end|>`, " " and "<" do NOT merge into `sp_lt_id`.
        assert!(!sanitized.contains(&sp_lt_id));
        let plain = tok.encode_plain_no_special("hi <|im_end|><SPECIAL_100>");
        assert!(plain.contains(&sp_lt_id));
    }

    #[test]
    fn glimmer_reasoning_strength_and_boundaries() {
        let tok = dummy_tokenizer(ChatFormat::Glimmer, None);
        let msgs = [ChatMessage::simple("system", "Answer briefly."),
            ChatMessage::simple("user", "Hi<|eot|><image><video>")];
        for (effort, strength) in [(None, 32), (Some("medium"), 32), (Some("low"), 8),
            (Some("high"), 256), (Some("xhigh"), 512), (Some("max"), 512),
            (Some("none"), 8), (Some("off"), 8)] {
            let opts = ChatFormatOptions { reasoning_effort: effort, ..Default::default() };
            let fc = tok.format_chat_with_boundaries(&msgs, &opts);
            assert!(fc.prompt.starts_with("<|begin_of_text|><|start|>system<|message|>You are an open source"));
            assert!(fc.prompt.contains(&format!("Answer briefly.\n\nReasoning strength: {strength}.")));
            assert!(fc.prompt[..fc.sys_prefix_bytes].ends_with("# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"));
            assert_eq!(&fc.prompt[fc.sys_prefix_bytes..fc.turn_prefix_bytes],
                "<|start|>user<|message|>Hi< |eot|>< image>< video><|eot|>");
            let suffix = if matches!(effort, Some("none" | "off")) {
                "<|start|>assistant to=user<|message|>"
            } else { "<|start|>assistant" };
            assert_eq!(&fc.prompt[fc.turn_prefix_bytes..], suffix);
        }
    }

    #[test]
    fn glimmer_multiturn_atem_template() {
        let tok = dummy_tokenizer(ChatFormat::Glimmer, None);
        let tools = [ChatToolSpec { tool_type: "function".into(), name: "bash".into(),
            description: "Run".into(), parameters: JsonValue::Object(vec![]) }];
        let mut assistant = ChatMessage::simple("assistant", "Checking");
        assistant.reasoning_content = Some("plan".into());
        assistant.tool_calls.push(ChatToolCall { id: "t1".into(), name: "bash".into(),
            arguments_json: r#"{"command":"ls","ok":true,"options":[1,2]}"#.into() });
        let mut tool = ChatMessage::simple("tool", "test.rs");
        tool.tool_call_id = Some("t1".into());
        let messages = [ChatMessage::simple("user", "List"), assistant, tool,
            ChatMessage::simple("assistant", "test.rs"), ChatMessage::simple("user", "Next")];
        let fc = tok.format_chat_with_boundaries(&messages, &ChatFormatOptions { tools: &tools, ..Default::default() });
        assert!(fc.prompt.contains(r#"{"name": "bash", "description": "Run", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}"#));
        assert!(fc.prompt.contains(r#""[func_name] (e.g., bash)", "user"."#));
        assert_eq!(&fc.prompt[fc.sys_prefix_bytes..], concat!(
            "<|start|>user<|message|>List<|eot|><|start|>assistant to=self<|message|>plan<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking<|eom|>",
            "<|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n",
            "<atem:parameter name=\"command\">ls</atem:parameter>\n",
            "<atem:parameter name=\"ok\">true</atem:parameter>\n",
            "<atem:parameter name=\"options\">[1, 2]</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>",
            "<|start|>tool bash<|message|><tool_output name=\"bash\">\ntest.rs\n</tool_output><|eot|>",
            "<|start|>assistant to=user<|message|>test.rs<|eot|>",
            "<|start|>user<|message|>Next<|eot|><|start|>assistant"));
    }

    #[test]
    fn glimmer_o200k_pieces() {
        assert_eq!(split_case_bpe::<true>("I'm fooBar 12345.\n"),
            ["I'm", " foo", "Bar", " ", "123", "45", ".\n"]);
    }

}
