//! Zero-dependency Mistral Tekken v15 (`n4-v6`, 262K vocab) tokenizer and
//! `InstructTokenizerV15` chat formatter (`ChatFormat::Mistral5`).
//!
//! Reads Mistral's native `tekken.json` directly (no Hugging Face `tokenizer.json`
//! or GGUF conversion required) with a streaming byte-scanner so 32 MB `tekken.json`
//! parses in ~40 ms without building a giant JSON DOM tree.

use crate::json::{push_json_str, JsonValue};
use crate::tokenizer::{ChatFormatOptions, ChatMessage, FormattedChat};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TekkenSpecialToken {
    pub rank: u32,
    pub token_str: String,
    pub is_control: bool,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct TekkenV15 {
    pub vocab_size: usize,
    pub num_special_tokens: usize,
    pub version: String,
    /// `vocab_bytes[rank]` = raw UTF-8/byte sequence for token ID `rank + num_special_tokens`.
    pub vocab_bytes: Vec<Vec<u8>>,
    /// Raw byte sequence -> rank (`0..vocab_bytes.len()`). Token ID = `rank + num_special_tokens`.
    pub byte_to_rank: HashMap<Vec<u8>, u32>,
    /// All special tokens (`0..num_special_tokens`), indexed by rank.
    pub special_tokens: Vec<TekkenSpecialToken>,
    /// True if pattern uses v15 right-to-left 3-digit grouping (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`).
    pub group_digits_3: bool,
}

impl TekkenV15 {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mut num_special_tokens: usize = 1000;
        let mut default_vocab_size: usize = 0;
        let mut version = String::from("v15");
        let mut pattern = String::new();
        let mut raw_vocab: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut special_tokens: Vec<TekkenSpecialToken> = Vec::new();

        let mut i = 0usize;
        skip_ws(data, &mut i);
        expect_byte(data, &mut i, b'{')?;
        loop {
            skip_ws(data, &mut i);
            if i >= data.len() {
                return Err("unexpected EOF in tekken.json".into());
            }
            if data[i] == b'}' {
                break;
            }
            let key = parse_json_string(data, &mut i)?;
            skip_ws(data, &mut i);
            expect_byte(data, &mut i, b':')?;
            skip_ws(data, &mut i);
            match key.as_str() {
                "config" => {
                    expect_byte(data, &mut i, b'{')?;
                    loop {
                        skip_ws(data, &mut i);
                        if data.get(i) == Some(&b'}') {
                            i += 1;
                            break;
                        }
                        let ck = parse_json_string(data, &mut i)?;
                        skip_ws(data, &mut i);
                        expect_byte(data, &mut i, b':')?;
                        skip_ws(data, &mut i);
                        match ck.as_str() {
                            "default_vocab_size" | "num_vocab_tokens" => {
                                let v = parse_json_u64(data, &mut i)? as usize;
                                if ck == "default_vocab_size" || default_vocab_size == 0 {
                                    default_vocab_size = v;
                                }
                            }
                            "default_num_special_tokens" => {
                                num_special_tokens = parse_json_u64(data, &mut i)? as usize;
                            }
                            "version" => {
                                version = parse_json_string(data, &mut i)?;
                            }
                            "pattern" => {
                                pattern = parse_json_string(data, &mut i)?;
                            }
                            _ => skip_json_value(data, &mut i)?,
                        }
                        skip_ws(data, &mut i);
                        if data.get(i) == Some(&b',') {
                            i += 1;
                        }
                    }
                }
                "vocab" => {
                    expect_byte(data, &mut i, b'[')?;
                    raw_vocab.reserve(default_vocab_size.max(65536));
                    loop {
                        skip_ws(data, &mut i);
                        if data.get(i) == Some(&b']') {
                            i += 1;
                            break;
                        }
                        expect_byte(data, &mut i, b'{')?;
                        let mut rank = u32::MAX;
                        let mut bytes_vec = Vec::new();
                        loop {
                            skip_ws(data, &mut i);
                            if data.get(i) == Some(&b'}') {
                                i += 1;
                                break;
                            }
                            let vk = parse_json_string(data, &mut i)?;
                            skip_ws(data, &mut i);
                            expect_byte(data, &mut i, b':')?;
                            skip_ws(data, &mut i);
                            match vk.as_str() {
                                "rank" => {
                                    rank = parse_json_u64(data, &mut i)? as u32;
                                }
                                "token_bytes" => {
                                    let b64 = parse_json_string_raw_ascii(data, &mut i)?;
                                    bytes_vec = decode_base64(b64)?;
                                }
                                _ => skip_json_value(data, &mut i)?,
                            }
                            skip_ws(data, &mut i);
                            if data.get(i) == Some(&b',') {
                                i += 1;
                            }
                        }
                        if rank != u32::MAX {
                            raw_vocab.push((rank, bytes_vec));
                        }
                        skip_ws(data, &mut i);
                        if data.get(i) == Some(&b',') {
                            i += 1;
                        }
                    }
                }
                "special_tokens" => {
                    expect_byte(data, &mut i, b'[')?;
                    special_tokens.reserve(num_special_tokens);
                    loop {
                        skip_ws(data, &mut i);
                        if data.get(i) == Some(&b']') {
                            i += 1;
                            break;
                        }
                        expect_byte(data, &mut i, b'{')?;
                        let mut rank = u32::MAX;
                        let mut token_str = String::new();
                        let mut is_control = true;
                        loop {
                            skip_ws(data, &mut i);
                            if data.get(i) == Some(&b'}') {
                                i += 1;
                                break;
                            }
                            let sk = parse_json_string(data, &mut i)?;
                            skip_ws(data, &mut i);
                            expect_byte(data, &mut i, b':')?;
                            skip_ws(data, &mut i);
                            match sk.as_str() {
                                "rank" => {
                                    rank = parse_json_u64(data, &mut i)? as u32;
                                }
                                "token_str" => {
                                    token_str = parse_json_string(data, &mut i)?;
                                }
                                "is_control" => {
                                    is_control = parse_json_bool(data, &mut i)?;
                                }
                                _ => skip_json_value(data, &mut i)?,
                            }
                            skip_ws(data, &mut i);
                            if data.get(i) == Some(&b',') {
                                i += 1;
                            }
                        }
                        if rank != u32::MAX {
                            special_tokens.push(TekkenSpecialToken {
                                rank,
                                token_str,
                                is_control,
                            });
                        }
                        skip_ws(data, &mut i);
                        if data.get(i) == Some(&b',') {
                            i += 1;
                        }
                    }
                }
                _ => skip_json_value(data, &mut i)?,
            }
            skip_ws(data, &mut i);
            if data.get(i) == Some(&b',') {
                i += 1;
            }
        }

        if special_tokens.len() > num_special_tokens {
            num_special_tokens = special_tokens.len();
        }
        let max_inner = if default_vocab_size > num_special_tokens {
            default_vocab_size - num_special_tokens
        } else {
            raw_vocab.len()
        };
        let inner_count = max_inner.min(raw_vocab.len());
        let vocab_size = num_special_tokens + inner_count;

        let mut vocab_bytes = vec![Vec::new(); inner_count];
        let mut byte_to_rank = HashMap::with_capacity(inner_count * 4 / 3 + 16);
        for (rank, bytes) in raw_vocab {
            let r = rank as usize;
            if r < inner_count {
                byte_to_rank.entry(bytes.clone()).or_insert(rank);
                vocab_bytes[r] = bytes;
            }
        }

        // Ensure special_tokens is sorted and dense by rank.
        special_tokens.sort_by_key(|t| t.rank);
        let group_digits_3 = pattern.contains(r"\p{N}{1,3}");

        Ok(Self {
            vocab_size,
            num_special_tokens,
            version,
            vocab_bytes,
            byte_to_rank,
            special_tokens,
            group_digits_3,
        })
    }

    /// Encode plain (non-special) text into Tekken token IDs (`rank + num_special_tokens`).
    pub fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let shift = self.num_special_tokens as u32;
        let pieces = split_tekken_v15_pretokens(text, self.group_digits_3);
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(64);
        for piece in pieces {
            let pb = piece.as_bytes();
            if pb.is_empty() {
                continue;
            }
            // Exact Tiktoken fast path: if the full piece is directly in the rank table, emit it.
            if let Some(&rank) = self.byte_to_rank.get(pb) {
                out.push(rank + shift);
                continue;
            }
            if pb.len() == 1 {
                // Single raw byte fallback (rank = byte value in Tekken 0..255).
                out.push(pb[0] as u32 + shift);
                continue;
            }
            self.byte_pair_merge(pb, &mut parts, shift, out);
        }
    }

    fn byte_pair_merge(
        &self,
        piece: &[u8],
        parts: &mut Vec<(usize, u32)>,
        shift: u32,
        out: &mut Vec<u32>,
    ) {
        parts.clear();
        let n = piece.len();
        // parts[i] = (byte_start, rank_of_merge(i, i+1)) where rank == u32::MAX if not mergeable.
        // Sentinel entries at the end: (n, u32::MAX).
        let mut min_rank = (u32::MAX, usize::MAX);
        for i in 0..n.saturating_sub(1) {
            let r = self
                .byte_to_rank
                .get(&piece[i..i + 2])
                .copied()
                .unwrap_or(u32::MAX);
            if r < min_rank.0 {
                min_rank = (r, i);
            }
            parts.push((i, r));
        }
        parts.push((n - 1, u32::MAX));
        parts.push((n, u32::MAX));

        while min_rank.0 != u32::MAX {
            let idx = min_rank.1;
            // Merge parts[idx] and parts[idx + 1]: remove parts[idx + 1].
            parts.remove(idx + 1);
            // Update merge rank for (idx - 1, idx) and (idx, idx + 1).
            if idx > 0 {
                let r = if idx + 1 < parts.len() {
                    let s = parts[idx - 1].0;
                    let e = parts[idx + 1].0;
                    self.byte_to_rank
                        .get(&piece[s..e])
                        .copied()
                        .unwrap_or(u32::MAX)
                } else {
                    u32::MAX
                };
                parts[idx - 1].1 = r;
            }
            if idx + 2 < parts.len() {
                let s = parts[idx].0;
                let e = parts[idx + 2].0;
                parts[idx].1 = self
                    .byte_to_rank
                    .get(&piece[s..e])
                    .copied()
                    .unwrap_or(u32::MAX);
            } else {
                parts[idx].1 = u32::MAX;
            }

            // Recompute global minimum rank.
            min_rank = (u32::MAX, usize::MAX);
            for (i, &(_, r)) in parts.iter().enumerate() {
                if r < min_rank.0 {
                    min_rank = (r, i);
                }
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            if let Some(&rank) = self.byte_to_rank.get(slice) {
                out.push(rank + shift);
            } else {
                for &b in slice {
                    out.push(b as u32 + shift);
                }
            }
        }
    }

    pub fn decode_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let idx = id as usize;
        if idx < self.num_special_tokens {
            return;
        }
        let inner = idx - self.num_special_tokens;
        if let Some(bytes) = self.vocab_bytes.get(inner) {
            out.extend_from_slice(bytes);
        }
    }

    #[allow(dead_code)]
    pub fn decode_token_raw_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let idx = id as usize;
        if idx < self.num_special_tokens {
            if let Some(st) = self.special_tokens.get(idx) {
                out.extend_from_slice(st.token_str.as_bytes());
            }
            return;
        }
        self.decode_token_bytes(id, out);
    }
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

#[inline]
fn is_tekken_letter(c: char) -> bool {
    c.is_alphabetic() || is_combining_mark(c)
}

#[inline]
fn is_tekken_hi(c: char) -> bool {
    c.is_uppercase() || is_combining_mark(c) || (c.is_alphabetic() && !c.is_lowercase())
}

#[inline]
fn is_tekken_lo(c: char) -> bool {
    c.is_lowercase() || is_combining_mark(c) || (c.is_alphabetic() && !c.is_uppercase())
}

/// Exact zero-dep matcher for Mistral Tekken v15 (`n4-v6`) pre-tokenizer regex:
/// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`
/// `|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`
/// `|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}` (when `group_digits_3 == true`, else `\p{N}`)
/// `| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn split_tekken_v15_pretokens(text: &str, group_digits_3: bool) -> Vec<&str> {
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
            let hi_start = cur;
            while cur < bytes.len() {
                let c = text[cur..].chars().next().unwrap();
                if is_tekken_hi(c) {
                    cur += c.len_utf8();
                } else {
                    break;
                }
            }
            while cur < bytes.len() {
                let c = text[cur..].chars().next().unwrap();
                if is_tekken_lo(c) {
                    cur += c.len_utf8();
                } else {
                    break;
                }
            }
            if cur > hi_start {
                pieces.push(&text[start..cur]);
                i = cur;
                continue;
            }
        }

        // Alt 3: numbers.
        if ch.is_numeric() {
            if group_digits_3 {
                // Count total consecutive \p{N} chars in this digit run.
                let mut end = i;
                let mut count = 0usize;
                while end < bytes.len() {
                    let c = text[end..].chars().next().unwrap();
                    if c.is_numeric() {
                        end += c.len_utf8();
                        count += 1;
                    } else {
                        break;
                    }
                }
                // Right-to-left 3-digit grouping: `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}`
                let mut pos = i;
                let mut rem = count;
                while rem > 0 {
                    let take = match rem % 3 {
                        0 => 3,
                        r => r,
                    };
                    let mut chunk_end = pos;
                    for _ in 0..take {
                        let c = text[chunk_end..].chars().next().unwrap();
                        chunk_end += c.len_utf8();
                    }
                    pieces.push(&text[pos..chunk_end]);
                    pos = chunk_end;
                    rem -= take;
                }
                i = end;
            } else {
                let next_i = i + ch.len_utf8();
                pieces.push(&text[i..next_i]);
                i = next_i;
            }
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

        // Alt 5, 6, 7: `\s*[\r\n]+|\s+(?!\S)|\s+`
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
            if cur < bytes.len() {
                let prev = text[i..cur]
                    .char_indices()
                    .next_back()
                    .map(|(o, _)| i + o)
                    .unwrap_or(i);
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

        let next_i = i + ch.len_utf8();
        pieces.push(&text[i..next_i]);
        i = next_i;
    }

    pieces
}

/// Format multi-turn chat messages matching Mistral `InstructTokenizerV15` (NemoChonk / Mistral 5):
///
/// - Begins with `<s>`
/// - System messages: `[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]`
/// - Before first user `[INST]`:
///   - Optional `[AVAILABLE_TOOLS]{tools_json}[/AVAILABLE_TOOLS]`
///   - Optional `[MODEL_SETTINGS]{"reasoning_effort": "<low|high|max>"}[/MODEL_SETTINGS]`
///     (defaults to `"high"` when unspecified; omitted when `"none"` or `"off"`)
/// - User message: `[INST]{content}[/INST]`
/// - Assistant message: optional `[THINK]{reasoning}[/THINK]` + `{content}`
///   + optional `[TOOL_CALLS]{name}[ARGS]{args_json}` + `</s>`
/// - Tool message: `[TOOL_RESULTS]{content}[/TOOL_RESULTS]`
pub fn format_mistral5_chat(
    messages: &[ChatMessage],
    opts: &ChatFormatOptions<'_>,
) -> FormattedChat {
    let mut out = String::with_capacity(512);
    out.push_str("<s>");

    let mut sys_prefix_bytes = 0usize;
    let mut turn_prefix_bytes = 0usize;
    let mut emitted_tools_settings = false;

    let effort_str: Option<&str> = match opts.reasoning_effort {
        Some("none") | Some("off") => None,
        Some("low") => Some("low"),
        Some("max") | Some("xhigh") => Some("max"),
        Some("high") | Some("medium") | None => Some("high"),
        Some(_) => Some("high"),
    };

    let last_non_sys = messages
        .iter()
        .rposition(|m| m.role != "system")
        .unwrap_or(messages.len());

    for (idx, msg) in messages.iter().enumerate() {
        match msg.role.as_str() {
            "system" => {
                out.push_str("[SYSTEM_PROMPT]");
                out.push_str(&msg.content);
                out.push_str("[/SYSTEM_PROMPT]");
                sys_prefix_bytes = out.len();
            }
            "user" => {
                if !emitted_tools_settings {
                    emitted_tools_settings = true;
                    if !opts.tools.is_empty() {
                        out.push_str("[AVAILABLE_TOOLS]");
                        out.push('[');
                        for (ti, t) in opts.tools.iter().enumerate() {
                            if ti > 0 {
                                out.push_str(", ");
                            }
                            let fn_obj = JsonValue::Object(vec![
                                ("name".into(), JsonValue::Str(t.name.clone())),
                                ("description".into(), JsonValue::Str(t.description.clone())),
                                ("parameters".into(), t.parameters.clone()),
                            ]);
                            let wrapper = JsonValue::Object(vec![
                                (
                                    "type".into(),
                                    JsonValue::Str(if t.tool_type.is_empty() {
                                        "function".into()
                                    } else {
                                        t.tool_type.clone()
                                    }),
                                ),
                                ("function".into(), fn_obj),
                            ]);
                            wrapper.write_json_spaced(&mut out, false);
                        }
                        out.push(']');
                        out.push_str("[/AVAILABLE_TOOLS]");
                    }
                    if let Some(eff) = effort_str {
                        out.push_str("[MODEL_SETTINGS]{\"reasoning_effort\": ");
                        push_json_str(&mut out, eff);
                        out.push_str("}[/MODEL_SETTINGS]");
                    }
                    if sys_prefix_bytes == 0 || !opts.tools.is_empty() {
                        sys_prefix_bytes = out.len();
                    }
                }
                if idx == last_non_sys {
                    turn_prefix_bytes = out.len();
                }
                out.push_str("[INST]");
                out.push_str(&msg.content);
                out.push_str("[/INST]");
            }
            "assistant" => {
                if let Some(ref think) = msg.reasoning_content {
                    if !think.is_empty() {
                        out.push_str("[THINK]");
                        out.push_str(think);
                        out.push_str("[/THINK]");
                    }
                }
                if !msg.content.is_empty() {
                    out.push_str(&msg.content);
                }
                for tc in &msg.tool_calls {
                    out.push_str("[TOOL_CALLS]");
                    out.push_str(&tc.name);
                    out.push_str("[ARGS]");
                    if tc.arguments_json.trim().is_empty() {
                        out.push_str("{}");
                    } else {
                        out.push_str(&tc.arguments_json);
                    }
                }
                let is_prefix = !opts.open_assistant_turn && idx + 1 == messages.len();
                if !is_prefix {
                    out.push_str("</s>");
                }
            }
            "tool" => {
                if idx == last_non_sys {
                    turn_prefix_bytes = out.len();
                }
                out.push_str("[TOOL_RESULTS]");
                out.push_str(&msg.content);
                out.push_str("[/TOOL_RESULTS]");
            }
            _ => {
                out.push_str("[INST]");
                out.push_str(&msg.content);
                out.push_str("[/INST]");
            }
        }
    }

    FormattedChat {
        prompt: out,
        sys_prefix_bytes,
        turn_prefix_bytes,
    }
}

// ============================================================================
// Streaming JSON & Base64 helpers (zero external dependencies)
// ============================================================================

#[inline]
fn skip_ws(data: &[u8], i: &mut usize) {
    while *i < data.len() && matches!(data[*i], b' ' | b'\n' | b'\r' | b'\t') {
        *i += 1;
    }
}

#[inline]
fn expect_byte(data: &[u8], i: &mut usize, b: u8) -> Result<(), String> {
    if data.get(*i) == Some(&b) {
        *i += 1;
        Ok(())
    } else {
        Err(format!(
            "tekken.json parse error at byte {}: expected '{}'",
            *i, b as char
        ))
    }
}

fn parse_json_u64(data: &[u8], i: &mut usize) -> Result<u64, String> {
    let start = *i;
    let mut v = 0u64;
    while *i < data.len() && data[*i].is_ascii_digit() {
        v = v
            .wrapping_mul(10)
            .wrapping_add((data[*i] - b'0') as u64);
        *i += 1;
    }
    if *i == start {
        return Err(format!("tekken.json expected integer at byte {start}"));
    }
    Ok(v)
}

fn parse_json_bool(data: &[u8], i: &mut usize) -> Result<bool, String> {
    if data[*i..].starts_with(b"true") {
        *i += 4;
        Ok(true)
    } else if data[*i..].starts_with(b"false") {
        *i += 5;
        Ok(false)
    } else {
        Err(format!("tekken.json expected bool at byte {}", *i))
    }
}

/// Fast path for plain ASCII strings without escapes (like base64 `token_bytes`).
fn parse_json_string_raw_ascii<'a>(data: &'a [u8], i: &mut usize) -> Result<&'a [u8], String> {
    expect_byte(data, i, b'"')?;
    let start = *i;
    while *i < data.len() {
        let b = data[*i];
        if b == b'"' {
            let slice = &data[start..*i];
            *i += 1;
            return Ok(slice);
        }
        if b == b'\\' {
            // Fall back by rewinding to opening quote? Base64 never contains backslashes except `\/`.
            return Err(format!("unexpected escape in base64 at byte {}", *i));
        }
        *i += 1;
    }
    Err("unterminated base64 string in tekken.json".into())
}

fn parse_json_string(data: &[u8], i: &mut usize) -> Result<String, String> {
    expect_byte(data, i, b'"')?;
    let start = *i;
    // Fast scan when no escapes are present.
    let mut has_escape = false;
    while *i < data.len() {
        let b = data[*i];
        if b == b'"' {
            let slice = &data[start..*i];
            *i += 1;
            if !has_escape {
                return Ok(String::from_utf8_lossy(slice).into_owned());
            }
            break;
        }
        if b == b'\\' {
            has_escape = true;
            *i += 2;
        } else {
            *i += 1;
        }
    }
    if !has_escape {
        return Err("unterminated string in tekken.json".into());
    }
    // Unescape slow path.
    let raw = &data[start..*i - 1];
    let mut out = String::with_capacity(raw.len());
    let mut p = 0usize;
    while p < raw.len() {
        if raw[p] != b'\\' {
            let s = p;
            while p < raw.len() && raw[p] != b'\\' {
                p += 1;
            }
            out.push_str(&String::from_utf8_lossy(&raw[s..p]));
            continue;
        }
        p += 1;
        if p >= raw.len() {
            break;
        }
        match raw[p] {
            b'"' => {
                out.push('"');
                p += 1;
            }
            b'\\' => {
                out.push('\\');
                p += 1;
            }
            b'/' => {
                out.push('/');
                p += 1;
            }
            b'b' => {
                out.push('\x08');
                p += 1;
            }
            b'f' => {
                out.push('\x0c');
                p += 1;
            }
            b'n' => {
                out.push('\n');
                p += 1;
            }
            b'r' => {
                out.push('\r');
                p += 1;
            }
            b't' => {
                out.push('\t');
                p += 1;
            }
            b'u' if p + 4 < raw.len() => {
                let hex = std::str::from_utf8(&raw[p + 1..p + 5]).unwrap_or("0000");
                let code = u16::from_str_radix(hex, 16).unwrap_or(0);
                p += 5;
                if (0xD800..=0xDBFF).contains(&code)
                    && p + 5 < raw.len()
                    && raw[p] == b'\\'
                    && raw[p + 1] == b'u'
                {
                    let hex2 = std::str::from_utf8(&raw[p + 2..p + 6]).unwrap_or("0000");
                    let low = u16::from_str_radix(hex2, 16).unwrap_or(0);
                    if (0xDC00..=0xDFFF).contains(&low) {
                        p += 6;
                        let cp = 0x10000
                            + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                        continue;
                    }
                }
                if let Some(ch) = char::from_u32(code as u32) {
                    out.push(ch);
                }
            }
            other => {
                out.push(other as char);
                p += 1;
            }
        }
    }
    Ok(out)
}

fn skip_json_value(data: &[u8], i: &mut usize) -> Result<(), String> {
    skip_ws(data, i);
    if *i >= data.len() {
        return Err("unexpected EOF skipping JSON value".into());
    }
    match data[*i] {
        b'"' => {
            *i += 1;
            while *i < data.len() {
                if data[*i] == b'\\' {
                    *i += 2;
                } else if data[*i] == b'"' {
                    *i += 1;
                    return Ok(());
                } else {
                    *i += 1;
                }
            }
            Err("unterminated string".into())
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            while *i < data.len() {
                match data[*i] {
                    b'"' => {
                        *i += 1;
                        while *i < data.len() {
                            if data[*i] == b'\\' {
                                *i += 2;
                            } else if data[*i] == b'"' {
                                *i += 1;
                                break;
                            } else {
                                *i += 1;
                            }
                        }
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        *i += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        *i += 1;
                        if depth == 0 {
                            return Ok(());
                        }
                    }
                    _ => *i += 1,
                }
            }
            Err("unterminated object/array".into())
        }
        _ => {
            while *i < data.len()
                && !matches!(data[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                *i += 1;
            }
            Ok(())
        }
    }
}

pub fn decode_base64(input: &[u8]) -> Result<Vec<u8>, String> {
    #[inline]
    fn val(b: u8) -> u8 {
        match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => 0xFF,
        }
    }
    let mut out = Vec::with_capacity((input.len() * 3) / 4 + 1);
    let mut buf = [0u8; 4];
    let mut n = 0usize;
    let mut pad = 0usize;
    for &b in input {
        if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
            continue;
        }
        if b == b'=' {
            buf[n] = 0;
            n += 1;
            pad += 1;
        } else {
            let v = val(b);
            if v == 0xFF {
                return Err(format!("invalid base64 byte 0x{b:02x}"));
            }
            buf[n] = v;
            n += 1;
        }
        if n == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad < 1 {
                out.push((buf[2] << 6) | buf[3]);
            }
            n = 0;
            pad = 0;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tekken_v15_digit_grouping_and_pretokens() {
        let p = split_tekken_v15_pretokens("2026 12345 123456 42 7", true);
        assert_eq!(
            p,
            vec!["2", "026", " ", "12", "345", " ", "123", "456", " ", "42", " ", "7"]
        );
        let q = split_tekken_v15_pretokens("HelloWorld HTTPServer fooBar", true);
        assert_eq!(q, vec!["Hello", "World", " HTTPServer", " foo", "Bar"]);
    }

    #[test]
    fn tekken_v15_parse_encode_decode_roundtrip() {
        // Minimal synthetic tekken.json: 4 special tokens + 256 bytes + 2 merges ("he", "hel").
        let mut vocab_entries = Vec::new();
        for b in 0u8..=255 {
            let b64 = encode_base64(&[b]);
            vocab_entries.push(format!(r#"{{"rank":{b},"token_bytes":"{b64}"}}"#));
        }
        vocab_entries.push(format!(
            r#"{{"rank":256,"token_bytes":"{}"}}"#,
            encode_base64(b"he")
        ));
        vocab_entries.push(format!(
            r#"{{"rank":257,"token_bytes":"{}"}}"#,
            encode_base64(b"hel")
        ));
        vocab_entries.push(format!(
            r#"{{"rank":258,"token_bytes":"{}"}}"#,
            encode_base64(b"lo")
        ));
        let json = format!(
            r#"{{
                "config": {{
                    "pattern": "\\p{{N}}{{1,3}}(?=(?:\\p{{N}}{{3}})*(?!\\p{{N}}))",
                    "default_vocab_size": 263,
                    "default_num_special_tokens": 4,
                    "version": "v15"
                }},
                "vocab": [{}],
                "special_tokens": [
                    {{"rank":0,"token_str":"<unk>","is_control":true}},
                    {{"rank":1,"token_str":"<s>","is_control":true}},
                    {{"rank":2,"token_str":"</s>","is_control":true}},
                    {{"rank":3,"token_str":"[INST]","is_control":true}}
                ]
            }}"#,
            vocab_entries.join(",")
        );
        let tk = TekkenV15::from_bytes(json.as_bytes()).unwrap();
        assert_eq!(tk.vocab_size, 263);
        assert_eq!(tk.num_special_tokens, 4);
        assert!(tk.group_digits_3);
        let mut ids = Vec::new();
        tk.encode_plain("hello", &mut ids);
        // "he"(256) -> "hel"(257), "lo"(258) => token IDs [261, 262]
        assert_eq!(ids, vec![257 + 4, 258 + 4]);
        let mut decoded = Vec::new();
        for &id in &ids {
            tk.decode_token_bytes(id, &mut decoded);
        }
        assert_eq!(decoded, b"hello");
    }

    fn encode_base64(input: &[u8]) -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        let mut i = 0;
        while i < input.len() {
            let b0 = input[i];
            let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
            let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };
            out.push(T[(b0 >> 2) as usize] as char);
            out.push(T[(((b0 & 3) << 4) | (b1 >> 4)) as usize] as char);
            if i + 1 < input.len() {
                out.push(T[(((b1 & 0xF) << 2) | (b2 >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if i + 2 < input.len() {
                out.push(T[(b2 & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
            i += 3;
        }
        out
    }

    #[test]
    fn mistral5_chat_template_matches_v15_spec() {
        let msgs = vec![
            ChatMessage::simple("system", "Be concise."),
            ChatMessage::simple("user", "2+2?"),
        ];
        let fc = format_mistral5_chat(
            &msgs,
            &ChatFormatOptions {
                tools: &[],
                reasoning_effort: Some("high"),
                open_assistant_turn: true,
            },
        );
        assert_eq!(
            fc.prompt,
            "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]2+2?[/INST]"
        );
    }
}
