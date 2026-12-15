//! GPT-2 style byte-level BPE (`tokenizer.ggml.model = "gpt2"`), as used by
//! Qwen, GLM-4 and many other model families, and Gemma 4's
//! SentencePiece-style BPE (`gemma4`).
//!
//! Encoding: special tokens (control and user-defined, e.g. `<|im_start|>`)
//! are matched verbatim first. The text between them is split by the
//! model's pre-tokenizer, each piece's UTF-8 bytes are mapped to printable
//! characters (the GPT-2 byte table), and merges are applied by rank.
//!
//! Gemma 4 instead replaces spaces with `▁`, splits only between runs of
//! newlines and other text, and merges characters. A character no token
//! covers becomes its bytes' `<0xXX>` tokens.

use crate::model::gguf::MetadataValue;
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;

/// GGUF token types that are never produced by BPE merges.
const TOKEN_TYPE_CONTROL: i64 = 3;
const TOKEN_TYPE_USER_DEFINED: i64 = 4;
/// SentencePiece byte-fallback tokens such as `<0x0A>`.
const TOKEN_TYPE_BYTE: i64 = 6;

/// SentencePiece's stand-in for a space.
const SPACE: char = '\u{2581}';

pub struct ByteBpeTokenizer {
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// (left, right) → (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special tokens matched verbatim in the input, longest first.
    specials: Vec<(String, u32)>,
    is_special: Vec<bool>,
    byte_to_id: [u32; 256],
    /// The GPT-2 byte table: the character each byte is written as.
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// Gemma 4: the byte each `<0xXX>` token stands for.
    id_to_byte: HashMap<u32, u8>,
    pub eos_id: u32,
    pre: PreTokenizer,
}

/// How text is split into words before BPE.
#[derive(Clone, Copy, Debug, PartialEq)]
enum PreTokenizer {
    Qwen2,
    /// Qwen3.5's rule: Qwen2's, with combining marks counted as letters.
    Qwen35,
    /// Gemma 4: not byte-level; see the module docs.
    Gemma4,
    /// GLM-4 (llama.cpp `chatglm-bpe`, `glm4`): Qwen2's rule with numbers
    /// in groups of up to three digits. With `whole_words`, a word that is
    /// a token is taken whole instead of merged (llama.cpp's
    /// `ignore_merges`).
    Glm4 {
        whole_words: bool,
    },
}

impl ByteBpeTokenizer {
    /// Build from GGUF tokenizer metadata. Byte-level BPE with the `qwen2`,
    /// `qwen35`, `glm4` and `chatglm-bpe` pre-tokenizers, and Gemma 4's BPE,
    /// are implemented.
    pub fn from_metadata(meta: &HashMap<String, MetadataValue>) -> Result<Self> {
        let model = meta.get("tokenizer.ggml.model").and_then(|v| v.as_string());
        let pre = match model {
            Some("gpt2") => {
                let pre = meta
                    .get("tokenizer.ggml.pre")
                    .and_then(|v| v.as_string())
                    .unwrap_or("default");
                match pre {
                    "qwen2" => PreTokenizer::Qwen2,
                    "qwen35" => PreTokenizer::Qwen35,
                    "chatglm-bpe" => PreTokenizer::Glm4 { whole_words: false },
                    "glm4" | "glm5" => PreTokenizer::Glm4 { whole_words: true },
                    _ => bail!(
                        "pre-tokenizer '{pre}' is not supported (qwen2, qwen35, glm4 and chatglm-bpe are)"
                    ),
                }
            }
            Some("gemma4") => PreTokenizer::Gemma4,
            _ => bail!("tokenizer model {model:?} is not supported (gpt2 or gemma4)"),
        };
        let strings = |key: &str| -> Result<Vec<String>> {
            match meta.get(key) {
                Some(MetadataValue::Array(a)) => Ok(a
                    .iter()
                    .map(|v| v.as_string().unwrap_or_default().to_string())
                    .collect()),
                _ => bail!("GGUF metadata has no {key}"),
            }
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let merges = strings("tokenizer.ggml.merges")?;
        let types: Vec<i64> = match meta.get("tokenizer.ggml.token_type") {
            Some(MetadataValue::Array(a)) => a.iter().map(metadata_int).collect(),
            _ => vec![1; tokens.len()],
        };
        let eos_id = meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .context("GGUF metadata has no tokenizer.ggml.eos_token_id")?;
        Self::new(tokens, &types, &merges, eos_id, pre)
    }

    fn new(
        tokens: Vec<String>,
        types: &[i64],
        merges: &[String],
        eos_id: u32,
        pre: PreTokenizer,
    ) -> Result<Self> {
        let token_to_id: HashMap<&str, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.as_str(), i as u32))
            .collect();

        let mut byte_to_id = [0u32; 256];
        let byte_to_char = byte_to_char_table();
        let mut char_to_byte = HashMap::new();
        let mut id_to_byte = HashMap::new();
        if pre == PreTokenizer::Gemma4 {
            for (b, slot) in byte_to_id.iter_mut().enumerate() {
                let id = *token_to_id
                    .get(format!("<0x{b:02X}>").as_str())
                    .with_context(|| format!("vocabulary has no token <0x{b:02X}>"))?;
                ensure!(
                    types.get(id as usize).is_none_or(|&t| t == TOKEN_TYPE_BYTE),
                    "token <0x{b:02X}> is not a byte token"
                );
                *slot = id;
                id_to_byte.insert(id, b as u8);
            }
        } else {
            let byte_chars = byte_to_char;
            for (b, c) in byte_chars.iter().enumerate() {
                byte_to_id[b] = *token_to_id
                    .get(c.to_string().as_str())
                    .with_context(|| format!("vocabulary has no token for byte {b:#04x}"))?;
            }
            char_to_byte = byte_chars
                .iter()
                .enumerate()
                .map(|(b, &c)| (c, b as u8))
                .collect();
        }

        let mut merge_map = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            let Some((l, r)) = m.split_once(' ') else {
                continue;
            };
            let merged = format!("{l}{r}");
            if let (Some(&l), Some(&r), Some(&m)) = (
                token_to_id.get(l),
                token_to_id.get(r),
                token_to_id.get(merged.as_str()),
            ) {
                merge_map.entry((l, r)).or_insert((rank as u32, m));
            }
        }

        let is_special: Vec<bool> = (0..tokens.len())
            .map(|i| {
                matches!(
                    types.get(i),
                    Some(&TOKEN_TYPE_CONTROL) | Some(&TOKEN_TYPE_USER_DEFINED)
                )
            })
            .collect();
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|&(i, t)| is_special[i] && !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        let token_to_id = token_to_id
            .into_iter()
            .map(|(t, i)| (t.to_string(), i))
            .collect();

        Ok(Self {
            id_to_token: tokens,
            token_to_id,
            merges: merge_map,
            specials,
            is_special,
            byte_to_id,
            byte_to_char,
            char_to_byte,
            id_to_byte,
            eos_id,
            pre,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Id of a token given its exact text, e.g. `<|im_end|>`.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.specials
            .iter()
            .find(|(t, _)| t == text)
            .map(|&(_, id)| id)
            .or_else(|| self.token_to_id.get(text).copied())
    }

    /// Encode `text`, recognizing special tokens written in it.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // The earliest special token in `rest` (longest wins on a tie).
            let next = self
                .specials
                .iter()
                .filter_map(|(t, id)| rest.find(t.as_str()).map(|at| (at, t.len(), *id)))
                .min_by_key(|&(at, len, _)| (at, std::cmp::Reverse(len)));
            let (plain, special) = match next {
                Some((at, len, id)) => (&rest[..at], Some((len, id, at))),
                None => (rest, None),
            };
            match self.pre {
                PreTokenizer::Qwen2 => split_qwen2(plain)
                    .into_iter()
                    .for_each(|p| self.bpe(p.as_bytes(), &mut ids)),
                PreTokenizer::Qwen35 => split_qwen35(plain)
                    .into_iter()
                    .for_each(|p| self.bpe(p.as_bytes(), &mut ids)),
                PreTokenizer::Gemma4 => self.encode_gemma4(plain, &mut ids),
                PreTokenizer::Glm4 { whole_words } => {
                    for p in split_glm4(plain) {
                        match self.whole_word(p).filter(|_| whole_words) {
                            Some(id) => ids.push(id),
                            None => self.bpe(p.as_bytes(), &mut ids),
                        }
                    }
                }
            }
            match special {
                Some((len, id, at)) => {
                    ids.push(id);
                    rest = &rest[at + len..];
                }
                None => break,
            }
        }
        ids
    }

    /// The token that is all of `word`, if there is one.
    fn whole_word(&self, word: &str) -> Option<u32> {
        let mapped: String = word
            .bytes()
            .map(|b| self.byte_to_char[b as usize])
            .collect();
        self.token_to_id.get(&mapped).copied()
    }

    fn bpe(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let mut syms: Vec<u32> = bytes.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        // Repeatedly apply the lowest-ranked merge, leftmost first.
        loop {
            let best = syms
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&(r, m)| (r, i, m)))
                .min_by_key(|&(r, i, _)| (r, i));
            let Some((_, i, merged)) = best else { break };
            syms[i] = merged;
            syms.remove(i + 1);
        }
        out.extend(syms);
    }

    /// Gemma 4: spaces become `▁`, and runs of newlines and runs of other
    /// text are merged separately. A run of newlines that is a token is
    /// taken whole (as llama.cpp does).
    fn encode_gemma4(&self, text: &str, out: &mut Vec<u32>) {
        let text = text.replace(' ', &SPACE.to_string());
        let mut rest = text.as_str();
        while let Some(c) = rest.chars().next() {
            let newlines = c == '\n';
            let end = rest
                .find(|ch: char| (ch == '\n') != newlines)
                .unwrap_or(rest.len());
            let (run, tail) = rest.split_at(end);
            match self.token_to_id.get(run).filter(|_| newlines) {
                Some(&id) => out.push(id),
                None => self.bpe_chars(run, out),
            }
            rest = tail;
        }
    }

    /// BPE over the characters of `text`; characters without a token, which
    /// never merge, become their bytes' tokens.
    fn bpe_chars(&self, text: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<std::result::Result<u32, &str>> = text
            .char_indices()
            .map(|(i, c)| {
                let s = &text[i..i + c.len_utf8()];
                self.token_to_id.get(s).copied().ok_or(s)
            })
            .collect();
        loop {
            let best = syms
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| match (w[0], w[1]) {
                    (Ok(l), Ok(r)) => self.merges.get(&(l, r)).map(|&(rank, m)| (rank, i, m)),
                    _ => None,
                })
                .min_by_key(|&(r, i, _)| (r, i));
            let Some((_, i, merged)) = best else { break };
            syms[i] = Ok(merged);
            let _merged_away = syms.remove(i + 1);
        }
        for s in syms {
            match s {
                Ok(id) => out.push(id),
                Err(c) => out.extend(c.bytes().map(|b| self.byte_to_id[b as usize])),
            }
        }
    }

    /// The raw bytes a token stands for. Special tokens decode to their text.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.id_to_token.get(id as usize) else {
            return Vec::new();
        };
        if self.is_special[id as usize] {
            return tok.as_bytes().to_vec();
        }
        if self.pre == PreTokenizer::Gemma4 {
            return match self.id_to_byte.get(&id) {
                Some(&b) => vec![b],
                None => tok.replace(SPACE, " ").into_bytes(),
            };
        }
        let mut out = Vec::with_capacity(tok.len());
        for c in tok.chars() {
            match self.char_to_byte.get(&c) {
                Some(&b) => out.push(b),
                None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn metadata_int(v: &MetadataValue) -> i64 {
    match *v {
        MetadataValue::Int32(x) => x as i64,
        MetadataValue::UInt32(x) => x as i64,
        MetadataValue::Int64(x) => x,
        MetadataValue::UInt64(x) => x as i64,
        MetadataValue::Int8(x) => x as i64,
        MetadataValue::UInt8(x) => x as i64,
        MetadataValue::Int16(x) => x as i64,
        MetadataValue::UInt16(x) => x as i64,
        _ => 1,
    }
}

/// Turns streamed token bytes into text, holding back an incomplete UTF-8
/// sequence until the token that completes it arrives.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(s) => s.len(),
            // An error with no length is a truncated sequence at the end:
            // keep it for the next token. Anything else is invalid and is
            // emitted lossily.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.pending.len(),
        };
        let text = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        text
    }
}

/// The GPT-2 byte → character table: printable bytes map to themselves, the
/// rest to code points from U+0100 upwards.
fn byte_to_char_table() -> [char; 256] {
    let printable = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for (b, slot) in table.iter_mut().enumerate() {
        let b = b as u32;
        let cp = if printable(b) {
            b
        } else {
            next += 1;
            next - 1
        };
        *slot = char::from_u32(cp).expect("valid code point");
    }
    table
}

/// Qwen2 pre-tokenizer, a port of llama.cpp's hand-written matcher for
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// (the regex needs look-ahead, which the `regex` crate lacks).
pub fn split_qwen2(text: &str) -> Vec<&str> {
    split_words(text, false, 1)
}

/// Qwen3.5 pre-tokenizer (llama.cpp `qwen35`):
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
/// which differs from Qwen2's only in treating combining marks as letters.
pub fn split_qwen35(text: &str) -> Vec<&str> {
    split_words(text, true, 1)
}

/// GLM-4 pre-tokenizer (llama.cpp `chatglm-bpe` and `glm4`, the same rule as
/// `llama3`):
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
/// which differs from Qwen2's only in taking up to three digits at a time.
pub fn split_glm4(text: &str) -> Vec<&str> {
    split_words(text, false, 3)
}

/// The Qwen2 family's matcher; `digits` is the longest run of numbers that
/// stays one word.
fn split_words(text: &str, marks_are_letters: bool, digits: usize) -> Vec<&str> {
    let cps: Vec<(usize, char)> = text.char_indices().collect();
    let n = cps.len();
    let get = |i: usize| cps.get(i).map(|&(_, c)| c);
    let letter = |c: Option<char>| {
        c.is_some_and(|c| c.is_alphabetic() || (marks_are_letters && is_combining_mark(c)))
    };
    let number = |c: Option<char>| c.is_some_and(char::is_numeric);
    let space = |c: Option<char>| c.is_some_and(char::is_whitespace);
    let other = |c: Option<char>| c.is_some() && !(space(c) || letter(c) || number(c));
    let lower = |c: char| c.to_lowercase().next().unwrap_or(c);

    let mut ends = Vec::new();
    let mut pos = 0;
    while pos < n {
        let c = cps[pos].1;
        let start = pos;

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' && pos + 1 < n {
            let c1 = lower(cps[pos + 1].1);
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                pos += 2;
            } else if pos + 2 < n
                && matches!(
                    (c1, lower(cps[pos + 2].1)),
                    ('r', 'e') | ('v', 'e') | ('l', 'l')
                )
            {
                pos += 3;
            }
            if pos != start {
                ends.push(pos);
                continue;
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if !(c == '\r' || c == '\n' || number(Some(c))) && (letter(Some(c)) || letter(get(pos + 1)))
        {
            pos += 1;
            while letter(get(pos)) {
                pos += 1;
            }
            ends.push(pos);
            continue;
        }

        // \p{N}, or \p{N}{1,digits}
        if number(Some(c)) {
            pos += 1;
            while pos - start < digits && number(get(pos)) {
                pos += 1;
            }
            ends.push(pos);
            continue;
        }

        // <space>?[^\s\p{L}\p{N}]+[\r\n]*
        if other(if c == ' ' { get(pos + 1) } else { Some(c) }) {
            if c == ' ' {
                pos += 1;
            }
            while other(get(pos)) {
                pos += 1;
            }
            while matches!(get(pos), Some('\r' | '\n')) {
                pos += 1;
            }
            ends.push(pos);
            continue;
        }

        let mut n_ws = 0;
        let mut last_newline_end = 0;
        while space(get(pos + n_ws)) {
            if matches!(get(pos + n_ws), Some('\r' | '\n')) {
                last_newline_end = pos + n_ws + 1;
            }
            n_ws += 1;
        }
        pos = if last_newline_end > 0 {
            // \s*[\r\n]+
            last_newline_end
        } else if n_ws > 1 && pos + n_ws < n {
            // \s+(?!\S): leave the last space to prefix the next word
            pos + n_ws - 1
        } else if n_ws > 0 {
            // \s+
            pos + n_ws
        } else {
            pos + 1
        };
        ends.push(pos);
    }

    let byte_at = |i: usize| cps.get(i).map_or(text.len(), |&(b, _)| b);
    let mut start = 0;
    ends.into_iter()
        .map(|e| {
            let s = &text[byte_at(start)..byte_at(e)];
            start = e;
            s
        })
        .collect()
}

/// Whether `c` is a combining mark (Unicode category M) that `char::is_alphabetic`
/// does not already cover. Rust's standard library has no general-category
/// lookup, so this lists the mark ranges of the common scripts; marks of
/// rarer scripts count as punctuation, which only changes how such text is
/// split into tokens.
fn is_combining_mark(c: char) -> bool {
    const RANGES: &[(u32, u32)] = &[
        (0x0300, 0x036F), // combining diacritical marks
        (0x0483, 0x0489), // Cyrillic
        (0x0591, 0x05BD), // Hebrew points
        (0x05BF, 0x05BF),
        (0x05C1, 0x05C2),
        (0x05C4, 0x05C5),
        (0x05C7, 0x05C7),
        (0x0610, 0x061A), // Arabic
        (0x064B, 0x065F),
        (0x0670, 0x0670),
        (0x06D6, 0x06DC),
        (0x06DF, 0x06E4),
        (0x06E7, 0x06E8),
        (0x06EA, 0x06ED),
        (0x0900, 0x0903), // Devanagari .. Malayalam signs, viramas, nuktas
        (0x093A, 0x093C),
        (0x093E, 0x094F),
        (0x0951, 0x0957),
        (0x0962, 0x0963),
        (0x0981, 0x0983),
        (0x09BC, 0x09BC),
        (0x09BE, 0x09CD),
        (0x09D7, 0x09D7),
        (0x09E2, 0x09E3),
        (0x0A01, 0x0A03),
        (0x0A3C, 0x0A51),
        (0x0A70, 0x0A71),
        (0x0A75, 0x0A75),
        (0x0A81, 0x0A83),
        (0x0ABC, 0x0ABC),
        (0x0ABE, 0x0ACD),
        (0x0AE2, 0x0AE3),
        (0x0B01, 0x0B03),
        (0x0B3C, 0x0B3C),
        (0x0B3E, 0x0B57),
        (0x0B62, 0x0B63),
        (0x0B82, 0x0B82),
        (0x0BBE, 0x0BCD),
        (0x0BD7, 0x0BD7),
        (0x0C00, 0x0C04),
        (0x0C3E, 0x0C56),
        (0x0C62, 0x0C63),
        (0x0C81, 0x0C83),
        (0x0CBC, 0x0CBC),
        (0x0CBE, 0x0CD6),
        (0x0CE2, 0x0CE3),
        (0x0D00, 0x0D03),
        (0x0D3B, 0x0D3C),
        (0x0D3E, 0x0D4D),
        (0x0D57, 0x0D57),
        (0x0D62, 0x0D63),
        (0x0E31, 0x0E31), // Thai
        (0x0E34, 0x0E3A),
        (0x0E47, 0x0E4E),
        (0x0EB1, 0x0EB1), // Lao
        (0x0EB4, 0x0EBC),
        (0x0EC8, 0x0ECE),
        (0x0F18, 0x0F19), // Tibetan
        (0x0F35, 0x0F39),
        (0x0F71, 0x0F84),
        (0x1AB0, 0x1AFF), // combining diacritical marks extended
        (0x1DC0, 0x1DFF), // .. supplement
        (0x20D0, 0x20FF), // .. for symbols
        (0x302A, 0x302F), // CJK tone marks
        (0x3099, 0x309A), // kana voicing marks
        (0xFE00, 0xFE0F), // variation selectors
        (0xFE20, 0xFE2F), // combining half marks
        (0xE0100, 0xE01EF),
    ];
    let c = c as u32;
    RANGES.iter().any(|&(lo, hi)| (lo..=hi).contains(&c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_byte_table_is_a_bijection_with_printable_identity() {
        let t = byte_to_char_table();
        let unique: std::collections::HashSet<char> = t.iter().copied().collect();
        assert_eq!(unique.len(), 256);
        assert_eq!(t[b'a' as usize], 'a');
        assert_eq!(t[b' ' as usize], 'Ġ'); // U+0120, the well-known GPT-2 space
        assert_eq!(t[b'\n' as usize], 'Ċ'); // U+010A
    }

    #[test]
    fn test_split_qwen2_matches_regex_semantics() {
        let cases: &[(&str, &[&str])] = &[
            ("Hello world", &["Hello", " world"]),
            (
                "I'm here, they'LL go",
                &["I", "'m", " here", ",", " they", "'LL", " go"],
            ),
            ("x = 123;", &["x", " =", " ", "1", "2", "3", ";"]),
            ("a  b", &["a", " ", " b"]),
            ("line1\n\n  next", &["line", "1", "\n\n", " ", " next"]),
            ("end  ", &["end", "  "]),
            ("fn(){}\r\n", &["fn", "(){}\r\n"]),
            ("héllo 世界", &["héllo", " 世界"]),
            (" !!", &[" !!"]),
        ];
        for (text, want) in cases {
            assert_eq!(split_qwen2(text), *want, "splitting {text:?}");
        }
    }

    #[test]
    fn test_split_qwen35_keeps_combining_marks_in_words() {
        // e + U+0301 (combining acute) is one word for qwen35; qwen2 splits
        // the mark off as punctuation.
        let text = "cafe\u{301} ok";
        assert_eq!(split_qwen35(text), ["cafe\u{301}", " ok"]);
        assert_eq!(split_qwen2(text), ["cafe", "\u{301}", " ok"]);
        // A leading mark starts a word, and like a letter it takes one
        // preceding punctuation character as the optional prefix.
        assert_eq!(split_qwen35("\u{301}a!\u{301}"), ["\u{301}a", "!\u{301}"]);
        // Everything else splits as qwen2 does.
        for text in [
            "Hello world",
            "I'm here, they'LL go",
            "x = 123;",
            "line1\n\n  next",
            "héllo 世界",
        ] {
            assert_eq!(split_qwen35(text), split_qwen2(text), "splitting {text:?}");
        }
    }

    #[test]
    fn test_split_covers_input_exactly() {
        let text = "def f(x):\n    return x**2  # ok\n\n\tdone 'quoted' ünïcode 42";
        assert_eq!(split_qwen2(text).concat(), text);
    }

    /// A small vocabulary: every byte, a few merges, and two special tokens.
    fn tiny() -> ByteBpeTokenizer {
        tiny_with(PreTokenizer::Qwen2)
    }

    /// [`tiny`] with another pre-tokenizer; it also has a token `Ġwor` that
    /// no merge makes.
    fn tiny_with(pre: PreTokenizer) -> ByteBpeTokenizer {
        let table = byte_to_char_table();
        let mut tokens: Vec<String> = table.iter().map(|c| c.to_string()).collect();
        let mut types = vec![1i64; 256];
        for t in ["he", "ll", "hell", "hello", "Ġw", "Ġwo", "Ġwor"] {
            tokens.push(t.to_string());
            types.push(1);
        }
        for t in ["<|im_start|>", "<|im_end|>"] {
            tokens.push(t.to_string());
            types.push(TOKEN_TYPE_CONTROL);
        }
        let merges: Vec<String> = ["h e", "l l", "he ll", "hell o", "Ġ w", "Ġw o"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        ByteBpeTokenizer::new(tokens, &types, &merges, 264, pre).unwrap()
    }

    /// A small Gemma 4-style vocabulary: `<0xXX>` byte tokens, a few
    /// characters and merges, newline runs and a special token.
    fn tiny_gemma() -> ByteBpeTokenizer {
        let mut tokens: Vec<String> = vec!["<eos>".into(), "<|turn>".into()];
        let mut types = vec![TOKEN_TYPE_CONTROL; 2];
        for b in 0..=255u8 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(TOKEN_TYPE_BYTE);
        }
        for t in ["h", "i", "▁", "!", "\n", "\n\n", "hi", "▁hi", "é"] {
            tokens.push(t.to_string());
            types.push(1);
        }
        let merges: Vec<String> = ["h i", "▁ hi"].iter().map(|s| s.to_string()).collect();
        ByteBpeTokenizer::new(tokens, &types, &merges, 0, PreTokenizer::Gemma4).unwrap()
    }

    #[test]
    fn test_split_glm4_groups_up_to_three_digits() {
        assert_eq!(
            split_glm4("abc 12345 x'S 7"),
            ["abc", " ", "123", "45", " x", "'S", " ", "7"]
        );
        assert_eq!(split_qwen2("12345"), ["1", "2", "3", "4", "5"]);
    }

    #[test]
    fn test_glm4_takes_words_that_are_tokens_whole() {
        let whole = tiny_with(PreTokenizer::Glm4 { whole_words: true });
        let merged = tiny_with(PreTokenizer::Glm4 { whole_words: false });
        let id = |t: &str| whole.token_to_id[t];
        assert_eq!(whole.encode("hello wor"), [id("hello"), id("Ġwor")]);
        assert_eq!(
            merged.encode("hello wor"),
            [id("hello"), id("Ġwo"), id("r")]
        );
        assert_eq!(whole.decode(&whole.encode("hello wor")), "hello wor");
    }

    #[test]
    fn test_gemma4_spaces_newlines_and_byte_fallback() {
        let tok = tiny_gemma();
        let id = |t: &str| tok.token_id(t).unwrap();
        // "▁hi" merges across the space; "\n\n" is one token; "z" has no
        // token and falls back to its byte; "é" is a token of its own.
        let ids = tok.encode("<|turn>hi hi\n\nz!é");
        assert_eq!(
            ids,
            [
                id("<|turn>"),
                id("hi"),
                id("▁hi"),
                id("\n\n"),
                id("<0x7A>"),
                id("!"),
                id("é")
            ]
        );
        assert_eq!(tok.decode(&ids), "<|turn>hi hi\n\nz!é");
        // A character without a token becomes all of its bytes.
        let ids = tok.encode("ü");
        assert_eq!(ids, [id("<0xC3>"), id("<0xBC>")]);
        assert_eq!(tok.decode(&ids), "ü");
    }

    #[test]
    fn test_bpe_merges_by_rank_and_falls_back_to_bytes() {
        let tok = tiny();
        let ids = tok.encode("hello wo!");
        let pieces: Vec<String> = ids
            .iter()
            .map(|&i| String::from_utf8(tok.token_bytes(i)).unwrap())
            .collect();
        assert_eq!(pieces, ["hello", " wo", "!"]);
        assert_eq!(tok.decode(&ids), "hello wo!");
    }

    #[test]
    fn test_special_tokens_are_matched_verbatim() {
        let tok = tiny();
        let start = tok.token_id("<|im_start|>").unwrap();
        let end = tok.token_id("<|im_end|>").unwrap();
        let ids = tok.encode("<|im_start|>hello<|im_end|>\n");
        assert_eq!(ids.first(), Some(&start));
        assert!(ids.contains(&end));
        assert_eq!(tok.decode(&ids), "<|im_start|>hello<|im_end|>\n");
    }

    #[test]
    fn test_utf8_stream_holds_back_partial_characters() {
        let mut s = Utf8Stream::default();
        let bytes = "é世".as_bytes();
        assert_eq!(s.push(&bytes[..1]), "");
        assert_eq!(s.push(&bytes[1..3]), "é");
        assert_eq!(s.push(&bytes[3..]), "世");
    }
}

/// Checks against a real Qwen vocabulary. Set SSD_LLM_QWEN_GGUF to the first
/// file of a Qwen2/Qwen3 GGUF (only its header is read) and run with
/// `cargo test -- --ignored`.
#[cfg(test)]
mod real_vocab_tests {
    use super::*;

    fn tokenizer() -> Option<ByteBpeTokenizer> {
        let path = std::env::var("SSD_LLM_QWEN_GGUF").ok()?;
        let g = crate::model::gguf::GgufFile::open(std::path::Path::new(&path)).ok()?;
        Some(ByteBpeTokenizer::from_metadata(&g.metadata).unwrap())
    }

    #[test]
    #[ignore = "needs SSD_LLM_QWEN_GGUF"]
    fn test_qwen_vocab_known_ids_and_roundtrip() {
        let Some(tok) = tokenizer() else {
            eprintln!("SSD_LLM_QWEN_GGUF not set");
            return;
        };
        assert_eq!(tok.encode("Hello, world!"), [9707, 11, 1879, 0]);
        assert_eq!(tok.token_id("<|im_start|>"), Some(151644));
        assert_eq!(tok.token_id("<|im_end|>"), Some(151645));
        for text in [
            "<|im_start|>user\nWrite a function.<|im_end|>\n<|im_start|>assistant\n",
            "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
            "Prices: $1,234.56 — 3x faster! I'm sure they'll agree.\r\n\tTabs\tand  spaces  ",
            "Unicode: héllo wörld, 日本語のテキスト, emoji 🚀🎉, Ελληνικά",
        ] {
            let ids = tok.encode(text);
            eprintln!("{} tokens: {:?}", ids.len(), ids);
            assert_eq!(tok.decode(&ids), text);
        }
    }

    #[test]
    #[ignore = "needs SSD_LLM_GEMMA4_GGUF"]
    fn test_gemma4_vocab_roundtrip() {
        let Some(tok) = std::env::var("SSD_LLM_GEMMA4_GGUF").ok().map(|p| {
            let g = crate::model::gguf::GgufFile::open(std::path::Path::new(&p)).unwrap();
            ByteBpeTokenizer::from_metadata(&g.metadata).unwrap()
        }) else {
            eprintln!("SSD_LLM_GEMMA4_GGUF not set");
            return;
        };
        for text in [
            "<|turn>user\nWrite a short Python function that checks whether a number is prime, and explain how it works.<turn|>\n<|turn>model\n",
            "def fib(n):\n    if n < 2:\n        return n\n\n\n    return fib(n - 1)\n",
            "Unicode: héllo wörld, 日本語のテキスト, emoji 🚀🎉,  two  spaces\ttab",
        ] {
            let ids = tok.encode(text);
            let pieces: Vec<String> = ids
                .iter()
                .map(|&i| String::from_utf8_lossy(&tok.token_bytes(i)).into_owned())
                .collect();
            eprintln!("{} tokens: {:?}\n{:?}", ids.len(), ids, pieces);
            assert_eq!(tok.decode(&ids), text);
        }
    }
}
