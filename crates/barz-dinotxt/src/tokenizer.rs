//! OpenAI CLIP byte-level BPE tokenizer matching `facebookresearch/dinov3`'s
//! `dinov3.eval.text.tokenizer.Tokenizer` (`SimpleTokenizer`).
//!
//! Loads directly from the user-supplied `bpe_simple_vocab_16e6.txt.gz` (or uncompressed
//! merges text) with zero external regex crates. Valid UTF-8 text is HTML-unescaped (two
//! passes), whitespace-collapsed, lowercased, pretokenized using CLIP's Unicode letter/digit
//! pattern, byte-level BPE encoded, wrapped in `<|startoftext|>` (`49406`) and
//! `<|endoftext|>` (`49407`), truncated to `context_length` (`77`) with `<|endoftext|>`
//! preserved in the final slot, and zero-padded (`0`).
//!
//! Companion vocabulary (`bpe_simple_vocab_16e6.txt.gz`) is NOT bundled in this repository
//! and is distributed under the MIT License (Copyright (c) 2021 OpenAI; see `NOTICE`).

use crate::{Error, Result};
use flate2::read::GzDecoder;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

/// Number of BPE merge lines taken from `bpe_simple_vocab_16e6.txt.gz` (matches CLIP:
/// `49152 - 256 - 2 = 48894`, producing `256 + 256 + 48894 + 2 = 49408` tokens).
pub const CLIP_NUM_MERGES: usize = 49_152 - 256 - 2;

/// Pure-Rust CLIP byte-level BPE tokenizer for `dino.txt`.
#[derive(Debug, Clone)]
pub struct ClipTokenizer {
    encoder: HashMap<String, i32>,
    decoder: HashMap<i32, String>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    sot_token_id: i32,
    eot_token_id: i32,
    pad_token_id: i32,
    context_length: usize,
}

impl ClipTokenizer {
    /// Loads `bpe_simple_vocab_16e6.txt.gz` (gzip-compressed) or an uncompressed `.txt` merges file.
    pub fn from_file(path: &Path, context_length: usize) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let text = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
            let mut dec = GzDecoder::new(&bytes[..]);
            let mut out = String::new();
            dec.read_to_string(&mut out)
                .map_err(|e| Error::Io(format!("gzip decode {}: {e}", path.display())))?;
            out
        } else {
            String::from_utf8(bytes).map_err(|e| Error::Config(format!("invalid UTF-8 in {}: {e}", path.display())))?
        };
        Self::from_bpe_merges_str(&text, context_length, Some(CLIP_NUM_MERGES))
    }

    /// Builds a CLIP tokenizer from raw BPE merges text (line 0 is `#version: ...`, followed by
    /// `first second` merge pairs). Pass `max_merges = Some(CLIP_NUM_MERGES)` for the full
    /// 49,408-token OpenAI vocabulary or `None` for small synthetic vocabularies in unit tests.
    pub fn from_bpe_merges_str(text: &str, context_length: usize, max_merges: Option<usize>) -> Result<Self> {
        if context_length < 2 {
            return Err(Error::Config(format!(
                "context_length ({context_length}) must be >= 2 for SOT + EOT"
            )));
        }
        let byte_encoder = clip_bytes_to_unicode();
        let mut byte_decoder = HashMap::with_capacity(256);
        for (b, &ch) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(ch, b as u8);
        }

        // Always skip line 0 (header line, e.g. `#version: 0.2` or OpenAI's
        // `"bpe_simple_vocab_16e6.txt#version: 0.2`), matching CLIP's `merges[1 : ...]`.
        let mut lines = text.lines();
        let _header = lines.next();
        let mut raw_merges: Vec<(String, String)> = Vec::new();
        let parse_merge = |line: &str| -> Option<(String, String)> {
            let mut parts = line.split_whitespace();
            match (parts.next(), parts.next(), parts.next()) {
                (Some(a), Some(b), None) => Some((a.to_owned(), b.to_owned())),
                _ => None,
            }
        };
        for line in lines {
            if let Some(limit) = max_merges
                && raw_merges.len() >= limit
            {
                break;
            }
            if !line.trim().is_empty()
                && let Some(m) = parse_merge(line)
            {
                raw_merges.push(m);
            }
        }
        if let Some(limit) = max_merges
            && raw_merges.len() != limit
        {
            return Err(Error::Config(format!(
                "expected {limit} CLIP BPE merges, found {}",
                raw_merges.len()
            )));
        }

        // Exact CLIP vocab order:
        // 1) 256 byte-to-unicode symbols in `bytes_to_unicode()` insertion order
        // 2) those 256 symbols with `</w>` suffix
        // 3) concatenated merge pairs
        // 4) `<|startoftext|>`, `<|endoftext|>`
        let ordered_bytes = clip_byte_order();
        let mut vocab: Vec<String> = Vec::with_capacity(512 + raw_merges.len() + 2);
        for &b in &ordered_bytes {
            vocab.push(byte_encoder[b as usize].to_string());
        }
        for &b in &ordered_bytes {
            vocab.push(format!("{}</w>", byte_encoder[b as usize]));
        }
        let mut bpe_ranks = HashMap::with_capacity(raw_merges.len());
        for (rank, (a, b)) in raw_merges.into_iter().enumerate() {
            vocab.push(format!("{a}{b}"));
            bpe_ranks.insert((a, b), rank);
        }
        vocab.push("<|startoftext|>".to_owned());
        vocab.push("<|endoftext|>".to_owned());

        let mut encoder = HashMap::with_capacity(vocab.len());
        let mut decoder = HashMap::with_capacity(vocab.len());
        for (id, piece) in vocab.into_iter().enumerate() {
            let id_i32 = id as i32;
            encoder.insert(piece.clone(), id_i32);
            decoder.insert(id_i32, piece);
        }
        let sot_token_id = *encoder.get("<|startoftext|>").unwrap();
        let eot_token_id = *encoder.get("<|endoftext|>").unwrap();

        Ok(Self {
            encoder,
            decoder,
            bpe_ranks,
            byte_encoder,
            byte_decoder,
            sot_token_id,
            eot_token_id,
            pad_token_id: 0,
            context_length,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.encoder.len()
    }

    pub fn context_length(&self) -> usize {
        self.context_length
    }

    pub fn sot_token_id(&self) -> i32 {
        self.sot_token_id
    }

    pub fn eot_token_id(&self) -> i32 {
        self.eot_token_id
    }

    pub fn pad_token_id(&self) -> i32 {
        self.pad_token_id
    }

    /// Encodes `text` to the raw unpadded CLIP BPE token IDs (without SOT/EOT).
    pub fn encode_raw(&self, text: &str) -> Vec<i32> {
        let cleaned = whitespace_clean(&basic_clean(text)).to_lowercase();
        let mut out = Vec::new();
        for tok in clip_pretokenize(&cleaned) {
            if tok == "<|startoftext|>" {
                out.push(self.sot_token_id);
                continue;
            }
            if tok == "<|endoftext|>" {
                out.push(self.eot_token_id);
                continue;
            }
            let mapped: String = tok.as_bytes().iter().map(|&b| self.byte_encoder[b as usize]).collect();
            for piece in self.bpe(&mapped) {
                if let Some(&id) = self.encoder.get(&piece) {
                    out.push(id);
                }
            }
        }
        out
    }

    /// Tokenizes `text` into a fixed `context_length` (`77`) sequence matching
    /// `dinov3.eval.text.tokenizer.Tokenizer.tokenize`:
    /// `[SOT, ...tokens..., EOT, 0, 0, ...]`, truncating long inputs so `result[context_length - 1] == EOT`.
    pub fn tokenize_one(&self, text: &str) -> Vec<i32> {
        let mut tokens = Vec::with_capacity(self.context_length);
        tokens.push(self.sot_token_id);
        tokens.extend(self.encode_raw(text));
        tokens.push(self.eot_token_id);
        if tokens.len() > self.context_length {
            tokens.truncate(self.context_length);
            tokens[self.context_length - 1] = self.eot_token_id;
        }
        tokens.resize(self.context_length, self.pad_token_id);
        tokens
    }

    /// Tokenizes a batch of texts into `[texts.len(), context_length]` token rows.
    pub fn tokenize(&self, texts: &[&str]) -> Vec<Vec<i32>> {
        texts.iter().map(|t| self.tokenize_one(t)).collect()
    }

    /// Decodes CLIP token IDs back into readable UTF-8 text (skipping SOT/EOT/PAD when stripped
    /// by caller, or rendering full piece stream matching `SimpleTokenizer.decode`).
    pub fn decode(&self, tokens: &[i32]) -> String {
        let mut chars = String::new();
        for &id in tokens {
            if id == self.sot_token_id || id == self.eot_token_id || id == self.pad_token_id {
                continue;
            }
            if let Some(piece) = self.decoder.get(&id) {
                chars.push_str(piece);
            }
        }
        let bytes: Vec<u8> = chars
            .chars()
            .filter_map(|c| self.byte_decoder.get(&c).copied())
            .collect();
        String::from_utf8_lossy(&bytes).replace("</w>", " ").trim().to_owned()
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let chars: Vec<char> = token.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        let mut word: Vec<String> = chars[..chars.len() - 1].iter().map(|c| c.to_string()).collect();
        word.push(format!("{}</w>", chars[chars.len() - 1]));

        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for pair in word.windows(2) {
                let key = (pair[0].clone(), pair[1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&key)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = Some(key);
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut next = Vec::with_capacity(word.len());
            let mut i = 0usize;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    next.push(format!("{first}{second}"));
                    i += 2;
                } else {
                    next.push(word[i].clone());
                    i += 1;
                }
            }
            word = next;
        }
        word
    }
}

/// Exact byte insertion order of OpenAI CLIP's `bytes_to_unicode()`.
fn clip_byte_order() -> [u8; 256] {
    let mut order = [0u8; 256];
    let mut used = [false; 256];
    let mut idx = 0usize;
    for b in (b'!'..=b'~').chain(0xA1u8..=0xACu8).chain(0xAEu8..=0xFFu8) {
        order[idx] = b;
        used[b as usize] = true;
        idx += 1;
    }
    for b in 0u8..=255u8 {
        if !used[b as usize] {
            order[idx] = b;
            idx += 1;
        }
    }
    debug_assert_eq!(idx, 256);
    order
}

/// GPT-2 / CLIP byte-to-unicode lookup table.
fn clip_bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut used = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1u8..=0xACu8).chain(0xAEu8..=0xFFu8) {
        table[b as usize] = b as char;
        used[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0..=255usize {
        if !used[b] {
            table[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

/// Double HTML unescape + trim matching CLIP's `basic_clean` for valid UTF-8 strings.
fn basic_clean(text: &str) -> String {
    let once = html_unescape_once(text);
    html_unescape_once(&once).trim().to_owned()
}

fn html_unescape_once(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&'
            && let Some(rel_semi) = s[i..].find(';')
            && rel_semi <= 12
        {
            let entity = &s[i + 1..i + rel_semi];
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{00A0}'),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16).ok().and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => entity[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                i += rel_semi + 1;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn whitespace_clean(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut first = true;
    for part in text.split_whitespace() {
        if !first {
            out.push(' ');
        }
        out.push_str(part);
        first = false;
    }
    out
}

/// Pure-Rust implementation of CLIP's pretokenization regex on already-lowercased text:
/// `<|startoftext|>|<|endoftext|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+`
fn clip_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        let rest = &text[i..];
        let ch = rest.chars().next().unwrap();
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        if rest.starts_with("<|startoftext|>") {
            out.push(&text[i..i + 15]);
            i += 15;
            continue;
        }
        if rest.starts_with("<|endoftext|>") {
            out.push(&text[i..i + 13]);
            i += 13;
            continue;
        }
        if ch == '\''
            && let Some(len) = match_contraction(rest)
        {
            out.push(&text[i..i + len]);
            i += len;
            continue;
        }
        if ch.is_alphabetic() {
            let start = i;
            i += ch.len_utf8();
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[start..i]);
            continue;
        }
        if ch.is_numeric() {
            // Note: `[\p{N}]` matches ONE digit at a time in CLIP!
            out.push(&text[i..i + ch.len_utf8()]);
            i += ch.len_utf8();
            continue;
        }
        // `[^\s\p{L}\p{N}]+`, stopping before `<|startoftext|>`, `<|endoftext|>`, or contractions
        // when encountered at the start of a new regex token (note regex matches greedily here,
        // so only the leading token check above applies to contractions/specials).
        let start = i;
        i += ch.len_utf8();
        while i < bytes.len() {
            let c = text[i..].chars().next().unwrap();
            if c.is_whitespace() || c.is_alphabetic() || c.is_numeric() {
                break;
            }
            i += c.len_utf8();
        }
        out.push(&text[start..i]);
    }
    out
}

fn match_contraction(rest: &str) -> Option<usize> {
    for pat in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
        if rest.starts_with(pat) {
            return Some(pat.len());
        }
    }
    None
}
