//! Pure-Rust OpenAI Whisper / GPT-2 byte-level BPE tokenizer matching Hugging Face
//! `WhisperTokenizer` (`vocab.json` + `merges.txt` + `added_tokens.json` or `tokenizer.json`).

use crate::{Error, Result};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// Byte-level BPE tokenizer for Whisper prompts and decoded transcripts.
#[derive(Debug, Clone)]
pub struct WhisperTokenizer {
    encoder: HashMap<String, i32>,
    decoder: HashMap<i32, String>,
    special_ids: BTreeSet<i32>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
}

impl WhisperTokenizer {
    /// Loads from a model directory containing `vocab.json` + `merges.txt` (and optional
    /// `added_tokens.json`), or falls back to `tokenizer.json`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        if vocab_path.exists() && merges_path.exists() {
            let vocab = std::fs::read(&vocab_path).map_err(|e| Error::Io(format!("{}: {e}", vocab_path.display())))?;
            let merges = std::fs::read_to_string(&merges_path)
                .map_err(|e| Error::Io(format!("{}: {e}", merges_path.display())))?;
            let added_path = dir.join("added_tokens.json");
            let added = if added_path.exists() {
                Some(std::fs::read(&added_path).map_err(|e| Error::Io(format!("{}: {e}", added_path.display())))?)
            } else {
                None
            };
            Self::from_vocab_merges_added(&vocab, &merges, added.as_deref())
        } else {
            let tok_path = dir.join("tokenizer.json");
            let bytes = std::fs::read(&tok_path)
                .map_err(|e| Error::Io(format!("no vocab.json+merges.txt or {}: {e}", tok_path.display())))?;
            Self::from_tokenizer_json(&bytes)
        }
    }

    pub fn from_vocab_merges_added(
        vocab_json: &[u8],
        merges_txt: &str,
        added_tokens_json: Option<&[u8]>,
    ) -> Result<Self> {
        let mut encoder: HashMap<String, i32> =
            serde_json::from_slice(vocab_json).map_err(|e| Error::Config(format!("invalid vocab.json: {e}")))?;
        let mut special_ids = BTreeSet::new();
        if let Some(&eos) = encoder.get("<|endoftext|>") {
            special_ids.insert(eos);
        }
        if let Some(bytes) = added_tokens_json {
            let added: HashMap<String, i32> =
                serde_json::from_slice(bytes).map_err(|e| Error::Config(format!("invalid added_tokens.json: {e}")))?;
            for (tok, id) in added {
                special_ids.insert(id);
                encoder.insert(tok, id);
            }
        }
        let mut bpe_ranks = HashMap::new();
        for (idx, line) in merges_txt.lines().enumerate() {
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            let mut parts = line.split(' ');
            if let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) {
                bpe_ranks.insert((a.to_owned(), b.to_owned()), idx);
            }
        }
        Ok(Self::build(encoder, special_ids, bpe_ranks))
    }

    pub fn from_tokenizer_json(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| Error::Config(format!("invalid tokenizer.json: {e}")))?;
        let model = v
            .get("model")
            .ok_or_else(|| Error::Config("tokenizer.json missing model".into()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|x| x.as_object())
            .ok_or_else(|| Error::Config("tokenizer.json missing model.vocab".into()))?;
        let mut encoder = HashMap::with_capacity(vocab_obj.len());
        for (k, id) in vocab_obj {
            let id = id
                .as_i64()
                .ok_or_else(|| Error::Config(format!("non-integer vocab id for {k:?}")))? as i32;
            encoder.insert(k.clone(), id);
        }
        let mut special_ids = BTreeSet::new();
        if let Some(&eos) = encoder.get("<|endoftext|>") {
            special_ids.insert(eos);
        }
        if let Some(added) = v.get("added_tokens").and_then(|x| x.as_array()) {
            for entry in added {
                if let (Some(content), Some(id)) = (
                    entry.get("content").and_then(|x| x.as_str()),
                    entry.get("id").and_then(|x| x.as_i64()),
                ) {
                    encoder.insert(content.to_owned(), id as i32);
                    if entry.get("special").and_then(|x| x.as_bool()).unwrap_or(true) {
                        special_ids.insert(id as i32);
                    }
                }
            }
        }
        let merges_arr = model
            .get("merges")
            .and_then(|x| x.as_array())
            .ok_or_else(|| Error::Config("tokenizer.json missing model.merges".into()))?;
        let mut bpe_ranks = HashMap::with_capacity(merges_arr.len());
        for (idx, entry) in merges_arr.iter().enumerate() {
            if let Some(s) = entry.as_str() {
                let mut parts = s.split(' ');
                if let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) {
                    bpe_ranks.insert((a.to_owned(), b.to_owned()), idx);
                }
            } else if let Some(pair) = entry.as_array()
                && pair.len() == 2
                && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
            {
                bpe_ranks.insert((a.to_owned(), b.to_owned()), idx);
            }
        }
        Ok(Self::build(encoder, special_ids, bpe_ranks))
    }

    /// Looks up the ID of a token (including special tokens from `added_tokens.json`).
    pub fn token_id(&self, token: &str) -> Option<i32> {
        self.encoder.get(token).copied()
    }

    fn build(
        encoder: HashMap<String, i32>,
        special_ids: BTreeSet<i32>,
        bpe_ranks: HashMap<(String, String), usize>,
    ) -> Self {
        let mut decoder = HashMap::with_capacity(encoder.len());
        for (tok, &id) in &encoder {
            decoder.insert(id, tok.clone());
        }
        let byte_encoder = gpt2_bytes_to_unicode();
        let mut byte_decoder = HashMap::with_capacity(256);
        for (b, &ch) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(ch, b as u8);
        }
        Self {
            encoder,
            decoder,
            special_ids,
            bpe_ranks,
            byte_encoder,
            byte_decoder,
        }
    }

    /// Encodes plain UTF-8 text via GPT-2 byte-level BPE (no special tokens).
    pub fn encode_text(&self, text: &str) -> Result<Vec<i32>> {
        let mut ids = Vec::new();
        for piece in gpt2_pretokenize(text) {
            let encoded: String = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[b as usize])
                .collect();
            for sym in self.bpe(&encoded) {
                let id = self
                    .encoder
                    .get(&sym)
                    .copied()
                    .ok_or_else(|| Error::Input(format!("token {sym:?} missing from Whisper vocab")))?;
                ids.push(id);
            }
        }
        Ok(ids)
    }

    /// Encodes an `initial_prompt` into `[prev_sot_id, prompt_token_ids...]` matching
    /// Hugging Face `WhisperTokenizer.get_prompt_ids` (prepends a single space to `text.trim()`,
    /// refuses embedded special tokens and prompts longer than `max_prompt_tokens`).
    pub fn encode_prompt(&self, text: &str, prev_sot_id: i32, max_prompt_tokens: usize) -> Result<Vec<i32>> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        // Refuse special-token literals such as `<|endoftext|>` inside prompt text.
        if trimmed.contains("<|") && trimmed.contains("|>") {
            for &sid in &self.special_ids {
                if let Some(tok) = self.decoder.get(&sid)
                    && trimmed.contains(tok.as_str())
                {
                    return Err(Error::Input(format!(
                        "initial_prompt must not contain special token {tok:?}"
                    )));
                }
            }
        }
        let prefixed = format!(" {trimmed}");
        let body = self.encode_text(&prefixed)?;
        if body.len() + 1 > max_prompt_tokens {
            return Err(Error::Input(format!(
                "initial_prompt encodes to {} tokens (with <|startofprev|>), exceeding limit {max_prompt_tokens}",
                body.len() + 1
            )));
        }
        let mut out = Vec::with_capacity(body.len() + 1);
        out.push(prev_sot_id);
        out.extend(body);
        Ok(out)
    }

    /// Decodes token IDs back to UTF-8 text, optionally skipping Whisper special/timestamp tokens.
    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> String {
        let mut raw_bytes = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.special_ids.contains(&id) {
                continue;
            }
            if let Some(tok) = self.decoder.get(&id) {
                if self.special_ids.contains(&id) {
                    raw_bytes.extend_from_slice(tok.as_bytes());
                } else {
                    for ch in tok.chars() {
                        if let Some(&b) = self.byte_decoder.get(&ch) {
                            raw_bytes.push(b);
                        }
                    }
                }
            }
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }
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
            let mut i = 0;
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

fn gpt2_bytes_to_unicode() -> [char; 256] {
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

/// Exact GPT-2 pre-tokenization regex:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn gpt2_pretokenize(text: &str) -> Vec<&str> {
    const CONTRACTIONS: [&str; 7] = ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"];
    let mut out = Vec::new();
    let len = text.len();
    let mut i = 0;
    while i < len {
        let rest = &text[i..];
        if let Some(&c) = CONTRACTIONS.iter().find(|&&c| rest.starts_with(c)) {
            out.push(&text[i..i + c.len()]);
            i += c.len();
            continue;
        }

        let ch = rest.chars().next().unwrap();
        // Optional single ASCII space followed by letters, digits, or non-space/letter/digit punctuation.
        if ch == ' ' && i + 1 < len {
            let next = text[i + 1..].chars().next().unwrap();
            if next.is_alphabetic() {
                let start = i;
                i += 1 + next.len_utf8();
                while i < len {
                    let c2 = text[i..].chars().next().unwrap();
                    if c2.is_alphabetic() {
                        i += c2.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&text[start..i]);
                continue;
            } else if next.is_numeric() {
                let start = i;
                i += 1 + next.len_utf8();
                while i < len {
                    let c2 = text[i..].chars().next().unwrap();
                    if c2.is_numeric() {
                        i += c2.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&text[start..i]);
                continue;
            } else if !next.is_whitespace() {
                let start = i;
                i += 1 + next.len_utf8();
                while i < len {
                    let c2 = text[i..].chars().next().unwrap();
                    if !c2.is_whitespace() && !c2.is_alphabetic() && !c2.is_numeric() {
                        i += c2.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&text[start..i]);
                continue;
            }
        }

        if ch.is_alphabetic() {
            let start = i;
            i += ch.len_utf8();
            while i < len {
                let c2 = text[i..].chars().next().unwrap();
                if c2.is_alphabetic() {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[start..i]);
        } else if ch.is_numeric() {
            let start = i;
            i += ch.len_utf8();
            while i < len {
                let c2 = text[i..].chars().next().unwrap();
                if c2.is_numeric() {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[start..i]);
        } else if !ch.is_whitespace() {
            let start = i;
            i += ch.len_utf8();
            while i < len {
                let c2 = text[i..].chars().next().unwrap();
                if !c2.is_whitespace() && !c2.is_alphabetic() && !c2.is_numeric() {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[start..i]);
        } else {
            // Whitespace run: `\s+(?!\S)|\s+` splits off the last whitespace char if followed by non-whitespace.
            let start = i;
            let mut last_ws_start = i;
            i += ch.len_utf8();
            while i < len {
                let c2 = text[i..].chars().next().unwrap();
                if c2.is_whitespace() {
                    last_ws_start = i;
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            if i < len && last_ws_start > start {
                out.push(&text[start..last_ws_start]);
                i = last_ws_start;
            } else {
                out.push(&text[start..i]);
            }
        }
    }
    out
}
