//! A Hugging Face `tokenizer.json` with a BPE model, as Hugging Face's tokenizers runs it:
//!
//! 1. added tokens are split out of the raw text, the longest at the leftmost position;
//! 2. the rest is normalized (only `Replace` of one string by another is supported);
//! 3. pre-tokenized (only `Split` on a string is supported);
//! 4. each piece is split into characters, a character the vocabulary lacks becoming its
//!    UTF-8 bytes (byte fallback) or the unknown token, and adjacent symbols are merged by
//!    the rank of the pair in the merge list (lowest first, the leftmost among equals);
//! 5. decoding replaces strings back, joins byte tokens into UTF-8, and concatenates.
//!
//! Or, for a byte-level model (GPT-2's kind, which Qwen's is): the pre-tokenizer is a `Split`
//! on a regular expression, every match and every stretch between matches a piece of its
//! own, then `ByteLevel`, which writes each byte of a piece as one character of a fixed
//! alphabet of 256; a piece that is a token whole is that token (`ignore_merges`), and the
//! rest are merged as above; decoding turns the characters back into bytes.
//!
//! Each stage accepts only the forms it implements and refuses the rest at load.

use super::{Error, TokenId, overlaps};
use serde_json::Value;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;

#[derive(Debug, Clone)]
pub(crate) struct HfBpe {
    vocab: HashMap<String, TokenId>,
    tokens: Vec<String>,
    /// (left, right) → (rank, merged).
    merges: HashMap<(TokenId, TokenId), (u32, TokenId)>,
    /// Added tokens, longest first, matched whole in the raw text.
    added: Vec<(String, TokenId)>,
    unk: Option<TokenId>,
    fuse_unk: bool,
    /// The id of `<0xXX>` for each byte, when the model falls back to bytes.
    bytes: Option<[TokenId; 256]>,
    /// The normalizer's `Replace`: (pattern, content).
    replace: Option<(String, String)>,
    /// The pre-tokenizer's `Split` on a string, the delimiter kept with the piece before it.
    split: Option<String>,
    /// The decoder's `Replace`: (pattern, content).
    decode_replace: Option<(String, String)>,
    /// A byte-level model's `Split`: the expression whose matches, and the stretches between
    /// them, are the pieces.
    byte_level: Option<Box<fancy_regex::Regex>>,
    /// Whether a piece that is a token whole is taken as that token, unmerged.
    ignore_merges: bool,
}

/// The character `ByteLevel` writes a byte as: itself where it prints (as Latin-1), and the
/// rest, in order, from U+0100 on. GPT-2's alphabet.
fn byte_char(byte: u8) -> char {
    let prints = |b: u8| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    if prints(byte) {
        return char::from(byte);
    }
    let before = (0..byte).filter(|&b| !prints(b)).count() as u32;
    char::from_u32(0x100 + before).expect("below U+0200")
}

#[cfg(test)]
pub(super) fn byte_char_for_test(byte: u8) -> char {
    byte_char(byte)
}

/// The byte a `ByteLevel` character stands for, if it is one of the alphabet (all of which
/// lies below U+0200).
fn char_byte(c: char) -> Option<u8> {
    static BYTES: std::sync::OnceLock<[Option<u8>; 0x200]> = std::sync::OnceLock::new();
    let bytes = BYTES.get_or_init(|| {
        let mut bytes = [None; 0x200];
        for byte in 0..=255u8 {
            bytes[byte_char(byte) as usize] = Some(byte);
        }
        bytes
    });
    bytes.get(c as usize).copied().flatten()
}

fn bad(what: impl Into<String>) -> Error {
    Error::Model(what.into())
}

fn field<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or(&Value::Null)
}

fn string_pattern(v: &Value, what: &str) -> Result<String, Error> {
    field(v, "String")
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| bad(format!("{what}: only string patterns are supported, not {v}")))
}

fn refuse(stage: &str, v: &Value) -> Error {
    bad(format!(
        "{stage} {}, which barz's tokenizer does not implement",
        serde_json::to_string(v).unwrap_or_default()
    ))
}

impl HfBpe {
    pub(crate) fn from_json(bytes: &[u8]) -> Result<Self, Error> {
        let json: Value = serde_json::from_slice(bytes).map_err(|e| bad(format!("not JSON: {e}")))?;

        let model = field(&json, "model");
        if field(model, "type") != "BPE" {
            return Err(refuse("model", field(model, "type")));
        }
        // Options that change encoding, each accepted only absent or at its neutral value.
        for (key, neutral) in [
            ("dropout", Value::from(0.0)),
            ("continuing_subword_prefix", Value::from("")),
            ("end_of_word_suffix", Value::from("")),
        ] {
            let v = field(model, key);
            if !v.is_null() && *v != neutral {
                return Err(refuse(&format!("BPE {key}"), v));
            }
        }

        let mut vocab = HashMap::new();
        let mut tokens: Vec<String> = Vec::new();
        let entries = field(model, "vocab")
            .as_object()
            .ok_or_else(|| bad("BPE vocab is not an object"))?;
        for (token, id) in entries {
            let id = id_of(id)?;
            vocab.insert(token.clone(), id);
            place(&mut tokens, id, token)?;
        }

        let mut added = Vec::new();
        for a in field(&json, "added_tokens").as_array().into_iter().flatten() {
            let content = field(a, "content")
                .as_str()
                .ok_or_else(|| bad("added token without content"))?;
            let id = id_of(field(a, "id"))?;
            for flag in ["single_word", "lstrip", "rstrip", "normalized"] {
                if field(a, flag) == true {
                    return Err(refuse(&format!("added token {content:?} with {flag}"), field(a, flag)));
                }
            }
            vocab.insert(content.to_owned(), id);
            place(&mut tokens, id, content)?;
            added.push((content.to_owned(), id));
        }
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));

        let mut merges = HashMap::new();
        let list = field(model, "merges")
            .as_array()
            .ok_or_else(|| bad("BPE merges is not a list"))?;
        for (rank, m) in list.iter().enumerate() {
            let (left, right) = match m {
                Value::Array(pair) if pair.len() == 2 => (pair[0].as_str(), pair[1].as_str()),
                Value::String(s) => match s.split_once(' ') {
                    Some((l, r)) => (Some(l), Some(r)),
                    None => (None, None),
                },
                _ => (None, None),
            };
            let (Some(left), Some(right)) = (left, right) else {
                return Err(bad(format!("merge {rank} is not a pair: {m}")));
            };
            let id = |s: &str| {
                vocab
                    .get(s)
                    .copied()
                    .ok_or_else(|| bad(format!("merge {rank} names {s:?}, not in the vocabulary")))
            };
            let merged = id(&format!("{left}{right}"))?;
            let rank = u32::try_from(rank).map_err(|_| bad("more than 2^32 merges"))?;
            merges.entry((id(left)?, id(right)?)).or_insert((rank, merged));
        }

        let unk = match field(model, "unk_token") {
            Value::Null => None,
            Value::String(s) => Some(
                *vocab
                    .get(s)
                    .ok_or_else(|| bad(format!("unk_token {s:?} not in the vocabulary")))?,
            ),
            other => return Err(refuse("unk_token", other)),
        };
        let bytes = if field(model, "byte_fallback") == true {
            let mut ids = [0; 256];
            for (b, id) in ids.iter_mut().enumerate() {
                let piece = format!("<0x{b:02X}>");
                *id = *vocab
                    .get(&piece)
                    .ok_or_else(|| bad(format!("byte_fallback without {piece}")))?;
            }
            Some(ids)
        } else {
            None
        };

        let normalizer = field(&json, "normalizer");
        let replace = match field(normalizer, "type").as_str() {
            None if normalizer.is_null() => None,
            Some("Replace") => Some((
                string_pattern(field(normalizer, "pattern"), "normalizer Replace")?,
                field(normalizer, "content")
                    .as_str()
                    .ok_or_else(|| bad("normalizer Replace without content"))?
                    .to_owned(),
            )),
            _ => return Err(refuse("normalizer", normalizer)),
        };

        let pre = field(&json, "pre_tokenizer");
        // `ByteLevel` as barz implements it: no space put before the text, and no splitting
        // of its own (the `Split` before it has done that).
        let plain_byte_level = |v: &Value| {
            field(v, "type") == "ByteLevel" && field(v, "add_prefix_space") == false && field(v, "use_regex") == false
        };
        let mut byte_level = None;
        let split = match field(pre, "type").as_str() {
            None if pre.is_null() => None,
            Some("Split") if field(pre, "behavior") == "MergedWithPrevious" && field(pre, "invert") == false => {
                Some(string_pattern(field(pre, "pattern"), "pre_tokenizer Split")?)
            }
            Some("Sequence") => {
                let steps: Vec<&Value> = field(pre, "pretokenizers").as_array().into_iter().flatten().collect();
                let [split, bytes] = steps.as_slice() else {
                    return Err(refuse("pre_tokenizer", pre));
                };
                let pattern = field(field(split, "pattern"), "Regex").as_str();
                let isolated = field(split, "type") == "Split"
                    && field(split, "behavior") == "Isolated"
                    && field(split, "invert") == false;
                let (Some(pattern), true, true) = (pattern, isolated, plain_byte_level(bytes)) else {
                    return Err(refuse("pre_tokenizer", pre));
                };
                byte_level = Some(Box::new(
                    fancy_regex::Regex::new(pattern)
                        .map_err(|e| bad(format!("pre_tokenizer Split on {pattern:?}: {e}")))?,
                ));
                None
            }
            _ => return Err(refuse("pre_tokenizer", pre)),
        };
        let ignore_merges = field(model, "ignore_merges") == true;
        if ignore_merges && byte_level.is_none() {
            return Err(refuse("BPE ignore_merges", field(model, "ignore_merges")));
        }

        // A post-processor that adds nothing: the single template is the sequence alone, and
        // `ByteLevel`'s only trims offsets, which barz does not keep.
        let post = field(&json, "post_processor");
        let adds_nothing = post.is_null()
            || field(post, "type") == "ByteLevel"
            || (field(post, "type") == "TemplateProcessing"
                && field(post, "single")
                    .as_array()
                    .is_some_and(|s| s.len() == 1 && s[0].get("Sequence").is_some()));
        if !adds_nothing {
            return Err(refuse("post_processor", post));
        }

        let decoder = field(&json, "decoder");
        let steps: Vec<&Value> = match field(decoder, "type").as_str() {
            Some("Sequence") => field(decoder, "decoders").as_array().into_iter().flatten().collect(),
            _ => vec![decoder],
        };
        let mut decode_replace = None;
        let mut order = Vec::new();
        for step in steps {
            match field(step, "type").as_str() {
                Some("Replace") if decode_replace.is_none() => {
                    decode_replace = Some((
                        string_pattern(field(step, "pattern"), "decoder Replace")?,
                        field(step, "content")
                            .as_str()
                            .ok_or_else(|| bad("decoder Replace without content"))?
                            .to_owned(),
                    ));
                    order.push("Replace");
                }
                Some(t @ ("ByteFallback" | "Fuse" | "ByteLevel")) if !order.contains(&t) => order.push(t),
                _ => return Err(refuse("decoder", decoder)),
            }
        }
        // A byte-level model decodes by `ByteLevel` alone, and no other model by it.
        let decodes = match byte_level {
            Some(_) => order == ["ByteLevel"],
            None => order == ["Replace", "ByteFallback", "Fuse"],
        };
        if !decodes {
            return Err(refuse("decoder", decoder));
        }

        if tokens.iter().any(String::is_empty) {
            return Err(bad("the ids are not contiguous"));
        }

        Ok(HfBpe {
            vocab,
            tokens,
            merges,
            added,
            unk,
            fuse_unk: field(model, "fuse_unk") == true,
            bytes,
            replace,
            split,
            decode_replace,
            byte_level,
            ignore_merges,
        })
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub(crate) fn piece_to_id(&self, piece: &str) -> Option<TokenId> {
        self.vocab.get(piece).copied()
    }

    pub(crate) fn id_to_piece(&self, id: TokenId) -> Result<&str, Error> {
        self.tokens
            .get(id as usize)
            .map(String::as_str)
            .ok_or(Error::UnknownId(id))
    }

    pub(crate) fn encode(&self, text: &str) -> Vec<TokenId> {
        let mut ids = Vec::new();
        let mut rest = text;
        let mut plain = String::new();
        while !rest.is_empty() {
            if let Some((token, id)) = self.added.iter().find(|(t, _)| rest.starts_with(t.as_str())) {
                self.encode_plain(&plain, &[], &mut ids);
                plain.clear();
                ids.push(*id);
                rest = &rest[token.len()..];
            } else {
                let c = rest.chars().next().expect("not empty");
                plain.push(c);
                rest = &rest[c.len_utf8()..];
            }
        }
        self.encode_plain(&plain, &[], &mut ids);
        ids
    }

    pub(crate) fn encode_with_plain_spans(
        &self,
        text: &str,
        plain_spans: &[Range<usize>],
        blocked: &[&str],
    ) -> Vec<TokenId> {
        // Only added tokens are blocked on HF: trusted occurrences are always split out in the
        // outer loop before `encode_plain`, so masking `blocked_ids` inside `encode_plain` can
        // never suppress a legitimate merge in trusted text adjacent to a plain span.
        let blocked_ids: Vec<TokenId> = self
            .added
            .iter()
            .filter(|(t, _)| blocked.contains(&t.as_str()))
            .map(|(_, id)| *id)
            .collect();
        if plain_spans.is_empty() || blocked_ids.is_empty() {
            return self.encode(text);
        }
        let mut ids = Vec::new();
        let mut at = 0;
        let mut plain = String::new();
        let mut plain_has_span = false;
        while at < text.len() {
            let rest = &text[at..];
            if let Some((token, id)) = self.added.iter().find(|(t, id)| {
                rest.starts_with(t.as_str()) && !(blocked_ids.contains(id) && overlaps(plain_spans, at, at + t.len()))
            }) {
                let mask = if plain_has_span { blocked_ids.as_slice() } else { &[] };
                self.encode_plain(&plain, mask, &mut ids);
                plain.clear();
                plain_has_span = false;
                ids.push(*id);
                at += token.len();
            } else {
                let c = rest.chars().next().expect("not empty");
                let len = c.len_utf8();
                if overlaps(plain_spans, at, at + len) {
                    plain_has_span = true;
                }
                plain.push(c);
                at += len;
            }
        }
        let mask = if plain_has_span { blocked_ids.as_slice() } else { &[] };
        self.encode_plain(&plain, mask, &mut ids);
        ids
    }

    /// Normalizes, pre-tokenizes and runs BPE on text holding no added token. Any id in
    /// `blocked_ids` is refused during whole-piece lookup, single-character seeding, and BPE
    /// merges so skipped special tokens can never be re-formed.
    fn encode_plain(&self, text: &str, blocked_ids: &[TokenId], ids: &mut Vec<TokenId>) {
        if text.is_empty() {
            return;
        }
        if let Some(split) = &self.byte_level {
            // Every match a piece, and every stretch between two matches another.
            let mut start = 0;
            let matches = split.find_iter(text).map_while(|found| found.ok());
            for found in matches {
                self.byte_piece(&text[start..found.start()], blocked_ids, ids);
                self.byte_piece(found.as_str(), blocked_ids, ids);
                start = found.end();
            }
            self.byte_piece(&text[start..], blocked_ids, ids);
            return;
        }
        let normalized = match &self.replace {
            Some((pattern, content)) => text.replace(pattern.as_str(), content),
            None => text.to_owned(),
        };
        match &self.split {
            Some(delimiter) if !delimiter.is_empty() => {
                let mut start = 0;
                for (at, d) in normalized.match_indices(delimiter.as_str()) {
                    self.bpe(&normalized[start..at + d.len()], blocked_ids, ids);
                    start = at + d.len();
                }
                self.bpe(&normalized[start..], blocked_ids, ids);
            }
            _ => self.bpe(&normalized, blocked_ids, ids),
        }
    }

    /// One piece of a byte-level model: its bytes as the alphabet's characters, taken whole
    /// if that is a token and merges are to be ignored for it, and merged otherwise.
    fn byte_piece(&self, piece: &str, blocked_ids: &[TokenId], ids: &mut Vec<TokenId>) {
        if piece.is_empty() {
            return;
        }
        let written: String = piece.bytes().map(byte_char).collect();
        match self.vocab.get(&written) {
            Some(&id) if self.ignore_merges && !blocked_ids.contains(&id) => ids.push(id),
            _ => self.bpe(&written, blocked_ids, ids),
        }
    }

    fn bpe(&self, word: &str, blocked_ids: &[TokenId], ids: &mut Vec<TokenId>) {
        if word.is_empty() {
            return;
        }
        // Symbols: (id, prev, next, removed).
        let mut symbols: Vec<(TokenId, Option<usize>, Option<usize>, bool)> = Vec::new();
        let push = |symbols: &mut Vec<(TokenId, Option<usize>, Option<usize>, bool)>, id| {
            let i = symbols.len();
            if i > 0 {
                symbols[i - 1].2 = Some(i);
            }
            symbols.push((id, i.checked_sub(1), None, false));
        };
        let mut unknown_before = false;
        let mut buf = [0u8; 4];
        for c in word.chars() {
            let s = c.encode_utf8(&mut buf);
            if let Some(&id) = self.vocab.get(&*s).filter(|id| !blocked_ids.contains(id)) {
                push(&mut symbols, id);
                unknown_before = false;
            } else if let Some(bytes) = &self.bytes {
                for b in s.bytes() {
                    push(&mut symbols, bytes[b as usize]);
                }
                unknown_before = false;
            } else if let Some(unk) = self.unk {
                if !(self.fuse_unk && unknown_before) {
                    push(&mut symbols, unk);
                }
                unknown_before = true;
            }
        }

        let merge_of = |a: TokenId, b: TokenId| {
            self.merges
                .get(&(a, b))
                .copied()
                .filter(|&(_, merged)| !blocked_ids.contains(&merged))
        };

        // Lowest rank first; among equal ranks, the leftmost.
        #[derive(PartialEq, Eq)]
        struct Merge {
            rank: u32,
            pos: usize,
            merged: TokenId,
        }
        impl Ord for Merge {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                other.rank.cmp(&self.rank).then(other.pos.cmp(&self.pos))
            }
        }
        impl PartialOrd for Merge {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        let mut queue: BinaryHeap<Merge> = symbols
            .windows(2)
            .enumerate()
            .filter_map(|(pos, w)| merge_of(w[0].0, w[1].0).map(|(rank, merged)| Merge { rank, pos, merged }))
            .collect();
        while let Some(top) = queue.pop() {
            let (id, prev, next, removed) = symbols[top.pos];
            let Some(next) = next else { continue };
            if removed {
                continue;
            }
            // Expired: the pair at this position is no longer the one queued.
            if merge_of(id, symbols[next].0).is_none_or(|(_, m)| m != top.merged) {
                continue;
            }
            let after = symbols[next].2;
            symbols[top.pos] = (top.merged, prev, after, false);
            symbols[next].3 = true;
            if let Some(a) = after {
                symbols[a].1 = Some(top.pos);
            }
            if let Some(p) = prev
                && let Some((rank, merged)) = merge_of(symbols[p].0, top.merged)
            {
                queue.push(Merge { rank, pos: p, merged });
            }
            if let Some(a) = after
                && let Some((rank, merged)) = merge_of(top.merged, symbols[a].0)
            {
                queue.push(Merge {
                    rank,
                    pos: top.pos,
                    merged,
                });
            }
        }
        ids.extend(symbols.iter().filter(|s| !s.3).map(|s| s.0));
    }

    pub(crate) fn decode(&self, ids: &[TokenId]) -> Result<String, Error> {
        if self.byte_level.is_some() {
            // Each character back to its byte; one outside the alphabet stands for itself.
            let mut bytes = Vec::new();
            for &id in ids {
                for c in self.id_to_piece(id)?.chars() {
                    match char_byte(c) {
                        Some(byte) => bytes.push(byte),
                        None => bytes.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
                    }
                }
            }
            return Ok(String::from_utf8_lossy(&bytes).into_owned());
        }
        let mut text = String::new();
        let mut pending = Vec::new();
        let flush = |text: &mut String, pending: &mut Vec<u8>| {
            if !pending.is_empty() {
                match std::str::from_utf8(pending) {
                    Ok(s) => text.push_str(s),
                    // Hugging Face's ByteFallback: a run that is not UTF-8 is one U+FFFD per byte.
                    Err(_) => text.extend(std::iter::repeat_n('\u{FFFD}', pending.len())),
                }
                pending.clear();
            }
        };
        for &id in ids {
            let token = self.id_to_piece(id)?;
            let token = match &self.decode_replace {
                Some((pattern, content)) => token.replace(pattern.as_str(), content),
                None => token.to_owned(),
            };
            match byte_of(&token) {
                Some(b) if self.bytes.is_some() => pending.push(b),
                _ => {
                    flush(&mut text, &mut pending);
                    text.push_str(&token);
                }
            }
        }
        flush(&mut text, &mut pending);
        Ok(text)
    }
}

fn id_of(v: &Value) -> Result<TokenId, Error> {
    v.as_u64()
        .and_then(|n| TokenId::try_from(n).ok())
        .ok_or_else(|| bad(format!("{v} is not a token id")))
}

/// Puts `token` at `id` in the id-ordered token list. An id may carry the same text twice
/// (a vocabulary entry repeated as an added token), never two texts.
fn place(tokens: &mut Vec<String>, id: TokenId, token: &str) -> Result<(), Error> {
    let i = id as usize;
    if tokens.len() <= i {
        tokens.resize(i + 1, String::new());
    }
    if !tokens[i].is_empty() && tokens[i] != token {
        return Err(bad(format!("id {id} is both {:?} and {token:?}", tokens[i])));
    }
    tokens[i] = token.to_owned();
    Ok(())
}

/// The byte of a `<0xXX>` token.
fn byte_of(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2).then(|| u8::from_str_radix(hex, 16).ok()).flatten()
}
