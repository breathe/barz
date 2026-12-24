//! Tokenization in Rust, matching the reference implementation of each format token for
//! token. Two formats, because models ship one or the other, and each records its own rules:
//!
//! - SentencePiece (`.model`, also embedded in `.litertlm` bundles): merges by piece score,
//!   checked against Google's SentencePiece ([`Tokenizer::from_sentencepiece`]).
//! - Hugging Face `tokenizer.json`, as Gemma 4 ships: merges by rank from an explicit list,
//!   checked against Hugging Face's tokenizers and transformers ([`Tokenizer::from_hf_json`]).
//!
//! Everything that changes how text is encoded comes from the file. What a file asks for
//! that barz does not implement is refused when it is loaded, instead of encoding
//! differently.

mod hf;
mod proto;
mod sentencepiece;

use std::fmt;
use std::ops::Range;

/// A token id.
pub type TokenId = u32;

/// What is wrong with a tokenizer file, or a request of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The file cannot be read, or asks for something this tokenizer does not do.
    Model(String),
    /// An id the vocabulary does not have.
    UnknownId(TokenId),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Model(what) => write!(f, "tokenizer: {what}"),
            Error::UnknownId(id) => write!(f, "token id {id} is not in the vocabulary"),
        }
    }
}

impl std::error::Error for Error {}

/// A tokenizer, of either format.
#[derive(Debug, Clone)]
pub struct Tokenizer(Format);

#[derive(Debug, Clone)]
enum Format {
    SentencePiece(sentencepiece::SentencePiece),
    Hf(hf::HfBpe),
}

impl Tokenizer {
    /// Reads a SentencePiece model (the bytes of a `.model` file).
    pub fn from_sentencepiece(bytes: &[u8]) -> Result<Self, Error> {
        sentencepiece::SentencePiece::from_bytes(bytes).map(|t| Tokenizer(Format::SentencePiece(t)))
    }

    /// Reads a Hugging Face `tokenizer.json`.
    pub fn from_hf_json(bytes: &[u8]) -> Result<Self, Error> {
        hf::HfBpe::from_json(bytes).map(|t| Tokenizer(Format::Hf(t)))
    }

    /// The tokenizer a LiteRT-LM bundle carries: its Hugging Face `tokenizer.json` (barz's
    /// conversions), else its SentencePiece model (Google's published bundles), reading control
    /// pieces written in the text (`<bos>`) as those pieces, as the Hugging Face one does: the
    /// two then encode a rendered chat alike.
    #[cfg(feature = "litert")]
    pub fn from_bundle(bundle: &barz_litertlm::Bundle) -> Result<Self, Error> {
        let read = |e: barz_litertlm::Error| Error::Model(format!("reading the bundle's tokenizer: {e}"));
        if let Some(json) = bundle.hf_tokenizer_json().map_err(read)? {
            return Self::from_hf_json(&json);
        }
        let section = bundle
            .section(barz_litertlm::SectionType::SentencePieceTokenizer, None)
            .ok_or_else(|| Error::Model("the bundle carries no tokenizer".to_string()))?;
        let model = sentencepiece::SentencePiece::from_bytes(&bundle.bytes(section).map_err(read)?)?;
        Ok(Tokenizer(Format::SentencePiece(model.with_control_pieces_in_text())))
    }

    /// The number of ids, so ids are `0..vocab_size()`.
    pub fn vocab_size(&self) -> usize {
        match &self.0 {
            Format::SentencePiece(t) => t.vocab_size(),
            Format::Hf(t) => t.vocab_size(),
        }
    }

    /// The id of a token's text, if the vocabulary has it.
    pub fn piece_to_id(&self, piece: &str) -> Option<TokenId> {
        match &self.0 {
            Format::SentencePiece(t) => t.piece_to_id(piece),
            Format::Hf(t) => t.piece_to_id(piece),
        }
    }

    /// The text of token `id`, as the vocabulary writes it.
    pub fn id_to_piece(&self, id: TokenId) -> Result<&str, Error> {
        match &self.0 {
            Format::SentencePiece(t) => t.id_to_piece(id),
            Format::Hf(t) => t.id_to_piece(id),
        }
    }

    /// Encodes `text`, adding no beginning or end of sequence.
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        match &self.0 {
            Format::SentencePiece(t) => t.encode(text),
            Format::Hf(t) => t.encode(text),
        }
    }

    /// Encodes `text` as [`encode`](Self::encode) does, except that no piece in `blocked` is
    /// matched whole or formed by BPE anywhere that overlaps a byte range in `plain_spans`.
    ///
    /// `blocked` must name reserved control or media pieces (for a Hugging Face tokenizer,
    /// entries of `added_tokens`; non-added names are ignored on HF so trusted text never
    /// reaches BPE holding a blocked piece and ordinary trusted merges beside a plain span
    /// are never suppressed). Outside `plain_spans`, encoding is identical to
    /// [`encode`](Self::encode), so template syntax, trusted delimiters, and typed media
    /// placeholders keep their structural token ids. Ordinary non-blocked added or
    /// user-defined pieces (such as whitespace runs or HTML tags in SentencePiece) continue
    /// to encode normally inside `plain_spans`.
    ///
    /// `plain_spans` need not be sorted or disjoint; empty spans are ignored. Every span's
    /// endpoints must lie on UTF-8 character boundaries of `text`.
    pub fn encode_with_plain_spans(&self, text: &str, plain_spans: &[Range<usize>], blocked: &[&str]) -> Vec<TokenId> {
        let spans = normalize_plain_spans(text, plain_spans);
        if spans.is_empty() || blocked.is_empty() {
            return self.encode(text);
        }
        match &self.0 {
            Format::SentencePiece(t) => t.encode_with_plain_spans(text, &spans, blocked),
            Format::Hf(t) => t.encode_with_plain_spans(text, &spans, blocked),
        }
    }

    /// Decodes `ids` to text, special tokens included, as the format's reference does.
    pub fn decode(&self, ids: &[TokenId]) -> Result<String, Error> {
        match &self.0 {
            Format::SentencePiece(t) => t.decode(ids),
            Format::Hf(t) => t.decode(ids),
        }
    }
}

/// Validates `plain_spans` against `text` and returns sorted, disjoint, non-empty byte ranges
/// (merging overlapping or touching spans).
pub(crate) fn normalize_plain_spans(text: &str, plain_spans: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut spans: Vec<Range<usize>> = Vec::with_capacity(plain_spans.len());
    for span in plain_spans {
        assert!(
            span.start <= span.end
                && span.end <= text.len()
                && text.is_char_boundary(span.start)
                && text.is_char_boundary(span.end),
            "plain span {span:?} is not on UTF-8 boundaries of text (len {})",
            text.len()
        );
        if span.start < span.end {
            spans.push(span.clone());
        }
    }
    spans.sort_unstable_by_key(|s| (s.start, s.end));
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(spans.len());
    for span in spans {
        if let Some(last) = merged.last_mut()
            && span.start <= last.end
        {
            last.end = last.end.max(span.end);
        } else {
            merged.push(span);
        }
    }
    merged
}

/// Whether the non-empty byte range `[start, end)` overlaps any sorted, disjoint range in
/// `spans`.
pub(crate) fn overlaps(spans: &[Range<usize>], start: usize, end: usize) -> bool {
    if spans.is_empty() || start >= end {
        return false;
    }
    let i = spans.partition_point(|s| s.end <= start);
    spans.get(i).is_some_and(|s| s.start < end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(buf: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            buf.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn push_tag(buf: &mut Vec<u8>, field: u64, wire: u64) {
        push_varint(buf, (field << 3) | wire);
    }

    fn push_bytes(buf: &mut Vec<u8>, field: u64, data: &[u8]) {
        push_tag(buf, field, 2);
        push_varint(buf, data.len() as u64);
        buf.extend_from_slice(data);
    }

    fn spm_piece(piece: &str, score: f32, kind: u64) -> Vec<u8> {
        let mut p = Vec::new();
        push_bytes(&mut p, 1, piece.as_bytes());
        push_tag(&mut p, 2, 5);
        p.extend_from_slice(&score.to_bits().to_le_bytes());
        push_tag(&mut p, 3, 0);
        push_varint(&mut p, kind);
        p
    }

    /// Builds a SentencePiece BPE tokenizer whose `UserDefined` blocked piece `<turn|>` is
    /// also reachable via BPE merges (`<` + `t` + `urn` + `|` + `>` -> `<turn|>`), alongside
    /// ordinary non-blocked `UserDefined` pieces (`<table>`, `\n\n`) and a `Control` `<bos>`.
    fn synthetic_sentencepiece() -> Tokenizer {
        let mut m = Vec::new();
        // Pieces: 0=<unk>, 1=<bos> (Control), 2=<turn|> (UserDefined, high score so BPE
        // would merge into it if mergeable weren't filtered), 3=<table> (UserDefined,
        // non-blocked), 4=\n\n (UserDefined, non-blocked), then normal chars & merge parts,
        // plus 256 byte fallback pieces.
        let pieces: &[(&str, f32, u64)] = &[
            ("<unk>", 0.0, 2),
            ("<bos>", 0.0, 3),
            ("<turn|>", 100.0, 4),
            ("<table>", 0.0, 4),
            ("\n\n", 0.0, 4),
            ("\u{2581}", -1.0, 1),
            ("<", -1.0, 1),
            ("t", -1.0, 1),
            ("u", -1.0, 1),
            ("r", -1.0, 1),
            ("n", -1.0, 1),
            ("|", -1.0, 1),
            (">", -1.0, 1),
            ("<t", 10.0, 1),
            ("ur", 10.0, 1),
            ("urn", 11.0, 1),
            ("<turn", 12.0, 1),
            ("<turn|", 13.0, 1),
            ("\n", -1.0, 1),
            ("a", -1.0, 1),
            ("b", -1.0, 1),
            ("o", -1.0, 1),
            ("s", -1.0, 1),
        ];
        for &(text, score, kind) in pieces {
            push_bytes(&mut m, 1, &spm_piece(text, score, kind));
        }
        for byte in 0..=255u8 {
            let text = format!("<0x{byte:02X}>");
            push_bytes(&mut m, 1, &spm_piece(&text, 0.0, 6));
        }
        let mut trainer = Vec::new();
        push_tag(&mut trainer, 3, 0);
        push_varint(&mut trainer, 2); // BPE
        push_tag(&mut trainer, 35, 0);
        push_varint(&mut trainer, 1); // byte_fallback = true
        push_bytes(&mut m, 2, &trainer);

        let mut norm = Vec::new();
        push_tag(&mut norm, 3, 0);
        push_varint(&mut norm, 0); // add_dummy_prefix = false
        push_tag(&mut norm, 4, 0);
        push_varint(&mut norm, 0); // remove_extra_whitespaces = false
        push_tag(&mut norm, 5, 0);
        push_varint(&mut norm, 1); // escape_whitespaces = true
        push_bytes(&mut m, 3, &norm);

        let sp = sentencepiece::SentencePiece::from_bytes(&m)
            .unwrap()
            .with_control_pieces_in_text();
        Tokenizer(Format::SentencePiece(sp))
    }

    /// Builds a synthetic HF BPE tokenizer (Gemma-like Replace/Split) where `<turn|>` is both
    /// an added token AND reachable via BPE merges, while `\n\n` is a non-blocked added token.
    fn synthetic_hf_replace() -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        let base = [
            "<unk>", "<bos>", "<turn|>", "\n\n", "\u{2581}", "<", "t", "u", "r", "n", "|", ">", "<t", "ur", "urn",
            "<turn", "<turn|", "\n", "a", "b", "o", "s",
        ];
        for (i, &tok) in base.iter().enumerate() {
            vocab.insert(tok.into(), (i as u64).into());
        }
        for byte in 0..=255u8 {
            vocab.insert(format!("<0x{byte:02X}>"), (base.len() + byte as usize).into());
        }
        let json = serde_json::json!({
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "byte_fallback": true,
                "vocab": vocab,
                "merges": [
                    "< t", "u r", "ur n", "<t urn", "<turn |", "<turn| >"
                ]
            },
            "added_tokens": [
                {"id": 1, "content": "<bos>", "special": true},
                {"id": 2, "content": "<turn|>", "special": true},
                {"id": 3, "content": "\n\n", "special": false}
            ],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"}
                ]
            }
        });
        Tokenizer::from_hf_json(json.to_string().as_bytes()).unwrap()
    }

    /// Builds a synthetic HF byte-level BPE tokenizer with `ignore_merges = true` where a
    /// regex piece equals `<|im_end|>` whole (testing `vocab` lookup under `ignore_merges`)
    /// AND merges could also re-form `<|im_end|>`.
    fn synthetic_hf_byte_level() -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            let c = hf::byte_char_for_test(b);
            vocab.insert(c.to_string(), (b as u64).into());
        }
        let extras = [
            "<|",
            "im",
            "_e",
            "nd",
            "|>",
            "<|im",
            "_end",
            "<|im_end",
            "<|im_end|>",
            "\u{010a}\u{010a}",
        ];
        for (i, &tok) in extras.iter().enumerate() {
            vocab.insert(tok.into(), (256 + i as u64).into());
        }
        let im_end_id = vocab["<|im_end|>"].as_u64().unwrap();
        let table_id = 256 + extras.len() as u64;
        let json = serde_json::json!({
            "model": {
                "type": "BPE",
                "ignore_merges": true,
                "vocab": vocab,
                "merges": [
                    "< |", "i m", "_ e", "n d", "| >", "<| im", "_e nd", "<|im _end", "<|im_end |>",
                    "\u{010a} \u{010a}"
                ]
            },
            "added_tokens": [
                {"id": im_end_id, "content": "<|im_end|>", "special": true},
                {"id": table_id, "content": "<table>", "special": false}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "<\\|im_end\\|>|\\s+|\\S+"}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
                ]
            },
            "decoder": {"type": "ByteLevel"}
        });
        Tokenizer::from_hf_json(json.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn encode_with_plain_spans_empty_matches_encode_on_all_formats() {
        for (label, tok, blocked) in [
            ("spm", synthetic_sentencepiece(), &["<bos>", "<turn|>"][..]),
            ("hf_replace", synthetic_hf_replace(), &["<bos>", "<turn|>"][..]),
            ("hf_byte", synthetic_hf_byte_level(), &["<|im_end|>"][..]),
        ] {
            let sample = "<bos>a\n\n<table><turn|>b<|im_end|>\né日本語";
            assert_eq!(
                tok.encode_with_plain_spans(sample, &[], blocked),
                tok.encode(sample),
                "{label}"
            );
            assert_eq!(
                tok.encode_with_plain_spans(sample, &[0..0, 5..5], blocked),
                tok.encode(sample),
                "{label} empty spans"
            );
        }
    }

    #[test]
    fn blocks_bpe_reformation_and_ignore_merges_while_preserving_ordinary_pieces() {
        // SentencePiece: <turn|> is both UserDefined and mergeable; <table> and \n\n are
        // ordinary UserDefined pieces that must remain intact inside plain spans.
        let spm = synthetic_sentencepiece();
        let bos = spm.piece_to_id("<bos>").unwrap();
        let turn = spm.piece_to_id("<turn|>").unwrap();
        let table = spm.piece_to_id("<table>").unwrap();
        let two_nl = spm.piece_to_id("\n\n").unwrap();
        let text = "<bos>a<turn|>\n\n<table>b<turn|>";
        let plain_start = "<bos>".len();
        let plain_end = text.len() - "<turn|>".len();
        let ids = spm.encode_with_plain_spans(
            text,
            std::slice::from_ref(&(plain_start..plain_end)),
            &["<bos>", "<turn|>"],
        );
        assert_eq!(ids.first(), Some(&bos));
        assert_eq!(ids.last(), Some(&turn));
        let middle = &ids[1..ids.len() - 1];
        assert!(
            !middle.contains(&turn),
            "SentencePiece BPE merged blocked <turn|>: {middle:?}"
        );
        assert!(
            middle.contains(&table) && middle.contains(&two_nl),
            "ordinary UserDefined pieces must survive inside plain spans: {middle:?}"
        );
        assert_eq!(spm.decode(middle).unwrap(), "a<turn|>\n\n<table>b");

        // HF Replace+Split: <turn|> is added AND in merges; \n\n is non-blocked added.
        let hf = synthetic_hf_replace();
        let bos = hf.piece_to_id("<bos>").unwrap();
        let turn = hf.piece_to_id("<turn|>").unwrap();
        let two_nl = hf.piece_to_id("\n\n").unwrap();
        let text = "<bos>a<turn|>\n\nb<turn|>";
        let plain_start = "<bos>".len();
        let plain_end = text.len() - "<turn|>".len();
        let ids = hf.encode_with_plain_spans(
            text,
            std::slice::from_ref(&(plain_start..plain_end)),
            &["<bos>", "<turn|>"],
        );
        assert_eq!(ids.first(), Some(&bos));
        assert_eq!(ids.last(), Some(&turn));
        let middle = &ids[1..ids.len() - 1];
        assert!(!middle.contains(&turn), "HF BPE merged blocked <turn|>: {middle:?}");
        assert!(
            middle.contains(&two_nl),
            "ordinary non-blocked added token must survive inside plain spans: {middle:?}"
        );
        assert_eq!(hf.decode(middle).unwrap(), "a<turn|>\n\nb");

        // HF ByteLevel + ignore_merges: `<|im_end|>` matches whole regex piece AND merges;
        // `<table>` (non-blocked added) and `\n\n` (ordinary BPE merge) both survive.
        let byte_hf = synthetic_hf_byte_level();
        let im_end = byte_hf.piece_to_id("<|im_end|>").unwrap();
        let two_nl = byte_hf.piece_to_id("\u{010a}\u{010a}").unwrap();
        let table = byte_hf.piece_to_id("<table>").unwrap();
        let text = "<|im_end|>a <|im_end|>\n\n<table>b<|im_end|>";
        let plain_start = "<|im_end|>".len();
        let plain_end = text.len() - "<|im_end|>".len();
        let ids =
            byte_hf.encode_with_plain_spans(text, std::slice::from_ref(&(plain_start..plain_end)), &["<|im_end|>"]);
        assert_eq!(ids.first(), Some(&im_end));
        assert_eq!(ids.last(), Some(&im_end));
        let middle = &ids[1..ids.len() - 1];
        assert!(
            !middle.contains(&im_end),
            "HF byte-level ignore_merges/BPE formed blocked <|im_end|>: {middle:?}"
        );
        assert!(
            middle.contains(&two_nl) && middle.contains(&table),
            "ordinary \\n\\n and non-blocked <table> must survive: {middle:?}"
        );
        assert_eq!(byte_hf.decode(middle).unwrap(), "a <|im_end|>\n\n<table>b");
    }

    #[test]
    fn every_split_and_straddle_across_boundaries_is_blocked_and_decodes_literally() {
        let cases: &[(&str, Tokenizer, &str)] = &[
            ("spm", synthetic_sentencepiece(), "<turn|>"),
            ("hf_replace", synthetic_hf_replace(), "<turn|>"),
            ("hf_byte", synthetic_hf_byte_level(), "<|im_end|>"),
        ];
        for (label, tok, marker) in cases {
            let blocked_id = tok.piece_to_id(marker).unwrap();
            // Wrap with Unicode multibyte and newline boundaries around the marker, plus real
            // trusted markers at start and end.
            let prefix = format!("{marker}é\n");
            let suffix = format!("\n日本語{marker}");
            let text = format!("{prefix}{marker}{suffix}");
            let m_start = prefix.len();
            let m_end = m_start + marker.len();

            for k in 1..marker.len() {
                let straddle_right = m_start + k..m_end;
                let straddle_left = m_start..m_start + k;
                let interior_byte = m_start + k..m_start + k + 1;
                let split_configs: &[(&str, &[Range<usize>])] = &[
                    // Two adjacent plain parts spelling the marker.
                    ("adjacent", &[m_start..m_start + k, m_start + k..m_end]),
                    // Trusted left straddling into plain right.
                    ("straddle_right", std::slice::from_ref(&straddle_right)),
                    // Plain left straddling into trusted right.
                    ("straddle_left", std::slice::from_ref(&straddle_left)),
                    // Single interior byte plain.
                    ("interior_byte", std::slice::from_ref(&interior_byte)),
                ];
                for &(kind, spans) in split_configs {
                    let ids = tok.encode_with_plain_spans(&text, spans, &[marker]);
                    assert_eq!(
                        ids.first(),
                        Some(&blocked_id),
                        "{label} {kind} k={k}: leading trusted marker"
                    );
                    assert_eq!(
                        ids.last(),
                        Some(&blocked_id),
                        "{label} {kind} k={k}: trailing trusted marker"
                    );
                    let middle = &ids[1..ids.len() - 1];
                    assert!(
                        !middle.contains(&blocked_id),
                        "{label} {kind} k={k}: forged {marker} in {middle:?}"
                    );
                    assert_eq!(
                        tok.decode(middle).unwrap(),
                        format!("é\n{marker}\n日本語"),
                        "{label} {kind} k={k}: literal text lost"
                    );
                }
            }
        }
    }

    #[test]
    fn hf_ignores_non_added_names_in_blocked_so_trusted_merges_beside_spans_stay_intact() {
        // "ab" is a regular BPE merge (not an added token); passing it in `blocked` on HF
        // must be ignored so trusted "ab" before plain span 3..5 in "abXab" still merges.
        let json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "X": 2, "ab": 3, "<|im_end|>": 4},
                "merges": ["a b"]
            },
            "added_tokens": [
                {"id": 4, "content": "<|im_end|>", "special": true}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "[^X]+|X"}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
                ]
            },
            "decoder": {"type": "ByteLevel"}
        });
        let tok = Tokenizer::from_hf_json(json.to_string().as_bytes()).unwrap();
        let ab = tok.piece_to_id("ab").unwrap();
        let x = tok.piece_to_id("X").unwrap();
        let span = 3..5;
        let ids = tok.encode_with_plain_spans("abXab", std::slice::from_ref(&span), &["ab", "<|im_end|>"]);
        assert_eq!(ids, vec![ab, x, ab]);
    }
}
