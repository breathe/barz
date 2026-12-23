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

    /// Decodes `ids` to text, special tokens included, as the format's reference does.
    pub fn decode(&self, ids: &[TokenId]) -> Result<String, Error> {
        match &self.0 {
            Format::SentencePiece(t) => t.decode(ids),
            Format::Hf(t) => t.decode(ids),
        }
    }

    /// Control and added special pieces this tokenizer recognises directly in text.
    pub fn special_pieces(&self) -> Vec<&str> {
        match &self.0 {
            Format::SentencePiece(t) => t.special_pieces(),
            Format::Hf(t) => t.special_pieces(),
        }
    }

    /// The first reserved (control or media) piece that appears in `text`, if any: every
    /// [`special_pieces`](Self::special_pieces) entry plus any piece in `extra` that is in
    /// the vocabulary (needed for SentencePiece models that mark structural tokens as
    /// user-defined alongside ordinary whitespace/HTML). At the leftmost match, prefers the
    /// longest piece.
    pub fn special_in<'a>(&'a self, text: &str, extra: &[&'a str]) -> Option<&'a str> {
        let mut best: Option<(usize, &'a str)> = None;
        let consider = |best: &mut Option<(usize, &'a str)>, piece: &'a str| {
            if piece.is_empty() {
                return;
            }
            if let Some(at) = text.find(piece) {
                let better = match *best {
                    None => true,
                    Some((best_at, best_piece)) => at < best_at || (at == best_at && piece.len() > best_piece.len()),
                };
                if better {
                    *best = Some((at, piece));
                }
            }
        };
        for piece in self.special_pieces() {
            consider(&mut best, piece);
        }
        for &piece in extra {
            if self.piece_to_id(piece).is_some() {
                consider(&mut best, piece);
            }
        }
        best.map(|(_, piece)| piece)
    }
}
