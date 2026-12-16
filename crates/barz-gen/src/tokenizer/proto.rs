//! Just enough of protobuf's wire format to read a SentencePiece `ModelProto`
//! (sentencepiece_model.proto): the pieces, and the trainer and normalizer settings that
//! change how text is encoded. Fields barz does not read are skipped.

use super::Error;

/// A piece's type, as `SentencePiece.Type` numbers it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PieceType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

#[derive(Debug, Clone)]
pub(crate) struct Piece {
    pub piece: String,
    pub score: f32,
    pub kind: PieceType,
}

/// The fields of `ModelProto` barz reads, with protobuf's declared defaults where absent.
#[derive(Debug, Clone)]
pub(crate) struct ModelProto {
    pub pieces: Vec<Piece>,
    /// `TrainerSpec.model_type`: 1 unigram (the default), 2 BPE, 3 word, 4 char.
    pub model_type: u64,
    pub byte_fallback: bool,
    pub treat_whitespace_as_suffix: bool,
    /// `TrainerSpec.unk_surface`: what an unknown piece decodes to.
    pub unk_surface: String,
    pub normalizer_name: String,
    pub precompiled_charsmap: Vec<u8>,
    pub add_dummy_prefix: bool,
    pub remove_extra_whitespaces: bool,
    pub escape_whitespaces: bool,
    pub normalization_rule_tsv: String,
    pub has_denormalizer: bool,
}

pub(crate) fn parse(bytes: &[u8]) -> Result<ModelProto, Error> {
    let mut m = ModelProto {
        pieces: Vec::new(),
        model_type: 1,
        byte_fallback: false,
        treat_whitespace_as_suffix: false,
        unk_surface: " \u{2047} ".to_string(),
        normalizer_name: String::new(),
        precompiled_charsmap: Vec::new(),
        add_dummy_prefix: true,
        remove_extra_whitespaces: true,
        escape_whitespaces: true,
        normalization_rule_tsv: String::new(),
        has_denormalizer: false,
    };
    for field in Fields::new(bytes) {
        match field? {
            (1, Value::Bytes(b)) => m.pieces.push(piece(b)?),
            (2, Value::Bytes(b)) => {
                for field in Fields::new(b) {
                    match field? {
                        (3, Value::Varint(v)) => m.model_type = v,
                        (24, Value::Varint(v)) => m.treat_whitespace_as_suffix = v != 0,
                        (35, Value::Varint(v)) => m.byte_fallback = v != 0,
                        (44, Value::Bytes(b)) => m.unk_surface = utf8(b, "unk_surface")?,
                        _ => {}
                    }
                }
            }
            (3, Value::Bytes(b)) => {
                for field in Fields::new(b) {
                    match field? {
                        (1, Value::Bytes(b)) => m.normalizer_name = utf8(b, "normalizer name")?,
                        (2, Value::Bytes(b)) => m.precompiled_charsmap = b.to_vec(),
                        (3, Value::Varint(v)) => m.add_dummy_prefix = v != 0,
                        (4, Value::Varint(v)) => m.remove_extra_whitespaces = v != 0,
                        (5, Value::Varint(v)) => m.escape_whitespaces = v != 0,
                        (6, Value::Bytes(b)) => m.normalization_rule_tsv = utf8(b, "normalization rules")?,
                        _ => {}
                    }
                }
            }
            (5, Value::Bytes(b)) => m.has_denormalizer = !b.is_empty(),
            _ => {}
        }
    }
    Ok(m)
}

fn piece(bytes: &[u8]) -> Result<Piece, Error> {
    let mut p = Piece {
        piece: String::new(),
        score: 0.0,
        kind: PieceType::Normal,
    };
    for field in Fields::new(bytes) {
        match field? {
            (1, Value::Bytes(b)) => p.piece = utf8(b, "piece")?,
            (2, Value::Fixed32(v)) => p.score = f32::from_bits(v),
            (3, Value::Varint(v)) => {
                p.kind = match v {
                    1 => PieceType::Normal,
                    2 => PieceType::Unknown,
                    3 => PieceType::Control,
                    4 => PieceType::UserDefined,
                    5 => PieceType::Unused,
                    6 => PieceType::Byte,
                    other => {
                        return Err(Error::Model(format!(
                            "piece type {other} is not one SentencePiece defines"
                        )));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(p)
}

fn utf8(bytes: &[u8], what: &str) -> Result<String, Error> {
    String::from_utf8(bytes.to_vec()).map_err(|_| Error::Model(format!("{what} is not UTF-8")))
}

enum Value<'a> {
    Varint(u64),
    Fixed64,
    Bytes(&'a [u8]),
    Fixed32(u32),
}

/// The fields of one message, in order: (field number, value).
struct Fields<'a> {
    rest: &'a [u8],
}

impl<'a> Fields<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Fields { rest: bytes }
    }

    fn varint(&mut self) -> Result<u64, Error> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let (&byte, rest) = self.rest.split_first().ok_or_else(truncated)?;
            self.rest = rest;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(Error::Model("a varint longer than 10 bytes".into()))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if self.rest.len() < n {
            return Err(truncated());
        }
        let (head, rest) = self.rest.split_at(n);
        self.rest = rest;
        Ok(head)
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u64, Value<'a>), Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let field = (|| {
            let key = self.varint()?;
            let value = match key & 7 {
                0 => Value::Varint(self.varint()?),
                1 => {
                    self.take(8)?;
                    Value::Fixed64
                }
                2 => {
                    let len = usize::try_from(self.varint()?).map_err(|_| truncated())?;
                    Value::Bytes(self.take(len)?)
                }
                5 => Value::Fixed32(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes"))),
                other => return Err(Error::Model(format!("protobuf wire type {other} is not supported"))),
            };
            Ok((key >> 3, value))
        })();
        if field.is_err() {
            self.rest = &[];
        }
        Some(field)
    }
}

fn truncated() -> Error {
    Error::Model("the model file ends in the middle of a field".into())
}
