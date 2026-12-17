//! LiteRT-LM bundles (`.litertlm`): one file holding a model's TFLite graphs, their weights,
//! its tokenizer and its metadata, as sections.
//!
//! A [`Bundle`] reads and verifies the file's header (the layout LiteRT-LM's
//! `schema/core/litertlm_header_schema.fbs` defines, read by code `flatc` generates from it).
//! Nothing is copied: a TFLite graph is handed to LiteRT as a private, copy-on-write map of
//! its section ([`Bundle::model`]), and its weights stay in their sections, which LiteRT maps itself
//! ([`Bundle::external_weights`]). A weight several models share is stored, and mapped,
//! once. The bundle maps nothing itself: the address space a process needs is only what runs.
//!
//! The file layout:
//!
//! - bytes 0..8: `LITERTLM`; 8..20: the format version, major, minor, patch (`u32` LE);
//! - bytes 24..32: where the header ends (`u64` LE); 32..end: the header, a FlatBuffer;
//! - sections, each a byte range of the file with a type and key-value items (a TFLite
//!   model's `model_type` item names it, as `tf_lite_prefill_decode` does).

#[allow(clippy::all, unused_imports, dead_code, non_camel_case_types, non_snake_case, unsafe_op_in_unsafe_fn, mismatched_lifetime_syntaxes)]
#[rustfmt::skip]
mod litertlm_header_schema_generated;

use barz_litert::{Environment, ExternalWeights, Model, WeightGroup};
use litertlm_header_schema_generated::litert::lm::schema as fb;
use memmap2::MmapOptions;
use std::fmt;
use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// The major version of the format this reader knows.
pub const MAJOR_VERSION: u32 = 1;

/// The weight group a TFLite model names its own weights section by, and the separator
/// before a model type in the name of another model's (LiteRT-LM's `litertlm_builder`:
/// `tflite_weights:tf_lite_embedder`).
const WEIGHT_GROUP: &str = "tflite_weights";
const WEIGHT_GROUP_MODEL_TYPE_SEPARATOR: char = ':';

#[derive(Debug)]
pub enum Error {
    Io(PathBuf, std::io::Error),
    /// Not a bundle this reader can read: what is wrong with it.
    Format(String),
    LiteRt(barz_litert::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(path, e) => write!(f, "{}: {e}", path.display()),
            Error::Format(what) => write!(f, "LiteRT-LM bundle: {what}"),
            Error::LiteRt(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<barz_litert::Error> for Error {
    fn from(e: barz_litert::Error) -> Self {
        Error::LiteRt(e)
    }
}

fn format(what: impl Into<String>) -> Error {
    Error::Format(what.into())
}

/// What a section holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionType {
    TfliteModel,
    /// A TFLite model's external weights.
    TfliteWeights,
    /// A SentencePiece model.
    SentencePieceTokenizer,
    /// A Hugging Face `tokenizer.json`, zlib-compressed.
    HfTokenizerZlib,
    /// A `litert.lm.proto.LlmMetadata` protobuf.
    LlmMetadataProto,
    /// A `litert.lm.proto.ExecutorMetadata` protobuf.
    ExecutorMetadataProto,
    /// Another type, by its number in the schema.
    Other(u8),
}

/// The value of a section's or the bundle's metadata item.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    String(String),
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
}

/// One section: what it holds, its items, and where its bytes are in the file.
#[derive(Debug, Clone, PartialEq)]
pub struct Section {
    pub kind: SectionType,
    pub items: Vec<(String, Value)>,
    pub range: Range<usize>,
}

impl Section {
    /// The string value of item `key`.
    pub fn item(&self, key: &str) -> Option<&str> {
        self.items.iter().find_map(|(k, v)| match v {
            Value::String(s) if k == key => Some(s.as_str()),
            _ => None,
        })
    }

    /// The `model_type` item: which model a TFLite model or weights section is.
    pub fn model_type(&self) -> Option<&str> {
        self.item("model_type")
    }
}

/// A LiteRT-LM bundle: its header, read, and its file, open. No part of the file stays mapped
/// by the bundle: each model maps its own section, LiteRT maps the weights, and the small
/// sections (the tokenizer, metadata) are read when asked for, which keeps the address space
/// a process needs to what runs (on iOS, where it is capped).
#[derive(Debug)]
pub struct Bundle {
    path: PathBuf,
    file: File,
    pub version: (u32, u32, u32),
    pub metadata: Vec<(String, Value)>,
    pub sections: Vec<Section>,
}

impl Bundle {
    /// Opens the bundle at `path` and reads its header.
    ///
    /// The file must not change while the bundle, or any model compiled from it, lives: models
    /// and weights are mapped from it in place (a Nix store path cannot change).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let io = |e| Error::Io(path.clone(), e);
        let file = File::open(&path).map_err(io)?;
        let file_len = file.metadata().map_err(io)?.len();
        let mut preamble = [0u8; 32];
        file.read_exact_at(&mut preamble, 0).map_err(io)?;
        let mut head = vec![0u8; header_end(&preamble, file_len)?];
        file.read_exact_at(&mut head, 0).map_err(io)?;
        let (version, metadata, sections) = parse(&head, file_len)?;
        Ok(Bundle {
            path,
            file,
            version,
            metadata,
            sections,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The bytes of `section`, read from the file.
    pub fn bytes(&self, section: &Section) -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; section.range.len()];
        self.file
            .read_exact_at(&mut bytes, section.range.start as u64)
            .map_err(|e| Error::Io(self.path.clone(), e))?;
        Ok(bytes)
    }

    /// The first section of `kind` whose `model_type` is `model_type` (any, when `None`).
    pub fn section(&self, kind: SectionType, model_type: Option<&str>) -> Option<&Section> {
        self.sections
            .iter()
            .find(|s| s.kind == kind && model_type.is_none_or(|t| s.model_type() == Some(t)))
    }

    /// The TFLite model `model_type` (as `tf_lite_prefill_decode`), loaded without copying it
    /// from a private, copy-on-write map of its section: LiteRT rewrites sizes in a graph in
    /// place when its environment replaces magic numbers, which copies the few pages written
    /// and leaves the file, and every other model loaded from it, as they were.
    pub fn model(&self, env: &Environment, model_type: &str) -> Result<Model> {
        let section = self
            .section(SectionType::TfliteModel, Some(model_type))
            .ok_or_else(|| format(format!("no TFLite model {model_type}")))?;
        // Safety: the file is not to change while the bundle or its models live (`open`).
        let map = unsafe {
            MmapOptions::new()
                .offset(section.range.start as u64)
                .len(section.range.len())
                .map_copy(&self.file)
        }
        .map_err(|e| Error::Io(self.path.clone(), e))?;
        Ok(Model::from_buffer(env, map)?)
    }

    /// Where model `model_type`'s external weights are: its own weights section as
    /// `tflite_weights`, and every model's as `tflite_weights:{model_type}`, for the groups a
    /// model reuses from another. LiteRT maps only the groups the model's tensors name.
    pub fn external_weights(&self, model_type: &str) -> ExternalWeights {
        let mut groups = Vec::new();
        for s in self.sections.iter().filter(|s| s.kind == SectionType::TfliteWeights) {
            let Some(owner) = s.model_type() else { continue };
            let group = |name: String| WeightGroup {
                name,
                offset: s.range.start as u64,
                length: (s.range.end - s.range.start) as u64,
            };
            if owner == model_type {
                groups.push(group(WEIGHT_GROUP.to_string()));
            }
            groups.push(group(format!(
                "{WEIGHT_GROUP}{WEIGHT_GROUP_MODEL_TYPE_SEPARATOR}{owner}"
            )));
        }
        ExternalWeights {
            path: self.path.clone(),
            groups,
        }
    }

    /// The Hugging Face `tokenizer.json`, if the bundle has one, inflated.
    pub fn hf_tokenizer_json(&self) -> Result<Option<Vec<u8>>> {
        let Some(section) = self.section(SectionType::HfTokenizerZlib, None) else {
            return Ok(None);
        };
        // An 8-byte little-endian uncompressed size, then a zlib stream.
        let bytes = self.bytes(section)?;
        let (size, stream) = bytes
            .split_first_chunk::<8>()
            .ok_or_else(|| format("an HF tokenizer section shorter than its size field"))?;
        let size = u64::from_le_bytes(*size);
        let json = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(stream, size as usize)
            .map_err(|e| format(format!("the HF tokenizer does not inflate: {e:?}")))?;
        if json.len() as u64 != size {
            return Err(format(format!(
                "the HF tokenizer inflates to {} bytes, not {size}",
                json.len()
            )));
        }
        Ok(Some(json))
    }
}

/// Where the header ends, from the preamble (the file's first 32 bytes), checked against the
/// file's length.
fn header_end(preamble: &[u8], file_len: u64) -> Result<usize> {
    if preamble.len() < 32 || &preamble[..8] != b"LITERTLM" {
        return Err(format("no LITERTLM magic"));
    }
    let end = u64::from_le_bytes(preamble[24..32].try_into().expect("8 bytes"));
    usize::try_from(end)
        .ok()
        .filter(|&e| e >= 32 && e as u64 <= file_len)
        .ok_or_else(|| format(format!("a header ending at {end}, past the file")))
}

/// Reads the preamble and the header FlatBuffer (`head`, the file's bytes up to the header's
/// end), verifying it, and checks every section lies within the file (`file_len` bytes).
#[allow(clippy::type_complexity)]
fn parse(head: &[u8], file_len: u64) -> Result<((u32, u32, u32), Vec<(String, Value)>, Vec<Section>)> {
    let end = header_end(head, file_len)?;
    let u32_at = |at: usize| u32::from_le_bytes(head[at..at + 4].try_into().expect("4 bytes"));
    let version = (u32_at(8), u32_at(12), u32_at(16));
    if version.0 != MAJOR_VERSION {
        return Err(format(format!(
            "format version {}.{}.{}, not {MAJOR_VERSION}.x",
            version.0, version.1, version.2
        )));
    }
    let header = &head[32..end];
    let root =
        fb::root_as_lite_rtlmmeta_data(header).map_err(|e| format(format!("the header does not verify: {e}")))?;

    let metadata = match root.system_metadata() {
        Some(m) => items(Some(m.entries()))?,
        None => Vec::new(),
    };
    let objects = root
        .section_metadata()
        .ok_or_else(|| format("no section metadata"))?
        .objects();
    let mut sections = Vec::with_capacity(objects.len());
    for (i, o) in objects.iter().enumerate() {
        let range = usize::try_from(o.begin_offset())
            .ok()
            .zip(usize::try_from(o.end_offset()).ok())
            .filter(|&(begin, end)| begin <= end && end as u64 <= file_len)
            .map(|(begin, end)| begin..end)
            .ok_or_else(|| {
                format(format!(
                    "section {i} spans {}..{}, past the file",
                    o.begin_offset(),
                    o.end_offset()
                ))
            })?;
        let kind = match o.data_type() {
            fb::AnySectionDataType::TFLiteModel => SectionType::TfliteModel,
            fb::AnySectionDataType::TFLiteWeights => SectionType::TfliteWeights,
            fb::AnySectionDataType::SP_Tokenizer => SectionType::SentencePieceTokenizer,
            fb::AnySectionDataType::HF_Tokenizer_Zlib => SectionType::HfTokenizerZlib,
            fb::AnySectionDataType::LlmMetadataProto => SectionType::LlmMetadataProto,
            fb::AnySectionDataType::ExecutorMetadataProto => SectionType::ExecutorMetadataProto,
            other => SectionType::Other(other.0),
        };
        sections.push(Section {
            kind,
            items: items(o.items())?,
            range,
        });
    }
    Ok((version, metadata, sections))
}

fn items<'a>(
    entries: Option<flatbuffers::Vector<'a, flatbuffers::ForwardsUOffset<fb::KeyValuePair<'a>>>>,
) -> Result<Vec<(String, Value)>> {
    let mut out = Vec::new();
    for kv in entries.into_iter().flatten() {
        let value = match kv.value_type() {
            fb::VData::StringValue => Value::String(
                kv.value_as_string_value()
                    .and_then(|v| v.value())
                    .unwrap_or("")
                    .to_owned(),
            ),
            fb::VData::Bool => Value::Bool(kv.value_as_bool().is_some_and(|v| v.value())),
            fb::VData::Int8 => Value::Int(kv.value_as_int_8().map_or(0, |v| v.value().into())),
            fb::VData::Int16 => Value::Int(kv.value_as_int_16().map_or(0, |v| v.value().into())),
            fb::VData::Int32 => Value::Int(kv.value_as_int_32().map_or(0, |v| v.value().into())),
            fb::VData::Int64 => Value::Int(kv.value_as_int_64().map_or(0, |v| v.value())),
            fb::VData::UInt8 => Value::UInt(kv.value_as_uint_8().map_or(0, |v| v.value().into())),
            fb::VData::UInt16 => Value::UInt(kv.value_as_uint_16().map_or(0, |v| v.value().into())),
            fb::VData::UInt32 => Value::UInt(kv.value_as_uint_32().map_or(0, |v| v.value().into())),
            fb::VData::UInt64 => Value::UInt(kv.value_as_uint_64().map_or(0, |v| v.value())),
            fb::VData::Float32 => Value::Float(kv.value_as_float_32().map_or(0.0, |v| v.value().into())),
            fb::VData::Double => Value::Float(kv.value_as_double().map_or(0.0, |v| v.value())),
            other => return Err(format(format!("an item of value type {}", other.0))),
        };
        out.push((kv.key().to_owned(), value));
    }
    Ok(out)
}
