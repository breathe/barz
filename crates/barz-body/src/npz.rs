//! Pure-Rust reader (and test writer) for uncompressed `.npz` / `.npy` archives.
//!
//! Official `facebookresearch/MHR` `rig.npz` and `lod<N>.npz` assets are stored
//! uncompressed (`ZIP_STORED`, compression method `0`) with C-contiguous `.npy`
//! arrays. Compressed entries and Fortran-order arrays are refused explicitly.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::{Error, Result};
use crc32fast::hash as crc32;

const ZIP_LOCAL_HEADER_SIG: u32 = 0x0403_4b50;
const ZIP_CENTRAL_HEADER_SIG: u32 = 0x0201_4b50;
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Scalar data type supported by the `.npy` reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    /// Little-endian 32-bit IEEE float (`<f4`).
    F32,
    /// Little-endian 64-bit IEEE float (`<f8`).
    F64,
    /// Little-endian 32-bit signed integer (`<i4`).
    I32,
    /// Little-endian 64-bit signed integer (`<i8`).
    I64,
    /// Boolean byte (`|b1`).
    Bool,
    /// Little-endian fixed-width UCS-4 Unicode string (`<U<chars>`).
    Unicode(usize),
}

impl DType {
    fn item_size(self) -> Result<usize> {
        match self {
            Self::F32 | Self::I32 => Ok(4),
            Self::F64 | Self::I64 => Ok(8),
            Self::Bool => Ok(1),
            Self::Unicode(chars) => chars
                .checked_mul(4)
                .ok_or_else(|| Error::Format(format!("unicode dtype <U{chars} overflows usize"))),
        }
    }

    fn parse(descr: &str) -> Result<Self> {
        match descr {
            "<f4" => Ok(Self::F32),
            "<f8" => Ok(Self::F64),
            "<i4" => Ok(Self::I32),
            "<i8" => Ok(Self::I64),
            "|b1" => Ok(Self::Bool),
            _ if descr.starts_with("<U") => {
                let chars: usize = descr[2..]
                    .parse()
                    .map_err(|_| Error::Format(format!("invalid unicode .npy dtype '{descr}'")))?;
                if chars == 0 {
                    return Err(Error::Format(format!("zero-width unicode .npy dtype '{descr}'")));
                }
                Ok(Self::Unicode(chars))
            }
            _ => Err(Error::Format(format!("unsupported .npy dtype '{descr}'"))),
        }
    }

    fn descr(self) -> String {
        match self {
            Self::F32 => "<f4".to_string(),
            Self::F64 => "<f8".to_string(),
            Self::I32 => "<i4".to_string(),
            Self::I64 => "<i8".to_string(),
            Self::Bool => "|b1".to_string(),
            Self::Unicode(chars) => format!("<U{chars}"),
        }
    }
}

/// A parsed C-contiguous `.npy` array borrowing its raw payload bytes.
#[derive(Debug, Clone)]
pub struct NpyArray<'a> {
    dtype: DType,
    shape: Vec<usize>,
    data: &'a [u8],
}

impl<'a> NpyArray<'a> {
    /// Parses a `.npy` buffer (v1.0, v2.0, or v3.0, C-contiguous).
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < 10 || &bytes[..6] != NPY_MAGIC {
            return Err(Error::Format("missing \\x93NUMPY magic header".into()));
        }
        let major = bytes[6];
        let minor = bytes[7];
        let (header_start, header_len) = match major {
            1 => (10usize, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
            2 | 3 => {
                if bytes.len() < 12 {
                    return Err(Error::Format("truncated .npy v2/v3 header".into()));
                }
                (
                    12usize,
                    u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                )
            }
            _ => {
                return Err(Error::Format(format!("unsupported .npy version {major}.{minor}")));
            }
        };
        let data_start = header_start
            .checked_add(header_len)
            .ok_or_else(|| Error::Format("overflow in .npy header length".into()))?;
        if data_start > bytes.len() {
            return Err(Error::Format("truncated .npy header payload".into()));
        }
        let header_str = std::str::from_utf8(&bytes[header_start..data_start])
            .map_err(|_| Error::Format("non-UTF-8 .npy header".into()))?;
        let (dtype, fortran_order, shape) = parse_npy_header(header_str)?;
        if fortran_order {
            return Err(Error::Format("Fortran-order .npy arrays are not supported".into()));
        }

        let elem_count = checked_product(&shape)?;
        let expected_bytes = elem_count
            .checked_mul(dtype.item_size()?)
            .ok_or_else(|| Error::Format("overflow computing .npy payload size".into()))?;
        let data = &bytes[data_start..];
        if data.len() != expected_bytes {
            return Err(Error::Format(format!(
                ".npy payload size mismatch: expected {expected_bytes} bytes for shape {shape:?} and dtype {dtype:?}, got {}",
                data.len()
            )));
        }

        Ok(Self { dtype, shape, data })
    }

    /// Returns the parsed scalar dtype.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the array dimensions.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the total number of elements.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Returns whether the array has zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Decodes the array as `Vec<f32>`.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        if self.dtype != DType::F32 {
            return Err(Error::Format(format!("expected <f4 array, got {:?}", self.dtype)));
        }
        let mut out = Vec::with_capacity(self.len());
        for &chunk in self.data.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Decodes the array as `Vec<f64>`.
    pub fn to_f64_vec(&self) -> Result<Vec<f64>> {
        if self.dtype != DType::F64 {
            return Err(Error::Format(format!("expected <f8 array, got {:?}", self.dtype)));
        }
        let mut out = Vec::with_capacity(self.len());
        for &chunk in self.data.as_chunks::<8>().0 {
            out.push(f64::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Decodes the array as `Vec<i32>`.
    pub fn to_i32_vec(&self) -> Result<Vec<i32>> {
        if self.dtype != DType::I32 {
            return Err(Error::Format(format!("expected <i4 array, got {:?}", self.dtype)));
        }
        let mut out = Vec::with_capacity(self.len());
        for &chunk in self.data.as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Decodes the array as `Vec<i64>`.
    pub fn to_i64_vec(&self) -> Result<Vec<i64>> {
        if self.dtype != DType::I64 {
            return Err(Error::Format(format!("expected <i8 array, got {:?}", self.dtype)));
        }
        let mut out = Vec::with_capacity(self.len());
        for &chunk in self.data.as_chunks::<8>().0 {
            out.push(i64::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Decodes a single-element `i64` (or `i32`) scalar array.
    pub fn to_scalar_i64(&self) -> Result<i64> {
        if self.len() != 1 {
            return Err(Error::Format(format!(
                "expected 1-element integer scalar, got shape {:?}",
                self.shape
            )));
        }
        match self.dtype {
            DType::I64 => Ok(self.to_i64_vec()?[0]),
            DType::I32 => Ok(i64::from(self.to_i32_vec()?[0])),
            other => Err(Error::Format(format!(
                "expected integer scalar (<i8 or <i4), got {other:?}"
            ))),
        }
    }

    /// Decodes the array as `Vec<bool>`.
    pub fn to_bool_vec(&self) -> Result<Vec<bool>> {
        if self.dtype != DType::Bool {
            return Err(Error::Format(format!("expected |b1 array, got {:?}", self.dtype)));
        }
        let mut out = Vec::with_capacity(self.data.len());
        for &b in self.data {
            match b {
                0 => out.push(false),
                1 => out.push(true),
                other => {
                    return Err(Error::Format(format!("invalid boolean byte {other} in |b1 array")));
                }
            }
        }
        Ok(out)
    }

    /// Decodes a `<U<n>` fixed-width Unicode string array into `Vec<String>`.
    pub fn to_string_vec(&self) -> Result<Vec<String>> {
        let DType::Unicode(chars) = self.dtype else {
            return Err(Error::Format(format!(
                "expected <U* unicode string array, got {:?}",
                self.dtype
            )));
        };
        let stride = chars * 4;
        let mut out = Vec::with_capacity(self.len());
        for raw in self.data.chunks_exact(stride) {
            let mut units = Vec::with_capacity(chars);
            for &c in raw.as_chunks::<4>().0 {
                units.push(u32::from_le_bytes(c));
            }
            while units.last() == Some(&0) {
                units.pop();
            }
            let mut s = String::with_capacity(units.len());
            for code in units {
                let ch = char::from_u32(code)
                    .ok_or_else(|| Error::Format(format!("invalid Unicode scalar U+{code:04X} in .npy string")))?;
                s.push(ch);
            }
            out.push(s);
        }
        Ok(out)
    }
}

/// An opened uncompressed `.npz` archive in memory.
#[derive(Debug)]
pub struct NpzArchive {
    bytes: Vec<u8>,
    entries: BTreeMap<String, (usize, usize)>,
}

impl NpzArchive {
    /// Reads and parses an uncompressed `.npz` file from disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = fs::read(path.as_ref())?;
        Self::from_bytes(bytes)
    }

    /// Parses an uncompressed `.npz` archive from an owned byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let entries = parse_zip_directory(&bytes)?;
        Ok(Self { bytes, entries })
    }

    /// Returns whether an array with `name` (without `.npy` suffix) exists.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Lists array names (sorted, without `.npy` suffix).
    pub fn names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }

    /// Looks up and parses an array by name (without `.npy` suffix).
    pub fn array(&self, name: &str) -> Result<NpyArray<'_>> {
        let &(start, end) = self
            .entries
            .get(name)
            .ok_or_else(|| Error::Format(format!("missing required array '{name}' in .npz")))?;
        NpyArray::parse(&self.bytes[start..end]).map_err(|err| Error::Format(format!("array '{name}': {err}")))
    }
}

/// Serializes a single C-contiguous `.npy` v1.0 array (used by tests and tooling).
pub fn encode_npy(dtype: DType, shape: &[usize], payload: &[u8]) -> Result<Vec<u8>> {
    let elem_count = checked_product(shape)?;
    let expected = elem_count
        .checked_mul(dtype.item_size()?)
        .ok_or_else(|| Error::Format("overflow computing .npy payload size".into()))?;
    if payload.len() != expected {
        return Err(Error::Format(format!(
            "encode_npy payload length mismatch: expected {expected}, got {}",
            payload.len()
        )));
    }
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => {
            let inner: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", inner.join(", "))
        }
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        dtype.descr(),
        shape_str
    );
    // Pad header + trailing newline so total prefix (10 + header_len) is 64-byte aligned.
    let preamble = 10usize;
    let rem = (preamble + header.len() + 1) % 64;
    let pad = if rem == 0 { 0 } else { 64 - rem };
    header.extend(std::iter::repeat_n(' ', pad));
    header.push('\n');
    let header_len =
        u16::try_from(header.len()).map_err(|_| Error::Format(".npy v1.0 header exceeds 65535 bytes".into()))?;

    let mut out = Vec::with_capacity(preamble + header.len() + payload.len());
    out.extend_from_slice(NPY_MAGIC);
    out.push(1);
    out.push(0);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Writes an uncompressed (`ZIP_STORED`) `.npz` archive from `(name, npy_bytes)` pairs.
pub fn encode_npz(entries: &[(&str, &[u8])]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    let count = u16::try_from(entries.len()).map_err(|_| Error::Format("too many entries for ZIP32 .npz".into()))?;

    for &(name, npy_bytes) in entries {
        let filename = if name.ends_with(".npy") {
            name.to_string()
        } else {
            format!("{name}.npy")
        };
        let fname_bytes = filename.as_bytes();
        let fname_len =
            u16::try_from(fname_bytes.len()).map_err(|_| Error::Format("entry filename too long".into()))?;
        let local_offset =
            u32::try_from(out.len()).map_err(|_| Error::Format(".npz exceeds 4 GiB ZIP32 limit".into()))?;
        let size =
            u32::try_from(npy_bytes.len()).map_err(|_| Error::Format(".npy entry exceeds 4 GiB ZIP32 limit".into()))?;
        let crc = crc32(npy_bytes);

        // Local file header (30 bytes + filename + data)
        out.extend_from_slice(&ZIP_LOCAL_HEADER_SIG.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // compression = stored
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&fname_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(fname_bytes);
        out.extend_from_slice(npy_bytes);

        // Central directory header (46 bytes + filename)
        central.extend_from_slice(&ZIP_CENTRAL_HEADER_SIG.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&0u16.to_le_bytes()); // compression = stored
        central.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&fname_len.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&local_offset.to_le_bytes());
        central.extend_from_slice(fname_bytes);
    }

    let cd_offset = u32::try_from(out.len()).map_err(|_| Error::Format(".npz exceeds 4 GiB ZIP32 limit".into()))?;
    let cd_size = u32::try_from(central.len()).map_err(|_| Error::Format("central directory exceeds 4 GiB".into()))?;
    out.extend_from_slice(&central);

    // End of Central Directory (22 bytes)
    out.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // disk with cd
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    Ok(out)
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| Error::Format("unexpected EOF in ZIP header".into()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| Error::Format("unexpected EOF in ZIP header".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_zip_directory(bytes: &[u8]) -> Result<BTreeMap<String, (usize, usize)>> {
    if bytes.len() < 22 {
        return Err(Error::Format(
            "file is too small to be a valid .npz (ZIP) archive".into(),
        ));
    }
    let min_eocd = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for pos in (min_eocd..=bytes.len() - 22).rev() {
        if read_u32_le(bytes, pos)? == ZIP_EOCD_SIG {
            let comment_len = read_u16_le(bytes, pos + 20)? as usize;
            if pos + 22 + comment_len == bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd_pos = eocd_pos.ok_or_else(|| Error::Format("missing ZIP End of Central Directory in .npz".into()))?;

    let disk_num = read_u16_le(bytes, eocd_pos + 4)?;
    let cd_disk = read_u16_le(bytes, eocd_pos + 6)?;
    if disk_num != 0 || cd_disk != 0 {
        return Err(Error::Format("multi-disk ZIP archives are not supported".into()));
    }
    let entry_count = read_u16_le(bytes, eocd_pos + 10)?;
    let cd_size = read_u32_le(bytes, eocd_pos + 12)?;
    let cd_offset = read_u32_le(bytes, eocd_pos + 16)?;
    if entry_count == u16::MAX || cd_size == u32::MAX || cd_offset == u32::MAX {
        return Err(Error::Format("ZIP64 .npz archives are not supported".into()));
    }
    let cd_start = cd_offset as usize;
    let cd_end = cd_start
        .checked_add(cd_size as usize)
        .ok_or_else(|| Error::Format("overflow in ZIP central directory bounds".into()))?;
    if cd_end > eocd_pos {
        return Err(Error::Format("ZIP central directory extends past EOCD record".into()));
    }

    let mut entries = BTreeMap::new();
    let mut cursor = cd_start;
    for _ in 0..entry_count {
        if cursor + 46 > cd_end {
            return Err(Error::Format("truncated ZIP central directory entry".into()));
        }
        if read_u32_le(bytes, cursor)? != ZIP_CENTRAL_HEADER_SIG {
            return Err(Error::Format("invalid ZIP central directory entry signature".into()));
        }
        let compression = read_u16_le(bytes, cursor + 10)?;
        let comp_size = read_u32_le(bytes, cursor + 20)?;
        let uncomp_size = read_u32_le(bytes, cursor + 24)?;
        let name_len = read_u16_le(bytes, cursor + 28)? as usize;
        let extra_len = read_u16_le(bytes, cursor + 30)? as usize;
        let comment_len = read_u16_le(bytes, cursor + 32)? as usize;
        let local_offset = read_u32_le(bytes, cursor + 42)?;
        if comp_size == u32::MAX || uncomp_size == u32::MAX || local_offset == u32::MAX {
            return Err(Error::Format("ZIP64 .npz entry sizes are not supported".into()));
        }

        let name_start = cursor + 46;
        let name_end = name_start + name_len;
        let next_cursor = name_end + extra_len + comment_len;
        if next_cursor > cd_end {
            return Err(Error::Format(
                "ZIP central directory entry exceeds central directory bounds".into(),
            ));
        }
        let raw_name = std::str::from_utf8(&bytes[name_start..name_end])
            .map_err(|_| Error::Format("non-UTF-8 entry filename in .npz".into()))?;
        if compression != 0 {
            return Err(Error::Format(format!(
                "compressed .npz entry '{raw_name}' (method {compression}) is not supported; \
                 official MHR assets are uncompressed"
            )));
        }
        if comp_size != uncomp_size {
            return Err(Error::Format(format!(
                "stored .npz entry '{raw_name}' has mismatched compressed/uncompressed sizes"
            )));
        }

        let loc = local_offset as usize;
        if loc + 30 > bytes.len() || read_u32_le(bytes, loc)? != ZIP_LOCAL_HEADER_SIG {
            return Err(Error::Format(format!("invalid ZIP local file header for '{raw_name}'")));
        }
        let loc_name_len = read_u16_le(bytes, loc + 26)? as usize;
        let loc_extra_len = read_u16_le(bytes, loc + 28)? as usize;
        let data_start = loc
            .checked_add(30)
            .and_then(|v| v.checked_add(loc_name_len))
            .and_then(|v| v.checked_add(loc_extra_len))
            .ok_or_else(|| Error::Format("overflow in ZIP local header offset".into()))?;
        let data_end = data_start
            .checked_add(uncomp_size as usize)
            .ok_or_else(|| Error::Format("overflow in ZIP entry data end".into()))?;
        if data_end > cd_start {
            return Err(Error::Format(format!(
                "ZIP entry '{raw_name}' payload overlaps central directory or EOF"
            )));
        }

        if read_u16_le(bytes, loc + 8)? != compression
            || &bytes[loc + 30..loc + 30 + loc_name_len] != raw_name.as_bytes()
        {
            return Err(Error::Format(format!("inconsistent local header for '{raw_name}'")));
        }
        if crc32(&bytes[data_start..data_end]) != read_u32_le(bytes, cursor + 16)? {
            return Err(Error::Format(format!("CRC mismatch for '{raw_name}'")));
        }
        let key = raw_name.strip_suffix(".npy").unwrap_or(raw_name).to_string();
        if entries.insert(key.clone(), (data_start, data_end)).is_some() {
            return Err(Error::Format(format!("duplicate array '{key}' in .npz archive")));
        }
        cursor = next_cursor;
    }

    Ok(entries)
}

fn checked_product(shape: &[usize]) -> Result<usize> {
    let mut prod = 1usize;
    for &dim in shape {
        prod = prod
            .checked_mul(dim)
            .ok_or_else(|| Error::Format(format!("shape {shape:?} overflows usize")))?;
    }
    Ok(prod)
}

fn parse_npy_header(header: &str) -> Result<(DType, bool, Vec<usize>)> {
    let trimmed = header.trim();
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| Error::Format(format!("malformed .npy header dict: {trimmed}")))?;

    let mut descr: Option<DType> = None;
    let mut fortran_order: Option<bool> = None;
    let mut shape: Option<Vec<usize>> = None;

    let mut rest = inner.trim();
    while !rest.is_empty() {
        let (key, after_key) = parse_py_string(rest)?;
        let after_colon = after_key
            .trim_start()
            .strip_prefix(':')
            .ok_or_else(|| Error::Format(format!("expected ':' after .npy key '{key}'")))?
            .trim_start();
        match key {
            "descr" => {
                let (val, next) = parse_py_string(after_colon)?;
                descr = Some(DType::parse(val)?);
                rest = next.trim_start();
            }
            "fortran_order" => {
                if let Some(next) = after_colon.strip_prefix("False") {
                    fortran_order = Some(false);
                    rest = next.trim_start();
                } else if let Some(next) = after_colon.strip_prefix("True") {
                    fortran_order = Some(true);
                    rest = next.trim_start();
                } else {
                    return Err(Error::Format("expected True/False for .npy 'fortran_order'".into()));
                }
            }
            "shape" => {
                let (dims, next) = parse_py_shape(after_colon)?;
                shape = Some(dims);
                rest = next.trim_start();
            }
            other => {
                return Err(Error::Format(format!("unexpected key '{other}' in .npy header")));
            }
        }
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = after_comma.trim_start();
        } else if !rest.is_empty() {
            return Err(Error::Format(format!(
                "expected ',' between .npy header fields, found '{rest}'"
            )));
        }
    }

    let descr = descr.ok_or_else(|| Error::Format("missing 'descr' in .npy header".into()))?;
    let fortran_order = fortran_order.ok_or_else(|| Error::Format("missing 'fortran_order' in .npy header".into()))?;
    let shape = shape.ok_or_else(|| Error::Format("missing 'shape' in .npy header".into()))?;
    Ok((descr, fortran_order, shape))
}

fn parse_py_string(input: &str) -> Result<(&str, &str)> {
    let quote = input
        .chars()
        .next()
        .filter(|&c| c == '\'' || c == '"')
        .ok_or_else(|| Error::Format(format!("expected quoted string in .npy header: {input}")))?;
    let after_open = &input[quote.len_utf8()..];
    let end = after_open
        .find(quote)
        .ok_or_else(|| Error::Format("unterminated string in .npy header".into()))?;
    Ok((&after_open[..end], &after_open[end + quote.len_utf8()..]))
}

fn parse_py_shape(input: &str) -> Result<(Vec<usize>, &str)> {
    let after_open = input
        .strip_prefix('(')
        .ok_or_else(|| Error::Format("expected '(' starting .npy 'shape' tuple".into()))?;
    let close = after_open
        .find(')')
        .ok_or_else(|| Error::Format("unterminated .npy 'shape' tuple".into()))?;
    let tuple_body = after_open[..close].trim();
    let rest = &after_open[close + 1..];
    if tuple_body.is_empty() {
        return Ok((Vec::new(), rest));
    }
    let mut dims = Vec::new();
    for part in tuple_body.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let dim: usize = part
            .parse()
            .map_err(|_| Error::Format(format!("invalid dimension '{part}' in .npy shape")))?;
        dims.push(dim);
    }
    Ok((dims, rest))
}
