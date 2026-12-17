use barz_litert_sys::{LiteRtElementType, LiteRtRankedTensorType};

/// The type of a tensor's elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElementType {
    Bool,
    Int2,
    Int4,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float16,
    BFloat16,
    Float32,
    Float64,
    Complex64,
    Complex128,
    /// A type barz has no name for, by its `LiteRtElementType` code.
    Other(LiteRtElementType::Type),
}

impl ElementType {
    #[allow(non_upper_case_globals)]
    pub(crate) fn from_raw(raw: LiteRtElementType::Type) -> Self {
        use LiteRtElementType::*;
        match raw {
            kLiteRtElementTypeBool => Self::Bool,
            kLiteRtElementTypeInt2 => Self::Int2,
            kLiteRtElementTypeInt4 => Self::Int4,
            kLiteRtElementTypeInt8 => Self::Int8,
            kLiteRtElementTypeInt16 => Self::Int16,
            kLiteRtElementTypeInt32 => Self::Int32,
            kLiteRtElementTypeInt64 => Self::Int64,
            kLiteRtElementTypeUInt8 => Self::UInt8,
            kLiteRtElementTypeUInt16 => Self::UInt16,
            kLiteRtElementTypeUInt32 => Self::UInt32,
            kLiteRtElementTypeUInt64 => Self::UInt64,
            kLiteRtElementTypeFloat16 => Self::Float16,
            kLiteRtElementTypeBFloat16 => Self::BFloat16,
            kLiteRtElementTypeFloat32 => Self::Float32,
            kLiteRtElementTypeFloat64 => Self::Float64,
            kLiteRtElementTypeComplex64 => Self::Complex64,
            kLiteRtElementTypeComplex128 => Self::Complex128,
            other => Self::Other(other),
        }
    }
}

/// A tensor's element type and shape. A dimension of -1 is dynamic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorType {
    pub element: ElementType,
    pub dims: Vec<i32>,
}

impl TensorType {
    pub(crate) fn from_raw(raw: &LiteRtRankedTensorType) -> Self {
        let rank = (raw.layout.rank() as usize).min(raw.layout.dimensions.len());
        TensorType {
            element: ElementType::from_raw(raw.element_type),
            dims: raw.layout.dimensions[..rank].to_vec(),
        }
    }

    /// The number of elements, or `None` when a dimension is dynamic.
    pub fn len(&self) -> Option<usize> {
        self.dims
            .iter()
            .try_fold(1usize, |n, &d| usize::try_from(d).ok().map(|d| n * d))
    }

    /// True when the tensor holds no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == Some(0)
    }
}

/// A Rust type a tensor's elements can be read and written as.
///
/// # Safety
///
/// `TYPE` must be the element type whose in-memory form is exactly `Self`'s, so that a
/// buffer of `TYPE` elements is a valid `[Self]`, and every bit pattern must be a valid
/// `Self`.
pub unsafe trait Element: Copy + 'static {
    const TYPE: ElementType;
}

macro_rules! element {
    ($($t:ty => $e:ident),* $(,)?) => {
        $(unsafe impl Element for $t { const TYPE: ElementType = ElementType::$e; })*
    };
}
element! {
    i8 => Int8, i16 => Int16, i32 => Int32, i64 => Int64,
    u8 => UInt8, u16 => UInt16, u32 => UInt32, u64 => UInt64,
    f32 => Float32, f64 => Float64,
}

/// An IEEE 754 half-precision float, as its bits (Rust has no stable `f16` yet).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct F16(pub u16);

/// A bfloat16, as its bits: the top half of an `f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct BF16(pub u16);

impl BF16 {
    /// The nearest bfloat16, rounding half to even (NaN stays NaN).
    pub fn from_f32(x: f32) -> Self {
        let bits = x.to_bits();
        if x.is_nan() {
            return BF16((bits >> 16) as u16 | 0x40);
        }
        let round = 0x7fff + ((bits >> 16) & 1);
        BF16((bits.wrapping_add(round) >> 16) as u16)
    }

    /// Exactly, as an `f32`.
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}

/// A boolean as LiteRT stores one: a byte, 0 false and anything else true (a Rust `bool`
/// cannot hold the other bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct Bool(pub u8);

impl Bool {
    pub const FALSE: Self = Bool(0);
    pub const TRUE: Self = Bool(1);

    pub fn get(self) -> bool {
        self.0 != 0
    }
}

impl From<bool> for Bool {
    fn from(b: bool) -> Self {
        Bool(b as u8)
    }
}

element! { F16 => Float16, BF16 => BFloat16, Bool => Bool }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even_and_back_exactly() {
        for x in [0.0f32, -0.0, 1.0, -2.5, 3.140625, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(BF16::from_f32(x).to_f32(), x, "{x} is exact in bfloat16");
        }
        // 1 + 2^-8 sits halfway between 1 and 1 + 2^-7: ties go to the even, 1.
        assert_eq!(BF16::from_f32(1.0 + 1.0 / 256.0).to_f32(), 1.0);
        // Just above halfway rounds up.
        assert_eq!(
            BF16::from_f32(1.0 + 1.0 / 256.0 + 1.0 / 65536.0).to_f32(),
            1.0 + 1.0 / 128.0
        );
        assert!(BF16::from_f32(f32::NAN).to_f32().is_nan());
    }
}
