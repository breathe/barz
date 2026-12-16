use crate::error::{Error, Result};

/// The element type of a tensor barz can carry between a caller and a runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F16,
    BF16,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

/// A tensor's elements, typed. Half-precision floats are kept as their bits.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    /// IEEE 754 half-precision, as bits.
    F16(Vec<u16>),
    /// bfloat16, as bits.
    BF16(Vec<u16>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
}

/// Calls `$body` with `$v` bound to the vector inside a `TensorData`, whatever its type.
macro_rules! with_data {
    ($data:expr, $v:ident => $body:expr) => {
        match $data {
            TensorData::F16($v) => $body,
            TensorData::BF16($v) => $body,
            TensorData::F32($v) => $body,
            TensorData::F64($v) => $body,
            TensorData::I8($v) => $body,
            TensorData::I16($v) => $body,
            TensorData::I32($v) => $body,
            TensorData::I64($v) => $body,
            TensorData::U8($v) => $body,
            TensorData::U16($v) => $body,
            TensorData::U32($v) => $body,
            TensorData::U64($v) => $body,
        }
    };
}

impl TensorData {
    /// The element type.
    pub fn dtype(&self) -> DType {
        match self {
            TensorData::F16(_) => DType::F16,
            TensorData::BF16(_) => DType::BF16,
            TensorData::F32(_) => DType::F32,
            TensorData::F64(_) => DType::F64,
            TensorData::I8(_) => DType::I8,
            TensorData::I16(_) => DType::I16,
            TensorData::I32(_) => DType::I32,
            TensorData::I64(_) => DType::I64,
            TensorData::U8(_) => DType::U8,
            TensorData::U16(_) => DType::U16,
            TensorData::U32(_) => DType::U32,
            TensorData::U64(_) => DType::U64,
        }
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        with_data!(self, v => v.len())
    }

    /// True when there are no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A Rust type a tensor can be built from and read as. `u16` reads and builds `U16`
/// tensors; half-precision data goes through [`TensorData`] directly.
pub trait TensorElement: Copy + Sized {
    fn wrap(data: Vec<Self>) -> TensorData;
    fn slice(data: &TensorData) -> Option<&[Self]>;
}

macro_rules! tensor_element {
    ($($t:ty => $v:ident),* $(,)?) => {$(
        impl TensorElement for $t {
            fn wrap(data: Vec<Self>) -> TensorData {
                TensorData::$v(data)
            }
            fn slice(data: &TensorData) -> Option<&[Self]> {
                match data {
                    TensorData::$v(v) => Some(v),
                    _ => None,
                }
            }
        }
    )*};
}
tensor_element! {
    f32 => F32, f64 => F64, i8 => I8, i16 => I16, i32 => I32, i64 => I64,
    u8 => U8, u16 => U16, u32 => U32, u64 => U64,
}

/// A dense, row-major tensor in host memory.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: TensorData,
}

impl Tensor {
    /// A tensor of `shape` holding `data`, which must have as many elements as the shape.
    pub fn new<T: TensorElement>(shape: Vec<usize>, data: Vec<T>) -> Result<Self> {
        Self::from_data(shape, T::wrap(data))
    }

    /// A tensor of `shape` holding `data`, of any element type.
    pub fn from_data(shape: Vec<usize>, data: TensorData) -> Result<Self> {
        let len: usize = shape.iter().product();
        if len != data.len() {
            return Err(Error::Invalid(format!(
                "a tensor of shape {shape:?} needs {len} elements, given {}",
                data.len()
            )));
        }
        Ok(Tensor { shape, data })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    pub fn data(&self) -> &TensorData {
        &self.data
    }

    pub fn into_data(self) -> TensorData {
        self.data
    }

    /// The elements as `[T]`, when the tensor's element type is `T`'s.
    pub fn as_slice<T: TensorElement>(&self) -> Option<&[T]> {
        T::slice(&self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tensor_needs_as_many_elements_as_its_shape() {
        assert!(Tensor::new(vec![2, 3], vec![0f32; 6]).is_ok());
        assert!(matches!(Tensor::new(vec![2, 3], vec![0f32; 5]), Err(Error::Invalid(_))));
        // A scalar has one element.
        assert!(Tensor::new(vec![], vec![1i32]).is_ok());
    }

    #[test]
    fn reads_back_only_as_its_own_type() {
        let t = Tensor::new(vec![2], vec![1i64, 2]).unwrap();
        assert_eq!(t.dtype(), DType::I64);
        assert_eq!(t.as_slice::<i64>(), Some(&[1, 2][..]));
        assert_eq!(t.as_slice::<i32>(), None);
    }
}
