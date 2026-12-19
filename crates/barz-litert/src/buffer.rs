use crate::environment::Environment;
use crate::error::{Error, Result, call};
use crate::types::{Element, TensorType};
use barz_litert_sys as sys;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr;

/// Memory holding one tensor, allocated by LiteRT in a form an accelerator can use.
#[derive(Debug)]
pub struct TensorBuffer {
    pub(crate) raw: sys::LiteRtTensorBuffer,
    // The environment that allocated it, kept alive with it.
    pub(crate) _env: Environment,
}

impl TensorBuffer {
    /// The tensor's element type and shape.
    pub fn tensor_type(&self) -> Result<TensorType> {
        let mut ty = unsafe { std::mem::zeroed::<sys::LiteRtRankedTensorType>() };
        unsafe { call!(LiteRtGetTensorBufferTensorType(self.raw, &mut ty))? };
        Ok(TensorType::from_raw(&ty))
    }

    /// The buffer's size in bytes, which may exceed its elements' for alignment.
    pub fn size(&self) -> Result<usize> {
        let mut size = 0;
        unsafe { call!(LiteRtGetTensorBufferSize(self.raw, &mut size))? };
        Ok(size)
    }

    /// Locks the buffer for reading, as its bytes whatever they hold: for copying a buffer
    /// out whole. (An accelerator may keep a tensor in another form than its type says: a
    /// float32 tensor in half precision is half the bytes.)
    pub fn bytes(&self) -> Result<ReadLock<'_, u8>> {
        let (ptr, len) = self.lock_bytes(sys::LiteRtTensorBufferLockMode::kLiteRtTensorBufferLockModeRead)?;
        Ok(ReadLock {
            buffer: self.raw,
            ptr,
            len,
            _borrow: PhantomData,
        })
    }

    /// Locks the buffer for writing, as its bytes: for filling it or copying one back.
    pub fn bytes_mut(&mut self) -> Result<WriteLock<'_, u8>> {
        let (ptr, len) = self.lock_bytes(sys::LiteRtTensorBufferLockMode::kLiteRtTensorBufferLockModeWrite)?;
        Ok(WriteLock {
            buffer: self.raw,
            ptr,
            len,
            _borrow: PhantomData,
        })
    }

    fn lock_bytes(&self, mode: sys::LiteRtTensorBufferLockMode::Type) -> Result<(*mut u8, usize)> {
        let size = self.size()?;
        let mut host = ptr::null_mut();
        unsafe { call!(LiteRtLockTensorBuffer(self.raw, &mut host, mode))? };
        if host.is_null() {
            unsafe { sys::LiteRtUnlockTensorBuffer(self.raw) };
            return Err(Error::Invalid("LiteRT gave a null host address".into()));
        }
        Ok((host.cast(), size))
    }

    /// Locks the buffer for reading, as `[T]`.
    pub fn read<T: Element>(&self) -> Result<ReadLock<'_, T>> {
        let (ptr, len) = self.lock::<T>(sys::LiteRtTensorBufferLockMode::kLiteRtTensorBufferLockModeRead)?;
        Ok(ReadLock {
            buffer: self.raw,
            ptr,
            len,
            _borrow: PhantomData,
        })
    }

    /// Locks the buffer for writing, as `[T]`. What it held before may be gone, as for a
    /// buffer an accelerator has to copy back.
    pub fn write<T: Element>(&mut self) -> Result<WriteLock<'_, T>> {
        let (ptr, len) = self.lock::<T>(sys::LiteRtTensorBufferLockMode::kLiteRtTensorBufferLockModeWrite)?;
        Ok(WriteLock {
            buffer: self.raw,
            ptr,
            len,
            _borrow: PhantomData,
        })
    }

    fn lock<T: Element>(&self, mode: sys::LiteRtTensorBufferLockMode::Type) -> Result<(*mut T, usize)> {
        let ty = self.tensor_type()?;
        if ty.element != T::TYPE {
            return Err(Error::Invalid(format!(
                "a {:?} tensor locked as {}",
                ty.element,
                std::any::type_name::<T>()
            )));
        }
        let len = ty
            .len()
            .ok_or_else(|| Error::Invalid(format!("a tensor of dynamic shape {:?} locked", ty.dims)))?;
        let size = self.size()?;
        if size < len * size_of::<T>() {
            return Err(Error::Invalid(format!("a buffer of {size} bytes for {len} elements")));
        }
        let mut host = ptr::null_mut();
        unsafe { call!(LiteRtLockTensorBuffer(self.raw, &mut host, mode))? };
        if host.is_null() || !(host as usize).is_multiple_of(align_of::<T>()) {
            unsafe { sys::LiteRtUnlockTensorBuffer(self.raw) };
            return Err(Error::Invalid("LiteRT gave a null or misaligned host address".into()));
        }
        Ok((host.cast(), len))
    }
}

impl Drop for TensorBuffer {
    fn drop(&mut self) {
        unsafe { sys::LiteRtDestroyTensorBuffer(self.raw) }
    }
}

/// A buffer locked for reading; unlocks when dropped.
#[derive(Debug)]
pub struct ReadLock<'b, T> {
    buffer: sys::LiteRtTensorBuffer,
    ptr: *const T,
    len: usize,
    _borrow: PhantomData<&'b T>,
}

/// A buffer locked for writing; unlocks when dropped.
#[derive(Debug)]
pub struct WriteLock<'b, T> {
    buffer: sys::LiteRtTensorBuffer,
    ptr: *mut T,
    len: usize,
    _borrow: PhantomData<&'b mut T>,
}

impl<T> Deref for ReadLock<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T> Deref for WriteLock<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T> DerefMut for WriteLock<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T> Drop for ReadLock<'_, T> {
    fn drop(&mut self) {
        unsafe { sys::LiteRtUnlockTensorBuffer(self.buffer) };
    }
}

impl<T> Drop for WriteLock<'_, T> {
    fn drop(&mut self) {
        unsafe { sys::LiteRtUnlockTensorBuffer(self.buffer) };
    }
}
