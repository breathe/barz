//! MLX's arrays and the operations barz's models use, over `barz-mlx-sys`. macOS only:
//! elsewhere the crate is empty.
//!
//! MLX is lazy: an operation makes an array that names its computation, and nothing runs
//! until an array is evaluated ([`Array::eval`], [`eval`], or reading its values with
//! [`Stream::to_f32`]). An
//! [`Array`] is a counted reference to one, cheap to clone.
//!
//! Operations are methods of a [`Stream`], the device they run on. What MLX refuses (shapes
//! that do not fit, a file it cannot read) comes back as an [`Error`] with MLX's own words.
//!
//! Only what a model family here needs is wrapped; a new need adds its function to
//! `barz-mlx-sys/scripts/functions.txt` and a method here.

#![cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]

use barz_mlx_sys as sys;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt;
use std::path::Path;
use std::sync::Once;

pub use sys::mlx_dtype_ as dtype;
/// An array's element type: one of [`dtype`]'s constants.
pub type Dtype = sys::mlx_dtype;

/// What MLX said went wrong.
#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MLX: {}", self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

thread_local! {
    /// The message of the last failure on this thread, until the call that failed reads it.
    static LAST: RefCell<Option<String>> = const { RefCell::new(None) };
}

unsafe extern "C" fn remember(message: *const c_char, _: *mut c_void) {
    let message = unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned();
    LAST.with(|last| *last.borrow_mut() = Some(message));
}

/// The memory of freed arrays that MLX keeps to use again, at most, unless
/// [`set_kept_limit`] says otherwise. The last array freed may stand over it until the next
/// is made.
pub const KEPT: usize = 2 << 30;

/// Once, before MLX is first asked for anything.
///
/// MLX's own error handler prints a failure and ends the process; barz's keeps the message
/// for the call that failed, which runs on the thread that made it. And MLX's own limit on
/// the freed memory it keeps is about all there is: a cache that grows by a token frees an
/// array of a new size each time, so a long conversation would take the whole machine.
fn set_up() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        sys::mlx_set_error_handler(Some(remember), std::ptr::null_mut(), None);
        let mut before = 0;
        sys::mlx_set_cache_limit(&mut before, KEPT);
    });
}

fn check(status: c_int) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let message = LAST.with(|last| last.borrow_mut().take());
    Err(Error(message.unwrap_or_else(|| format!("status {status}"))))
}

/// One array: a counted reference to a value, or to the computation that will make it.
pub struct Array(sys::mlx_array);

impl Drop for Array {
    fn drop(&mut self) {
        unsafe { sys::mlx_array_free(self.0) };
    }
}

impl Clone for Array {
    fn clone(&self) -> Self {
        let mut copy = unsafe { sys::mlx_array_new() };
        unsafe { sys::mlx_array_set(&mut copy, self.0) };
        Array(copy)
    }
}

impl fmt::Debug for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Array{:?}", self.shape())
    }
}

/// An array an operation leaves out: mlx-c's null.
const NONE: sys::mlx_array = sys::mlx_array {
    ctx: std::ptr::null_mut(),
};

fn or_none(array: Option<&Array>) -> sys::mlx_array {
    array.map_or(NONE, |a| a.0)
}

/// The array an operation writes, or its failure.
fn made(operation: impl FnOnce(*mut sys::mlx_array) -> c_int) -> Result<Array> {
    set_up();
    let mut result = Array(unsafe { sys::mlx_array_new() });
    check(operation(&mut result.0))?;
    Ok(result)
}

fn some_int(value: i32) -> sys::mlx_optional_int {
    sys::mlx_optional_int { value, has_value: true }
}

impl Array {
    /// `values` in `shape`, copied.
    pub fn from_f32(values: &[f32], shape: &[i32]) -> Array {
        assert_eq!(
            values.len(),
            shape.iter().product::<i32>() as usize,
            "values for {shape:?}"
        );
        Array(unsafe {
            sys::mlx_array_new_data(
                values.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                dtype::MLX_FLOAT32,
            )
        })
    }

    /// `values` in `shape`, copied.
    pub fn from_i32(values: &[i32], shape: &[i32]) -> Array {
        assert_eq!(
            values.len(),
            shape.iter().product::<i32>() as usize,
            "values for {shape:?}"
        );
        Array(unsafe {
            sys::mlx_array_new_data(
                values.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                dtype::MLX_INT32,
            )
        })
    }

    /// One number, which operations broadcast.
    pub fn scalar(value: f32) -> Array {
        Array(unsafe { sys::mlx_array_new_float32(value) })
    }

    /// One 32-bit integer.
    pub fn scalar_i32(value: i32) -> Array {
        Array(unsafe { sys::mlx_array_new_int(value) })
    }

    pub fn shape(&self) -> Vec<i32> {
        let dims = unsafe { sys::mlx_array_ndim(self.0) };
        if dims == 0 {
            return Vec::new();
        }
        unsafe { std::slice::from_raw_parts(sys::mlx_array_shape(self.0), dims) }.to_vec()
    }

    pub fn dtype(&self) -> Dtype {
        unsafe { sys::mlx_array_dtype(self.0) }
    }

    /// The one element of an array of unsigned 32-bit integers (what [`Stream::argmax`]
    /// gives), evaluated first.
    pub fn item_u32(&self) -> Result<u32> {
        set_up();
        let mut value = 0;
        check(unsafe { sys::mlx_array_item_uint32(&mut value, self.0) })?;
        Ok(value)
    }

    /// Runs the computation this array names, if it has not run.
    pub fn eval(&self) -> Result<()> {
        set_up();
        check(unsafe { sys::mlx_array_eval(self.0) })
    }
}

/// Evaluates `arrays` together, as one computation.
pub fn eval(arrays: &[&Array]) -> Result<()> {
    set_up();
    let list = List::of(arrays);
    check(unsafe { sys::mlx_eval(list.0) })
}

/// Starts evaluating `arrays` and returns at once: what reads one of them later waits for
/// it then. So the next computation can be built, and started, while this one runs.
pub fn async_eval(arrays: &[&Array]) -> Result<()> {
    set_up();
    let list = List::of(arrays);
    check(unsafe { sys::mlx_async_eval(list.0) })
}

/// Lets MLX keep up to `bytes` of its memory wired, which the system then neither
/// compresses nor pages out; 0 wires none. Returns what the limit was.
pub fn set_wired_limit(bytes: usize) -> usize {
    let mut before = 0;
    unsafe { sys::mlx_set_wired_limit(&mut before, bytes) };
    before
}

/// The most memory MLX has held at once, in bytes, since [`reset_peak_memory`].
pub fn peak_memory() -> usize {
    let mut bytes = 0;
    unsafe { sys::mlx_get_peak_memory(&mut bytes) };
    bytes
}

pub fn reset_peak_memory() {
    unsafe { sys::mlx_reset_peak_memory() };
}

/// The memory of the arrays now alive, in bytes.
pub fn active_memory() -> usize {
    let mut bytes = 0;
    unsafe { sys::mlx_get_active_memory(&mut bytes) };
    bytes
}

/// The memory of freed arrays that MLX keeps to use again, in bytes.
pub fn kept_memory() -> usize {
    let mut bytes = 0;
    unsafe { sys::mlx_get_cache_memory(&mut bytes) };
    bytes
}

/// Lets MLX keep at most `bytes` of freed arrays' memory to use again, for the whole
/// process: [`KEPT`] until this is called. Returns what the limit was.
pub fn set_kept_limit(bytes: usize) -> usize {
    set_up();
    let mut before = 0;
    unsafe { sys::mlx_set_cache_limit(&mut before, bytes) };
    before
}

/// Gives back the buffers MLX keeps to use again.
pub fn clear_cache() {
    unsafe { sys::mlx_clear_cache() };
}

/// mlx-c's list of arrays, for the calls that take or return one.
struct List(sys::mlx_vector_array);

impl List {
    fn of(arrays: &[&Array]) -> List {
        let list = List(unsafe { sys::mlx_vector_array_new() });
        for array in arrays {
            unsafe { sys::mlx_vector_array_append_value(list.0, array.0) };
        }
        list
    }

    fn arrays(&self) -> Result<Vec<Array>> {
        (0..unsafe { sys::mlx_vector_array_size(self.0) })
            .map(|i| made(|result| unsafe { sys::mlx_vector_array_get(result, self.0, i) }))
            .collect()
    }
}

impl Drop for List {
    fn drop(&mut self) {
        unsafe { sys::mlx_vector_array_free(self.0) };
    }
}

/// What a [`Function`] computes: arrays from arrays.
type Body = Box<dyn Fn(&[Array]) -> Result<Vec<Array>>>;

/// A computation MLX has compiled: traced once, its elementwise operations fused into one
/// kernel, and run again for inputs of any shape. For a run of small operations done many
/// times a token (an activation written out, say), each of which is otherwise a kernel of
/// its own. Arrays the computation names besides its inputs are its constants.
pub struct Function(sys::mlx_closure);

impl Drop for Function {
    fn drop(&mut self) {
        unsafe { sys::mlx_closure_free(self.0) };
    }
}

impl fmt::Debug for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Function")
    }
}

unsafe extern "C" fn call_body(
    result: *mut sys::mlx_vector_array,
    inputs: sys::mlx_vector_array,
    body: *mut c_void,
) -> c_int {
    let body = unsafe { &*(body as *const Body) };
    // The inputs are MLX's to free.
    let inputs = std::mem::ManuallyDrop::new(List(inputs));
    match inputs.arrays().and_then(|inputs| body(&inputs)) {
        Ok(outputs) => {
            let outputs: Vec<sys::mlx_array> = outputs.iter().map(|a| a.0).collect();
            unsafe { sys::mlx_vector_array_set_data(result, outputs.as_ptr(), outputs.len()) }
        }
        Err(Error(message)) => {
            LAST.with(|last| *last.borrow_mut() = Some(message));
            1
        }
    }
}

unsafe extern "C" fn drop_body(body: *mut c_void) {
    drop(unsafe { Box::from_raw(body as *mut Body) });
}

impl Function {
    /// `body`, its operations compiled into one for `device`, which is where they run. It is
    /// run when first called, to be traced, and then not again. On the CPU it is left as it
    /// is, run at every call: MLX compiles there by running the machine's C++ compiler, which
    /// an application's user has none of.
    pub fn compile(device: Device, body: impl Fn(&[Array]) -> Result<Vec<Array>> + 'static) -> Result<Function> {
        set_up();
        let body: *mut Body = Box::into_raw(Box::new(Box::new(body)));
        let plain = unsafe { sys::mlx_closure_new_func_payload(Some(call_body), body.cast(), Some(drop_body)) };
        if device == Device::Cpu {
            return Ok(Function(plain));
        }
        let mut compiled = Function(unsafe { sys::mlx_closure_new() });
        let status = unsafe { sys::mlx_compile(&mut compiled.0, plain, true) };
        unsafe { sys::mlx_closure_free(plain) };
        check(status)?;
        Ok(compiled)
    }

    pub fn call(&self, inputs: &[&Array]) -> Result<Vec<Array>> {
        let inputs = List::of(inputs);
        let mut outputs = List(unsafe { sys::mlx_vector_array_new() });
        check(unsafe { sys::mlx_closure_apply(&mut outputs.0, self.0, inputs.0) })?;
        outputs.arrays()
    }
}

/// Where operations run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Gpu,
}

/// Which earlier positions attention may read.
#[derive(Debug, Clone, Copy)]
pub enum Mask<'a> {
    /// All the keys given.
    All,
    /// Each query the keys up to its own, the queries being the last of the keys.
    Causal,
    /// Where this is true (or, of floats, added to the scores).
    Array(&'a Array),
}

/// A weight matrix MLX quantized: its packed integers, and each group's scale and bias.
#[derive(Debug, Clone)]
pub struct Quantized {
    pub weights: Array,
    pub scales: Array,
    pub biases: Array,
    pub group_size: i32,
    pub bits: i32,
}

/// A kernel of barz's own for the GPU (Metal on macOS, HIP on x86_64-linux): the body of a
/// function MLX writes the signature of, from the names of its inputs and outputs. Compiled
/// when first applied, for each set of template arguments.
#[cfg(target_os = "macos")]
pub struct Kernel(sys::mlx_fast_metal_kernel);
#[cfg(not(target_os = "macos"))]
pub struct Kernel(sys::mlx_fast_cuda_kernel);

impl Drop for Kernel {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            sys::mlx_fast_metal_kernel_free(self.0)
        };
        #[cfg(not(target_os = "macos"))]
        unsafe {
            sys::mlx_fast_cuda_kernel_free(self.0)
        };
    }
}

impl fmt::Debug for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Kernel")
    }
}

/// A template argument of a [`Kernel`]: a type or an integer.
#[derive(Debug, Clone, Copy)]
pub enum Template {
    Type(Dtype),
    Int(i32),
}

/// mlx-c's list of strings.
struct Strings(sys::mlx_vector_string);

impl Strings {
    fn of(names: &[&str]) -> Result<Strings> {
        let list = Strings(unsafe { sys::mlx_vector_string_new() });
        for name in names {
            let name = CString::new(*name).map_err(|_| Error(format!("{name:?}: a name with a NUL")))?;
            unsafe { sys::mlx_vector_string_append_value(list.0, name.as_ptr()) };
        }
        Ok(list)
    }
}

impl Drop for Strings {
    fn drop(&mut self) {
        unsafe { sys::mlx_vector_string_free(self.0) };
    }
}

/// How a [`Kernel`] is applied: mlx-c's configuration of it.
#[cfg(target_os = "macos")]
struct KernelConfig(sys::mlx_fast_metal_kernel_config);
#[cfg(not(target_os = "macos"))]
struct KernelConfig(sys::mlx_fast_cuda_kernel_config);

impl Drop for KernelConfig {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            sys::mlx_fast_metal_kernel_config_free(self.0)
        };
        #[cfg(not(target_os = "macos"))]
        unsafe {
            sys::mlx_fast_cuda_kernel_config_free(self.0)
        };
    }
}

impl Kernel {
    /// The kernel `name` of `source`, which reads `inputs` and writes `outputs` (the names
    /// it uses for them), the inputs made contiguous rows first.
    pub fn new(name: &str, inputs: &[&str], outputs: &[&str], source: &str) -> Result<Kernel> {
        set_up();
        let c = |text: &str| CString::new(text).map_err(|_| Error(format!("{name}: text with a NUL")));
        let (name, source, header) = (c(name)?, c(source)?, c("")?);
        let (inputs, outputs) = (Strings::of(inputs)?, Strings::of(outputs)?);
        #[cfg(target_os = "macos")]
        let kernel = unsafe {
            sys::mlx_fast_metal_kernel_new(
                name.as_ptr(),
                inputs.0,
                outputs.0,
                source.as_ptr(),
                header.as_ptr(),
                true,
                false,
            )
        };
        #[cfg(not(target_os = "macos"))]
        let kernel = unsafe {
            sys::mlx_fast_cuda_kernel_new(
                name.as_ptr(),
                inputs.0,
                outputs.0,
                source.as_ptr(),
                header.as_ptr(),
                true,
                0,
            )
        };
        if kernel.ctx.is_null() {
            return Err(Error(format!("{}: no kernel", name.to_string_lossy())));
        }
        Ok(Kernel(kernel))
    }

    /// The kernel run on `inputs` by threads in a grid of `grid` threads, in groups of
    /// `group`: its outputs, each of the shape and type given.
    pub fn apply(
        &self,
        stream: &Stream,
        inputs: &[&Array],
        templates: &[(&str, Template)],
        grid: [i32; 3],
        group: [i32; 3],
        outputs: &[(&[i32], Dtype)],
    ) -> Result<Vec<Array>> {
        set_up();
        #[cfg(target_os = "macos")]
        {
            let config = KernelConfig(unsafe { sys::mlx_fast_metal_kernel_config_new() });
            for (shape, dtype) in outputs {
                check(unsafe {
                    sys::mlx_fast_metal_kernel_config_add_output_arg(config.0, shape.as_ptr(), shape.len(), *dtype)
                })?;
            }
            check(unsafe { sys::mlx_fast_metal_kernel_config_set_grid(config.0, grid[0], grid[1], grid[2]) })?;
            check(unsafe {
                sys::mlx_fast_metal_kernel_config_set_thread_group(config.0, group[0], group[1], group[2])
            })?;
            for (name, value) in templates {
                let name = CString::new(*name).map_err(|_| Error(format!("{name:?}: a name with a NUL")))?;
                check(match value {
                    Template::Type(dtype) => unsafe {
                        sys::mlx_fast_metal_kernel_config_add_template_arg_dtype(config.0, name.as_ptr(), *dtype)
                    },
                    Template::Int(value) => unsafe {
                        sys::mlx_fast_metal_kernel_config_add_template_arg_int(config.0, name.as_ptr(), *value)
                    },
                })?;
            }
            let inputs = List::of(inputs);
            let mut results = List(unsafe { sys::mlx_vector_array_new() });
            check(unsafe { sys::mlx_fast_metal_kernel_apply(&mut results.0, self.0, inputs.0, config.0, stream.0) })?;
            results.arrays()
        }
        #[cfg(not(target_os = "macos"))]
        {
            let config = KernelConfig(unsafe { sys::mlx_fast_cuda_kernel_config_new() });
            for (shape, dtype) in outputs {
                check(unsafe {
                    sys::mlx_fast_cuda_kernel_config_add_output_arg(config.0, shape.as_ptr(), shape.len(), *dtype)
                })?;
            }
            check(unsafe { sys::mlx_fast_cuda_kernel_config_set_grid(config.0, grid[0], grid[1], grid[2]) })?;
            check(unsafe {
                sys::mlx_fast_cuda_kernel_config_set_thread_group(config.0, group[0], group[1], group[2])
            })?;
            for (name, value) in templates {
                let name = CString::new(*name).map_err(|_| Error(format!("{name:?}: a name with a NUL")))?;
                check(match value {
                    Template::Type(dtype) => unsafe {
                        sys::mlx_fast_cuda_kernel_config_add_template_arg_dtype(config.0, name.as_ptr(), *dtype)
                    },
                    Template::Int(value) => unsafe {
                        sys::mlx_fast_cuda_kernel_config_add_template_arg_int(config.0, name.as_ptr(), *value)
                    },
                })?;
            }
            let inputs = List::of(inputs);
            let mut results = List(unsafe { sys::mlx_vector_array_new() });
            check(unsafe { sys::mlx_fast_cuda_kernel_apply(&mut results.0, self.0, inputs.0, config.0, stream.0) })?;
            results.arrays()
        }
    }
}

/// A device's default stream of work: what every operation is given.
pub struct Stream(sys::mlx_stream);

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { sys::mlx_stream_free(self.0) };
    }
}

impl fmt::Debug for Stream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Stream")
    }
}

macro_rules! unary {
    ($($(#[$doc:meta])* $name:ident => $function:ident;)*) => {$(
        $(#[$doc])*
        pub fn $name(&self, a: &Array) -> Result<Array> {
            made(|result| unsafe { sys::$function(result, a.0, self.0) })
        }
    )*};
}

macro_rules! binary {
    ($($(#[$doc:meta])* $name:ident => $function:ident;)*) => {$(
        $(#[$doc])*
        pub fn $name(&self, a: &Array, b: &Array) -> Result<Array> {
            made(|result| unsafe { sys::$function(result, a.0, b.0, self.0) })
        }
    )*};
}

impl Stream {
    pub fn new(device: Device) -> Stream {
        set_up();
        Stream(match device {
            Device::Cpu => unsafe { sys::mlx_default_cpu_stream_new() },
            Device::Gpu => unsafe { sys::mlx_default_gpu_stream_new() },
        })
    }

    unary! {
        tanh => mlx_tanh;
        negative => mlx_negative;
        exp => mlx_exp;
        /// The error function.
        erf => mlx_erf;
        /// The natural logarithm of one more than the element.
        log1p => mlx_log1p;
        /// One over one more than the exponential of minus the element.
        sigmoid => mlx_sigmoid;
        sqrt => mlx_sqrt;
        /// One over the root.
        rsqrt => mlx_rsqrt;
        square => mlx_square;
        abs => mlx_abs;
        /// -1, 0 or 1, as the element is below, at or above 0.
        sign => mlx_sign;
    }

    binary! {
        add => mlx_add;
        subtract => mlx_subtract;
        multiply => mlx_multiply;
        divide => mlx_divide;
        /// The matrix product over the last two axes.
        matmul => mlx_matmul;
        greater_equal => mlx_greater_equal;
        less => mlx_less;
        less_equal => mlx_less_equal;
        /// The smaller of the two, element by element.
        minimum => mlx_minimum;
        /// The larger of the two, element by element.
        maximum => mlx_maximum;
        logical_and => mlx_logical_and;
    }

    /// `x` where `condition` is true, `y` elsewhere.
    pub fn select(&self, condition: &Array, x: &Array, y: &Array) -> Result<Array> {
        made(|result| unsafe { sys::mlx_where(result, condition.0, x.0, y.0, self.0) })
    }

    /// `start`, `start + 1`, ... below `stop`, as 32-bit integers.
    pub fn arange(&self, start: i32, stop: i32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_arange(result, start.into(), stop.into(), 1.0, dtype::MLX_INT32, self.0) })
    }

    pub fn astype(&self, a: &Array, to: Dtype) -> Result<Array> {
        made(|result| unsafe { sys::mlx_astype(result, a.0, to, self.0) })
    }

    /// The sum of every element.
    pub fn sum(&self, a: &Array) -> Result<Array> {
        made(|result| unsafe { sys::mlx_sum(result, a.0, false, self.0) })
    }

    /// The sum along `axis`, which is dropped, or kept as 1 if `keep`.
    pub fn sum_axis(&self, a: &Array, axis: i32, keep: bool) -> Result<Array> {
        made(|result| unsafe { sys::mlx_sum_axis(result, a.0, axis, keep, self.0) })
    }

    /// The mean along `axis`, which is dropped, or kept as 1 if `keep`.
    pub fn mean_axis(&self, a: &Array, axis: i32, keep: bool) -> Result<Array> {
        made(|result| unsafe { sys::mlx_mean_axis(result, a.0, axis, keep, self.0) })
    }

    /// `a` repeated along the axes of size 1, and new ones in front, to `shape`.
    pub fn broadcast_to(&self, a: &Array, shape: &[i32]) -> Result<Array> {
        made(|result| unsafe { sys::mlx_broadcast_to(result, a.0, shape.as_ptr(), shape.len(), self.0) })
    }

    /// Along `axis`, the index of the largest element; the axis is dropped.
    pub fn argmax(&self, a: &Array, axis: i32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_argmax_axis(result, a.0, axis, false, self.0) })
    }

    /// Along `axis`, the indices that would sort it, smallest first.
    pub fn argsort(&self, a: &Array, axis: i32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_argsort_axis(result, a.0, axis, self.0) })
    }

    /// Along `axis`, indices that put the `kth` smallest element (from 0) at `kth`, every
    /// smaller one before it and every larger one after, in no order.
    pub fn argpartition(&self, a: &Array, kth: i32, axis: i32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_argpartition_axis(result, a.0, kth, axis, self.0) })
    }

    /// Along `axis`, the exponentials over their sum.
    pub fn softmax(&self, a: &Array, axis: i32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_softmax_axis(result, a.0, axis, true, self.0) })
    }

    /// The running sum of the elements in order, each with those before it.
    pub fn cumsum(&self, a: &Array) -> Result<Array> {
        let same = sys::mlx_optional_dtype {
            value: dtype::MLX_FLOAT32,
            has_value: false,
        };
        made(|result| unsafe { sys::mlx_cumsum(result, a.0, false, true, same, self.0) })
    }

    /// `a` with `values` at `indices` along `axis`.
    pub fn put(&self, a: &Array, indices: &Array, values: &Array, axis: i32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_put_along_axis(result, a.0, indices.0, values.0, axis, self.0) })
    }

    /// The same elements in `shape`; one dimension may be -1, to be worked out.
    pub fn reshape(&self, a: &Array, shape: &[i32]) -> Result<Array> {
        made(|result| unsafe { sys::mlx_reshape(result, a.0, shape.as_ptr(), shape.len(), self.0) })
    }

    /// The axes in the order `axes` names them.
    pub fn transpose(&self, a: &Array, axes: &[i32]) -> Result<Array> {
        made(|result| unsafe { sys::mlx_transpose_axes(result, a.0, axes.as_ptr(), axes.len(), self.0) })
    }

    /// With a new axis of size 1 at `axis`.
    pub fn expand_dims(&self, a: &Array, axis: i32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_expand_dims(result, a.0, axis, self.0) })
    }

    /// From `start` to before `stop` along each axis.
    pub fn slice(&self, a: &Array, start: &[i32], stop: &[i32]) -> Result<Array> {
        let strides = vec![1; start.len()];
        made(|result| unsafe {
            sys::mlx_slice(
                result,
                a.0,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                self.0,
            )
        })
    }

    /// `a` with `update` in place of what is from `start` to before `stop` along each axis.
    /// It takes `a`: when nothing else holds `a` by the time this is computed, MLX writes
    /// into its buffer rather than copying it.
    pub fn slice_update(&self, a: Array, update: &Array, start: &[i32], stop: &[i32]) -> Result<Array> {
        let strides = vec![1; start.len()];
        made(|result| unsafe {
            sys::mlx_slice_update(
                result,
                a.0,
                update.0,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                self.0,
            )
        })
    }

    /// An array of `shape` and `dtype`, of zeros.
    pub fn zeros(&self, shape: &[i32], dtype: Dtype) -> Result<Array> {
        made(|result| unsafe { sys::mlx_zeros(result, shape.as_ptr(), shape.len(), dtype, self.0) })
    }

    /// `arrays` end to end along `axis`.
    pub fn concatenate(&self, arrays: &[&Array], axis: i32) -> Result<Array> {
        let list = List::of(arrays);
        made(|result| unsafe { sys::mlx_concatenate_axis(result, list.0, axis, self.0) })
    }

    /// The slices of `a` along `axis` that `indices` names: an embedding's rows for tokens.
    pub fn take(&self, a: &Array, indices: &Array, axis: i32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_take_axis(result, a.0, indices.0, axis, self.0) })
    }

    /// Along `axis`, the elements of `a` at `indices`, which has `a`'s shape but along it.
    pub fn take_along(&self, a: &Array, indices: &Array, axis: i32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_take_along_axis(result, a.0, indices.0, axis, self.0) })
    }

    /// Matrix products of `a` by the matrices of `b` that `indices` names, one for each
    /// index: `b` is `[count, k, n]`, `a` `[..., m, k]` and `indices` of `a`'s leading shape
    /// broadcast. `sorted` says the indices are in order, which MLX makes use of.
    pub fn gather_mm(&self, a: &Array, b: &Array, indices: &Array, sorted: bool) -> Result<Array> {
        made(|result| unsafe { sys::mlx_gather_mm(result, a.0, b.0, NONE, indices.0, sorted, self.0) })
    }

    /// [`Stream::gather_mm`] by the matrices `quantized` stands for (`[count, n, k]`),
    /// transposed: each a linear layer whose weight it is.
    pub fn gather_quantized_linear(
        &self,
        x: &Array,
        quantized: &Quantized,
        indices: &Array,
        sorted: bool,
    ) -> Result<Array> {
        made(|result| unsafe {
            sys::mlx_gather_qmm(
                result,
                x.0,
                quantized.weights.0,
                quantized.scales.0,
                quantized.biases.0,
                NONE,
                indices.0,
                true,
                some_int(quantized.group_size),
                some_int(quantized.bits),
                c"affine".as_ptr(),
                NONE,
                sorted,
                self.0,
            )
        })
    }

    /// `x` over the root of the mean of its squares along the last axis, times `weight` if
    /// there is one.
    pub fn rms_norm(&self, x: &Array, weight: Option<&Array>, eps: f32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_fast_rms_norm(result, x.0, or_none(weight), eps, self.0) })
    }

    /// `x` less its mean along the last axis, over the root of its variance there, times
    /// `weight` and plus `bias`.
    pub fn layer_norm(&self, x: &Array, weight: &Array, bias: &Array, eps: f32) -> Result<Array> {
        made(|result| unsafe { sys::mlx_fast_layer_norm(result, x.0, weight.0, bias.0, eps, self.0) })
    }

    /// 1-D convolution in MLX's channels-last layout: `input` is `[batch, length, in_channels]`
    /// and `weight` is `[out_channels, kernel, in_channels / groups]`.
    pub fn conv1d(
        &self,
        input: &Array,
        weight: &Array,
        stride: i32,
        padding: i32,
        dilation: i32,
        groups: i32,
    ) -> Result<Array> {
        made(|result| unsafe { sys::mlx_conv1d(result, input.0, weight.0, stride, padding, dilation, groups, self.0) })
    }

    /// 2-D convolution in MLX's channels-last layout: `input` is
    /// `[batch, height, width, in_channels]` and `weight` is
    /// `[out_channels, kernel_h, kernel_w, in_channels / groups]`.
    pub fn conv2d(
        &self,
        input: &Array,
        weight: &Array,
        stride: [i32; 2],
        padding: [i32; 2],
        dilation: [i32; 2],
        groups: i32,
    ) -> Result<Array> {
        made(|result| unsafe {
            sys::mlx_conv2d(
                result,
                input.0,
                weight.0,
                stride[0],
                stride[1],
                padding[0],
                padding[1],
                dilation[0],
                dilation[1],
                groups,
                self.0,
            )
        })
    }

    /// NHWC input and OHWI weights (PyTorch IOHW permuted by [1, 2, 3, 0]).
    /// Unit dilation, no output padding, one group.
    pub fn conv_transpose2d(
        &self,
        input: &Array,
        weight: &Array,
        stride: [i32; 2],
        padding: [i32; 2],
    ) -> Result<Array> {
        made(|result| unsafe {
            sys::mlx_conv_transpose2d(
                result, input.0, weight.0, stride[0], stride[1], padding[0], padding[1], 1, 1, 0, 0, 1, self.0,
            )
        })
    }

    /// Rotary position embedding of the last axis, of `dims`, the next to last being the
    /// positions, from `offset` on. The frequencies are `base`'s, or `freqs` given outright
    /// (each a period: an infinite one leaves its pair of dimensions unrotated).
    pub fn rope(&self, x: &Array, dims: i32, base: Option<f32>, offset: i32, freqs: Option<&Array>) -> Result<Array> {
        let base = sys::mlx_optional_float {
            value: base.unwrap_or(0.0),
            has_value: base.is_some(),
        };
        made(|result| unsafe {
            sys::mlx_fast_rope(result, x.0, dims, false, base, 1.0, offset, or_none(freqs), self.0)
        })
    }

    /// Attention: softmax of `scale` times queries by keys, masked, over the values. Each of
    /// `[batch, heads, positions, width]`; fewer heads of keys and values are shared among
    /// the queries'.
    pub fn attention(
        &self,
        queries: &Array,
        keys: &Array,
        values: &Array,
        scale: f32,
        mask: Mask<'_>,
    ) -> Result<Array> {
        let (mode, array) = match mask {
            Mask::All => (c"", NONE),
            Mask::Causal => (c"causal", NONE),
            Mask::Array(array) => (c"array", array.0),
        };
        made(|result| unsafe {
            sys::mlx_fast_scaled_dot_product_attention(
                result,
                queries.0,
                keys.0,
                values.0,
                scale,
                mode.as_ptr(),
                array,
                NONE,
                false,
                self.0,
            )
        })
    }

    /// `weights`, a matrix, rounded to `bits` bits in groups of `group_size` along its rows,
    /// each group with a scale and a bias (MLX's affine quantization).
    pub fn quantize(&self, weights: &Array, group_size: i32, bits: i32) -> Result<Quantized> {
        set_up();
        let mut list = List(unsafe { sys::mlx_vector_array_new() });
        check(unsafe {
            sys::mlx_quantize(
                &mut list.0,
                weights.0,
                some_int(group_size),
                some_int(bits),
                c"affine".as_ptr(),
                NONE,
                self.0,
            )
        })?;
        let mut parts = list.arrays()?.into_iter();
        match (parts.next(), parts.next(), parts.next()) {
            (Some(weights), Some(scales), Some(biases)) => Ok(Quantized {
                weights,
                scales,
                biases,
                group_size,
                bits,
            }),
            _ => Err(Error("quantize did not return weights, scales and biases".into())),
        }
    }

    /// `x` times the matrix `quantized` stands for, transposed: a linear layer whose weight
    /// it is.
    pub fn quantized_linear(&self, x: &Array, quantized: &Quantized) -> Result<Array> {
        made(|result| unsafe {
            sys::mlx_quantized_matmul(
                result,
                x.0,
                quantized.weights.0,
                quantized.scales.0,
                quantized.biases.0,
                true,
                some_int(quantized.group_size),
                some_int(quantized.bits),
                c"affine".as_ptr(),
                self.0,
            )
        })
    }

    /// The matrix `quantized` stands for, as floats.
    pub fn dequantize(&self, quantized: &Quantized) -> Result<Array> {
        made(|result| unsafe {
            sys::mlx_dequantize(
                result,
                quantized.weights.0,
                quantized.scales.0,
                quantized.biases.0,
                some_int(quantized.group_size),
                some_int(quantized.bits),
                c"affine".as_ptr(),
                NONE,
                sys::mlx_optional_dtype {
                    value: dtype::MLX_FLOAT32,
                    has_value: false,
                },
                self.0,
            )
        })
    }

    /// The values of `a` as 32-bit floats, in the order of its shape: converted if they are
    /// of another type, and evaluated.
    pub fn to_f32(&self, a: &Array) -> Result<Vec<f32>> {
        let floats = self.astype(a, dtype::MLX_FLOAT32)?;
        // An array may be a view of another's memory (a transpose, a slice): its own copy.
        let own = made(|result| unsafe { sys::mlx_contiguous(result, floats.0, false, self.0) })?;
        own.eval()?;
        let size = unsafe { sys::mlx_array_size(own.0) };
        let data = unsafe { sys::mlx_array_data_float32(own.0) };
        if data.is_null() {
            return Err(Error("an evaluated array without data".into()));
        }
        Ok(unsafe { std::slice::from_raw_parts(data, size) }.to_vec())
    }

    /// The arrays of a safetensors file, by name. Read when first evaluated, by the CPU
    /// whatever this stream's device is (MLX reads files there only); what is computed
    /// from them is computed on this stream.
    pub fn load_safetensors(&self, file: &Path) -> Result<BTreeMap<String, Array>> {
        let reader = Stream::new(Device::Cpu);
        set_up();
        let path = CString::new(file.as_os_str().as_encoded_bytes())
            .map_err(|_| Error(format!("{}: a path with a NUL", file.display())))?;
        let mut arrays = unsafe { sys::mlx_map_string_to_array_new() };
        let mut metadata = unsafe { sys::mlx_map_string_to_string_new() };
        let status = unsafe { sys::mlx_load_safetensors(&mut arrays, &mut metadata, path.as_ptr(), reader.0) };
        let mut loaded = BTreeMap::new();
        if status == 0 {
            let iterator = unsafe { sys::mlx_map_string_to_array_iterator_new(arrays) };
            loop {
                let mut name = std::ptr::null();
                let mut value = Array(unsafe { sys::mlx_array_new() });
                if unsafe { sys::mlx_map_string_to_array_iterator_next(&mut name, &mut value.0, iterator) } != 0 {
                    break;
                }
                loaded.insert(unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned(), value);
            }
            unsafe { sys::mlx_map_string_to_array_iterator_free(iterator) };
        }
        unsafe {
            sys::mlx_map_string_to_array_free(arrays);
            sys::mlx_map_string_to_string_free(metadata);
        }
        check(status)?;
        Ok(loaded)
    }
}
