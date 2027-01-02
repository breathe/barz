//! Multiplies two small matrices through the raw C API, on the CPU and on the GPU. This
//! checks that the bindings match the library, and that the library finds its Metal
//! kernels (mlx.metallib, beside it) and runs them.

#![cfg(target_os = "macos")]

use barz_mlx_sys::*;

/// The sum of [[1, 2, 3], [4, 5, 6]] times [[1, 0], [0, 1], [1, 1]], computed on `stream`.
fn product_sum(stream: mlx_stream) -> f32 {
    let a: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    unsafe {
        let a = mlx_array_new_data(a.as_ptr().cast(), [2, 3].as_ptr(), 2, mlx_dtype_::MLX_FLOAT32);
        let b = mlx_array_new_data(b.as_ptr().cast(), [3, 2].as_ptr(), 2, mlx_dtype_::MLX_FLOAT32);
        let mut product = mlx_array_new();
        let mut sum = mlx_array_new();
        assert_eq!(mlx_matmul(&mut product, a, b, stream), 0, "matmul");
        assert_eq!(mlx_sum(&mut sum, product, false, stream), 0, "sum");
        assert_eq!(mlx_array_eval(sum), 0, "eval");
        let mut value = 0.0;
        assert_eq!(mlx_array_item_float32(&mut value, sum), 0, "item");
        for array in [a, b, product, sum] {
            mlx_array_free(array);
        }
        mlx_stream_free(stream);
        value
    }
}

#[test]
fn matmul_on_the_cpu() {
    // [[4, 5], [10, 11]].
    assert_eq!(product_sum(unsafe { mlx_default_cpu_stream_new() }), 30.0);
}

#[test]
fn matmul_on_the_gpu() {
    unsafe {
        let cpu = mlx_default_cpu_stream_new();
        assert!(!is_metal_stream(cpu));
        mlx_stream_free(cpu);
        let gpu = mlx_default_gpu_stream_new();
        assert!(is_metal_stream(gpu));
        assert_eq!(product_sum(gpu), 30.0);
    }
}
