//! The wrapper's operations against values worked out by hand, on the CPU and the GPU, and
//! a failure of MLX's as an error and not the end of the process.

#![cfg(target_os = "macos")]

use barz_mlx::{Array, Device, Function, Mask, Stream};

fn close(got: &[f32], want: &[f32], within: f32) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= within, "{got:?} is not {want:?}");
    }
}

fn arithmetic(device: Device) {
    let s = Stream::new(device);
    let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let b = Array::from_f32(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2]);
    let product = s.matmul(&a, &b).unwrap();
    assert_eq!(product.shape(), [2, 2]);
    assert_eq!(s.to_f32(&product).unwrap(), [4.0, 5.0, 10.0, 11.0]);
    let moved = s.transpose(&s.reshape(&a, &[3, 2]).unwrap(), &[1, 0]).unwrap();
    assert_eq!(s.to_f32(&moved).unwrap(), [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
    let rows = s.take(&a, &Array::from_i32(&[1, 1, 0], &[3]), 0).unwrap();
    assert_eq!(s.to_f32(&rows).unwrap(), [4.0, 5.0, 6.0, 4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
    let tail = s.slice(&a, &[0, 1], &[2, 3]).unwrap();
    assert_eq!(s.to_f32(&tail).unwrap(), [2.0, 3.0, 5.0, 6.0]);
    let joined = s.concatenate(&[&tail, &tail], 1).unwrap();
    assert_eq!(joined.shape(), [2, 4]);
    let zeros = s.zeros(&[2, 3], barz_mlx::dtype::MLX_FLOAT32).unwrap();
    let written = s.slice_update(zeros, &tail, &[0, 1], &[2, 3]).unwrap();
    assert_eq!(s.to_f32(&written).unwrap(), [0.0, 2.0, 3.0, 0.0, 5.0, 6.0]);
    // A row of 3s and 4s has a root mean square of 3.5355.
    let normed = s.rms_norm(&Array::from_f32(&[3.0, 4.0], &[1, 2]), None, 0.0).unwrap();
    close(&s.to_f32(&normed).unwrap(), &[0.848_528, 1.131_371], 1e-5);
    let half = s.multiply(&s.tanh(&Array::scalar(0.0)).unwrap(), &a).unwrap();
    assert_eq!(s.to_f32(&s.sum(&half).unwrap()).unwrap(), [0.0]);
}

#[test]
fn arithmetic_on_the_cpu() {
    arithmetic(Device::Cpu);
}

#[test]
fn arithmetic_on_the_gpu() {
    arithmetic(Device::Gpu);
}

#[test]
fn attention_reads_only_what_its_mask_allows_on_the_gpu() {
    let s = Stream::new(Device::Gpu);
    // One head, two positions, width 2: equal scores, so each query is the mean of the
    // values it may read.
    let zeros = Array::from_f32(&[0.0; 4], &[1, 1, 2, 2]);
    let values = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
    let all = s.attention(&zeros, &zeros, &values, 1.0, Mask::All).unwrap();
    close(&s.to_f32(&all).unwrap(), &[2.0, 3.0, 2.0, 3.0], 1e-5);
    let causal = s.attention(&zeros, &zeros, &values, 1.0, Mask::Causal).unwrap();
    close(&s.to_f32(&causal).unwrap(), &[1.0, 2.0, 2.0, 3.0], 1e-5);
}

#[test]
fn a_quantized_matrix_multiplies_as_its_floats_do_on_the_gpu() {
    let s = Stream::new(Device::Gpu);
    let weights: Vec<f32> = (0..2 * 64).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let weights = Array::from_f32(&weights, &[2, 64]);
    let quantized = s.quantize(&weights, 64, 8).unwrap();
    let x = Array::from_f32(&[1.0; 64], &[1, 64]);
    let exact = s
        .to_f32(&s.matmul(&x, &s.transpose(&weights, &[1, 0]).unwrap()).unwrap())
        .unwrap();
    let rounded = s.to_f32(&s.quantized_linear(&x, &quantized).unwrap()).unwrap();
    close(&rounded, &exact, 0.3);
    let again = s
        .matmul(&x, &s.transpose(&s.dequantize(&quantized).unwrap(), &[1, 0]).unwrap())
        .unwrap();
    close(&s.to_f32(&again).unwrap(), &rounded, 1e-3);
}

#[test]
fn what_mlx_refuses_is_an_error() {
    let s = Stream::new(Device::Cpu);
    let a = Array::from_f32(&[1.0, 2.0, 3.0], &[1, 3]);
    let error = s.matmul(&a, &a).unwrap_err();
    assert!(error.to_string().contains("matmul"), "{error}");
    // And the next call is not blamed for it.
    assert_eq!(s.to_f32(&s.add(&a, &a).unwrap()).unwrap(), [2.0, 4.0, 6.0]);
    assert!(
        s.load_safetensors(std::path::Path::new("/nonexistent.safetensors"))
            .is_err()
    );
}

fn a_compiled_function(device: Device) {
    let s = Stream::new(device);
    let three = Array::scalar(3.0);
    // a times 3, plus b: for any shape, after being traced for one.
    let function = Function::compile(device, move |inputs| {
        let s = Stream::new(device);
        Ok(vec![s.add(&s.multiply(&inputs[0], &three)?, &inputs[1])?])
    })
    .unwrap();
    for size in [2, 5] {
        let a = Array::from_f32(&vec![2.0; size], &[size as i32]);
        let b = Array::from_f32(&vec![1.0; size], &[size as i32]);
        let out = function.call(&[&a, &b]).unwrap();
        assert_eq!(s.to_f32(&out[0]).unwrap(), vec![7.0; size]);
    }
}

#[test]
fn a_compiled_function_computes_what_its_body_does_on_the_gpu() {
    a_compiled_function(Device::Gpu);
}

/// Without a C++ compiler, which MLX would run to compile it.
#[test]
fn a_compiled_function_computes_what_its_body_does_on_the_cpu() {
    a_compiled_function(Device::Cpu);
}

/// An array that grows a step at a time frees one of a new size at each, as Qwen4's cache
/// does: 3 GiB in all here, of which MLX left to itself keeps nearly every byte.
#[test]
fn freed_memory_is_kept_only_up_to_the_limit() {
    let s = Stream::new(Device::Cpu);
    let step = || s.zeros(&[1 << 20], barz_mlx::dtype::MLX_FLOAT32).unwrap();
    let mut grown = step();
    grown.eval().unwrap();
    for held in 1..=38 {
        grown = s.concatenate(&[&grown, &step()], 0).unwrap();
        grown.eval().unwrap();
        // The array just freed, `held` steps of 4 MiB, may stand over the limit until the
        // next is made.
        assert!(barz_mlx::kept_memory() <= barz_mlx::KEPT + (held << 22));
    }
    assert!(barz_mlx::active_memory() >= 39 << 22);
    assert_eq!(barz_mlx::set_kept_limit(1 << 20), barz_mlx::KEPT);
}
