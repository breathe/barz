//! The wrapper's operations against values worked out by hand, on the CPU and the GPU, and
//! a failure of MLX's as an error and not the end of the process.

#![cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]

use barz_mlx::{Array, Device, Function, Kernel, Mask, Stream, Template, dtype};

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

#[allow(clippy::too_many_arguments)]
fn ref_conv1d(
    x: &[f32],
    w: &[f32],
    batch: usize,
    len: usize,
    in_ch: usize,
    out_ch: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    groups: usize,
) -> (Vec<f32>, usize) {
    let eff_k = (k - 1) * dilation + 1;
    let out_len = (len + 2 * pad - eff_k) / stride + 1;
    let in_per_g = in_ch / groups;
    let out_per_g = out_ch / groups;
    let mut out = vec![0.0f32; batch * out_len * out_ch];
    for b in 0..batch {
        for o in 0..out_len {
            for oc in 0..out_ch {
                let g = oc / out_per_g;
                let mut acc = 0.0f64;
                for ki in 0..k {
                    let pos = (o * stride + ki * dilation) as isize - pad as isize;
                    if pos < 0 || pos >= len as isize {
                        continue;
                    }
                    let pos = pos as usize;
                    for ic in 0..in_per_g {
                        let xv = x[(b * len + pos) * in_ch + g * in_per_g + ic] as f64;
                        let wv = w[(oc * k + ki) * in_per_g + ic] as f64;
                        acc += xv * wv;
                    }
                }
                out[(b * out_len + o) * out_ch + oc] = acc as f32;
            }
        }
    }
    (out, out_len)
}

#[allow(clippy::too_many_arguments)]
fn ref_conv2d(
    x: &[f32],
    w: &[f32],
    batch: usize,
    h: usize,
    wi: usize,
    in_ch: usize,
    out_ch: usize,
    kh: usize,
    kw: usize,
    stride: [usize; 2],
    pad: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> (Vec<f32>, usize, usize) {
    let eff_kh = (kh - 1) * dilation[0] + 1;
    let eff_kw = (kw - 1) * dilation[1] + 1;
    let oh = (h + 2 * pad[0] - eff_kh) / stride[0] + 1;
    let ow = (wi + 2 * pad[1] - eff_kw) / stride[1] + 1;
    let in_per_g = in_ch / groups;
    let out_per_g = out_ch / groups;
    let mut out = vec![0.0f32; batch * oh * ow * out_ch];
    for b in 0..batch {
        for oy in 0..oh {
            for ox in 0..ow {
                for oc in 0..out_ch {
                    let g = oc / out_per_g;
                    let mut acc = 0.0f64;
                    for ky in 0..kh {
                        let iy = (oy * stride[0] + ky * dilation[0]) as isize - pad[0] as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        let iy = iy as usize;
                        for kx in 0..kw {
                            let ix = (ox * stride[1] + kx * dilation[1]) as isize - pad[1] as isize;
                            if ix < 0 || ix >= wi as isize {
                                continue;
                            }
                            let ix = ix as usize;
                            for ic in 0..in_per_g {
                                let xv = x[((b * h + iy) * wi + ix) * in_ch + g * in_per_g + ic] as f64;
                                let wv = w[((oc * kh + ky) * kw + kx) * in_per_g + ic] as f64;
                                acc += xv * wv;
                            }
                        }
                    }
                    out[((b * oh + oy) * ow + ox) * out_ch + oc] = acc as f32;
                }
            }
        }
    }
    (out, oh, ow)
}

fn deterministic(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 17) % 97) as f32 - 48.0) / 32.0)
        .collect()
}

fn convolutions(device: Device) {
    let s = Stream::new(device);

    // 1-D strided + padded convolution.
    let x1 = deterministic(2 * 9 * 3, 1);
    let w1 = deterministic(4 * 3 * 3, 2);
    let y1 = s
        .conv1d(
            &Array::from_f32(&x1, &[2, 9, 3]),
            &Array::from_f32(&w1, &[4, 3, 3]),
            2,
            1,
            1,
            1,
        )
        .unwrap();
    let (want1, out_len1) = ref_conv1d(&x1, &w1, 2, 9, 3, 4, 3, 2, 1, 1, 1);
    assert_eq!(y1.shape(), [2, out_len1 as i32, 4]);
    close(&s.to_f32(&y1).unwrap(), &want1, 1e-4);

    // 1-D depthwise dilated convolution (groups == channels).
    let x1d = deterministic(11 * 4, 3);
    let w1d = deterministic(4 * 5, 4);
    let y1d = s
        .conv1d(
            &Array::from_f32(&x1d, &[1, 11, 4]),
            &Array::from_f32(&w1d, &[4, 5, 1]),
            1,
            0,
            2,
            4,
        )
        .unwrap();
    let (want1d, out_len1d) = ref_conv1d(&x1d, &w1d, 1, 11, 4, 4, 5, 1, 0, 2, 4);
    assert_eq!(y1d.shape(), [1, out_len1d as i32, 4]);
    close(&s.to_f32(&y1d).unwrap(), &want1d, 1e-4);

    // 2-D convolution with asymmetric stride, padding, and dilation.
    let x2 = deterministic(2 * 6 * 7 * 3, 5);
    let w2 = deterministic(5 * 3 * 2 * 3, 6);
    let y2 = s
        .conv2d(
            &Array::from_f32(&x2, &[2, 6, 7, 3]),
            &Array::from_f32(&w2, &[5, 3, 2, 3]),
            [2, 1],
            [1, 0],
            [1, 2],
            1,
        )
        .unwrap();
    let (want2, oh2, ow2) = ref_conv2d(&x2, &w2, 2, 6, 7, 3, 5, 3, 2, [2, 1], [1, 0], [1, 2], 1);
    assert_eq!(y2.shape(), [2, oh2 as i32, ow2 as i32, 5]);
    close(&s.to_f32(&y2).unwrap(), &want2, 1e-4);

    // 2-D grouped convolution with stride [2, 2], padding [1, 1], kernel 3x3.
    let x2g = deterministic(5 * 6 * 4, 7);
    let w2g = deterministic(6 * 3 * 3 * 2, 8);
    let y2g = s
        .conv2d(
            &Array::from_f32(&x2g, &[1, 5, 6, 4]),
            &Array::from_f32(&w2g, &[6, 3, 3, 2]),
            [2, 2],
            [1, 1],
            [1, 1],
            2,
        )
        .unwrap();
    let (want2g, oh2g, ow2g) = ref_conv2d(&x2g, &w2g, 1, 5, 6, 4, 6, 3, 3, [2, 2], [1, 1], [1, 1], 2);
    assert_eq!(y2g.shape(), [1, oh2g as i32, ow2g as i32, 6]);
    close(&s.to_f32(&y2g).unwrap(), &want2g, 1e-4);

    // Invalid channel/group shapes return an error rather than aborting.
    let bad1 = s.conv1d(
        &Array::from_f32(&x1, &[2, 9, 3]),
        &Array::from_f32(&w1, &[4, 3, 3]),
        1,
        0,
        1,
        2,
    );
    assert!(bad1.is_err());
    let bad2 = s.conv2d(
        &Array::from_f32(&x2, &[2, 6, 7, 3]),
        &Array::from_f32(&w2, &[5, 3, 2, 3]),
        [1, 1],
        [0, 0],
        [1, 1],
        2,
    );
    assert!(bad2.is_err());
}

#[test]
fn convolutions_on_the_cpu() {
    convolutions(Device::Cpu);
}

#[test]
fn convolutions_on_the_gpu() {
    convolutions(Device::Gpu);
}

fn transpose_convolution(device: Device) {
    let s = Stream::new(device);
    for (kernel, stride, pad) in [(2usize, [2usize, 2], [0, 0]), (4, [4, 4], [0, 0]), (3, [1, 2], [1, 0])] {
        let [h, w] = [2 * stride[0] + kernel - 2 * pad[0], 3 * stride[1] + kernel - 2 * pad[1]];
        let input = deterministic(3 * 4 * 2, 9);
        let weights = deterministic(3 * kernel * kernel * 2, 10);
        let mut expected = vec![0.; h * w * 3];
        // Scatter each input into a kernel-sized output neighborhood.
        for (pixel, src) in input.as_chunks::<2>().0.iter().enumerate() {
            for (k, tap) in weights.as_chunks::<2>().0.iter().enumerate() {
                let y = (pixel / 4 * stride[0] + k / kernel % kernel).wrapping_sub(pad[0]);
                let x = (pixel % 4 * stride[1] + k % kernel).wrapping_sub(pad[1]);
                if y < h && x < w {
                    expected[(y * w + x) * 3 + k / (kernel * kernel)] += src[0] * tap[0] + src[1] * tap[1];
                }
            }
        }
        let got = s
            .conv_transpose2d(
                &Array::from_f32(&input, &[1, 3, 4, 2]),
                &Array::from_f32(&weights, &[3, kernel as i32, kernel as i32, 2]),
                stride.map(|n| n as i32),
                pad.map(|n| n as i32),
            )
            .unwrap();
        assert_eq!(got.shape(), [1, h as i32, w as i32, 3]);
        close(&s.to_f32(&got).unwrap(), &expected, 1e-4);
    }
}
#[test]
fn transpose_convolution_on_the_cpu() {
    transpose_convolution(Device::Cpu)
}
#[test]
fn transpose_convolution_on_the_gpu() {
    transpose_convolution(Device::Gpu)
}

#[test]
fn gather_mm_on_the_gpu() {
    let s = Stream::new(Device::Gpu);
    let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 1, 3]);
    let b = Array::from_f32(
        &[
            1.0, 0.0, 0.0, 1.0, 1.0, 1.0, // expert 0: [3, 2]
            2.0, 0.0, 0.0, 2.0, 0.0, 0.0, // expert 1: [3, 2]
        ],
        &[2, 3, 2],
    );
    let idx = Array::from_i32(&[0, 1], &[2]);
    let out = s.gather_mm(&a, &b, &idx, false).unwrap();
    close(&s.to_f32(&out).unwrap(), &[4.0, 5.0, 8.0, 10.0], 1e-4);

    // Also test a larger prefill-sized batch with 8 experts/token and transposed weights like Qwen4 MoE.
    let big_a = Array::from_f32(&vec![0.01f32; 303 * 128], &[303, 1, 1, 128]);
    let big_b = Array::from_f32(&vec![0.01f32; 16 * 64 * 128], &[16, 64, 128]);
    let big_bt = s.transpose(&big_b, &[0, 2, 1]).unwrap();
    let big_idx = Array::from_i32(&(0..303 * 8).map(|i| i % 16).collect::<Vec<_>>(), &[303, 8]);
    let big_out = s.gather_mm(&big_a, &big_bt, &big_idx, false).unwrap();
    let got = s.to_f32(&big_out).unwrap();
    assert_eq!(got.len(), 303 * 8 * 64);
    close(&got[..4], &[0.0128; 4], 1e-4);
}

#[test]
fn custom_kernel_runs_on_the_gpu() {
    let s = Stream::new(Device::Gpu);
    #[cfg(target_os = "macos")]
    let source = r#"
        uint i = thread_position_in_grid.x;
        if (i < N) {
            out[i] = static_cast<InT>(static_cast<float>(x[i]) * static_cast<float>(scale[0]) + 1.0f);
        }
    "#;
    #[cfg(not(target_os = "macos"))]
    let source = r#"
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < N) {
            out[i] = static_cast<InT>(static_cast<float>(x[i]) * static_cast<float>(scale[0]) + 1.0f);
        }
    "#;
    let kernel = Kernel::new("barz_test_scale_add", &["x", "scale"], &["out"], source).unwrap();
    let x = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let scale = Array::scalar(2.5);
    let outs = kernel
        .apply(
            &s,
            &[&x, &scale],
            &[("InT", Template::Type(dtype::MLX_FLOAT32)), ("N", Template::Int(4))],
            [4, 1, 1],
            [4, 1, 1],
            &[(&[4], dtype::MLX_FLOAT32)],
        )
        .unwrap();
    close(&s.to_f32(&outs[0]).unwrap(), &[3.5, 6.0, 8.5, 11.0], 1e-5);
}
