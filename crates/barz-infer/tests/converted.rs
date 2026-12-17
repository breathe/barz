//! A model litert-torch converted, run by barz-infer's LiteRT runtime and compared with
//! torch's own outputs for the same inputs (models/converters/litert-torch/tiny/).
//!
//! Not on aarch64-linux: Google publishes no converter wheels for it, so the flake has no
//! converted model there.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_infer::litert::LiteRt;
use barz_infer::{DType, Device, Runtime, Tensor};
use std::path::PathBuf;

/// Whether this test's data is absent: the checks' shell sets it (flake.nix, `testEnv`), the
/// development shell does not, to stay light. A plain `cargo test` there skips the test, saying
/// so; `provable check` always runs it.
fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

const BATCH: usize = 2;
const D_IN: usize = 16;
const D_OUT: usize = 8;
/// float32 throughout, so the converted model may differ from torch only by rounding.
const TOLERANCE: f32 = 1e-5;

fn testdata() -> PathBuf {
    let dir = std::env::var("BARZ_CONVERTED_TESTDATA")
        .expect("BARZ_CONVERTED_TESTDATA names the converted test model; the checks' shell sets it");
    PathBuf::from(dir)
}

fn read_f32s(name: &str) -> Vec<f32> {
    let bytes = std::fs::read(testdata().join(name)).unwrap();
    let (words, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "{name} is not a whole number of float32s");
    words.iter().map(|w| f32::from_le_bytes(*w)).collect()
}

fn max_abs_error(device: Device) -> f32 {
    let mut model = LiteRt::new()
        .unwrap()
        .load(&testdata().join("tiny.tflite"), device)
        .unwrap();
    let sig = &model.info().signatures[0];
    assert_eq!((sig.inputs.len(), sig.outputs.len()), (1, 1));
    assert_eq!(sig.inputs[0].dtype, Some(DType::F32));
    assert_eq!(sig.inputs[0].shape, [Some(BATCH), Some(D_IN)]);
    assert_eq!(sig.outputs[0].shape, [Some(BATCH), Some(D_OUT)]);

    let input = Tensor::new(vec![BATCH, D_IN], read_f32s("input.f32")).unwrap();
    let expected = read_f32s("expected.f32");
    let out = model.run(0, &[input]).unwrap();
    let got = out[0].as_slice::<f32>().unwrap();
    assert_eq!(got.len(), expected.len());
    let err = got
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    eprintln!("{device:?}: max abs error against torch {err:e}");
    err
}

#[test]
fn matches_torch_on_the_cpu() {
    if absent("BARZ_CONVERTED_TESTDATA") {
        return;
    }
    let err = max_abs_error(Device::Cpu);
    assert!(err <= TOLERANCE, "max abs error {err:e} > {TOLERANCE:e}");
}

/// The GPU accelerators may compute in half precision.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn matches_torch_on_the_gpu() {
    if absent("BARZ_CONVERTED_TESTDATA") {
        return;
    }
    if !barz_testing::gpu_present() {
        return;
    }
    const GPU_TOLERANCE: f32 = 2e-3;
    let err = barz_testing::on_gpu_hardware(|| max_abs_error(Device::Gpu));
    assert!(err <= GPU_TOLERANCE, "max abs error {err:e} > {GPU_TOLERANCE:e}");
}
