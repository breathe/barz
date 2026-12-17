//! barz-infer's LiteRT runtime against LiteRT's own `simple_model.tflite`:
//! out = in0 + in1, float[2].

use barz_infer::litert::LiteRt;
use barz_infer::{DType, Device, Error, LoadedModel, Runtime, Tensor};
use std::path::PathBuf;

fn model_path() -> PathBuf {
    let dir = std::env::var("BARZ_LITERT_TESTDATA")
        .expect("BARZ_LITERT_TESTDATA names LiteRT's test models; the flake's shell sets it");
    PathBuf::from(dir).join("simple_model.tflite")
}

fn load(device: Device) -> Box<dyn LoadedModel> {
    LiteRt::new().unwrap().load(&model_path(), device).unwrap()
}

fn f32s(values: &[f32]) -> Tensor {
    Tensor::new(vec![values.len()], values.to_vec()).unwrap()
}

#[test]
fn describes_the_model() {
    let model = load(Device::Cpu);
    let info = model.info();
    assert_eq!(info.signatures.len(), 1);
    let sig = &info.signatures[0];
    assert_eq!((sig.inputs.len(), sig.outputs.len()), (2, 1));
    for spec in sig.inputs.iter().chain(&sig.outputs) {
        assert_eq!(spec.dtype, Some(DType::F32));
        assert_eq!(spec.shape, [Some(2)]);
    }
}

#[test]
fn runs_on_the_cpu_and_reuses_its_buffers() {
    let mut model = load(Device::Cpu);
    let out = model.run(0, &[f32s(&[1.0, 2.0]), f32s(&[10.0, 20.0])]).unwrap();
    assert_eq!(out, [f32s(&[11.0, 22.0])]);
    // A second run writes the same buffers with new values.
    let out = model.run(0, &[f32s(&[3.0, 4.0]), f32s(&[30.0, 40.0])]).unwrap();
    assert_eq!(out[0].as_slice::<f32>(), Some(&[33.0, 44.0][..]));
}

#[test]
fn runs_by_name_in_any_order() {
    let mut model = load(Device::Cpu);
    let sig = model.info().signatures[0].clone();
    let (a, b) = (sig.inputs[0].name.as_str(), sig.inputs[1].name.as_str());
    let out = model
        .run_named(&sig.key, &[(b, f32s(&[10.0, 20.0])), (a, f32s(&[1.0, 2.0]))])
        .unwrap();
    assert_eq!(out, [(sig.outputs[0].name.clone(), f32s(&[11.0, 22.0]))]);
    let missing = model.run_named(&sig.key, &[(a, f32s(&[1.0, 2.0])), ("nope", f32s(&[1.0, 2.0]))]);
    assert!(matches!(missing, Err(Error::Invalid(_))));
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn runs_on_the_gpu() {
    if !barz_testing::gpu_present() {
        return;
    }
    let mut model = barz_testing::on_gpu_hardware(|| load(Device::Gpu));
    let out = model.run(0, &[f32s(&[1.0, 2.0]), f32s(&[10.0, 20.0])]).unwrap();
    assert_eq!(out, [f32s(&[11.0, 22.0])]);
}

#[test]
fn refuses_inputs_that_do_not_fit() {
    let mut model = load(Device::Cpu);
    let ints = Tensor::new(vec![2], vec![1i32, 2]).unwrap();
    let three = f32s(&[1.0, 2.0, 3.0]);
    for inputs in [
        vec![f32s(&[1.0, 2.0])],
        vec![ints, f32s(&[1.0, 2.0])],
        vec![three, f32s(&[1.0, 2.0])],
    ] {
        assert!(matches!(model.run(0, &inputs), Err(Error::Invalid(_))), "{inputs:?}");
    }
    assert!(matches!(model.run(1, &[]), Err(Error::Invalid(_))));
}

#[test]
fn reports_a_missing_model_as_a_runtime_error() {
    let err = LiteRt::new()
        .unwrap()
        .load("/nonexistent.tflite".as_ref(), Device::Cpu)
        .err()
        .unwrap();
    assert!(matches!(err, Error::Runtime { runtime: "litert", .. }), "{err}");
}
