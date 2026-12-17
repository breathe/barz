//! barz-litert against LiteRT's own `simple_model.tflite`: out = in0 + in1, float[2].

use barz_litert::{Accelerators, CompiledModel, ElementType, Environment, Error, Model, TensorType};
use std::path::PathBuf;

fn model_path() -> PathBuf {
    let dir = std::env::var("BARZ_LITERT_TESTDATA")
        .expect("BARZ_LITERT_TESTDATA names LiteRT's test models; the flake's shell sets it");
    PathBuf::from(dir).join("simple_model.tflite")
}

fn float2() -> TensorType {
    TensorType {
        element: ElementType::Float32,
        dims: vec![2],
    }
}

fn add(model: Model, accelerators: Accelerators) -> Vec<f32> {
    let compiled = CompiledModel::new(model, accelerators).unwrap();
    let mut inputs = compiled.input_buffers(0).unwrap();
    let mut outputs = compiled.output_buffers(0).unwrap();
    inputs[0].write::<f32>().unwrap().copy_from_slice(&[1.0, 2.0]);
    inputs[1].write::<f32>().unwrap().copy_from_slice(&[10.0, 20.0]);
    let inputs: Vec<_> = inputs.iter().collect();
    let mut outputs_mut: Vec<_> = outputs.iter_mut().collect();
    compiled.run(0, &inputs, &mut outputs_mut).unwrap();
    outputs[0].read::<f32>().unwrap().to_vec()
}

#[test]
fn reads_the_signature() {
    let env = Environment::new().unwrap();
    let model = Model::from_file(&env, model_path()).unwrap();
    let signatures = model.signatures().unwrap();
    assert_eq!(signatures.len(), 1);
    let sig = &signatures[0];
    assert_eq!(sig.inputs.len(), 2);
    assert_eq!(sig.outputs.len(), 1);
    assert!(sig.inputs.iter().chain(&sig.outputs).all(|t| t.ty == float2()));
    assert_eq!(model.signature_index(&sig.key).unwrap(), 0);
    assert!(model.signature_index("no such signature").is_err());
}

#[test]
fn adds_on_the_cpu() {
    let env = Environment::new().unwrap();
    let model = Model::from_file(&env, model_path()).unwrap();
    assert_eq!(add(model, Accelerators::CPU), [11.0, 22.0]);
}

#[test]
fn adds_from_a_model_in_memory() {
    let env = Environment::new().unwrap();
    let model = Model::from_bytes(&env, std::fs::read(model_path()).unwrap()).unwrap();
    assert_eq!(add(model, Accelerators::CPU), [11.0, 22.0]);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn adds_on_the_gpu() {
    if !barz_testing::gpu_present() {
        return;
    }
    let env = Environment::new().unwrap();
    let model = Model::from_file(&env, model_path()).unwrap();
    let sum = barz_testing::on_gpu_hardware(|| add(model, Accelerators::GPU));
    assert_eq!(sum, [11.0, 22.0]);
}

#[test]
fn refuses_the_wrong_element_type() {
    let env = Environment::new().unwrap();
    let model = Model::from_file(&env, model_path()).unwrap();
    let compiled = CompiledModel::new(model, Accelerators::CPU).unwrap();
    let mut buffer = compiled.input_buffer(0, 0).unwrap();
    assert!(matches!(buffer.write::<i32>(), Err(Error::Invalid(_))));
    assert_eq!(buffer.tensor_type().unwrap(), float2());
}

#[test]
fn refuses_out_of_range_indices_and_counts() {
    let env = Environment::new().unwrap();
    let model = Model::from_file(&env, model_path()).unwrap();
    assert!(matches!(model.signature(1), Err(Error::Invalid(_))));
    let compiled = CompiledModel::new(model, Accelerators::CPU).unwrap();
    assert!(matches!(compiled.input_buffer(0, 2), Err(Error::Invalid(_))));
    let input = compiled.input_buffer(0, 0).unwrap();
    let mut output = compiled.output_buffer(0, 0).unwrap();
    assert!(matches!(
        compiled.run(0, &[&input], &mut [&mut output]),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn names_a_missing_file_in_the_error() {
    let env = Environment::new().unwrap();
    let err = Model::from_file(&env, "/nonexistent/model.tflite").unwrap_err();
    assert!(
        err.to_string().starts_with("LiteRtCreateModelFromFile returned"),
        "{err}"
    );
}
