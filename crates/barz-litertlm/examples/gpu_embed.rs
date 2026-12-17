//! Compiles a bundle's embedder on the GPU with its weights mapped, with LiteRT logging
//! everything, and embeds one token: for diagnosing the GPU's external-weights path.
//! `cargo run -p barz-litertlm --example gpu_embed -- path/to/model.litertlm`
use barz_litert::{Accelerators, CompiledModel, Environment, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: gpu_embed BUNDLE")?;
    let bundle = Bundle::open(&path)?;
    let env = Environment::with_options(EnvironmentOptions {
        min_log_severity: Some(LogSeverity::Debug),
        ..EnvironmentOptions::default()
    })?;
    let model = bundle.model(&env, "tf_lite_embedder")?;
    let weights = bundle.external_weights("tf_lite_embedder");
    eprintln!(
        "barz: compiling the embedder on the GPU with {} weight groups",
        weights.groups.len()
    );
    let compiled = CompiledModel::with_external_weights(model, Accelerators::GPU | Accelerators::CPU, &weights)?;
    let mut input = compiled.input_buffer(0, 0)?;
    let mut output = compiled.output_buffer(0, 0)?;
    input.write::<i32>()?[0] = 2;
    compiled.run(0, &[&input], &mut [&mut output])?;
    eprintln!("barz: embedding[..4] = {:?}", &output.read::<f32>()?[..4]);
    Ok(())
}
