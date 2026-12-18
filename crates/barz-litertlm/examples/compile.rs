//! Compiles one model of a bundle, with its weights mapped from the bundle, and says how
//! long it took: whether this LiteRT can take the model at all, on a device.
//! `cargo run --release -p barz-litertlm --example compile -- path/to/model.litertlm MODEL cpu|gpu`
use barz_litert::{Accelerators, CompiledModel, Environment, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: compile BUNDLE MODEL cpu|gpu";
    let mut args = std::env::args().skip(1);
    let (path, name) = (args.next().ok_or(usage)?, args.next().ok_or(usage)?);
    let accelerators = match args.next().as_deref() {
        Some("cpu") => Accelerators::CPU,
        Some("gpu") => Accelerators::GPU,
        _ => return Err(usage.into()),
    };
    let bundle = Bundle::open(&path)?;
    let env = Environment::with_options(EnvironmentOptions {
        min_log_severity: Some(LogSeverity::Warning),
        ..EnvironmentOptions::default()
    })?;
    let model = bundle.model(&env, &name)?;
    let weights = bundle.external_weights(&name);
    let start = std::time::Instant::now();
    let compiled = CompiledModel::with_external_weights(model, accelerators, &weights)?;
    println!(
        "compiled {name} with {} weight groups in {:.1} s",
        weights.groups.len(),
        start.elapsed().as_secs_f64()
    );
    drop(compiled);
    Ok(())
}
