//! Prints a bundle's sections and each TFLite model's signatures:
//! `cargo run -p barz-litertlm --example inspect -- path/to/model.litertlm`
use barz_litert::Environment;
use barz_litertlm::{Bundle, SectionType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: inspect BUNDLE")?;
    let bundle = Bundle::open(&path)?;
    println!("version {:?}, metadata {:?}", bundle.version, bundle.metadata);
    let env = Environment::new()?;
    for s in &bundle.sections {
        println!("{:?} {:?} {} bytes", s.kind, s.model_type(), s.range.len());
        if s.kind == SectionType::TfliteModel {
            let model = bundle.model(&env, s.model_type().unwrap_or_default())?;
            for sig in model.signatures()? {
                let io = |ts: &[barz_litert::TensorInfo]| {
                    ts.iter()
                        .map(|t| format!("{}{:?}:{:?}", t.name, t.ty.dims, t.ty.element))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let ins: Vec<_> = sig
                    .inputs
                    .iter()
                    .filter(|t| !t.name.starts_with("kv_cache"))
                    .cloned()
                    .collect();
                println!(
                    "    {}: ({}) -> ({})",
                    sig.key,
                    io(&ins),
                    io(&sig
                        .outputs
                        .iter()
                        .filter(|t| !t.name.starts_with("kv_cache"))
                        .cloned()
                        .collect::<Vec<_>>())
                );
            }
        }
    }
    Ok(())
}
