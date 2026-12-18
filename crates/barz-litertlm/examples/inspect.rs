//! Prints a bundle's sections and each TFLite model's signatures, its cache in sum:
//! `cargo run -p barz-litertlm --example inspect -- path/to/model.litertlm [DIR]`
//!
//! With DIR, each section that is not a model or its weights (the metadata, the tokenizer)
//! is written there as it is in the bundle, named by its kind, to be read with other tools.
use barz_litert::Environment;
use barz_litertlm::{Bundle, SectionType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: inspect BUNDLE [DIR]")?;
    let dump = std::env::args().nth(2).map(std::path::PathBuf::from);
    let bundle = Bundle::open(&path)?;
    println!("version {:?}, metadata {:?}", bundle.version, bundle.metadata);
    let env = Environment::new()?;
    for (n, s) in bundle.sections.iter().enumerate() {
        println!("{:?} {:?} {} bytes", s.kind, s.model_type(), s.range.len());
        if let Some(dir) = &dump
            && !matches!(s.kind, SectionType::TfliteModel | SectionType::TfliteWeights)
        {
            std::fs::create_dir_all(dir)?;
            std::fs::write(dir.join(format!("{n}-{:?}", s.kind)), bundle.bytes(s)?)?;
        }
        if s.kind == SectionType::TfliteModel {
            let model = bundle.model(&env, s.model_type().unwrap_or_default())?;
            for sig in model.signatures()? {
                let io = |ts: &[&barz_litert::TensorInfo]| {
                    ts.iter()
                        .map(|t| format!("{}{:?}:{:?}", t.name, t.ty.dims, t.ty.element))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                // The cache's tensors are many and alike: each kind of them (a name without
                // its layer's number, a shape, an element type) once, with how many.
                let apart = |ts: &[barz_litert::TensorInfo]| {
                    let (cache, rest): (Vec<_>, Vec<_>) = ts.iter().partition(|t| t.name.starts_with("kv_cache"));
                    let mut kinds: Vec<(String, usize)> = Vec::new();
                    for t in &cache {
                        let name = t.name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_');
                        let kind = format!("{name}{:?}:{:?}", t.ty.dims, t.ty.element);
                        match kinds.iter_mut().find(|(k, _)| *k == kind) {
                            Some((_, count)) => *count += 1,
                            None => kinds.push((kind, 1)),
                        }
                    }
                    let cache: String = kinds.iter().map(|(kind, count)| format!("; {count} {kind}")).collect();
                    format!("{}{cache}", io(&rest))
                };
                println!("    {}: ({}) -> ({})", sig.key, apart(&sig.inputs), apart(&sig.outputs));
            }
        }
    }
    Ok(())
}
