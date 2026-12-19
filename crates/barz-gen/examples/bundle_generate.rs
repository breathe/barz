//! Generates from a text as it is, with any LiteRT-LM bundle barz can drive: for bringing a
//! model up before its chat format is written.
//!
//! ```sh
//! cargo run --release -p barz-gen --features litert --example bundle_generate -- \
//!     BUNDLE TEXT [MAX_TOKENS] [STOP_PIECE] [CONTEXT] [THREADS] [GPU_CACHE_DIR]
//! ```
//!
//! TEXT is tokenized with the bundle's tokenizer, special tokens read as themselves (a
//! backslash-n in it is a line break), and the model writes on from it, greedily, on the
//! CPU (or, with GPU_CACHE_DIR, on the GPU, which keeps its own form of the model in that
//! folder), until STOP_PIECE (`<|im_end|>` by default) or MAX_TOKENS (64). It prints what it
//! wrote, each token's id, the two speeds, and how much of the time was the decoder's runs.
//! With `BARZ_GENERATE_HALF_PRECISION` set, the GPU computes in half precision.
use barz_gen::bundle::{BundleLm, Options};
use barz_gen::causal_lm::Input;
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::Session;
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: bundle_generate BUNDLE TEXT [MAX_TOKENS] [STOP_PIECE] [CONTEXT] [THREADS]";
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, text) = (
        args.first().ok_or(usage)?,
        args.get(1).ok_or(usage)?.replace("\\n", "\n"),
    );
    let max_tokens: usize = args.get(2).map_or(Ok(64), |n| n.parse())?;
    let stop_piece = args.get(3).map_or("<|im_end|>", String::as_str);
    let bundle = Bundle::open(path)?;
    let tokenizer = Tokenizer::from_bundle(&bundle)?;
    let mut options = Options {
        max_positions: args.get(4).map_or(Ok(4096), |n| n.parse())?,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Error),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    };
    if let Some(threads) = args.get(5) {
        options.cpu.num_threads = Some(threads.parse()?);
    }
    // On the GPU, with the delegate's own form of the model kept in this folder.
    if let Some(cache) = args.get(6) {
        options.device = barz_gen::bundle::Device::Gpu;
        options.gpu.serialization_dir = Some(cache.into());
        options.gpu.model_cache_key = std::path::Path::new(path)
            .canonicalize()?
            .to_str()
            .map(|p| p.replace('/', "_"));
    }
    // The GPU's arithmetic in half precision, not the full that barz asks for.
    if std::env::var_os("BARZ_GENERATE_HALF_PRECISION").is_some() {
        options.gpu.precision = Some(barz_litert::GpuPrecision::Fp16);
    }
    let loading = Instant::now();
    let lm = BundleLm::load(&bundle, options)?;
    eprintln!("loaded in {:.1} s", loading.elapsed().as_secs_f64());
    let mut session = Session::new(lm)?;
    let prompt = Input::tokens(&tokenizer.encode(&text));
    let stop: Vec<u32> = tokenizer.piece_to_id(stop_piece).into_iter().collect();
    eprintln!("{} prompt tokens; stopping at {stop_piece:?} ({stop:?})", prompt.len());
    let mut sampler = SamplerState::new(Sampler::Greedy);
    let (start, mut first) = (Instant::now(), None);
    let (out, stopped) = session.generate(&prompt, max_tokens, &stop, &mut sampler, |_| {
        first.get_or_insert_with(Instant::now);
        true
    })?;
    let first = first.unwrap_or(start);
    println!("{}", tokenizer.decode(&out)?);
    eprintln!("tokens {out:?}, stopped by {stopped:?}");
    let timings = session.lm().timings();
    eprintln!(
        "of {:.2} s after the first token: decoder {:.2} s, reading logits {:.2} s, inputs {:.2} s, {} runs",
        first.elapsed().as_secs_f64(),
        timings.decoder.as_secs_f64(),
        timings.logits.as_secs_f64(),
        timings.inputs.as_secs_f64(),
        timings.runs
    );
    eprintln!(
        "read {} inputs at {:.1} a second, wrote {} tokens at {:.1} a second",
        prompt.len(),
        prompt.len() as f64 / (first - start).as_secs_f64(),
        out.len(),
        out.len().saturating_sub(1) as f64 / first.elapsed().as_secs_f64()
    );
    Ok(())
}
