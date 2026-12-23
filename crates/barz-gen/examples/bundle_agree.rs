//! Whether a bundle's ways of running the same text agree: one position at a time, twice,
//! and through its batched prefills. For telling a model's own arithmetic (threads, a
//! prefill's other kernels, a quantized cache) from a fault in how barz drives it.
//!
//! ```sh
//! cargo run --release -p barz-gen --features litert --example bundle_agree -- BUNDLE TEXT [THREADS] [CONTEXT] [TARGET]
//! ```
//!
//! With TARGET, a text to follow TEXT, it also prints each way's log-likelihood of each of
//! TARGET's tokens in turn: what LiteRT-LM's own `run_text_scoring` gives after a prefill of
//! the same TEXT, to set beside it. With `BARZ_AGREE_DEFAULT_ARITHMETIC` set, the CPU runs
//! with LiteRT's own arithmetic, not the consistent kind barz asks for; with
//! `BARZ_AGREE_GPU`, the model runs on the GPU, and there `BARZ_SRC_QUANTIZED` (`0` or `1`)
//! sets whether a prefill rounds its layers' inputs to 8 bits
//! (`GpuOptions::allow_src_quantized_fc_conv_ops`).
//!
//! Prints, for each pair of ways, how far the logits for the token after TEXT part (the
//! largest difference, beside the largest logit) and whether the likeliest token is the same.
use barz_gen::bundle::{BundleLm, Options};
use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: bundle_agree BUNDLE TEXT [THREADS] [CONTEXT]";
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, text) = (
        args.first().ok_or(usage)?,
        args.get(1).ok_or(usage)?.replace("\\n", "\n"),
    );
    let bundle = Bundle::open(path)?;
    let tokenizer = Tokenizer::from_bundle(&bundle)?;
    let mut options = Options {
        max_positions: args.get(3).map_or(Ok(1024), |n| n.parse())?,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Error),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    };
    if let Some(threads) = args.get(2) {
        options.cpu.num_threads = Some(threads.parse()?);
    }
    // LiteRT's own arithmetic on the CPU, not the consistent kind barz asks for: how far
    // the kernels alone move a model's outputs.
    if std::env::var_os("BARZ_AGREE_DEFAULT_ARITHMETIC").is_some() {
        options.cpu.xnnpack_flags = None;
    }
    // On the GPU, where a delegate's kernels for a batched prefill and for one position
    // are not the same ones.
    if std::env::var_os("BARZ_AGREE_GPU").is_some() {
        options.device = barz_gen::bundle::Device::Gpu;
    }
    if let Ok(on) = std::env::var("BARZ_SRC_QUANTIZED") {
        options.gpu.allow_src_quantized_fc_conv_ops = Some(on == "1");
    }
    let mut lm = BundleLm::load(&bundle, options)?;
    let inputs = Input::tokens(&tokenizer.encode(&text));
    let (body, last) = inputs.split_at(inputs.len() - 1);
    eprintln!("{} inputs", inputs.len());

    let single = |lm: &mut BundleLm| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        lm.truncate(0)?;
        let mut logits = Vec::new();
        for input in &inputs {
            logits = lm.decode_input(input)?.to_vec();
        }
        Ok(logits)
    };
    let (first, second) = (single(&mut lm)?, single(&mut lm)?);
    let batched = |lm: &mut BundleLm| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        lm.truncate(0)?;
        lm.prefill_inputs(body)?;
        Ok(lm.decode_input(&last[0])?.to_vec())
    };
    let (third, fourth) = (batched(&mut lm)?, batched(&mut lm)?);

    let greatest = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
    let report = |what: &str, a: &[f32], b: &[f32]| {
        let apart = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let scale = a.iter().fold(0f32, |m, l| m.max(l.abs()));
        println!(
            "{what}: apart by {apart:.4} of {scale:.2}; likeliest {} and {}",
            tokenizer
                .decode(&[greatest(a) as u32])
                .unwrap_or_default()
                .escape_debug(),
            tokenizer
                .decode(&[greatest(b) as u32])
                .unwrap_or_default()
                .escape_debug()
        );
    };
    report("one at a time, twice", &first, &second);
    report("batched, twice", &third, &fourth);
    report("one at a time and batched", &first, &third);

    if let Some(target) = args.get(4) {
        let target = tokenizer.encode(target);
        // The log-likelihood of each target token after what is before it.
        let score = |lm: &mut BundleLm, mut logits: Vec<f32>| -> Result<Vec<f64>, Box<dyn std::error::Error>> {
            let mut scores = Vec::new();
            for &token in &target {
                let top = logits.iter().fold(f32::MIN, |m, &l| m.max(l)) as f64;
                let sum: f64 = logits.iter().map(|&l| (l as f64 - top).exp()).sum();
                scores.push(logits[token as usize] as f64 - top - sum.ln());
                logits = lm.decode(token)?.to_vec();
            }
            Ok(scores)
        };
        let after = single(&mut lm)?;
        println!("one at a time, then {target:?}: {:?}", score(&mut lm, after)?);
        let after = batched(&mut lm)?;
        println!("batched, then {target:?}: {:?}", score(&mut lm, after)?);
    }
    Ok(())
}
