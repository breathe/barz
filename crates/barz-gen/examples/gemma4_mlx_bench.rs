//! Gemma 4 E2B's speed and memory in barz on MLX, in one fresh process, beside
//! `gemma4_bench` (the same model on LiteRT) and with the same prompts:
//!
//! ```sh
//! cargo run --release -p barz-gen --example gemma4_mlx_bench -- HF_DIR stored|float32|q8|q4
//! ```
//!
//! `HF_DIR` holds the model as Google publishes it (`BARZ_GEMMA4_HF` in the checks' shell).
//! It loads the decoder with its weights as published (16-bit floats), widened to 32 bits,
//! or quantized by MLX to 8 or 4 bits in groups of 64 as `mlx-lm` does, then measures: a
//! short chat prompt's time to first token; a long prompt's (about 1000 tokens) and its
//! prefill rate; decoding 128 tokens after it; and 300 tokens after a short question.
//! macOS only.

#[cfg(all(feature = "mlx", target_os = "macos"))]
fn main() {
    use barz_gen::causal_lm::CausalLm;
    use barz_gen::chat::{Conversation, Message, Role};
    use barz_gen::models::gemma4;
    use barz_gen::models::gemma4::mlx::{Gemma4Mlx, Options, Weights};
    use barz_gen::tokenizer::Tokenizer;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    fn ms(d: Duration) -> f64 {
        d.as_secs_f64() * 1000.0
    }
    fn memory(stage: &str) {
        let m = barz_testing::memory();
        let mib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
        println!(
            "memory after {stage:<12} now {:>7.0} MiB, peak {:>7.0} MiB; MLX's peak {:>7.0} MiB",
            mib(m.now),
            mib(m.peak),
            mib(barz_mlx::peak_memory() as u64)
        );
    }
    fn argmax(logits: &[f32]) -> u32 {
        (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap() as u32
    }
    /// The prompt's time to first token: all but its last token prefilled, the last decoded.
    fn first_token(lm: &mut Gemma4Mlx, prompt: &[u32]) -> (Duration, u32) {
        lm.truncate(0).unwrap();
        let start = Instant::now();
        lm.prefill(&prompt[..prompt.len() - 1]).unwrap();
        let next = argmax(lm.decode(prompt[prompt.len() - 1]).unwrap());
        (start.elapsed(), next)
    }
    /// `count` tokens decoded greedily after `first`, without stopping: tokens a second.
    fn decode(lm: &mut Gemma4Mlx, first: u32, count: usize) -> f64 {
        let mut token = first;
        let start = Instant::now();
        for _ in 0..count {
            token = argmax(lm.decode(token).unwrap());
        }
        count as f64 / start.elapsed().as_secs_f64()
    }

    let mut args = std::env::args().skip(1);
    let usage = "usage: gemma4_mlx_bench HF_DIR stored|float32|q8|q4";
    let dir = PathBuf::from(args.next().expect(usage));
    let weights = match args.next().expect(usage).as_str() {
        "stored" => Weights::Stored,
        "float32" => Weights::Float32,
        "q8" => Weights::Quantized {
            bits: 8,
            group_size: 64,
        },
        "q4" => Weights::Quantized {
            bits: 4,
            group_size: 64,
        },
        other => panic!("{other}: {usage}"),
    };
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    let render = |text: &str| {
        let text = gemma4::render(&Conversation {
            messages: vec![Message::text(Role::User, text)],
            add_generation_prompt: true,
            ..Conversation::default()
        })
        .unwrap();
        tokenizer.encode(&text)
    };
    if let Ok(gib) = std::env::var("BARZ_BENCH_WIRED_GIB") {
        barz_mlx::set_wired_limit(gib.parse::<usize>().unwrap() << 30);
    }
    let start = Instant::now();
    let mut lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: barz_mlx::Device::Gpu,
            weights,
            max_positions: 4096,
        },
    )
    .unwrap();
    println!("weights {weights:?}: loaded in {:.0} ms", ms(start.elapsed()));
    memory("loading");

    let short = render("What is the capital of France? Answer in one word.");
    first_token(&mut lm, &short); // warm up
    let (ttft, _) = first_token(&mut lm, &short);
    println!(
        "short prompt: {} tokens, first token in {:.0} ms",
        short.len(),
        ms(ttft)
    );

    let paragraph = "The river ran past the old mill, where the wheel still turned in spring floods, \
                     and the miller's children counted boats from the bridge each evening. ";
    let long = render(&format!("{}\nSummarise this in one sentence.", paragraph.repeat(30)));
    let (ttft, first) = first_token(&mut lm, &long);
    println!(
        "long prompt: {} tokens, first token in {:.0} ms ({:.0} tokens/s prefill)",
        long.len(),
        ms(ttft),
        long.len() as f64 / ttft.as_secs_f64()
    );
    println!(
        "decode after it: 128 tokens, {:.1} tokens/s",
        decode(&mut lm, first, 128)
    );

    let question = render("Explain in detail how a bicycle stays upright while moving.");
    let (_, first) = first_token(&mut lm, &question);
    println!(
        "decode after a question: 300 tokens, {:.1} tokens/s",
        decode(&mut lm, first, 300)
    );
    let (_, first) = first_token(&mut lm, &question);
    let start = Instant::now();
    let chosen = lm.greedy(first, 300).unwrap();
    println!(
        "the same 300 chosen on the GPU: {:.1} tokens/s",
        chosen.len() as f64 / start.elapsed().as_secs_f64()
    );
    memory("decoding");
}

#[cfg(not(all(feature = "mlx", target_os = "macos")))]
fn main() {
    eprintln!("gemma4_mlx_bench: MLX is on macOS only");
}
