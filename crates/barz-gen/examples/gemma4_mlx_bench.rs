//! Gemma 4 E2B's speed and memory in barz on MLX, in one fresh process, beside
//! `gemma4_bench` (the same model on LiteRT) and with the same prompts:
//!
//! ```sh
//! cargo run --release -p barz-gen --example gemma4_mlx_bench -- HF_DIR stored|float32|q8|q4
//! ```
//!
//! `HF_DIR` holds the model as Google publishes it (`BARZ_GEMMA4_HF` in the checks).
//! It loads the decoder with its weights as published (16-bit floats), widened to 32 bits,
//! or quantized by MLX to 8 or 4 bits in groups of 64 as `mlx-lm` does, then measures: a
//! short chat prompt's time to first token; a long prompt's (about 1000 tokens) and its
//! prefill rate; decoding 128 tokens after it, and 300 after a short question, the logits
//! read back for each; then that question's 300 tokens generated through a session, greedily
//! and sampled, free and with tokens banned, each token chosen by the model on the GPU and
//! chosen here from its logits. macOS only.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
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
    memory("decoding");

    // A generation through a session, as an application runs one: its tokens chosen by the
    // model on the GPU, and chosen here from its logits (every model's default).
    use barz_gen::causal_lm::Input;
    use barz_gen::constraint::{Allowed, Constraint};
    use barz_gen::sampler::{Sampler, SamplerState};
    use barz_gen::session::Session;
    struct ChosenHere(Gemma4Mlx);
    impl CausalLm for ChosenHere {
        fn max_positions(&self) -> usize {
            self.0.max_positions()
        }
        fn vocab_size(&self) -> usize {
            self.0.vocab_size()
        }
        fn position(&self) -> usize {
            self.0.position()
        }
        fn truncate(&mut self, position: usize) -> barz_gen::causal_lm::Result<()> {
            self.0.truncate(position)
        }
        fn prefill(&mut self, tokens: &[u32]) -> barz_gen::causal_lm::Result<()> {
            self.0.prefill(tokens)
        }
        fn decode(&mut self, token: u32) -> barz_gen::causal_lm::Result<&[f32]> {
            self.0.decode(token)
        }
    }
    /// What a grammar says inside free text: any token but a few.
    struct AllBut(Vec<u32>);
    impl Constraint for AllBut {
        fn allowed(&self) -> Allowed<'_> {
            Allowed::AllBut(&self.0)
        }
        fn advance(&mut self, _token: u32) {}
    }
    fn rate<M: CausalLm>(session: &mut Session<M>, prompt: &[Input], sampler: &Sampler, banned: Option<&[u32]>) -> f64 {
        let mut state = SamplerState::new(sampler.clone());
        let mut tokens = 0;
        let mut started = None;
        // From the second token: the first is the prompt's.
        let mut on_token = |_| {
            started.get_or_insert_with(Instant::now);
            tokens += 1;
            true
        };
        match banned {
            Some(banned) => session
                .generate_with(
                    prompt,
                    300,
                    &[],
                    &mut state,
                    &mut AllBut(banned.to_vec()),
                    &mut on_token,
                )
                .unwrap(),
            None => session.generate(prompt, 300, &[], &mut state, &mut on_token).unwrap(),
        };
        (tokens - 1) as f64 / started.unwrap().elapsed().as_secs_f64()
    }
    let prompt = Input::tokens(&question);
    let sampled = Sampler::Random {
        temperature: 1.0,
        top_k: 64,
        top_p: 0.95,
        seed: 1,
    };
    let banned = [1u32, 2, 105, 106];
    let mut on_gpu = Session::new(lm).unwrap();
    let mut rates = Vec::new();
    for (sampler, banned) in [
        (&Sampler::Greedy, None),
        (&sampled, None),
        (&sampled, Some(&banned[..])),
    ] {
        rates.push(rate(&mut on_gpu, &prompt, sampler, banned));
    }
    let mut here = Session::new(ChosenHere(on_gpu.into_lm())).unwrap();
    for (i, (name, sampler, banned)) in [
        ("greedy", &Sampler::Greedy, None),
        ("sampled (top 64, 0.95)", &sampled, None),
        ("sampled, 4 tokens banned", &sampled, Some(&banned[..])),
    ]
    .into_iter()
    .enumerate()
    {
        println!(
            "a session's 300 tokens, {name}: chosen on the GPU {:.1} tokens/s, chosen here {:.1}",
            rates[i],
            rate(&mut here, &prompt, sampler, banned)
        );
    }
}

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("gemma4_mlx_bench: MLX is on macOS only");
}
