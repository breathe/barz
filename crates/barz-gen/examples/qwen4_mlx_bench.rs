//! Qwen4-35B-A3B's speed and memory in barz on MLX, in one fresh process:
//!
//! ```sh
//! cargo run --release -p barz-gen --example qwen4_mlx_bench -- HF_DIR stored|float32|q8|q4 [KEPT_GIB]
//! ```
//!
//! `HF_DIR` holds the model as Alibaba publishes it (`BARZ_QWEN4_HF` in the checks). It
//! loads the decoder with its weights as published (16-bit floats), widened to 32 bits where
//! used, or quantized by MLX at load to 8 or 4 bits in groups of 64, then measures: loading;
//! a short chat prompt's time to first token; a long prompt's (about 1000 tokens) and its
//! prefill rate; decoding 128 tokens after it, and 200 after the short question, the logits
//! read back for each; and prints the short answer. Then a conversation's worth of rounds, each
//! a longer prompt and 256 tokens after it: what MLX holds after each, in arrays and in freed
//! memory kept to use again. `KEPT_GIB` limits the latter. macOS only.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_gen::causal_lm::CausalLm;
    use barz_gen::chat::{Conversation, Message, Role};
    use barz_gen::models::qwen4;
    use barz_gen::models::qwen4::mlx::{Options, Qwen4Mlx, Weights};
    use barz_gen::tokenizer::Tokenizer;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    fn ms(d: Duration) -> f64 {
        d.as_secs_f64() * 1000.0
    }
    fn memory(stage: &str) {
        let m = barz_testing::memory();
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        println!(
            "memory after {stage:<12} now {:>6.1} GiB, peak {:>6.1} GiB; MLX's arrays {:>6.1} GiB, kept {:>6.1} GiB, peak {:>6.1} GiB",
            gib(m.now),
            gib(m.peak),
            gib(barz_mlx::active_memory() as u64),
            gib(barz_mlx::kept_memory() as u64),
            gib(barz_mlx::peak_memory() as u64)
        );
    }
    fn argmax(logits: &[f32]) -> u32 {
        (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap() as u32
    }
    /// The prompt's time to first token: all but its last token prefilled, the last decoded.
    fn first_token(lm: &mut Qwen4Mlx, prompt: &[u32]) -> (Duration, u32) {
        lm.truncate(0).unwrap();
        let start = Instant::now();
        lm.prefill(&prompt[..prompt.len() - 1]).unwrap();
        let next = argmax(lm.decode(prompt[prompt.len() - 1]).unwrap());
        (start.elapsed(), next)
    }
    /// `count` tokens decoded greedily after `first`, without stopping: the tokens, and
    /// tokens a second.
    fn decode(lm: &mut Qwen4Mlx, first: u32, count: usize) -> (Vec<u32>, f64) {
        let mut tokens = vec![first];
        let start = Instant::now();
        for _ in 0..count {
            let next = argmax(lm.decode(*tokens.last().unwrap()).unwrap());
            tokens.push(next);
        }
        (tokens, count as f64 / start.elapsed().as_secs_f64())
    }

    let mut args = std::env::args().skip(1);
    let usage = "usage: qwen4_mlx_bench HF_DIR stored|float32|q8|q4 [KEPT_GIB]";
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
            group_size: 32,
        },
        other => panic!("{other}: {usage}"),
    };
    if let Some(gib) = args.next() {
        barz_mlx::set_kept_limit((gib.parse::<f64>().expect(usage) * (1u64 << 30) as f64) as usize);
    }
    let tokenizer =
        Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer-compat/tokenizer.json")).unwrap()).unwrap();
    let render = |text: &str| {
        let text = qwen4::render(&Conversation {
            messages: vec![Message::text(Role::User, text)],
            add_generation_prompt: true,
            ..Conversation::default()
        })
        .unwrap();
        tokenizer.encode(&text)
    };
    let start = Instant::now();
    let mut lm = Qwen4Mlx::load(
        &dir,
        Options {
            device: barz_mlx::Device::Gpu,
            weights,
            max_positions: 32768,
        },
    )
    .unwrap();
    println!("weights {weights:?}: loaded in {:.1} s", start.elapsed().as_secs_f64());
    memory("loading");

    let short = render("What is the capital of France? Answer in one word.");
    first_token(&mut lm, &short); // warm up
    let (ttft, first) = first_token(&mut lm, &short);
    println!(
        "short prompt: {} tokens, first token in {:.0} ms",
        short.len(),
        ms(ttft)
    );
    let (answer, rate) = decode(&mut lm, first, 200);
    println!("decoding after it: {rate:.1} tokens/s");
    println!("answer: {:?}", tokenizer.decode(&answer));
    memory("the short");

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
    let (_, rate) = decode(&mut lm, first, 128);
    println!("decoding after it: {rate:.1} tokens/s");
    memory("the long");

    for round in 1..=8 {
        let prompt = render(&format!("{}\nSummarise this.", paragraph.repeat(30 * round + round)));
        let (ttft, first) = first_token(&mut lm, &prompt);
        let (_, rate) = decode(&mut lm, first, 256);
        println!(
            "round {round}: {} tokens, first token in {:.0} ms, then {rate:.1} tokens/s",
            prompt.len(),
            ms(ttft)
        );
        memory(&format!("round {round}"));
    }

    // A generation through a session, as an application runs one: its tokens chosen on the
    // GPU (`Qwen4Mlx::decode_choosing`) and chosen here from its logits (every model's
    // default), alternated over three rounds.
    use barz_gen::causal_lm::Input;
    use barz_gen::constraint::{Allowed, Constraint};
    use barz_gen::sampler::{Sampler, SamplerState};
    use barz_gen::session::Session;
    struct ChosenHere(Qwen4Mlx);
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
        fn rewindable(&self) -> bool {
            self.0.rewindable()
        }
        fn prefill(&mut self, tokens: &[u32]) -> barz_gen::causal_lm::Result<()> {
            self.0.prefill(tokens)
        }
        fn decode(&mut self, token: u32) -> barz_gen::causal_lm::Result<&[f32]> {
            self.0.decode(token)
        }
    }
    struct AllBut(Vec<u32>);
    impl Constraint for AllBut {
        fn allowed(&self) -> Allowed<'_> {
            Allowed::AllBut(&self.0)
        }
        fn advance(&mut self, _token: u32) {}
    }
    fn session_rate<M: CausalLm>(
        session: &mut Session<M>,
        prompt: &[Input],
        sampler: &Sampler,
        banned: Option<&[u32]>,
    ) -> (Vec<u32>, f64) {
        session.feed(prompt).unwrap();
        let mut state = SamplerState::new(sampler.clone());
        let start = Instant::now();
        let (written, _) = match banned {
            Some(banned) => session
                .generate_with(prompt, 200, &[], &mut state, &mut AllBut(banned.to_vec()), |_| true)
                .unwrap(),
            None => session.generate(prompt, 200, &[], &mut state, |_| true).unwrap(),
        };
        let elapsed = start.elapsed().as_secs_f64();
        let count = written.len();
        (written, count as f64 / elapsed)
    }
    let question = Input::tokens(&render("Explain in detail how a bicycle stays upright while moving."));
    let sampled = Sampler::Random {
        temperature: 1.0,
        top_k: 64,
        top_p: 0.95,
        seed: 7,
    };
    let banned = [0u32, 1, 2, 3];
    for (name, sampler, banned) in [
        ("greedy", &Sampler::Greedy, None),
        ("sampled (top 64, 0.95)", &sampled, None),
        ("sampled, 4 tokens banned", &sampled, Some(&banned[..])),
    ] {
        let mut gpu_rates = Vec::new();
        let mut cpu_rates = Vec::new();
        for _ in 0..3 {
            let mut on_gpu = Session::new(lm).unwrap();
            let (g_toks, g_rate) = session_rate(&mut on_gpu, &question, sampler, banned);
            let mut here = Session::new(ChosenHere(on_gpu.into_lm())).unwrap();
            let (c_toks, c_rate) = session_rate(&mut here, &question, sampler, banned);
            assert_eq!(g_toks, c_toks, "{name}: GPU and CPU choices parted");
            lm = here.into_lm().0;
            gpu_rates.push(g_rate);
            cpu_rates.push(c_rate);
        }
        gpu_rates.sort_by(f64::total_cmp);
        cpu_rates.sort_by(f64::total_cmp);
        println!(
            "a session's 200 tokens, {name}: chosen on the GPU {:.1} ({:.1}..{:.1}) tokens/s, \
             chosen here {:.1} ({:.1}..{:.1})",
            gpu_rates[1], gpu_rates[0], gpu_rates[2], cpu_rates[1], cpu_rates[0], cpu_rates[2],
        );
    }
}

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("qwen4_mlx_bench runs on macOS, with barz-gen's mlx feature");
}
