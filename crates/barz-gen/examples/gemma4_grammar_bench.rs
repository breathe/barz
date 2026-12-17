//! What Gemma 4's tool grammar costs in writing speed, on one device:
//!
//! ```sh
//! cargo run --release -p barz-gen --features litert --example gemma4_grammar_bench -- BUNDLE_DIR cpu|gpu [RUNS]
//! ```
//!
//! The same tool-calling prompts are generated greedily with the grammar off and on, RUNS
//! times each (5 by default; the first run of each is a warm-up, left out). Each token's time
//! is from the one before it to it, so the first, which pays for the prompt, is left out.
//! Tokens inside a call (from `<|tool_call>` to its close) are counted apart from free text,
//! since the grammar acts only inside a call. Of the grammar's own cost, a wrapper times its
//! steps (`allowed`, `advance`) and records how many tokens each step allowed; choosing
//! among those (`SamplerState::sample_among`, greedily) is timed apart, over the
//! same sizes, since `Session` does it inside its loop.

use barz_gen::chat::{Conversation, Message, Role, Tool};
use barz_gen::constraint::{Allowed, Constraint, Unconstrained};
use barz_gen::models::gemma4::litert::{Device, Gemma4LiteRt, Options};
use barz_gen::models::gemma4::{self, TokenTexts, ToolGrammar};
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::Session;
use barz_gen::tokenizer::{TokenId, Tokenizer};
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use serde_json::json;
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Where a turn stops: `<eos>`, `<turn|>`, and `<|tool_response>`.
const STOP: [u32; 3] = [1, 106, 50];

/// A constraint, with the time its steps took and what each step allowed.
struct Timed<'a> {
    inner: &'a mut dyn Constraint,
    spent: Cell<Duration>,
    /// For each step that allowed a choice of tokens, how many; forced steps (one token) and
    /// free ones (any) are counted apart.
    choices: RefCell<Vec<usize>>,
    forced: Cell<usize>,
}

impl Constraint for Timed<'_> {
    fn allowed(&self) -> Allowed<'_> {
        let start = Instant::now();
        let allowed = self.inner.allowed();
        self.spent.set(self.spent.get() + start.elapsed());
        match allowed {
            Allowed::Only([_]) => self.forced.set(self.forced.get() + 1),
            Allowed::Only(only) => self.choices.borrow_mut().push(only.len()),
            Allowed::Any => {}
        }
        allowed
    }

    fn advance(&mut self, token: TokenId) {
        let start = Instant::now();
        self.inner.advance(token);
        self.spent.set(self.spent.get() + start.elapsed());
    }
}

/// One run: token times inside and outside calls, the grammar's own time and choices.
struct Run {
    free: Vec<Duration>,
    call: Vec<Duration>,
    grammar: Duration,
    choices: Vec<usize>,
    forced: usize,
    text: String,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: gemma4_grammar_bench BUNDLE_DIR cpu|gpu [RUNS]";
    let dir = PathBuf::from(args.first().expect(usage));
    let device = match args.get(1).map(String::as_str) {
        Some("cpu") => Device::Cpu,
        Some("gpu") => Device::Gpu,
        _ => panic!("{usage}"),
    };
    let runs: usize = args.get(2).map_or(5, |r| r.parse().unwrap());
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    let lm = Gemma4LiteRt::load(
        &bundle,
        Options {
            max_positions: 4096,
            device,
            environment: EnvironmentOptions {
                min_log_severity: Some(LogSeverity::Error),
                ..EnvironmentOptions::default()
            },
            ..Options::default()
        },
    )
    .unwrap();
    let mut session = Session::new(lm).unwrap();
    // The tokenizer's index for the grammar, made once as the agent makes it.
    let indexed = Instant::now();
    let texts = std::sync::Arc::new(TokenTexts::new(&tokenizer).unwrap());
    println!(
        "indexing the tokenizer's texts for the grammar, once: {:.0} ms",
        indexed.elapsed().as_secs_f64() * 1e3
    );
    let id = |piece: &str| tokenizer.piece_to_id(piece).unwrap();
    let (call_open, call_close) = (id("<|tool_call>"), id("<tool_call|>"));

    let weather = json!({"type": "function", "function": {
        "name": "get_weather",
        "description": "Gets the current weather in a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "The city's name."},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "The temperature unit."}
        }, "required": ["city", "unit"]}
    }});
    let forecast = json!({"type": "function", "function": {
        "name": "get_forecast",
        "description": "Gets the weather forecast for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "The city's name."},
            "days": {"type": "integer", "description": "How many days ahead, 1 to 7."},
            "hourly": {"type": "boolean", "description": "Whether to give hourly detail."}
        }, "required": ["city", "days", "hourly"]}
    }});
    let both: Vec<Tool> = vec![weather.clone(), forecast.clone()];
    let cases: Vec<(&str, Vec<Tool>, &str)> = vec![
        (
            "weather",
            vec![weather],
            "What's the weather in Paris? Give me the temperature in kelvin.",
        ),
        (
            "forecast",
            vec![forecast],
            "What's the forecast for Rome for the next three days? Hour by hour, please.",
        ),
        (
            "two tools",
            both.clone(),
            "I'm flying to Lisbon tomorrow. What's the weather like there right now, in celsius?",
        ),
        (
            "no call",
            both,
            "Without looking anything up, tell me in a few sentences why it rains more in autumn.",
        ),
    ];

    println!("{device:?}, {runs} runs each (the first a warm-up, left out), greedy, 4096 positions");
    for (name, tools, question) in &cases {
        let conversation = Conversation {
            messages: vec![Message::text(Role::User, *question)],
            tools: tools.clone(),
            add_generation_prompt: true,
            ..Conversation::default()
        };
        let prompt = barz_gen::causal_lm::Input::tokens(&tokenizer.encode(&gemma4::render(&conversation).unwrap()));
        for grammar_on in [false, true] {
            let mut results: Vec<Run> = Vec::new();
            let mut build: Vec<Duration> = Vec::new();
            for _ in 0..runs {
                let built = Instant::now();
                let mut grammar = ToolGrammar::with_texts(tools, texts.clone()).unwrap();
                build.push(built.elapsed());
                let mut free = Unconstrained;
                let mut timed = Timed {
                    inner: if grammar_on { &mut grammar } else { &mut free },
                    spent: Cell::new(Duration::ZERO),
                    choices: RefCell::new(Vec::new()),
                    forced: Cell::new(0),
                };
                let mut sampler = SamplerState::new(Sampler::Greedy);
                let (mut free_times, mut call_times) = (Vec::new(), Vec::new());
                let (mut last, mut first, mut in_call) = (Instant::now(), true, false);
                let (out, _) = session
                    .generate_with(&prompt, 200, &STOP, &mut sampler, &mut timed, |token| {
                        let now = Instant::now();
                        let took = now - last;
                        last = now;
                        // A token belongs to a call from its opening to its close.
                        if token == call_open {
                            in_call = true;
                        }
                        if !first {
                            if in_call { &mut call_times } else { &mut free_times }.push(took);
                        }
                        if token == call_close {
                            in_call = false;
                        }
                        first = false;
                        true
                    })
                    .unwrap();
                results.push(Run {
                    free: free_times,
                    call: call_times,
                    grammar: timed.spent.get(),
                    choices: timed.choices.take(),
                    forced: timed.forced.get(),
                    text: tokenizer.decode(&out).unwrap(),
                });
            }
            report(name, grammar_on, &results[1..]);
            if grammar_on {
                let ms: Vec<f64> = build[1..].iter().map(|d| d.as_secs_f64() * 1e3).collect();
                println!("           building the grammar over the index: {} ms", spread(ms));
            }
        }
    }
}

/// Tokens a second over `times`, or None for none.
fn rate(times: &[Duration]) -> Option<f64> {
    let total: f64 = times.iter().map(Duration::as_secs_f64).sum();
    (!times.is_empty()).then(|| times.len() as f64 / total)
}

/// The median, the least and the most of `values`.
fn spread(mut values: Vec<f64>) -> String {
    if values.is_empty() {
        return "-".into();
    }
    values.sort_by(f64::total_cmp);
    format!(
        "{:.1} ({:.1}–{:.1})",
        values[values.len() / 2],
        values[0],
        values[values.len() - 1]
    )
}

fn report(name: &str, grammar_on: bool, runs: &[Run]) {
    let free: Vec<f64> = runs.iter().filter_map(|r| rate(&r.free)).collect();
    let call: Vec<f64> = runs.iter().filter_map(|r| rate(&r.call)).collect();
    let run = &runs[0];
    let tokens = run.free.len() + run.call.len() + 1;
    let grammar_per_token = run.grammar.as_secs_f64() * 1e6 / tokens as f64;
    // Masking and the greedy choice, as Session does them, over the same allowed sizes.
    let logits: Vec<f32> = (0..262_144u32)
        .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 1000.0)
        .collect();
    let start = Instant::now();
    for &n in &run.choices {
        let allowed: Vec<TokenId> = (0..n as u32).map(|i| i * 7 % 262_144).collect();

        std::hint::black_box(SamplerState::new(Sampler::Greedy).sample_among(&logits, &allowed));
    }
    let mask_per_choice = if run.choices.is_empty() {
        0.0
    } else {
        start.elapsed().as_secs_f64() * 1e6 / run.choices.len() as f64
    };
    println!(
        "{name:<10} grammar {:<3} free text {:>3} tokens at {} tok/s; in the call {:>2} tokens at {} tok/s; \
         grammar steps {grammar_per_token:.1} µs a token; {} choices (largest {}), {} forced, masking {mask_per_choice:.0} µs a choice",
        if grammar_on { "on" } else { "off" },
        run.free.len(),
        spread(free),
        run.call.len(),
        spread(call),
        run.choices.len(),
        run.choices.iter().max().copied().unwrap_or(0),
        run.forced,
    );
    println!("           wrote {:?}", run.text);
}
