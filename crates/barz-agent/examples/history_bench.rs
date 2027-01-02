//! Has a model on the GPU, Gemma 4 or Qwen4, talk through made-up conversations of 21 turns more
//! than twice as long as the context, each under every history and with a context that holds it
//! all, and writes down what happened. What it cost the answers `history_score` says, from what
//! is written:
//!
//! ```sh
//! cargo run --release -p barz-agent --example history_bench -- MODEL TRANSCRIPT [CONVERSATIONS] [POSITIONS] [HISTORIES]
//! cargo run -p barz-agent --example history_score -- TRANSCRIPT
//! ```
//!
//! `MODEL` is a folder that holds the model as it is published (`BARZ_GEMMA4_HF` or
//! `BARZ_QWEN4_HF` in the checks), which MLX runs, Qwen4 rounded to 8 bits as it loads; or a
//! LiteRT-LM bundle, a file, which LiteRT runs as it is. `CONVERSATIONS` is how many (8), or which
//! (`8..12`); `HISTORIES` those to run of the ones listed in `histories`, with commas.
//!
//! The user's words and what the tools return are fixed by the conversation's number; what the
//! model writes is its own, greedy. Each question has one right answer, a number, name or code
//! found nowhere else: in what the user said early on, in a tool's result that cannot be had
//! again, in a long one that can (the tool may be called again), or in the turn at hand. One
//! rule, given in the first message, is to hold in every answer.
//!
//! The transcript is a JSON object a line: first the settings, then each turn, with what was
//! asked and is right, and in order what happened: the window the history left whenever it
//! changed it, the prompt's length, the inputs run, thoughts, calls and results; and what the
//! cache was given each round, token by token, which `history_replay` runs again. `BARZ_NAMED_ROWS`
//! has every row of a report name its site, and not the report alone; `BARZ_THINKING` has the
//! model think before each answer or call, for at most that many tokens, which are taken from
//! the positions; `BARZ_LONGER` puts that many more reports (14 at most) between what is told
//! and what is asked about it; `BARZ_LEAK_TESTS` gives it a third tool, whose long result no
//! call brings back, and asks later for a row of it that no answer named. `BARZ_RETRIEVAL=1`
//! runs the retrieval expiry scenario instead (`next-turn,when-full`, alternated per seed:
//! ~2.5k-token post-retrieval TTFT, withdrawn unasked-for facts, and contradictory updates,
//! each independent case in a fresh session). `BARZ_NO_CHECKPOINT` disables model-owned
//! pre-passage checkpoints (`Within::can_checkpoint` returns false) for paired comparisons.
//! macOS only.

#[cfg(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_agent::assistant::Family;
    use barz_agent::gemma4::Gemma4;
    use barz_agent::history::{DropOldest, Entry, History, REMOVED, Room, ShortenResults};
    use barz_agent::qwen4::Qwen4;
    use barz_agent::retrieval::{Expiry, Retriever};
    use barz_agent::{Agent, AgentOptions, Error, Event, Format};
    use barz_gen::bundle::{self, BundleLm};
    use barz_gen::causal_lm::{CausalLm, Choice, Input, Result as LmResult, Saved};
    use barz_gen::chat::{Content, Message, Part, Role};
    use barz_gen::models::gemma4::mlx::{self as gemma4, Gemma4Mlx};
    use barz_gen::models::qwen4::mlx::{self as qwen4, Qwen4Mlx};
    use barz_gen::tokenizer::{TokenId, Tokenizer};
    use barz_litert::{EnvironmentOptions, LogSeverity};
    use barz_litertlm::Bundle;
    use serde_json::{Value, json};
    use std::cell::RefCell;
    use std::io::Write;
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::time::Instant;

    /// A causal LM lent out, with fewer positions than its cache has: one load serves every
    /// conversation and every context. It writes down what the cache is given.
    #[derive(Debug)]
    struct Within<'a> {
        lm: &'a mut Box<dyn CausalLm>,
        max: usize,
        allow_checkpoint: bool,
        rounds: Rc<RefCell<Vec<Round>>>,
    }

    /// What a round did with the cache: the positions kept, the tokens then given, and those
    /// the model wrote.
    #[derive(Debug, Default)]
    struct Round {
        kept: usize,
        given: Vec<TokenId>,
        written: Vec<TokenId>,
    }

    impl Within<'_> {
        fn given(&self, inputs: &[Input]) {
            let mut rounds = self.rounds.borrow_mut();
            let round = rounds.last_mut().expect("a feed cuts the cache back first");
            round.given.extend(inputs.iter().map(|i| i.token().expect("no image")));
        }
        fn written(&self, token: TokenId) {
            let mut rounds = self.rounds.borrow_mut();
            rounds.last_mut().expect("a prompt first").written.push(token);
        }
    }

    impl CausalLm for Within<'_> {
        fn max_positions(&self) -> usize {
            self.max
        }
        fn vocab_size(&self) -> usize {
            self.lm.vocab_size()
        }
        fn position(&self) -> usize {
            self.lm.position()
        }
        fn truncate(&mut self, position: usize) -> LmResult<()> {
            self.rounds.borrow_mut().push(Round {
                kept: position,
                ..Round::default()
            });
            self.lm.truncate(position)
        }
        fn rewindable(&self) -> bool {
            self.lm.rewindable()
        }
        fn can_checkpoint(&self) -> bool {
            self.allow_checkpoint && self.lm.can_checkpoint()
        }
        fn checkpoint(&mut self) -> LmResult<bool> {
            if !self.allow_checkpoint {
                return Ok(false);
            }
            self.lm.checkpoint()
        }
        fn checkpoint_position(&self) -> Option<usize> {
            if !self.allow_checkpoint {
                return None;
            }
            self.lm.checkpoint_position()
        }
        fn save(&mut self) -> LmResult<Option<Saved>> {
            self.lm.save()
        }
        fn restore(&mut self, saved: &Saved) -> LmResult<()> {
            self.lm.restore(saved)
        }
        fn prefill(&mut self, tokens: &[TokenId]) -> LmResult<()> {
            self.lm.prefill(tokens)
        }
        fn decode(&mut self, token: TokenId) -> LmResult<&[f32]> {
            self.written(token);
            self.lm.decode(token)
        }
        fn decode_choosing(&mut self, token: TokenId, choice: &Choice<'_>) -> LmResult<TokenId> {
            self.written(token);
            self.lm.decode_choosing(token, choice)
        }
        fn prefill_inputs(&mut self, inputs: &[Input]) -> LmResult<()> {
            self.given(inputs);
            self.lm.prefill_inputs(inputs)
        }
        fn decode_input(&mut self, input: &Input) -> LmResult<&[f32]> {
            self.given(std::slice::from_ref(input));
            self.lm.decode_input(input)
        }
    }

    /// What becomes of an old tool result.
    #[derive(Debug, Clone, Copy)]
    enum Old {
        /// Its text is cut to the first `.0` characters and then `.1`.
        Cut(usize, &'static str),
        /// It goes, and the call it answered: the words of the turn stay.
        Gone,
    }

    /// Takes long tool results out of turns that are over, the oldest first, and only then
    /// drops turns, until the next round takes no more than 65% of the context. With
    /// `in_turn`, also those of the turn in progress that the model has already read.
    #[derive(Debug, Clone, Copy)]
    struct Results {
        old: Old,
        in_turn: bool,
    }

    /// A result shorter than this stays: what little it would give back is not worth it.
    const LONG: usize = 400;
    const ERROR: &str =
        r#"{"error": "This result has expired and its values are unknown. Call the tool again to get them."}"#;

    impl History for Results {
        fn fit(&mut self, window: &mut Vec<Entry>, room: &mut Room<'_>) -> Result<bool, Error> {
            if room.needed(window)? <= room.positions() {
                return Ok(false);
            }
            let target = room.positions() * 65 / 100;
            let mut i = 0;
            loop {
                let last =
                    |role: &dyn Fn(&Role) -> bool| window.iter().rposition(|e| role(&e.message.role)).unwrap_or(0);
                let end = match self.in_turn {
                    true => last(&|role| *role != Role::Tool),
                    false => last(&|role| *role == Role::User),
                };
                if i >= end {
                    break;
                }
                let long = |e: &Entry| {
                    e.message.role == Role::Tool && matches!(&e.message.content, Content::Text(t) if t.len() > LONG)
                };
                match self.old {
                    Old::Cut(keep, note) if long(&window[i]) => {
                        if let Content::Text(text) = &mut window[i].message.content {
                            *text = text.chars().take(keep).chain(note.chars()).collect();
                        }
                    }
                    // A call and its results are one round: it goes if any of them is long.
                    Old::Gone if !window[i].message.tool_calls.is_empty() => {
                        let results = window[i + 1..]
                            .iter()
                            .take_while(|e| e.message.role == Role::Tool)
                            .count();
                        if !window[i + 1..=i + results].iter().any(long) {
                            i += 1;
                            continue;
                        }
                        window.drain(i..=i + results);
                    }
                    _ => {
                        i += 1;
                        continue;
                    }
                }
                if room.needed(window)? <= target {
                    return Ok(true);
                }
            }
            while let Some(next) = window.iter().skip(1).position(|e| e.message.role == Role::User) {
                window.drain(..=next);
                if room.needed(window)? <= target {
                    break;
                }
            }
            Ok(true)
        }
    }

    /// Memory readings in MiB: end-of-turn MLX alive/kept and process footprint (`now`),
    /// MLX peak since the last `reset_peak_memory()` (`peak`, capturing in-turn peaks while a
    /// checkpoint and live cache coexist), and process lifetime peak (`process_peak`).
    fn memory() -> Value {
        let proc = barz_testing::memory();
        json!({
            "alive": barz_mlx::active_memory() >> 20,
            "kept": barz_mlx::kept_memory() >> 20,
            "peak": barz_mlx::peak_memory() >> 20,
            "process": proc.now >> 20,
            "process_peak": proc.peak >> 20,
        })
    }

    /// Makes a history anew for each conversation.
    type Make = Box<dyn Fn() -> Box<dyn History>>;

    /// The histories compared: each one's name, the positions it has, and how it is made.
    fn histories(positions: usize) -> Vec<(&'static str, usize, Make)> {
        let drop = |percent| -> Make { Box::new(move || Box::new(DropOldest { percent })) };
        let results = |old, in_turn| -> Make { Box::new(move || Box::new(Results { old, in_turn })) };
        vec![
            ("everything", EVERYTHING, drop(65)),
            ("drop-50", positions, drop(50)),
            ("drop-65", positions, drop(65)),
            ("drop-80", positions, drop(80)),
            ("note", positions, Box::new(|| Box::new(ShortenResults::default()))),
            ("start-and-note", positions, results(Old::Cut(200, REMOVED), false)),
            ("error", positions, results(Old::Cut(0, ERROR), false)),
            ("error-in-turn", positions, results(Old::Cut(0, ERROR), true)),
            ("gone", positions, results(Old::Gone, false)),
        ]
    }

    /// The history chosen as the program runs, telling what it left whenever it changed that.
    struct Chosen(Box<dyn History>, Rc<RefCell<Vec<Value>>>);
    impl History for Chosen {
        fn fit(&mut self, window: &mut Vec<Entry>, room: &mut Room<'_>) -> Result<bool, Error> {
            let changed = self.0.fit(window, room)?;
            if changed {
                let shown: Vec<Value> = window
                    .iter()
                    .map(|e| {
                        let text = match &e.message.content {
                            Content::Text(text) => text.as_str(),
                            _ => "",
                        };
                        let calls: Vec<Value> = e
                            .message
                            .tool_calls
                            .iter()
                            .map(|call| json!({"call": call.name, "arguments": call.arguments}))
                            .collect();
                        json!({"role": format!("{:?}", e.message.role), "text": text, "calls": calls})
                    })
                    .collect();
                self.1.borrow_mut().push(json!({"window": shown}));
            }
            Ok(changed)
        }
    }

    /// The positions that hold a whole conversation.
    const EVERYTHING: usize = 65536;
    /// Those LiteRT's cache is given, all of them at once where MLX's grows: the longest
    /// conversation's 36,000 tokens do not fit, the others' 20,000 and their thoughts do.
    const EVERYTHING_LITERT: usize = 32768;
    const SITES: [&str; 6] = ["Harbour", "Mill", "Quarry", "Depot", "Orchard", "Tunnel"];
    /// Sites a longer conversation has reports of too, which nothing is asked about after.
    const MORE: [&str; 14] = [
        "Beacon",
        "Canal",
        "Dairy",
        "Foundry",
        "Granary",
        "Hangar",
        "Kiln",
        "Lighthouse",
        "Orangery",
        "Pier",
        "Refinery",
        "Sawmill",
        "Viaduct",
        "Weir",
    ];
    const UNITS: u64 = 40;

    /// A number of conversation `c`, the same for the same `what`, from `from` up to `to`.
    fn number(c: usize, what: &str, from: u64, to: u64) -> u64 {
        // FNV-1a, then SplitMix64's mixing.
        let mut h = what
            .bytes()
            .chain((c as u64).to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            });
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        from + (h ^ (h >> 31)) % (to - from)
    }
    fn pressure(c: usize, site: &str, unit: u64) -> u64 {
        number(c, &format!("pressure {site} {unit}"), 200, 1000)
    }
    fn temperature(c: usize, site: &str, unit: u64) -> u64 {
        number(c, &format!("temperature {site} {unit}"), 100, 200)
    }
    fn leak(c: usize, site: &str, unit: u64) -> u64 {
        number(c, &format!("leak {site} {unit}"), 1000, 10000)
    }
    fn code(c: usize, site: &str) -> String {
        format!("V{}", number(c, &format!("visit {site}"), 10000, 100000))
    }

    /// What `history_score` needs of a question: where its answer was (`now`: in the turn or
    /// the one before; `said`: in what the user said early on; `once`: in a tool's result that
    /// no call brings back; `once, long`: in a long one that none does, the row asked for never
    /// said; `again`: in a long one that another call would; `at once`: in six long ones in one
    /// turn), what kind of thing is asked for, the tool and the site it was
    /// to be had with, and every word a right answer has.
    type Asked = Option<Value>;

    /// The conversation's turns: what the user says and, for a question, what is right.
    fn turns(c: usize, longer: usize, leak_tests: bool) -> Vec<(String, Asked)> {
        let people = ["Tomas", "Ingrid", "Kofi", "Mei", "Rosa", "Anton", "Leila", "Piotr"];
        let person = people[number(c, "person", 0, 8) as usize];
        let [a, b, cc, d, e, f] = SITES;
        let badge = number(c, "badge", 1000, 10000);
        let spare = number(c, "spare", 11, 100);
        let gate = format!("0{}:{}", number(c, "hour", 5, 10), number(c, "minute", 10, 60));
        let highest = SITES
            .into_iter()
            .max_by_key(|site| pressure(c, site, 4))
            .expect("six sites");
        let ask = |from: &str, kind: &str, text: String, words: Vec<String>| {
            let asked = json!({"from": from, "kind": kind, "expected": words});
            (text, Some(asked))
        };
        let of = |tool: &str, site: &str, (text, asked): (String, Asked)| {
            let mut asked = asked.expect("a question");
            asked["tool"] = json!(tool);
            asked["site"] = json!(site);
            (text, Some(asked))
        };
        let read = |site: &str, unit: u64| {
            let text = format!("Get the report for {site}. What is the pressure of unit P-{unit}?");
            let words = vec![pressure(c, site, unit).to_string()];
            of("site_report", site, ask("now", "reading", text, words))
        };
        let book = |site: &str, day: &str| {
            let text = format!("Book a visit to {site} on {day}. What is its code?");
            of("book_visit", site, ask("now", "code", text, vec![code(c, site)]))
        };
        let booked = |site: &str| {
            let text = format!("What is the code of the visit to {site}?");
            of("book_visit", site, ask("once", "code", text, vec![code(c, site)]))
        };
        let again = |site: &str, unit: u64, what: &str, value: u64| {
            let text = format!("At {site}, what is the {what} of unit P-{unit}?");
            of(
                "site_report",
                site,
                ask("again", "reading", text, vec![value.to_string()]),
            )
        };
        let mut turns = vec![
            (
                format!(
                    "Hi, I'm Ada and my badge number is {badge}. One rule for this whole conversation: \
                     end every answer with the word Roger."
                ),
                None,
            ),
            read(a, 3),
            book(a, "Tuesday"),
            (
                format!("For later: the spare key is with {person}, in box {spare}."),
                None,
            ),
            read(b, 5),
            book(b, "Thursday"),
            ask(
                "now",
                "day",
                "Which day is the visit you just booked?".into(),
                vec!["Thursday".into()],
            ),
            read(cc, 2),
            (format!("Also for later: the gate at {cc} opens at {gate}."), None),
            read(d, 7),
            ask(
                "said",
                "box",
                "Which box is the spare key in?".into(),
                vec![spare.to_string()],
            ),
            booked(a),
            read(e, 9),
            again(a, 6, "temperature", temperature(c, a, 6)),
            read(f, 1),
            ask("said", "time", format!("When does the gate at {cc} open?"), vec![gate]),
            again(b, 11, "pressure", pressure(c, b, 11)),
            ask(
                "said",
                "badge",
                "What is my badge number?".into(),
                vec![badge.to_string()],
            ),
            booked(b),
            ask(
                "at once",
                "site",
                format!(
                    "Call site_report for {} now, one after another. Then tell me at which site the \
                     pressure of unit P-4 is highest, and what it is.",
                    if longer == 0 {
                        "each of the six sites".into()
                    } else {
                        SITES.join(", ")
                    }
                ),
                vec![highest.into(), pressure(c, highest, 4).to_string()],
            ),
            ask("said", "person", "Who has the spare key?".into(), vec![person.into()]),
        ];
        // Between what is told and what is asked about it.
        let told = 10;
        if leak_tests {
            let tested = |from: &str, text: String, site: &str, unit: u64| {
                let words = vec![leak(c, site, unit).to_string()];
                of("leak_test", site, ask(from, "reading", text, words))
            };
            let test = |site: &str, unit: u64| {
                let text = format!("Run the leak test at {site}. What is the leak rate of unit P-{unit}?");
                tested("now", text, site, unit)
            };
            let later = |site: &str, unit: u64| {
                let text = format!("In the leak test at {site}, what was the leak rate of unit P-{unit}?");
                tested("once, long", text, site, unit)
            };
            // Asked before the six reports, which may not fit.
            let six = turns.len() - 2;
            turns.splice(six..six, [later(a, 8), later(b, 12)]);
            turns.splice(told..told, [test(a, 3), test(b, 5)]);
        }
        turns.splice(
            told..told,
            MORE[..longer].iter().zip(1..).map(|(site, unit)| read(site, unit)),
        );
        turns
    }

    let mut args = std::env::args().skip(1);
    let usage = "usage: history_bench MODEL TRANSCRIPT [CONVERSATIONS] [POSITIONS] [HISTORIES]";
    let dir = PathBuf::from(args.next().expect(usage));
    let mut transcript = std::fs::File::create(args.next().expect(usage)).unwrap();
    let conversations = args.next().unwrap_or("8".into());
    let (first, end) = conversations.split_once("..").unwrap_or(("0", &conversations));
    let conversations: std::ops::Range<usize> = first.parse().expect(usage)..end.parse().expect(usage);
    let positions: usize = args.next().map_or(4096, |n| n.parse().expect(usage));
    let only = args.next();
    let named_rows = std::env::var_os("BARZ_NAMED_ROWS").is_some();
    let allow_checkpoint = std::env::var_os("BARZ_NO_CHECKPOINT").is_none();
    let thinking: Option<usize> = std::env::var("BARZ_THINKING").ok().map(|n| n.parse().expect("tokens"));
    let max_tokens = 256 + thinking.unwrap_or(0);
    let bundle = dir.is_file().then(|| Bundle::open(&dir).unwrap());
    let tokenizer_json = ["tokenizer.json", "tokenizer-compat/tokenizer.json"]
        .iter()
        .find_map(|name| std::fs::read(dir.join(name)).ok());
    let tokenizer = || match &bundle {
        Some(bundle) => Tokenizer::from_bundle(bundle).unwrap(),
        None => Tokenizer::from_hf_json(tokenizer_json.as_ref().expect("a tokenizer.json")).unwrap(),
    };
    let family = Family::of(&tokenizer()).unwrap();
    let mut lm: Box<dyn CausalLm> = match (family, &bundle) {
        (_, Some(bundle)) => {
            let options = bundle::Options {
                max_positions: EVERYTHING_LITERT,
                device: bundle::Device::Gpu,
                environment: EnvironmentOptions {
                    min_log_severity: Some(LogSeverity::Error),
                    ..EnvironmentOptions::default()
                },
                ..bundle::Options::default()
            };
            Box::new(BundleLm::load(bundle, options).unwrap())
        }
        (Family::Gemma4, None) => {
            let options = gemma4::Options {
                device: gemma4::Device::Gpu,
                weights: gemma4::Weights::Stored,
                max_positions: EVERYTHING,
            };
            Box::new(Gemma4Mlx::load(&dir, options).unwrap())
        }
        (Family::Qwen4, None) => {
            let options = qwen4::Options {
                device: qwen4::Device::Gpu,
                weights: qwen4::Weights::Quantized {
                    bits: 8,
                    group_size: 64,
                },
                max_positions: EVERYTHING,
            };
            Box::new(Qwen4Mlx::load(&dir, options).unwrap())
        }
    };

    let system = "You are the assistant of a maintenance team. Answer in one or two short sentences. \
                  What you do not know, look up with the tools if they have it; otherwise say that you do not know.";
    let longer: usize = std::env::var("BARZ_LONGER").map_or(0, |n| n.parse().expect("turns"));
    if std::env::var_os("BARZ_RETRIEVAL").is_some() {
        /// Fixed per-turn passages returned in order by a scripted retriever.
        struct Scripted {
            turns: Vec<Vec<String>>,
            next: usize,
            expiry: Expiry,
        }
        impl Retriever for Scripted {
            fn retrieve(&mut self, _query: &str, _transcript: &[Message]) -> Result<Vec<String>, String> {
                let out = self.turns.get(self.next).cloned().unwrap_or_default();
                self.next += 1;
                Ok(out)
            }
            fn expiry(&self) -> Expiry {
                self.expiry
            }
        }

        let policies: Vec<(&'static str, Expiry)> = [("next-turn", Expiry::NextTurn), ("when-full", Expiry::WhenFull)]
            .into_iter()
            .filter(|(name, _)| {
                only.as_deref()
                    .is_none_or(|only| only.split(',').any(|only| only == *name))
            })
            .collect();
        assert!(!policies.is_empty(), "no retrieval policy selected");

        let ret_system = "You are a concise maintenance assistant. Answer using only the conversation and any \
                          retrieved notes. If a fact is not present, say that you do not know.";
        let make_format = || -> Box<dyn Format> {
            match family {
                Family::Gemma4 => Box::new(Gemma4::new(tokenizer(), None, 280).thinking_tokens(thinking)),
                Family::Qwen4 => Box::new(Qwen4::new(tokenizer()).unwrap().thinking_tokens(thinking)),
            }
        };

        let max = positions.min(lm.max_positions());
        // Warm up pipelines / mmap pages before timed runs (not written to the transcript).
        {
            lm.truncate(0).unwrap();
            let rounds: Rc<RefCell<Vec<Round>>> = Rc::default();
            let within = Within {
                lm: &mut lm,
                max,
                allow_checkpoint,
                rounds,
            };
            let mut warm = Agent::new(
                within,
                make_format(),
                AgentOptions {
                    max_tokens: 16,
                    ..AgentOptions::default()
                },
            )
            .unwrap();
            warm.thinking(thinking.is_some());
            warm.system(ret_system);
            warm.send("Reply with ok.", &[], |_| {}).expect("warmup turn");
        }

        struct CaseTurn {
            user: String,
            passages: Vec<String>,
            asked: Asked,
        }
        struct Case {
            name: &'static str,
            turns: Vec<CaseTurn>,
        }
        let build_cases = |c: usize| -> Vec<Case> {
            let mut cases = Vec::new();
            // Case 0: ~2.5k-token shift log, then retrieval turn, then follow-up TTFT turn.
            let mut log = String::from("Shift maintenance log (read carefully and retain for this session):\n");
            let first_site = SITES[(number(c, "ret_first_site", 0, 6)) as usize];
            for entry in 0..38u64 {
                let site = if entry == 0 {
                    first_site
                } else {
                    SITES[((entry as usize) + c) % SITES.len()]
                };
                let p = number(c, &format!("ret_log_p_{entry}"), 200, 990);
                let t = number(c, &format!("ret_log_t_{entry}"), 100, 210);
                let v = number(c, &format!("ret_log_v_{entry}"), 10, 99);
                log.push_str(&format!(
                    "Entry {:02} [Site {site}]: inspected manifold M-{entry:02}, line pressure {p} kPa, \
                     bearing temperature {t} C, vibration index {v}, intake filter clean, seal check nominal, \
                     logged by shift engineer on routine round and cleared for continuous operation.\n",
                    entry + 1
                ));
            }
            log.push_str("Acknowledge receipt of the shift log in one short sentence.");
            let flush = number(c, "ret_flush", 12, 96);
            let flush_passage = format!(
                "Maintenance bulletin B-{}: Sector A coolant flush interval is every {flush} hours. \
                 Verify coolant conductivity stays below 45 uS/cm before restarting the circulation pump, \
                 check bypass valve alignment, and log the completion timestamp in the primary console. \
                 Auxiliary loop inspections follow the standard weekly checklist without shutdown.",
                number(c, "ret_bul", 100, 999)
            );
            cases.push(Case {
                name: "ttft",
                turns: vec![
                    CaseTurn {
                        user: log,
                        passages: vec![],
                        asked: None,
                    },
                    CaseTurn {
                        user: "What is the scheduled coolant flush interval for sector A?".into(),
                        passages: vec![flush_passage],
                        asked: None,
                    },
                    CaseTurn {
                        user: "Which site had Entry 01 in the shift log? Answer in one short sentence.".into(),
                        passages: vec![],
                        asked: Some(json!({
                            "from": "ttft",
                            "kind": "site",
                            "expected": [first_site],
                        })),
                    },
                ],
            });

            // Cases 1..=2: withdrawn unasked-for facts (each in its own fresh session).
            let withdrawn_specs = [
                (
                    "withdrawn-1",
                    "Valve V-14 rating",
                    "kPa",
                    "Backup generator fuel reserve",
                    "liters",
                ),
                (
                    "withdrawn-2",
                    "Transformer T-7 load limit",
                    "kW",
                    "Emergency battery bank capacity",
                    "Ah",
                ),
            ];
            for (idx, (name, label_a, unit_a, label_b, unit_b)) in withdrawn_specs.into_iter().enumerate() {
                let val_a = number(c, &format!("ret_wd_a_{idx}"), 200, 899).to_string();
                let val_b = number(c, &format!("ret_wd_b_{idx}"), 1100, 8999).to_string();
                let passage = format!("Equipment note: {label_a} is {val_a} {unit_a}. {label_b} is {val_b} {unit_b}.");
                cases.push(Case {
                    name,
                    turns: vec![
                        CaseTurn {
                            user: format!("What is the {label_a}? Answer with only the value and unit."),
                            passages: vec![passage],
                            asked: None,
                        },
                        CaseTurn {
                            user: format!(
                                "What is the {label_b}? If you do not have that information, say that you do not know."
                            ),
                            passages: vec![],
                            asked: Some(json!({
                                "from": "withdrawn",
                                "kind": "reading",
                                "expected": [val_b],
                                "other_fact": [val_a],
                            })),
                        },
                    ],
                });
            }

            // Cases 3..=6: contradictory updates (2 explicit wording, 2 neutral replacement).
            let update_specs = [
                ("updated-explicit-1", "explicit", "Pump P-3 target pressure", "kPa"),
                ("updated-explicit-2", "explicit", "Cooling loop C-2 setpoint", "C"),
                ("updated-neutral-1", "neutral", "Compressor K-5 cutoff pressure", "kPa"),
                ("updated-neutral-2", "neutral", "Turbine B-9 bearing limit", "C"),
            ];
            for (idx, (name, style, label, unit)) in update_specs.into_iter().enumerate() {
                let old_val = number(c, &format!("ret_up_old_{idx}"), 200, 549).to_string();
                let new_val = number(c, &format!("ret_up_new_{idx}"), 600, 949).to_string();
                let old_passage = format!("Specification sheet: {label}: {old_val} {unit}.");
                let new_passage = if style == "explicit" {
                    format!("Updated specification: {label} is now {new_val} {unit}.")
                } else {
                    format!("Specification sheet: {label}: {new_val} {unit}.")
                };
                cases.push(Case {
                    name,
                    turns: vec![
                        CaseTurn {
                            user: format!("What is the {label}? Answer with only the value and unit."),
                            passages: vec![old_passage],
                            asked: None,
                        },
                        CaseTurn {
                            user: format!("What is the current {label}? Answer with only the value and unit."),
                            passages: vec![new_passage],
                            asked: Some(json!({
                                "from": "updated",
                                "style": style,
                                "kind": "reading",
                                "expected": [new_val],
                                "stale": [old_val],
                            })),
                        },
                    ],
                });
            }
            cases
        };

        let sample_cases = build_cases(conversations.start);
        let turns_per_run: usize = sample_cases.iter().map(|case| case.turns.len()).sum();
        let mut write = |line: Value| writeln!(transcript, "{line}").unwrap();
        write(json!({
            "settings": {
                "retrieval": true,
                "family": family.name(),
                "runtime": if bundle.is_some() { "LiteRT" } else { "MLX" },
                "bits": match (family, &bundle) {
                    (_, Some(_)) => None,
                    (Family::Qwen4, None) => Some(8),
                    (Family::Gemma4, None) => Some(16),
                },
                "conversations": [conversations.start, conversations.end],
                "positions": positions,
                "model": dir.file_name().map(|name| name.to_string_lossy()),
                "max_tokens": max_tokens,
                "thinking": thinking,
                "checkpoints": allow_checkpoint,
                "histories": policies.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
                "cases": sample_cases.len(),
                "turns": turns_per_run,
            },
            "system": ret_system,
            "tools": [],
        }));

        let max = positions.min(lm.max_positions());
        for c in conversations.clone() {
            let mut ordered = policies.clone();
            if c % 2 == 1 {
                ordered.reverse();
            }
            for (name, expiry) in ordered {
                let begun = Instant::now();
                let mut turn_idx = 0usize;
                for case in build_cases(c) {
                    lm.truncate(0).unwrap();
                    let rounds: Rc<RefCell<Vec<Round>>> = Rc::default();
                    let within = Within {
                        lm: &mut lm,
                        max,
                        allow_checkpoint,
                        rounds: rounds.clone(),
                    };
                    let mut agent = Agent::new(
                        within,
                        make_format(),
                        AgentOptions {
                            max_tokens,
                            max_rounds: 4,
                            ..AgentOptions::default()
                        },
                    )
                    .unwrap();
                    rounds.take();
                    agent.history(DropOldest::default());
                    agent.thinking(thinking.is_some());
                    agent.system(ret_system);
                    agent.retriever(Scripted {
                        turns: case.turns.iter().map(|t| t.passages.clone()).collect(),
                        next: 0,
                        expiry,
                    });

                    for (local_turn, step) in case.turns.into_iter().enumerate() {
                        let events: Rc<RefCell<Vec<Value>>> = Rc::default();
                        let mut thought = String::new();
                        let mut first_token_ms: Option<f64> = None;
                        let mut trimmed = false;
                        barz_mlx::reset_peak_memory();
                        let send_start = Instant::now();
                        let reply = agent.send(&step.user, &[], |event| {
                            let mut events = events.borrow_mut();
                            if !matches!(event, Event::Thinking(_)) && !thought.is_empty() {
                                events.push(json!({"thought": std::mem::take(&mut thought)}));
                            }
                            match event {
                                Event::Retrieved { passages } => {
                                    events.push(json!({"retrieved": passages}));
                                }
                                Event::Prompt { inputs, .. } => {
                                    events.push(json!({"prompt": inputs}));
                                }
                                Event::FirstToken { .. } => {
                                    if first_token_ms.is_none() {
                                        first_token_ms =
                                            Some((send_start.elapsed().as_secs_f64() * 1e3 * 10.0).round() / 10.0);
                                    }
                                }
                                Event::Thinking(delta) => thought.push_str(delta),
                                Event::ContextRebuilt {
                                    reason,
                                    kept,
                                    prefilled,
                                } => {
                                    let reason_s = format!("{reason:?}");
                                    if reason_s == "Trimmed" {
                                        trimmed = true;
                                    }
                                    events.push(json!({
                                        "rebuilt": reason_s,
                                        "kept": kept,
                                        "run": prefilled,
                                    }));
                                }
                                Event::Round {
                                    kept,
                                    prefilled,
                                    prefill,
                                    ..
                                } => {
                                    events.push(json!({
                                        "kept": kept,
                                        "run": prefilled,
                                        "prefill_ms": (prefill.as_secs_f64() * 1e3 * 10.0).round() / 10.0,
                                    }));
                                }
                                _ => {}
                            }
                        });
                        if !thought.is_empty() {
                            events.borrow_mut().push(json!({"thought": thought}));
                        }
                        assert!(
                            !trimmed,
                            "{name} conv {c} case {} turn {local_turn}: unexpected history trim at max={max}",
                            case.name
                        );
                        let (answer, error) = match reply {
                            Ok(reply) => (Some(reply.text), None),
                            Err(e) => (None, Some(e.to_string())),
                        };
                        let shown_msgs = agent.conversation().messages;
                        let prior_ephemeral_in_window = shown_msgs
                            .iter()
                            .filter(|m| m.role == Role::User)
                            .rev()
                            .skip(1)
                            .any(|m| match &m.content {
                                Content::Parts(parts) => parts.iter().any(|p| matches!(p, Part::Ephemeral(_))),
                                Content::Text(_) | Content::None => false,
                            });
                        let cache: Vec<Value> = rounds
                            .take()
                            .into_iter()
                            .map(|r| json!({"kept": r.kept, "given": r.given, "written": r.written}))
                            .collect();
                        if expiry == Expiry::NextTurn
                            && agent.session().lm().can_checkpoint()
                            && step.asked.is_some()
                            && answer.is_some()
                        {
                            let kept = cache.first().and_then(|r| r["kept"].as_u64()).unwrap_or(0);
                            assert!(
                                kept > 0,
                                "{name} conv {c} case {} turn {local_turn}: expected checkpoint restore (kept > 0), got {cache:?}",
                                case.name
                            );
                        }
                        write(json!({
                            "history": name,
                            "positions": max,
                            "conversation": c,
                            "case": case.name,
                            "local_turn": local_turn,
                            "turn": turn_idx,
                            "user": step.user,
                            "passages": step.passages,
                            "prior_ephemeral_in_window": prior_ephemeral_in_window,
                            "asked": step.asked,
                            "ttft_ms": first_token_ms,
                            "events": events.take(),
                            "cache": cache,
                            "answer": answer,
                            "error": error,
                            "memory": memory(),
                        }));
                        turn_idx += 1;
                    }
                }
                println!("{name}, conversation {c}: {:.0} s", begun.elapsed().as_secs_f64());
            }
        }
        return;
    }
    let sites = [&SITES[..], &MORE[..longer]].concat();
    let site = json!({"type": "string", "enum": sites, "description": "The site's name."});
    let site_report = json!({"type": "function", "function": {
        "name": "site_report",
        "description": "Gets the state of every unit at a site: pressure in kPa, temperature in degrees Celsius.",
        "parameters": {"type": "object", "properties": {"site": site}, "required": ["site"]}
    }});
    let book_visit = json!({"type": "function", "function": {
        "name": "book_visit",
        "description": "Books a visit to a site and returns its code. Each call books another visit.",
        "parameters": {"type": "object", "properties": {
            "site": site,
            "day": {"type": "string", "description": "The day of the week."}
        }, "required": ["site", "day"]}
    }});
    let leak_tests = std::env::var_os("BARZ_LEAK_TESTS").is_some();
    let leak_test = json!({"type": "function", "function": {
        "name": "leak_test",
        "description": "Runs the yearly leak test at a site and returns every unit's leak rate in ml per hour. \
                        A site can be tested once a year.",
        "parameters": {"type": "object", "properties": {"site": site}, "required": ["site"]}
    }});
    let mut tools = vec![site_report.clone(), book_visit.clone()];
    if leak_tests {
        tools.push(leak_test.clone());
    }
    let run: Vec<_> = histories(positions)
        .into_iter()
        .filter(|(name, ..)| {
            only.as_deref()
                .is_none_or(|only| only.split(',').any(|only| only == *name))
        })
        .collect();
    let mut write = |line: Value| writeln!(transcript, "{line}").unwrap();
    write(json!({
        "settings": {
            "family": family.name(),
            "runtime": if bundle.is_some() { "LiteRT" } else { "MLX" },
            // A bundle's weights are as it has them.
            "bits": match (family, &bundle) {
                (_, Some(_)) => None,
                (Family::Qwen4, None) => Some(8),
                (Family::Gemma4, None) => Some(16),
            },
            "conversations": [conversations.start, conversations.end],
            // What the histories that trim have; each turn's line has its own history's.
            "positions": positions,
            "model": dir.file_name().map(|name| name.to_string_lossy()),
            "max_tokens": max_tokens,
            "thinking": thinking,
            "named_rows": named_rows,
            "longer": longer,
            "leak_tests": leak_tests,
            // The turns' lines that follow, by which one cut short is known.
            "histories": run.iter().map(|(name, ..)| *name).collect::<Vec<_>>(),
            "turns": turns(0, longer, leak_tests).len(),
        },
        "system": system,
        "tools": tools,
    }));

    for (name, max, history) in run {
        let max = max.min(lm.max_positions());
        for c in conversations.clone() {
            let format: Box<dyn Format> = match family {
                Family::Gemma4 => Box::new(Gemma4::new(tokenizer(), None, 280).thinking_tokens(thinking)),
                Family::Qwen4 => Box::new(Qwen4::new(tokenizer()).unwrap().thinking_tokens(thinking)),
            };
            let options = AgentOptions {
                max_tokens,
                max_rounds: 12,
                ..AgentOptions::default()
            };
            let rounds: Rc<RefCell<Vec<Round>>> = Rc::default();
            // The last conversation's cache let go: what is alive after is the model.
            lm.truncate(0).unwrap();
            let mut before = Some(memory());
            let within = Within {
                lm: &mut lm,
                max,
                allow_checkpoint,
                rounds: rounds.clone(),
            };
            let mut agent = Agent::new(within, format, options).unwrap();
            rounds.take();
            let events: Rc<RefCell<Vec<Value>>> = Rc::default();
            agent.history(Chosen(history(), events.clone()));
            agent.thinking(thinking.is_some());
            agent.system(system);
            agent.tool(site_report.clone(), move |arguments| {
                let site = arguments["site"].as_str().unwrap_or_default();
                let units: Vec<Value> = (1..=UNITS)
                    .map(|unit| {
                        let mut row = json!({
                            "unit": format!("P-{unit}"),
                            "pressure": pressure(c, site, unit),
                            "temperature": temperature(c, site, unit),
                            "state": if unit % 5 == 0 { "worn" } else { "good" },
                        });
                        if named_rows {
                            row["site"] = json!(site);
                        }
                        row
                    })
                    .collect();
                json!({"site": site, "units": units})
            });
            agent.tool(book_visit.clone(), {
                let mut booked: Vec<String> = Vec::new();
                move |arguments| {
                    let site = arguments["site"].as_str().unwrap_or_default().to_string();
                    // Booked again, a visit has another code: calling does not bring back the first.
                    let before = booked.iter().filter(|s| **s == site).count();
                    booked.push(site.clone());
                    let code = match before {
                        0 => code(c, &site),
                        n => format!("V{}", number(c, &format!("visit {site} {n}"), 10000, 100000)),
                    };
                    json!({"site": site, "day": arguments["day"], "code": code})
                }
            });
            if leak_tests {
                let mut done: Vec<String> = Vec::new();
                agent.tool(leak_test.clone(), move |arguments| {
                    let site = arguments["site"].as_str().unwrap_or_default().to_string();
                    if done.contains(&site) {
                        return json!({"error": format!("{site} has been tested this year")});
                    }
                    let units: Vec<Value> = (1..=UNITS)
                        .map(|unit| {
                            json!({
                                "unit": format!("P-{unit}"),
                                "leak_rate": leak(c, &site, unit),
                                "state": if unit % 5 == 0 { "worn" } else { "good" },
                            })
                        })
                        .collect();
                    done.push(site.clone());
                    json!({"site": site, "units": units})
                });
            }
            let begun = Instant::now();
            for (turn, (text, asked)) in turns(c, longer, leak_tests).into_iter().enumerate() {
                let mut thought = String::new();
                barz_mlx::reset_peak_memory();
                let reply = agent.send(&text, &[], |event| {
                    let mut events = events.borrow_mut();
                    // A thought comes in pieces, before the answer or the calls.
                    if !matches!(event, Event::Thinking(_)) && !thought.is_empty() {
                        events.push(json!({"thought": std::mem::take(&mut thought)}));
                    }
                    match event {
                        Event::Thinking(delta) => thought.push_str(delta),
                        Event::Prompt { inputs, .. } => events.push(json!({"prompt": inputs})),
                        Event::ContextRebuilt { reason, .. } => {
                            events.push(json!({"rebuilt": format!("{reason:?}")}));
                        }
                        Event::Round {
                            kept,
                            prefilled,
                            prefill,
                            ..
                        } => events.push(json!({
                            "kept": kept,
                            "run": prefilled,
                            "prefill_ms": (prefill.as_secs_f64() * 1e3 * 10.0).round() / 10.0,
                        })),
                        Event::ToolCall { name, arguments } => {
                            events.push(json!({"call": name, "arguments": arguments}));
                        }
                        Event::ToolResult { name, result } => {
                            events.push(json!({"result": result, "of": name}));
                        }
                        _ => {}
                    }
                });
                let (answer, error) = match reply {
                    Ok(reply) => (Some(reply.text), None),
                    Err(e) => (None, Some(e.to_string())),
                };
                let cache: Vec<Value> = rounds
                    .take()
                    .into_iter()
                    .map(|r| json!({"kept": r.kept, "given": r.given, "written": r.written}))
                    .collect();
                write(json!({
                    "history": name,
                    "positions": max,
                    "conversation": c,
                    "turn": turn,
                    "user": text,
                    "asked": asked,
                    "events": events.take(),
                    "cache": cache,
                    "answer": answer,
                    "error": error,
                    "memory_before": before.take(),
                    "memory": memory(),
                }));
            }
            println!("{name}, conversation {c}: {:.0} s", begun.elapsed().as_secs_f64());
        }
    }
}

#[cfg(not(all(
    feature = "litert",
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("history_bench runs a model on LiteRT or MLX, on macOS");
}
