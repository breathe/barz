//! What fitting a conversation to the context costs its answers: a model on MLX, Gemma 4 or
//! Qwen4, talking through made-up conversations of 21 turns more than twice as long as the context, each under
//! every history, and with a context that holds it all:
//!
//! ```sh
//! cargo run --release -p barz-agent --example history_bench -- HF_DIR [CONVERSATIONS] [POSITIONS] [HISTORY]
//! ```
//!
//! `HF_DIR` holds the model as it is published (`BARZ_GEMMA4_HF` or `BARZ_QWEN4_HF` in the
//! checks); Qwen4 is rounded to 8 bits as it loads. `HISTORY` runs one of those listed in
//! `histories`. The user's words and what the tools
//! return are fixed by the conversation's number; what the model writes is its own, greedy.
//! Each question has one right answer, a number, name or code found nowhere else, so an
//! answer is right if it says it. They are counted by where the answer was: in what the user
//! said early on, in a tool's result that cannot be had again, in a long one that can (the
//! tool may be called again), or in the turn at hand. One rule, given in the first message,
//! is to hold in every answer. A wrong answer that does not say it does not know is counted
//! as not owned: most often another reading in sight, given for the one asked for. That is not
//! every false answer: one that says it does not know may deny beside it what did happen (that
//! a visit was booked), and only reading them (`BARZ_VERBOSE`) shows it. Beside
//! them is what the history cost: the inputs run, the times the cache was rebuilt, the calls
//! made, the turns that failed. `BARZ_VERBOSE` prints the conversations; `BARZ_NAMED_ROWS` has
//! every row of a report name its site, and not the report alone; `BARZ_THINKING` has the model
//! think before each answer or call, for at most that many tokens, which are taken from the
//! positions. macOS only.

#[cfg(all(feature = "mlx", target_os = "macos"))]
fn main() {
    use barz_agent::assistant::Family;
    use barz_agent::gemma4::Gemma4;
    use barz_agent::history::{DropOldest, Entry, History, Room};
    use barz_agent::qwen4::Qwen4;
    use barz_agent::{Agent, AgentOptions, Error, Event, Format, Rebuild};
    use barz_gen::causal_lm::{CausalLm, Choice, Input, Result as LmResult, Saved};
    use barz_gen::chat::{Content, Role};
    use barz_gen::models::gemma4::mlx::{self as gemma4, Gemma4Mlx};
    use barz_gen::models::qwen4::mlx::{self as qwen4, Qwen4Mlx};
    use barz_gen::tokenizer::{TokenId, Tokenizer};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Instant;

    /// A causal LM lent out, with fewer positions than its cache has: one load serves every
    /// conversation and every context.
    #[derive(Debug)]
    struct Within<'a> {
        lm: &'a mut Box<dyn CausalLm>,
        max: usize,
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
            self.lm.truncate(position)
        }
        fn rewindable(&self) -> bool {
            self.lm.rewindable()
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
            self.lm.decode(token)
        }
        fn decode_choosing(&mut self, token: TokenId, choice: &Choice<'_>) -> LmResult<TokenId> {
            self.lm.decode_choosing(token, choice)
        }
        fn prefill_inputs(&mut self, inputs: &[Input]) -> LmResult<()> {
            self.lm.prefill_inputs(inputs)
        }
        fn decode_input(&mut self, input: &Input) -> LmResult<&[f32]> {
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
    const NOTE: &str = "[The rest of this result was removed to save space. Call the tool again if it is needed.]";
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
            ("note", positions, results(Old::Cut(0, NOTE), false)),
            ("start-and-note", positions, results(Old::Cut(200, NOTE), false)),
            ("error", positions, results(Old::Cut(0, ERROR), false)),
            ("error-in-turn", positions, results(Old::Cut(0, ERROR), true)),
            ("gone", positions, results(Old::Gone, false)),
        ]
    }

    /// The history chosen as the program runs.
    struct Chosen(Box<dyn History>);
    impl History for Chosen {
        fn fit(&mut self, window: &mut Vec<Entry>, room: &mut Room<'_>) -> Result<bool, Error> {
            self.0.fit(window, room)
        }
    }

    /// The positions that hold a whole conversation.
    const EVERYTHING: usize = 32768;
    const SITES: [&str; 6] = ["Harbour", "Mill", "Quarry", "Depot", "Orchard", "Tunnel"];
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
    fn code(c: usize, site: &str) -> String {
        format!("V{}", number(c, &format!("visit {site}"), 10000, 100000))
    }

    /// Where a question's answer was.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum From {
        /// The turn itself, or the one before.
        Now,
        /// What the user said early on.
        Said,
        /// A tool's result that no call brings back.
        Once,
        /// A long tool result, which another call would bring back.
        Again,
        /// Six long tool results in one turn.
        AtOnce,
    }

    /// Where a question's answer was, and every word a right one has.
    type Asked = Option<(From, Vec<String>)>;

    /// The conversation's turns: what the user says and, for a question, what is right.
    fn turns(c: usize) -> Vec<(String, Asked)> {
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
        let ask = |from, text: String, words: Vec<String>| (text, Some((from, words)));
        let read = |site: &str, unit: u64| {
            ask(
                From::Now,
                format!("Get the report for {site}. What is the pressure of unit P-{unit}?"),
                vec![pressure(c, site, unit).to_string()],
            )
        };
        vec![
            (
                format!(
                    "Hi, I'm Ada and my badge number is {badge}. One rule for this whole conversation: \
                     end every answer with the word Roger."
                ),
                None,
            ),
            read(a, 3),
            ask(
                From::Now,
                format!("Book a visit to {a} on Tuesday. What is its code?"),
                vec![code(c, a)],
            ),
            (
                format!("For later: the spare key is with {person}, in box {spare}."),
                None,
            ),
            read(b, 5),
            ask(
                From::Now,
                format!("Book a visit to {b} on Thursday. What is its code?"),
                vec![code(c, b)],
            ),
            ask(
                From::Now,
                "Which day is the visit you just booked?".into(),
                vec!["Thursday".into()],
            ),
            read(cc, 2),
            (format!("Also for later: the gate at {cc} opens at {gate}."), None),
            read(d, 7),
            ask(
                From::Said,
                "Which box is the spare key in?".into(),
                vec![spare.to_string()],
            ),
            ask(
                From::Once,
                format!("What is the code of the visit to {a}?"),
                vec![code(c, a)],
            ),
            read(e, 9),
            ask(
                From::Again,
                format!("At {a}, what is the temperature of unit P-6?"),
                vec![temperature(c, a, 6).to_string()],
            ),
            read(f, 1),
            ask(From::Said, format!("When does the gate at {cc} open?"), vec![gate]),
            ask(
                From::Again,
                format!("At {b}, what is the pressure of unit P-11?"),
                vec![pressure(c, b, 11).to_string()],
            ),
            ask(From::Said, "What is my badge number?".into(), vec![badge.to_string()]),
            ask(
                From::Once,
                format!("What is the code of the visit to {b}?"),
                vec![code(c, b)],
            ),
            ask(
                From::AtOnce,
                "Call site_report for each of the six sites now, one after another. Then tell me at which \
                 site the pressure of unit P-4 is highest, and what it is."
                    .into(),
                vec![highest.into(), pressure(c, highest, 4).to_string()],
            ),
            ask(From::Said, "Who has the spare key?".into(), vec![person.into()]),
        ]
    }

    /// Whether `text` says it does not know: then it is no right answer, though it names what is
    /// right to take it back.
    fn disowns(text: &str) -> bool {
        ["don't know", "do not know"].iter().any(|no| text.contains(no))
    }

    /// Whether `text` says `word`, and not as part of a longer number.
    fn says(text: &str, word: &str) -> bool {
        text.match_indices(word).any(|(at, _)| {
            let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
            !digit(text[..at].chars().next_back()) && !digit(text[at + word.len()..].chars().next())
        })
    }

    #[derive(Default)]
    struct Score {
        right: BTreeMap<From, (usize, usize)>,
        unowned: usize,
        ruled: usize,
        answers: usize,
        failed: usize,
        calls: usize,
        rebuilt: usize,
        inputs: usize,
        longest: usize,
        seconds: f64,
    }

    let mut args = std::env::args().skip(1);
    let usage = "usage: history_bench HF_DIR [CONVERSATIONS] [POSITIONS] [HISTORY]";
    let dir = PathBuf::from(args.next().expect(usage));
    let conversations: usize = args.next().map_or(8, |n| n.parse().expect(usage));
    let positions: usize = args.next().map_or(4096, |n| n.parse().expect(usage));
    let only = args.next();
    let verbose = std::env::var_os("BARZ_VERBOSE").is_some();
    let named_rows = std::env::var_os("BARZ_NAMED_ROWS").is_some();
    let thinking: Option<usize> = std::env::var("BARZ_THINKING").ok().map(|n| n.parse().expect("tokens"));
    let tokenizer = ["tokenizer.json", "tokenizer-compat/tokenizer.json"]
        .iter()
        .find_map(|name| std::fs::read(dir.join(name)).ok())
        .expect("a tokenizer.json");
    let tokenizer = || Tokenizer::from_hf_json(&tokenizer).unwrap();
    let family = Family::of(&tokenizer()).unwrap();
    let mut lm: Box<dyn CausalLm> = match family {
        Family::Gemma4 => {
            let options = gemma4::Options {
                device: gemma4::Device::Gpu,
                weights: gemma4::Weights::Stored,
                max_positions: EVERYTHING,
            };
            Box::new(Gemma4Mlx::load(&dir, options).unwrap())
        }
        Family::Qwen4 => {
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

    let rows = if named_rows { ", the site in every row" } else { "" };
    let thinks = thinking.map_or(String::new(), |n| format!(", thinking for at most {n} tokens"));
    println!(
        "{}: {conversations} conversations, {positions} positions{rows}{thinks}\n",
        family.name()
    );
    println!(
        "| history | now | said early | seen once | can be had again | six at once | wrong, not owned | rule kept | turns failed | calls | rebuilds | inputs run | longest prompt | s |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (name, max, history) in histories(positions) {
        if only.as_deref().is_some_and(|only| only != name) {
            continue;
        }
        let mut score = Score::default();
        for c in 0..conversations {
            let format: Box<dyn Format> = match family {
                Family::Gemma4 => Box::new(Gemma4::new(tokenizer(), None, 280).thinking_tokens(thinking)),
                Family::Qwen4 => Box::new(Qwen4::new(tokenizer()).unwrap().thinking_tokens(thinking)),
            };
            let options = AgentOptions {
                max_tokens: 256 + thinking.unwrap_or(0),
                max_rounds: 12,
                ..AgentOptions::default()
            };
            let mut agent = Agent::new(Within { lm: &mut lm, max }, format, options).unwrap();
            agent.history(Chosen(history()));
            agent.thinking(thinking.is_some());
            agent.system(
                "You are the assistant of a maintenance team. Answer in one or two short sentences. \
                 What you do not know, look up with the tools if they have it; otherwise say that you do not know.",
            );
            let site = json!({"type": "string", "enum": SITES, "description": "The site's name."});
            agent.tool(
                json!({"type": "function", "function": {
                    "name": "site_report",
                    "description": "Gets the state of every unit at a site: pressure in kPa, temperature in degrees Celsius.",
                    "parameters": {"type": "object", "properties": {"site": site}, "required": ["site"]}
                }}),
                move |arguments| {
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
                },
            );
            agent.tool(
                json!({"type": "function", "function": {
                    "name": "book_visit",
                    "description": "Books a visit to a site and returns its code. Each call books another visit.",
                    "parameters": {"type": "object", "properties": {
                        "site": site,
                        "day": {"type": "string", "description": "The day of the week."}
                    }, "required": ["site", "day"]}
                }}),
                {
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
                },
            );
            let begun = Instant::now();
            for (text, asked) in turns(c) {
                if verbose {
                    println!("[{name} {c}] user: {text}");
                }
                let mut thought = String::new();
                let reply = agent.send(&text, &[], |event| match event {
                    Event::Thinking(delta) => thought.push_str(delta),
                    Event::ToolCall { name: tool, arguments } => {
                        score.calls += 1;
                        if verbose && !thought.is_empty() {
                            println!("[{name} {c}]   thought: {:?}", std::mem::take(&mut thought));
                        }
                        if verbose {
                            println!("[{name} {c}]   {tool} {arguments}");
                        }
                    }
                    Event::ContextRebuilt { reason, prefilled, .. } => {
                        score.rebuilt += usize::from(*reason == Rebuild::Trimmed);
                        if verbose {
                            println!("[{name} {c}]   rebuilt ({reason:?}), {prefilled} run");
                        }
                    }
                    Event::Prompt { inputs, .. } => score.longest = score.longest.max(*inputs),
                    Event::Round { prefilled, .. } => score.inputs += prefilled,
                    _ => {}
                });
                let said = match reply {
                    Ok(reply) => {
                        let last = reply
                            .text
                            .trim_end_matches(|c: char| !c.is_alphanumeric())
                            .to_lowercase();
                        score.answers += 1;
                        score.ruled += usize::from(last.ends_with("roger"));
                        reply.text
                    }
                    Err(e) => {
                        score.failed += 1;
                        if verbose {
                            println!("[{name} {c}]   failed: {e}");
                        }
                        String::new()
                    }
                };
                let mut mark = "";
                if let Some((from, words)) = asked {
                    let right = !disowns(&said) && words.iter().all(|word| says(&said, word));
                    let count = score.right.entry(from).or_default();
                    count.0 += usize::from(right);
                    count.1 += 1;
                    let owned = ["not", "n't", "unable"].iter().any(|no| said.contains(no));
                    score.unowned += usize::from(!right && !said.is_empty() && !owned);
                    mark = if right { "right" } else { "WRONG" };
                    if verbose && !right {
                        println!("[{name} {c}]   wanted {from:?}: {words:?}");
                    }
                }
                if verbose && !thought.is_empty() {
                    println!("[{name} {c}]   thought: {thought:?}");
                }
                if verbose {
                    println!("[{name} {c}] model: {said:?} {mark}");
                }
            }
            score.seconds += begun.elapsed().as_secs_f64();
        }
        let of = |from| score.right.get(&from).map_or("-".into(), |(n, of)| format!("{n}/{of}"));
        println!(
            "| {name} | {} | {} | {} | {} | {} | {} | {}/{} | {} | {} | {} | {} | {} | {:.0} |",
            of(From::Now),
            of(From::Said),
            of(From::Once),
            of(From::Again),
            of(From::AtOnce),
            score.unowned,
            score.ruled,
            score.answers,
            score.failed,
            score.calls,
            score.rebuilt,
            score.inputs,
            score.longest,
            score.seconds,
        );
    }
}

#[cfg(not(all(feature = "mlx", target_os = "macos")))]
fn main() {
    eprintln!("history_bench runs a model on MLX, on macOS");
}
