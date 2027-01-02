//! Runs a conversation `history_bench` recorded again, on MLX, to tell what a shorter
//! window does to what the model says from what the cache does to it:
//!
//! ```sh
//! cargo run --release -p barz-agent --example history_replay -- HF_DIR TRANSCRIPT HISTORY
//! ```
//!
//! Every round is a prompt and what the model wrote after it. The same words are given to the
//! model again after the same prompt, token for token, and how likely it holds each next token
//! is compared between caches:
//!
//! - `run`: filled as in the conversation, each round added to what the ones before left, cut
//!   back where it was then (Gemma 4's) or emptied (Qwen4's, which cannot be cut back);
//! - `fresh`: emptied, and the whole prompt given at once;
//! - `pieces`: the same, given in two parts, the first what the round found in the cache (half
//!   of it where that was nothing): the same arithmetic in another order, so what it
//!   differs by from `fresh` is rounding, and what any other may;
//! - `whole`: the whole conversation instead of what the history left of it, every message as
//!   it was, before the same last message. Qwen4's alone, whose chat only grows, and none from
//!   the first turn that failed on, whose results the cache was never given whole.
//!
//! `run` away from `fresh` by more than `pieces` would be the cache's doing; `whole` away
//! from `fresh` is the history's. Each line is a round: whether the answer's words are in the
//! prompt at all (`has it`, Qwen4's alone), and for each pair the mean KL in nats over what was
//! written, how often the likeliest token is the same, and the first token it is not. macOS
//! only.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_agent::assistant::Family;
    use barz_gen::causal_lm::CausalLm;
    use barz_gen::models::gemma4::mlx::{self as gemma4, Gemma4Mlx};
    use barz_gen::models::qwen4::mlx::{self as qwen4, Qwen4Mlx};
    use barz_gen::tokenizer::{TokenId, Tokenizer};
    use serde_json::Value;
    use std::path::PathBuf;

    /// How likely each token is, as its logarithm, after each of a round's.
    type Told = Vec<Vec<f32>>;

    /// Gives `lm`, which holds what comes before, `prompt`, parted at `cut`, then `written`.
    fn told(lm: &mut dyn CausalLm, prompt: &[TokenId], cut: usize, written: &[TokenId]) -> Told {
        let (&last, body) = prompt.split_last().expect("a prompt");
        for part in [&body[..cut], &body[cut..]] {
            if !part.is_empty() {
                lm.prefill(part).unwrap();
            }
        }
        let mut told = Vec::new();
        // After the last token written nothing was asked.
        for token in std::iter::once(last).chain(written.iter().copied()) {
            let logits = lm.decode(token).unwrap();
            let most = logits.iter().copied().fold(f32::MIN, f32::max);
            let sum: f64 = logits.iter().map(|l| f64::from(l - most).exp()).sum();
            let all = most + sum.ln() as f32;
            told.push(logits.iter().map(|l| l - all).collect());
        }
        told.pop();
        told
    }

    #[derive(Debug, Default, Clone)]
    struct Away {
        kl: f64,
        same: usize,
        of: usize,
        first: Option<usize>,
    }

    fn away(from: &Told, to: &Told) -> Away {
        let top = |of: &[f32]| (0..of.len()).max_by(|&a, &b| of[a].total_cmp(&of[b]));
        let mut away = Away::default();
        for (i, (p, q)) in from.iter().zip(to).enumerate() {
            away.kl += p
                .iter()
                .zip(q)
                .map(|(&p, &q)| f64::from(p).exp() * f64::from(p - q))
                .sum::<f64>();
            away.of += 1;
            if top(p) == top(q) {
                away.same += 1;
            } else if away.first.is_none() {
                away.first = Some(i);
            }
        }
        away
    }

    impl std::fmt::Display for Away {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            if self.of == 0 {
                return f.write_str("-");
            }
            let first = self.first.map_or("-".into(), |i| i.to_string());
            let kl = self.kl / self.of as f64;
            write!(f, "{kl:.5} {}/{} {first}", self.same, self.of)
        }
    }

    /// A round to be run again.
    struct Round {
        conversation: u64,
        turn: u64,
        /// The answer's words, if they are asked for, and whether the prompt has them all.
        has: Option<bool>,
        /// What was done to the cache for it.
        cache: &'static str,
        kept: usize,
        prompt: Vec<TokenId>,
        whole: Option<Vec<TokenId>>,
        written: Vec<TokenId>,
    }

    /// Whether some message of `text` has every word `asked` is answered by: one about its
    /// site, if it is about one, and otherwise one that is no tool's, whose many numbers may
    /// have any.
    fn has(asked: &Value, text: &str) -> Option<bool> {
        let words = asked["expected"].as_array()?;
        Some(text.split("<|im_start|>").any(|message| {
            let of = match asked["site"].as_str() {
                Some(site) => message.contains(site),
                None => !message.starts_with("tool"),
            };
            of && words.iter().all(|w| message.contains(w.as_str().unwrap()))
        }))
    }

    let mut args = std::env::args().skip(1);
    let usage = "usage: history_replay HF_DIR TRANSCRIPT HISTORY";
    let dir = PathBuf::from(args.next().expect(usage));
    let transcript = std::fs::read_to_string(args.next().expect(usage)).unwrap();
    let history = args.next().expect(usage);
    let header: Value =
        serde_json::from_str(transcript.lines().next().expect("a transcript")).expect("transcript settings");
    if header["settings"]["retrieval"].as_bool() == Some(true) {
        eprintln!(
            "history_replay does not support retrieval transcripts (independent cases and model-owned checkpoints); use history_score instead"
        );
        std::process::exit(1);
    }
    let tokenizer = ["tokenizer.json", "tokenizer-compat/tokenizer.json"]
        .iter()
        .find_map(|name| std::fs::read(dir.join(name)).ok())
        .expect("a tokenizer.json");
    let tokenizer = Tokenizer::from_hf_json(&tokenizer).unwrap();
    let family = Family::of(&tokenizer).unwrap();
    // How a message begins.
    let start = tokenizer.encode("<|im_start|>");
    let newline = tokenizer.encode("\n");

    let mut rounds: Vec<Round> = Vec::new();
    let (mut cache, mut whole, mut conversation) = (Vec::new(), None, None);
    for line in transcript.lines().skip(1) {
        let turn: Value = serde_json::from_str(line).unwrap();
        if turn["history"] != *history {
            continue;
        }
        if conversation != turn["conversation"].as_u64() {
            conversation = turn["conversation"].as_u64();
            cache = Vec::new();
            whole = (family == Family::Qwen4).then(Vec::new);
        }
        let ids = |v: &Value| -> Vec<TokenId> {
            let ids = v.as_array().expect("the cache's tokens").iter();
            ids.map(|id| id.as_u64().unwrap() as TokenId).collect()
        };
        for round in turn["cache"].as_array().expect("a transcript with its cache") {
            let (kept, given, written) = (
                round["kept"].as_u64().unwrap() as usize,
                ids(&round["given"]),
                ids(&round["written"]),
            );
            let did = match kept {
                0 => "emptied",
                _ if kept < cache.len() => "cut back",
                _ => "added to",
            };
            if let Some(whole) = &mut whole {
                if kept == cache.len() {
                    whole.extend_from_slice(&given);
                } else {
                    // The message before the model's own, which the prompt ends by opening.
                    let mut starts = (0..given.len()).rev().filter(|&i| given[i..].starts_with(&start));
                    let last = starts.nth(1).expect("a message");
                    whole.extend_from_slice(&newline);
                    whole.extend_from_slice(&given[last..]);
                }
            }
            cache.truncate(kept);
            cache.extend_from_slice(&given);
            let text = tokenizer.decode(&cache).unwrap();
            let has = has(&turn["asked"], &text).filter(|_| family == Family::Qwen4);
            rounds.push(Round {
                conversation: conversation.unwrap(),
                turn: turn["turn"].as_u64().unwrap(),
                has,
                cache: did,
                kept,
                prompt: cache.clone(),
                whole: whole.clone(),
                written: written.clone(),
            });
            cache.extend_from_slice(&written);
            if let Some(whole) = &mut whole {
                whole.extend_from_slice(&written);
            }
        }
        // Its results stay in the window, and the cache had none of those that did not fit.
        if turn["error"].is_string() {
            whole = None;
        }
    }

    const POSITIONS: usize = 32768;
    let mut lm: Box<dyn CausalLm> = match family {
        Family::Gemma4 => {
            let options = gemma4::Options {
                device: gemma4::Device::Gpu,
                weights: gemma4::Weights::Stored,
                max_positions: POSITIONS,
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
                max_positions: POSITIONS,
            };
            Box::new(Qwen4Mlx::load(&dir, options).unwrap())
        }
    };
    let lm = &mut *lm;

    println!("| conversation | turn | has it | kept | prompt | whole | run | pieces | whole |");
    println!("|{}", "---|".repeat(9));
    // By what was done to the cache, and whether the prompt has what is asked for.
    let (mut chosen, mut of) = (0, 0);
    let mut sums: std::collections::BTreeMap<String, [Away; 3]> = Default::default();
    let conversations: std::collections::BTreeSet<u64> = rounds.iter().map(|r| r.conversation).collect();
    for c in conversations {
        let rounds: Vec<&Round> = rounds.iter().filter(|r| r.conversation == c).collect();
        // A cache is one sequence's, so each pass is over every round.
        let run: Vec<Told> = rounds
            .iter()
            .map(|r| {
                lm.truncate(r.kept).unwrap();
                told(lm, &r.prompt[r.kept..], 0, &r.written)
            })
            .collect();
        lm.truncate(0).unwrap();
        let whole: Vec<Option<Told>> = rounds
            .iter()
            .map(|r| {
                let new = &r.whole.as_ref()?[lm.position()..];
                Some(told(lm, new, 0, &r.written))
            })
            .collect();
        for ((round, run), whole) in rounds.iter().zip(&run).zip(&whole) {
            // The conversation's own choices, greedy: `run` is the run if it makes them too.
            for (told, &token) in run.iter().zip(&round.written) {
                chosen += usize::from(told.iter().all(|&l| l <= told[token as usize]));
                of += 1;
            }
            lm.truncate(0).unwrap();
            let fresh = told(lm, &round.prompt, 0, &round.written);
            lm.truncate(0).unwrap();
            let cut = match round.kept {
                0 => round.prompt.len() / 2,
                kept => kept,
            };
            let pieces = told(lm, &round.prompt, cut, &round.written);
            let each = [Some(run), Some(&pieces), whole.as_ref()]
                .map(|other| other.map_or(Away::default(), |other| away(&fresh, other)));
            let has = round.has.map_or("-", |has| if has { "yes" } else { "no" });
            println!(
                "| {c} | {} | {has} | {} | {} | {} | {} | {} | {} |",
                round.turn,
                round.kept,
                round.prompt.len(),
                round.whole.as_ref().map_or("-".into(), |whole| whole.len().to_string()),
                each[0],
                each[1],
                each[2],
            );
            let kinds = [
                "all".to_string(),
                round.cache.to_string(),
                match &round.whole {
                    Some(whole) if *whole == round.prompt => "nothing left out".to_string(),
                    Some(_) => format!("shortened, has it: {has}"),
                    None => "no whole".to_string(),
                },
            ];
            for kind in kinds {
                for (sum, one) in sums.entry(kind).or_default().iter_mut().zip(&each) {
                    sum.kl += one.kl;
                    sum.same += one.same;
                    sum.of += one.of;
                }
            }
        }
        lm.truncate(0).unwrap();
    }
    println!("\n`run` holds likeliest the token the conversation has {chosen} times of {of}.");
    println!("\n| rounds | run | pieces | whole |\n|---|---|---|---|");
    for (kind, [run, pieces, whole]) in sums {
        println!("| {kind} | {run} | {pieces} | {whole} |");
    }
}

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("history_replay runs a model on MLX, on macOS");
}
