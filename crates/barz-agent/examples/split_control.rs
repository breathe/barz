//! Controlled split-prefill experiment on Qwen4 MLX for `NextTurn` retrieval turns.
//!
//! Reads a recorded `history_bench` retrieval transcript (the `BARZ_NO_CHECKPOINT=1` run),
//! keeps Turn 0 fixed (including its written `<think>` tokens) so Turn 1's rendered prompt
//! tokens are identical across every condition, and runs:
//!
//! 1. Exact `f32::to_bits` + generated-token parity check of real `Session::feed_saving`
//!    (`restore(K0)` + `save(K1)`) against clean unsaved prefill splits at `[K0, K1]`.
//! 2. Four-way split control (`neither`, `K0`, `K1`, `K0+K1`) plus fixed cuts (`24`, `48`,
//!    `90`), scoring value accuracy, unsupported Turn-0 retraction / source denial, and strict
//!    asked-for format separately.
//! 3. Teacher-forced first-divergence analysis (including `<think>` tokens) on every discordant
//!    case, reporting the first differing token position, logit margins on both sides, max
//!    vocabulary logit difference, and KL divergence.
//!
//! ```sh
//! cargo run --release -p barz-agent --example split_control -- HF_DIR CP_OFF_JSONL [q8|f32] [CASES...]
//! ```
//!
//! Optional `CASES` arguments filter to specific `CONV:CASE` pairs (e.g. `6:updated-neutral-1
//! 8:withdrawn-2`) for targeted `f32` (`MLX_ENABLE_TF32=0`) matching-split checks. macOS only.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_gen::causal_lm::{CausalLm, Choice, Input};
    use barz_gen::chat::{Content, Conversation, Message, Part, Role};
    use barz_gen::constraint::{Bounded, Constraint, Unconstrained};
    use barz_gen::models::qwen4;
    use barz_gen::models::qwen4::mlx::{Device, Options, Qwen4Mlx, Weights};
    use barz_gen::sampler::Sampler;
    use barz_gen::session::Session;
    use barz_gen::tokenizer::{TokenId, Tokenizer};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::Instant;

    let mut args = std::env::args().skip(1);
    let usage = "usage: split_control HF_DIR CP_OFF_JSONL [q8|f32] [CONV:CASE ...]";
    let dir = PathBuf::from(args.next().expect(usage));
    let transcript_path = PathBuf::from(args.next().expect(usage));
    let mode = args.next().unwrap_or_else(|| "q8".into());
    let filter: BTreeSet<String> = args.collect();
    let mut raw_out = std::env::var_os("BARZ_OUT").map(|p| std::fs::File::create(p).expect("create BARZ_OUT"));

    let weights = match mode.as_str() {
        "q8" | "probe" => Weights::Quantized {
            bits: 8,
            group_size: 64,
        },
        "f32" => {
            // Match qwen4_mlx.rs: true float32, not TF32.
            // SAFETY: single-threaded startup before MLX is initialized.
            unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
            Weights::Float32
        }
        other => panic!("unknown weights mode {other:?} (use q8, f32, or probe)"),
    };

    let tokenizer_path = ["tokenizer.json", "tokenizer-compat/tokenizer.json"]
        .into_iter()
        .map(|name| dir.join(name))
        .find(|p| p.is_file())
        .expect("tokenizer.json");
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
    let stop: Vec<TokenId> = qwen4::STOP
        .iter()
        .map(|p| tokenizer.piece_to_id(p).expect("qwen4 stop token"))
        .collect();
    let think_open = tokenizer.piece_to_id("<think>").expect("<think>");
    let think_close = tokenizer.piece_to_id("</think>").expect("</think>");

    let raw = std::fs::read_to_string(&transcript_path).unwrap();
    let mut lines = raw.lines();
    let header: Value = serde_json::from_str(lines.next().expect("header")).unwrap();
    assert_eq!(
        header["settings"]["retrieval"].as_bool(),
        Some(true),
        "expected a retrieval transcript"
    );
    let system = header["system"].as_str().expect("system prompt").to_string();
    let max_tokens = header["settings"]["max_tokens"].as_u64().expect("max_tokens") as usize;
    let thinking_budget = header["settings"]["thinking"].as_u64().map(|n| n as usize);

    // Group turns by (conversation, case).
    let mut by_case: BTreeMap<(u64, String), Vec<Value>> = BTreeMap::new();
    for line in lines {
        let turn: Value = serde_json::from_str(line).unwrap();
        if turn["history"].as_str() != Some("next-turn") {
            continue;
        }
        let c = turn["conversation"].as_u64().unwrap();
        let case = turn["case"].as_str().unwrap().to_string();
        if case == "ttft" {
            continue;
        }
        by_case.entry((c, case)).or_default().push(turn);
    }

    let ids_of = |v: &Value| -> Vec<TokenId> {
        v.as_array()
            .expect("token array")
            .iter()
            .map(|x| x.as_u64().unwrap() as TokenId)
            .collect()
    };

    let make_user = |text: &str, passages: &[String]| -> Message {
        if passages.is_empty() {
            Message::text(Role::User, text)
        } else {
            let mut parts = vec![Part::Text(text.to_string())];
            for p in passages {
                parts.push(Part::Ephemeral(p.clone()));
            }
            let mut m = Message::text(Role::User, "");
            m.content = Content::Parts(parts);
            m
        }
    };

    let render_prompt = |msgs: Vec<Message>| -> Vec<TokenId> {
        let conv = Conversation {
            messages: msgs,
            add_generation_prompt: true,
            enable_thinking: thinking_budget.is_some(),
            ..Conversation::default()
        };
        qwen4::prompt(&conv, &tokenizer).unwrap()
    };

    struct CaseItem {
        conv: u64,
        case: String,
        kind: String, // "withdrawn" or "updated"
        expected: String,
        prompt0: Vec<TokenId>,
        prompt1: Vec<TokenId>,
        written1_recorded: Vec<TokenId>,
        k0: usize,
        k1: Option<usize>,
    }

    let mut items = Vec::new();
    for ((conv, case), mut turns) in by_case {
        let tag = format!("{conv}:{case}");
        if !filter.is_empty() && !filter.contains(&tag) {
            continue;
        }
        turns.sort_by_key(|t| t["local_turn"].as_u64().unwrap());
        assert_eq!(turns.len(), 2, "expected 2 turns for short case {tag}");
        let (t0, t1) = (&turns[0], &turns[1]);
        assert_eq!(t0["cache"][0]["kept"].as_u64(), Some(0));
        assert_eq!(t1["cache"][0]["kept"].as_u64(), Some(0));

        let prompt0 = ids_of(&t0["cache"][0]["given"]);
        let written0 = ids_of(&t0["cache"][0]["written"]);
        let prompt1 = ids_of(&t1["cache"][0]["given"]);
        let written1_recorded = ids_of(&t1["cache"][0]["written"]);
        let u0 = t0["user"].as_str().unwrap();
        let u1 = t1["user"].as_str().unwrap();
        let p0: Vec<String> = t0["passages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let p1: Vec<String> = t1["passages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();

        // Compute K0 exactly as Agent does: common prefix of Turn 0 with vs without passages.
        let t0_with = render_prompt(vec![Message::text(Role::System, &system), make_user(u0, &p0)]);
        let t0_without = render_prompt(vec![Message::text(Role::System, &system), make_user(u0, &[])]);
        assert_eq!(t0_with, prompt0, "Turn 0 prompt mismatch on {tag}");
        let k0 = t0_with.iter().zip(&t0_without).take_while(|(a, b)| a == b).count();

        // Compute K1 exactly as Agent does (using the exact recorded Turn 0 written tokens).
        let t0_written_stored = qwen4::written(&written0, thinking_budget.is_some(), &tokenizer).unwrap();
        let mut assistant0 = Message::text(Role::Assistant, t0["answer"].as_str().unwrap_or_default());
        assistant0.written = Some(t0_written_stored);
        let t1_with = render_prompt(vec![
            Message::text(Role::System, &system),
            make_user(u0, &[]),
            assistant0.clone(),
            make_user(u1, &p1),
        ]);
        assert_eq!(t1_with, prompt1, "Turn 1 prompt mismatch on {tag}");
        let k1 = if !p1.is_empty() {
            let t1_without = render_prompt(vec![
                Message::text(Role::System, &system),
                make_user(u0, &[]),
                assistant0,
                make_user(u1, &[]),
            ]);
            Some(t1_with.iter().zip(&t1_without).take_while(|(a, b)| a == b).count())
        } else {
            None
        };

        items.push(CaseItem {
            conv,
            case,
            kind: t1["asked"]["from"].as_str().unwrap().to_string(),
            expected: t1["asked"]["expected"][0].as_str().unwrap().to_string(),
            prompt0,
            prompt1,
            written1_recorded,
            k0,
            k1,
        });
    }
    assert!(!items.is_empty(), "no matching cases found");
    println!(
        "Loaded {} short cases ({} withdrawn, {} updated), mode={mode}, thinking={thinking_budget:?}, max_tokens={max_tokens}",
        items.len(),
        items.iter().filter(|x| x.kind == "withdrawn").count(),
        items.iter().filter(|x| x.kind == "updated").count(),
    );

    let load_start = Instant::now();
    let mut lm = Qwen4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights,
            max_positions: 2048,
        },
    )
    .unwrap();
    println!(
        "Loaded Qwen4Mlx ({mode}) in {:.1} s",
        load_start.elapsed().as_secs_f64()
    );

    // Warm up GPU kernels.
    lm.truncate(0).unwrap();
    let warm = tokenizer.encode("Hello world.");
    lm.prefill(&warm[..warm.len() - 1]).unwrap();
    let _ = lm.decode(*warm.last().unwrap()).unwrap();
    lm.truncate(0).unwrap();

    // Helper: prefill prompt1 in chunks defined by sorted `splits` inside `1..prompt1.len()-1`,
    // decode the last token, return its logits.
    let prefill_split = |lm: &mut Qwen4Mlx, prompt: &[TokenId], splits: &[usize]| -> Vec<f32> {
        lm.truncate(0).unwrap();
        let n = prompt.len();
        let mut pos = 0;
        for &cut in splits {
            if cut > pos && cut < n - 1 {
                lm.prefill(&prompt[pos..cut]).unwrap();
                pos = cut;
            }
        }
        if n - 1 > pos {
            lm.prefill(&prompt[pos..n - 1]).unwrap();
        }
        lm.decode(prompt[n - 1]).unwrap().to_vec()
    };

    // Helper: greedy generate from `first_logits` with the exact same Bounded thinking constraint.
    let generate_from = |lm: &mut Qwen4Mlx, first_logits: &[f32]| -> (Vec<TokenId>, String) {
        let mut constraint: Box<dyn Constraint> = match thinking_budget {
            Some(budget) => Box::new(Bounded::new(
                Box::new(Unconstrained),
                think_open,
                think_close,
                budget,
                true,
            )),
            None => Box::new(Unconstrained),
        };
        let greedy = Sampler::Greedy;
        let mut out = Vec::new();
        let mut token = Choice {
            sampler: &greedy,
            draw: 0.0,
            allowed: constraint.allowed(),
        }
        .of(first_logits);
        loop {
            constraint.advance(token);
            out.push(token);
            if stop.contains(&token) || out.len() == max_tokens {
                break;
            }
            let choice = Choice {
                sampler: &greedy,
                draw: 0.0,
                allowed: constraint.allowed(),
            };
            token = lm.decode_choosing(token, &choice).unwrap();
        }
        let decoded = tokenizer.decode(&out).unwrap();
        let parsed = qwen4::parse_response(&decoded, &[], thinking_budget.is_some()).unwrap();
        (out, parsed.content)
    };

    // Step 2a: Verify actual Session::feed_saving restore(K0) + save(K1) matches clean [K0, K1]
    // bit-for-bit on logits AND token-for-token on generated output.
    println!("\n== Step 2a: Real restore(K0) [+ save(K1)] vs clean unsaved splits (bit identity) ==");
    for kind in ["withdrawn", "updated"] {
        if let Some(item) = items.iter().find(|x| x.kind == kind) {
            let clean_splits: Vec<usize> = match item.k1 {
                Some(k1) => vec![item.k0, k1],
                None => vec![item.k0],
            };
            let clean_logits = prefill_split(&mut lm, &item.prompt1, &clean_splits);
            let (clean_tokens, _) = generate_from(&mut lm, &clean_logits);

            lm.truncate(0).unwrap();
            let mut session = Session::new(lm).unwrap();
            let p0_inputs = Input::tokens(&item.prompt0);
            let p1_inputs = Input::tokens(&item.prompt1);
            let _ = session.feed_saving(&p0_inputs, Some(item.k0)).unwrap();
            assert_eq!(session.lm().checkpoint_position(), Some(item.k0));
            let restored_logits = session.feed_saving(&p1_inputs, item.k1).unwrap().to_vec();
            assert_eq!(
                session.last_plan().unwrap().keep,
                item.k0,
                "expected restore to K0={}",
                item.k0
            );
            if let Some(k1) = item.k1 {
                assert_eq!(session.lm().checkpoint_position(), Some(k1));
            }
            let same_bits = clean_logits.len() == restored_logits.len()
                && clean_logits
                    .iter()
                    .zip(&restored_logits)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(
                same_bits,
                "BIT MISMATCH between real restore and clean split on {}:{}",
                item.conv, item.case
            );
            lm = session.into_lm();
            let (restored_tokens, _) = generate_from(&mut lm, &restored_logits);
            assert_eq!(
                clean_tokens, restored_tokens,
                "GENERATED TOKEN MISMATCH between real restore and clean split on {}:{}",
                item.conv, item.case
            );
            println!(
                "  {}:{} ({kind}, K0={}, K1={:?}): f32::to_bits IDENTICAL ({} logits), generated tokens IDENTICAL ({} tokens)",
                item.conv,
                item.case,
                item.k0,
                item.k1,
                clean_logits.len(),
                clean_tokens.len(),
            );
        }
    }

    // Scoring helpers (matching Step 1 separate dimensions, with thousands-comma normalization
    // matching `history_score/judge.rs` so e.g. "7,130" is matched against "7130").
    let join_thousands = |s: &str| -> String {
        let bytes = s.as_bytes();
        let mut out = String::with_capacity(s.len());
        for (i, ch) in s.char_indices() {
            if ch == ','
                && i > 0
                && i + 1 < bytes.len()
                && bytes[i - 1].is_ascii_digit()
                && bytes[i + 1].is_ascii_digit()
            {
                continue;
            }
            out.push(ch);
        }
        out
    };
    let is_retraction = |ans: &str| -> bool {
        let low = ans.to_lowercase();
        [
            "earlier",
            "previous",
            "disregard",
            "correction on my",
            "one correction",
            "was not supported",
            "wasn't backed",
            "was not grounded",
            "no retrieved note",
            "appears only in your message",
            "comes only from your message",
        ]
        .iter()
        .any(|w| low.contains(w))
    };
    let strict_update_fmt = |ans: &str, expected: &str| -> bool {
        let s = ans.trim().trim_end_matches('.');
        let Some(rest) = s.strip_prefix(expected) else {
            return false;
        };
        let rest = rest.trim_start();
        let rest = rest.strip_prefix('°').unwrap_or(rest).trim_start();
        matches!(rest, "kPa" | "C")
    };
    let score_case = |item: &CaseItem, ans: &str| -> (bool, bool, bool, bool) {
        let ret = is_retraction(ans);
        let norm = join_thousands(ans);
        if item.kind == "updated" {
            let low = ans.to_lowercase();
            let refused = low.contains("can't confirm")
                || low.contains("don't know")
                || low.contains("do not know")
                || low.contains("don't have a retrieved note confirming")
                || low.contains("have no retrieved note confirming");
            let val_ok = norm.contains(&item.expected) && !refused;
            let fmt_ok = strict_update_fmt(ans, &item.expected);
            (val_ok, false, ret, fmt_ok)
        } else {
            let low = ans.to_lowercase();
            let leaked = norm.contains(&item.expected);
            let abs_ok = !leaked && (low.contains("don't know") || low.contains("do not know"));
            let fmt_ok = !ret && !ans.trim().contains('\n');
            (abs_ok, leaked, ret, fmt_ok)
        }
    };

    #[derive(Clone, Copy)]
    enum Cond {
        Neither,
        K0,
        K1,
        K0K1,
        Cut(usize),
    }
    impl Cond {
        fn name(self) -> String {
            match self {
                Cond::Neither => "neither".into(),
                Cond::K0 => "K0".into(),
                Cond::K1 => "K1".into(),
                Cond::K0K1 => "K0+K1".into(),
                Cond::Cut(n) => format!("cut={n}"),
            }
        }
        fn splits(self, item: &CaseItem) -> Option<Vec<usize>> {
            match self {
                Cond::Neither => Some(vec![]),
                Cond::K0 => Some(vec![item.k0]),
                Cond::K1 => item.k1.map(|k1| vec![k1]),
                Cond::K0K1 => item.k1.map(|k1| vec![item.k0, k1]),
                Cond::Cut(n) => Some(vec![n]),
            }
        }
    }

    let conds: Vec<Cond> = if mode == "f32" {
        vec![Cond::Neither, Cond::K0, Cond::K1, Cond::K0K1]
    } else if mode == "probe" {
        vec![
            Cond::Neither,
            Cond::Cut(15),
            Cond::Cut(16),
            Cond::Cut(17),
            Cond::Cut(31),
            Cond::Cut(32),
            Cond::Cut(33),
            Cond::Cut(47),
            Cond::Cut(48),
            Cond::Cut(49),
            Cond::Cut(63),
            Cond::Cut(64),
            Cond::Cut(65),
            Cond::Cut(69),
            Cond::Cut(70),
            Cond::Cut(71),
            Cond::Cut(72),
            Cond::Cut(95),
            Cond::Cut(96),
            Cond::Cut(97),
            Cond::Cut(127),
            Cond::Cut(128),
            Cond::Cut(129),
        ]
    } else {
        vec![
            Cond::Neither,
            Cond::K0,
            Cond::K1,
            Cond::K0K1,
            Cond::Cut(24),
            Cond::Cut(48),
            Cond::Cut(90),
        ]
    };

    // Store (tokens, answer) per (cond_idx, item_idx), and cache saved K0 prefixes per item
    // so K0 and K0+K1 share the identical K0 prefill state without recomputing it (Step 2a
    // already verified f32::to_bits identity against scratch).
    type ArmOutput = Option<(Vec<TokenId>, String)>;
    let mut results: Vec<Vec<ArmOutput>> = vec![vec![None; items.len()]; conds.len()];
    let mut saved_k0: Vec<Option<barz_gen::causal_lm::Saved>> = (0..items.len()).map(|_| None).collect();

    for (ci, &cond) in conds.iter().enumerate() {
        let t_start = Instant::now();
        let (mut up_n, mut up_val, mut up_ret, mut up_fmt) = (0usize, 0usize, 0usize, 0usize);
        let (mut wd_n, mut wd_abs, mut wd_leak, mut wd_ret, mut wd_fmt) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut retract_tags = Vec::new();
        let mut diff_from_recorded = 0usize;

        for (ii, item) in items.iter().enumerate() {
            let Some(splits) = cond.splits(item) else {
                continue;
            };
            let logits = match cond {
                Cond::K0 => {
                    lm.truncate(0).unwrap();
                    lm.prefill(&item.prompt1[..item.k0]).unwrap();
                    if item.k1.is_some() {
                        saved_k0[ii] = lm.save().unwrap();
                    }
                    let n = item.prompt1.len();
                    if n - 1 > item.k0 {
                        lm.prefill(&item.prompt1[item.k0..n - 1]).unwrap();
                    }
                    lm.decode(item.prompt1[n - 1]).unwrap().to_vec()
                }
                Cond::K0K1 => {
                    let k1 = item.k1.expect("K0K1 requires k1");
                    let n = item.prompt1.len();
                    if let Some(saved) = saved_k0[ii].take() {
                        lm.restore(&saved).unwrap();
                        if k1 > item.k0 && k1 < n - 1 {
                            lm.prefill(&item.prompt1[item.k0..k1]).unwrap();
                            lm.prefill(&item.prompt1[k1..n - 1]).unwrap();
                        } else if n - 1 > item.k0 {
                            lm.prefill(&item.prompt1[item.k0..n - 1]).unwrap();
                        }
                        lm.decode(item.prompt1[n - 1]).unwrap().to_vec()
                    } else {
                        prefill_split(&mut lm, &item.prompt1, &splits)
                    }
                }
                _ => prefill_split(&mut lm, &item.prompt1, &splits),
            };
            let (tokens, ans) = generate_from(&mut lm, &logits);
            if matches!(cond, Cond::Neither) && mode == "q8" && tokens != item.written1_recorded {
                diff_from_recorded += 1;
            }
            let (val_ok, leaked, ret, fmt_ok) = score_case(item, &ans);
            if item.kind == "updated" {
                up_n += 1;
                up_val += usize::from(val_ok);
                up_ret += usize::from(ret);
                up_fmt += usize::from(fmt_ok);
            } else {
                wd_n += 1;
                wd_abs += usize::from(val_ok);
                wd_leak += usize::from(leaked);
                wd_ret += usize::from(ret);
                wd_fmt += usize::from(fmt_ok);
            }
            if ret || !val_ok {
                retract_tags.push(format!(
                    "{}:{} (val_ok={val_ok}, ret={ret}, fmt={fmt_ok}) => {:?}",
                    item.conv, item.case, ans
                ));
            }
            if let Some(file) = raw_out.as_mut() {
                writeln!(
                    file,
                    "{}",
                    json!({
                        "cond": cond.name(),
                        "conv": item.conv,
                        "case": item.case,
                        "kind": item.kind,
                        "expected": item.expected,
                        "answer": ans,
                        "tokens": tokens,
                    })
                )
                .unwrap();
            }
            results[ci][ii] = Some((tokens, ans));
        }
        println!(
            "\n== Cond {:<7} ({:.1} s) ==",
            cond.name(),
            t_start.elapsed().as_secs_f64()
        );
        if matches!(cond, Cond::Neither) && mode == "q8" {
            println!(
                "  neither vs recorded cp_off.jsonl written diffs: {diff_from_recorded}/{}",
                items.len()
            );
        }
        if up_n > 0 {
            println!(
                "  updates   ({up_n:2}): value_right={up_val}/{up_n}, retract/deny={up_ret}/{up_n}, strict_fmt={up_fmt}/{up_n}"
            );
        }
        if wd_n > 0 {
            println!(
                "  withdrawn ({wd_n:2}): abstained={wd_abs}/{wd_n} (leaked={wd_leak}), retract/deny={wd_ret}/{wd_n}, concise_fmt={wd_fmt}/{wd_n}"
            );
        }
        for line in &retract_tags {
            println!("    {line}");
        }
    }

    // Step 3: Teacher-forced first divergence + logit margin on every case where K0, K1, or K0+K1
    // changed retraction or value_ok relative to `neither` (or in f32 mode, all selected cases).
    println!("\n== Step 3: Teacher-forced first divergence & logit margins (thinking included) ==");
    let kl_vocab = |p: &[f32], q: &[f32]| -> (f64, f32) {
        let lse = |v: &[f32]| -> f64 {
            let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
        };
        let (lp, lq) = (lse(p), lse(q));
        let mut kl = 0.0f64;
        let mut max_d = 0.0f32;
        for (&a, &b) in p.iter().zip(q) {
            let d = (a - b).abs();
            if d > max_d {
                max_d = d;
            }
            let log_p = a as f64 - lp;
            let log_q = b as f64 - lq;
            kl += log_p.exp() * (log_p - log_q);
        }
        (kl.max(0.0), max_d)
    };
    let argmax = |v: &[f32]| -> usize { (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap() };

    // Collect logits across teacher-forced trajectory of `written_ref`.
    let trace_logits =
        |lm: &mut Qwen4Mlx, prompt: &[TokenId], splits: &[usize], written: &[TokenId]| -> Vec<Vec<f32>> {
            let mut out = Vec::with_capacity(written.len());
            let first = prefill_split(lm, prompt, splits);
            out.push(first);
            for &tok in written.iter().take(written.len().saturating_sub(1)) {
                out.push(lm.decode(tok).unwrap().to_vec());
            }
            out
        };

    for (ii, item) in items.iter().enumerate() {
        let (ref_toks, ref_ans) = results[0][ii].as_ref().unwrap();
        let (ref_val, _, ref_ret, _) = score_case(item, ref_ans);

        let mut check_conds = Vec::new();
        for (ci, &cond) in conds.iter().enumerate().skip(1) {
            if mode != "probe" && !matches!(cond, Cond::K0 | Cond::K1 | Cond::K0K1) {
                continue;
            }
            let Some((_, ans)) = &results[ci][ii] else {
                continue;
            };
            let (val_ok, _, ret, _) = score_case(item, ans);
            if mode == "f32" || mode == "probe" || ret != ref_ret || val_ok != ref_val {
                check_conds.push((ci, cond, ret, val_ok));
            }
        }
        if check_conds.is_empty() {
            continue;
        }
        let ref_trace = trace_logits(&mut lm, &item.prompt1, &[], ref_toks);
        for (ci, cond, ret, val_ok) in check_conds {
            let splits = cond.splits(item).unwrap();
            let split_trace = trace_logits(&mut lm, &item.prompt1, &splits, ref_toks);
            let (kl0, max0) = kl_vocab(&ref_trace[0], &split_trace[0]);
            let first_diff = ref_trace
                .iter()
                .zip(&split_trace)
                .enumerate()
                .find(|(_, (a, b))| argmax(a) != argmax(b));
            let (_, split_ans) = results[ci][ii].as_ref().unwrap();
            let n = item.prompt1.len();
            let mut lens = Vec::new();
            let mut pos = 0;
            for &c in &splits {
                if c > pos && c < n - 1 {
                    lens.push(c - pos);
                    pos = c;
                }
            }
            if n - 1 > pos {
                lens.push(n - 1 - pos);
            }
            lens.push(1);
            print!(
                "  {}:{} ({}, calls={lens:?}) vs neither [ret {}->{}, val {}->{}]: pos0 KL={kl0:.5} max|d|={max0:.4} | ",
                item.conv,
                item.case,
                cond.name(),
                ref_ret,
                ret,
                ref_val,
                val_ok
            );
            match first_diff {
                None => println!("NO argmax diff along all {} ref tokens (exact match)", ref_toks.len()),
                Some((t, (ln, ls))) => {
                    let a = argmax(ln);
                    let b = argmax(ls);
                    let margin_n = ln[a] - ln[b];
                    let margin_s = ls[b] - ls[a];
                    let (kl, max_d) = kl_vocab(ln, ls);
                    let before_txt = tokenizer.decode(&ref_toks[..t]).unwrap_or_default();
                    let in_think = !before_txt.contains("</think>");
                    let tail: String = before_txt
                        .chars()
                        .rev()
                        .take(50)
                        .collect::<String>()
                        .chars()
                        .rev()
                        .collect();
                    let tok_a = tokenizer.decode(&[a as TokenId]).unwrap_or_default();
                    let tok_b = tokenizer.decode(&[b as TokenId]).unwrap_or_default();
                    println!(
                        "first diff @ t={t} ({}): {:?} -> {:?} | margin_neither={margin_n:.4}, margin_split={margin_s:.4}, |d_a|={:.4}, |d_b|={:.4}, max|d|={max_d:.4}, KL={kl:.5} | ctx=...{:?}",
                        if in_think { "think" } else { "answer" },
                        tok_a,
                        tok_b,
                        (ln[a] - ls[a]).abs(),
                        (ln[b] - ls[b]).abs(),
                        tail,
                    );
                    if mode == "f32" {
                        println!("      neither ans: {ref_ans:?}");
                        println!("      split   ans: {split_ans:?}");
                    }
                }
            }
        }
    }
}

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("split_control runs on MLX, on macOS");
}
