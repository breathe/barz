//! Benchmark for the single pre-passage cache checkpoint on Qwen4 MLX through production
//! `Session::feed_saving` and `Session::aside`: saves the checkpoint right before `NextTurn`
//! ephemeral passages on turn `T`, restores it on turn `T + 1`, and replays only the tail
//! (reply, tool rounds, next user turn) instead of rebuilding the entire conversation from
//! position 0.
//!
//! ```sh
//! cargo run --release -p barz-gen --features mlx --example qwen4_snapshot_bench -- BARZ_QWEN4_HF [q8|f32] [PREFIX_TOKENS]
//! ```
//!
//! Measures four things:
//! 1. Full-rebuild split-prefill noise yardstick (unsplit vs split at `K` and at 2048);
//! 2. Overhead on the retrieval turn `T` itself (extra render + `Session::feed_saving`);
//! 3. Five consecutive retrieval turns (`T = 1..=5`, with a multi-round tool turn and both
//!    normal and error-return `Session::aside` calls on `T = 2`), a restore-and-drop turn
//!    (`T = 6`), and a prefix-change fallback (`T = 7`), checking true end-to-end TTFT to
//!    `wanted[n - 1]`, untimed 5-position logit/KL probes against fresh full rebuild, exact
//!    `f32::to_bits` identity at `T = 3` and `T = 6` against the same prefill chunks without
//!    checkpoints, and `WhenFull` latency;
//! 4. MLX active/kept memory and process footprint across every phase (including `Session::aside`
//!    with both live cache and checkpoint saved). macOS only.

#[cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]
fn main() {
    use barz_gen::causal_lm::{CausalLm, Error, Input};
    use barz_gen::chat::{Content, Conversation, Message, Part, Role};
    use barz_gen::models::qwen4;
    use barz_gen::models::qwen4::mlx::{Device, Options, Qwen4Mlx, Weights};
    use barz_gen::session::Session;
    use barz_gen::tokenizer::Tokenizer;
    use std::path::PathBuf;
    use std::time::Instant;

    let mut args = std::env::args().skip(1);
    let usage = "usage: qwen4_snapshot_bench BARZ_QWEN4_HF [q8|f32] [PREFIX_TOKENS]";
    let dir = PathBuf::from(args.next().expect(usage));
    let mode = args.next().unwrap_or_else(|| "q8".into());
    let target_prefix: usize = args.next().map_or(4096, |n| n.parse().expect(usage));

    let weights = match mode.as_str() {
        "q8" => Weights::Quantized {
            bits: 8,
            group_size: 64,
        },
        "f32" => {
            // Match qwen4_mlx.rs: true float32, not TF32.
            // SAFETY: single-threaded startup before MLX is initialized.
            unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
            Weights::Float32
        }
        other => panic!("unknown weights mode {other:?} (use q8 or f32)"),
    };

    let tokenizer_path = ["tokenizer.json", "tokenizer-compat/tokenizer.json"]
        .into_iter()
        .map(|name| dir.join(name))
        .find(|p| p.is_file())
        .expect("tokenizer.json");
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
    let max_positions = (target_prefix + 4096).next_power_of_two().max(8192);

    let load_start = Instant::now();
    let mut lm = Qwen4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights,
            max_positions,
        },
    )
    .unwrap();
    let load_s = load_start.elapsed().as_secs_f64();

    // Warm up GPU kernels before timing.
    lm.truncate(0).unwrap();
    let warm = Input::tokens(&tokenizer.encode("Hello world."));
    lm.prefill_inputs(&warm[..warm.len() - 1]).unwrap();
    let _ = lm.decode_input(warm.last().unwrap()).unwrap();
    lm.truncate(0).unwrap();
    barz_mlx::clear_cache();

    let mem_line = |label: &str| {
        let active = barz_mlx::active_memory() as f64 / (1u64 << 20) as f64;
        let kept = barz_mlx::kept_memory() as f64 / (1u64 << 20) as f64;
        let proc = barz_testing::memory();
        println!(
            "  {label:<26} active {:>7.1} MiB | kept {:>7.1} MiB | proc now {:>7.1} MiB | peak {:>7.1} MiB",
            active,
            kept,
            proc.now as f64 / (1u64 << 20) as f64,
            proc.peak as f64 / (1u64 << 20) as f64,
        );
    };

    println!(
        "qwen4_snapshot_bench: mode={mode}, target_prefix={target_prefix}, max_positions={max_positions}, loaded in {load_s:.1} s"
    );
    println!("\n== Memory trace ==");
    mem_line("loaded (empty cache)");

    let render_inputs = |messages: &[Message], enable_thinking: bool, add_generation_prompt: bool| -> Vec<Input> {
        let text = qwen4::render(&Conversation {
            messages: messages.to_vec(),
            add_generation_prompt,
            enable_thinking,
            ..Conversation::default()
        })
        .unwrap();
        Input::tokens(&tokenizer.encode(&text))
    };

    let common_prefix = |a: &[Input], b: &[Input]| -> usize { a.iter().zip(b).take_while(|(x, y)| x == y).count() };

    let logsumexp = |l: &[f32]| -> f64 {
        let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        max + l.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln()
    };
    let kl_vocab = |a: &[f32], b: &[f32]| -> (f64, f32, bool) {
        let argmax = |l: &[f32]| (0..l.len()).max_by(|&i, &j| l[i].total_cmp(&l[j])).unwrap();
        let (la, lb) = (logsumexp(a), logsumexp(b));
        let mut kl = 0.0f64;
        let mut max_diff = 0.0f32;
        for (&x, &y) in a.iter().zip(b) {
            let (px, py) = (x as f64 - la, y as f64 - lb);
            kl += px.exp() * (px - py);
            max_diff = max_diff.max((x - y).abs());
        }
        (kl.max(0.0), max_diff, argmax(a) == argmax(b))
    };

    // Time true TTFT to `wanted[n - 1]` with a normal prefill (`start..n - 1`) + final decode.
    let time_ttft = |lm: &mut Qwen4Mlx, wanted: &[Input]| -> f64 {
        let start = lm.position();
        let n = wanted.len();
        let t0 = Instant::now();
        if n - 1 > start {
            lm.prefill_inputs(&wanted[start..n - 1]).unwrap();
        }
        let _ = lm.decode_input(&wanted[n - 1]).unwrap();
        t0.elapsed().as_secs_f64() * 1e3
    };

    // Untimed 5-position logit probes over the last `PROBE` positions of `wanted` from the
    // current cache state (`lm.position() <= wanted.len() - PROBE`).
    const PROBE: usize = 5;
    let eval_probes = |lm: &mut Qwen4Mlx, wanted: &[Input]| -> Vec<Vec<f32>> {
        let start = lm.position();
        let tail_start = wanted.len() - PROBE;
        if tail_start > start {
            lm.prefill_inputs(&wanted[start..tail_start]).unwrap();
        }
        let mut out = Vec::with_capacity(PROBE);
        for inp in &wanted[tail_start..] {
            out.push(lm.decode_input(inp).unwrap().to_vec());
        }
        out
    };

    let bit_identical = |a: &[Vec<f32>], b: &[Vec<f32>]| -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits()))
    };

    let summarize_logits = |a: &[Vec<f32>], b: &[Vec<f32>]| -> (f64, f64, f32, usize, usize) {
        let (mut kl_sum, mut kl_max, mut diff_max, mut top1) = (0.0f64, 0.0f64, 0.0f32, 0usize);
        for (x, y) in a.iter().zip(b) {
            let (kl, diff, same) = kl_vocab(x, y);
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            diff_max = diff_max.max(diff);
            top1 += usize::from(same);
        }
        (kl_sum / a.len() as f64, kl_max, diff_max, top1, a.len())
    };

    // Build deterministic base conversation sized to ~target_prefix tokens.
    let system = Message::text(
        Role::System,
        "You are a concise maintenance assistant. Answer using only the conversation and retrieved notes.",
    );
    let mut base_messages = vec![system.clone()];
    let mut chunk_idx = 0usize;
    while render_inputs(&base_messages, false, false).len() + 300 < target_prefix {
        let mut block = format!("Shift log batch {chunk_idx:02}:\n");
        for row in 0..8usize {
            let id = chunk_idx * 8 + row + 1;
            block.push_str(&format!(
                "Entry {id:03} [Harbour unit P-{}]: pressure {} kPa, temp {} C, seal nominal, vibration {}. \
                 Cleared by duty engineer for steady operation.\n",
                (id % 20) + 1,
                310 + (id * 37) % 500,
                110 + (id * 19) % 80,
                12 + (id * 7) % 40,
            ));
        }
        base_messages.push(Message::text(Role::User, block));
        base_messages.push(Message::text(
            Role::Assistant,
            format!("Logged shift batch {chunk_idx:02}."),
        ));
        chunk_idx += 1;
    }
    let base_len = render_inputs(&base_messages, false, false).len();
    println!("  base prefix: {base_len} tokens ({} messages)", base_messages.len());

    // Build 5 consecutive retrieval turns (T = 1..=5). Turn 2 includes a tool call + result.
    struct RetTurn {
        user: String,
        passage: String,
        /// Messages appended after turn T completes (assistant reply, or tool call + tool result + final reply).
        after: Vec<Message>,
        has_aside: bool,
    }
    let ret_turns = [
        RetTurn {
            user: "What is the coolant flush interval for sector A?".into(),
            passage: "Maintenance bulletin B-101: Sector A coolant flush interval is every 48 hours. \
                      Verify conductivity stays below 45 uS/cm before restarting the primary loop and \
                      check bypass valve alignment across all secondary manifolds."
                .into(),
            after: vec![Message::text(
                Role::Assistant,
                "Sector A's coolant flush interval is every 48 hours.",
            )],
            has_aside: false,
        },
        RetTurn {
            user: "Check pump P-3 target pressure and log whether it needs inspection.".into(),
            passage: "Equipment note E-204: Pump P-3 target pressure is 689 kPa under winter load. \
                      Units above 650 kPa require a routine seal check during the next scheduled round."
                .into(),
            after: vec![
                Message::text(
                    Role::Assistant,
                    "Checking pump P-3 status against the 689 kPa winter threshold.",
                ),
                Message::text(
                    Role::User,
                    "Tool result [pump_status]: P-3 pressure 688 kPa, seal nominal.",
                ),
                Message::text(
                    Role::Assistant,
                    "Pump P-3 is at 688 kPa against the 689 kPa target and its seal is nominal; scheduled for routine check.",
                ),
            ],
            has_aside: true,
        },
        RetTurn {
            user: "What is the backup generator fuel reserve at Mill?".into(),
            passage:
                "Site memo M-309: Mill backup generator fuel reserve is 7,130 liters as of Tuesday's gauge reading. \
                      Minimum dispatch reserve is 2,500 liters; refuel orders trigger below 3,000 liters."
                    .into(),
            after: vec![Message::text(
                Role::Assistant,
                "Mill's backup generator fuel reserve is 7,130 liters.",
            )],
            has_aside: false,
        },
        RetTurn {
            user: "What is the compressor K-5 cutoff pressure?".into(),
            passage: "Spec sheet S-412: Compressor K-5 high-pressure cutoff is 812 kPa with a 15-second reset delay. \
                      Low-suction trip sits at 195 kPa; bypass solenoid tests passed last Thursday."
                .into(),
            after: vec![Message::text(
                Role::Assistant,
                "Compressor K-5's cutoff pressure is 812 kPa.",
            )],
            has_aside: false,
        },
        RetTurn {
            user: "What is the turbine B-9 bearing temperature limit?".into(),
            passage: "Engineering bulletin E-518: Turbine B-9 bearing limit is 184 C continuous, 196 C trip. \
                      Oil cooler delta-T should remain within 12–18 C under full load."
                .into(),
            after: vec![Message::text(
                Role::Assistant,
                "Turbine B-9's bearing temperature limit is 184 C continuous.",
            )],
            has_aside: false,
        },
    ];

    let msg_with_passage = |user: &str, passage: &str| {
        let mut msg = Message::text(Role::User, user);
        msg.content = Content::Parts(vec![Part::Text(user.into()), Part::Ephemeral(passage.into())]);
        msg
    };
    let msg_plain = |user: &str| Message::text(Role::User, user);

    // == 1. Noise yardstick on Turn 2's post-retrieval sequence ==
    let mut msgs_t1_with = base_messages.clone();
    msgs_t1_with.push(msg_with_passage(&ret_turns[0].user, &ret_turns[0].passage));
    let mut msgs_t1_without = base_messages.clone();
    msgs_t1_without.push(msg_plain(&ret_turns[0].user));
    let p_t1_with = render_inputs(&msgs_t1_with, false, true);
    let p_t1_without = render_inputs(&msgs_t1_without, false, true);
    let k1 = common_prefix(&p_t1_without, &p_t1_with);
    assert!(k1 > 0 && k1 < p_t1_with.len());

    let mut msgs_t2_expired = base_messages.clone();
    msgs_t2_expired.push(msg_plain(&ret_turns[0].user));
    msgs_t2_expired.extend(ret_turns[0].after.clone());
    msgs_t2_expired.push(msg_plain(&ret_turns[1].user));
    let wanted_t2_probe = render_inputs(&msgs_t2_expired, false, true);

    lm.truncate(0).unwrap();
    let ref_unsplit = eval_probes(&mut lm, &wanted_t2_probe);

    lm.truncate(0).unwrap();
    lm.prefill_inputs(&wanted_t2_probe[..k1]).unwrap();
    let split_at_k = eval_probes(&mut lm, &wanted_t2_probe);

    lm.truncate(0).unwrap();
    let split_2048 = 2048.min(wanted_t2_probe.len() - PROBE);
    lm.prefill_inputs(&wanted_t2_probe[..split_2048]).unwrap();
    let split_at_2048 = eval_probes(&mut lm, &wanted_t2_probe);

    let (y_k_kl, y_k_max, y_k_diff, y_k_top1, n_p) = summarize_logits(&ref_unsplit, &split_at_k);
    let (y_2k_kl, y_2k_max, y_2k_diff, y_2k_top1, _) = summarize_logits(&ref_unsplit, &split_at_2048);

    // == 2. Cost on retrieval turn T itself (unsplit Session::feed vs extra render + Session::feed_saving) ==
    let mut unsplit_ms = Vec::new();
    let mut split_ms = Vec::new();
    let mut extra_render_ms_list = Vec::new();
    let base_inputs = render_inputs(&base_messages, false, false);
    assert!(p_t1_with.starts_with(&base_inputs));
    let mut session = Session::new(lm).unwrap();
    for _ in 0..3 {
        // Prepare cache at base prefix through Session.
        session = Session::new(session.into_lm()).unwrap();
        session.feed(&base_inputs).unwrap();

        let t0 = Instant::now();
        let _ = session.feed(&p_t1_with).unwrap();
        unsplit_ms.push(t0.elapsed().as_secs_f64() * 1e3);

        // Now extra render + Session::feed_saving at K.
        session = Session::new(session.into_lm()).unwrap();
        session.feed(&base_inputs).unwrap();
        let t0 = Instant::now();
        let r0 = Instant::now();
        let without = render_inputs(&msgs_t1_without, false, true);
        let k = common_prefix(&without, &p_t1_with);
        extra_render_ms_list.push(r0.elapsed().as_secs_f64() * 1e3);
        let _ = session.feed_saving(&p_t1_with, Some(k)).unwrap();
        assert_eq!(session.lm().checkpoint_position(), Some(k));
        split_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let median = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };

    // == 3. Five consecutive retrieval turns + restore-drop + fallback on production Session ==
    let eval_probes_session =
        |s: &mut Session<Qwen4Mlx>, wanted: &[Input]| -> barz_gen::causal_lm::Result<Vec<Vec<f32>>> {
            let tail_start = wanted.len() - PROBE;
            let mut out = Vec::with_capacity(PROBE);
            for i in 0..PROBE {
                out.push(s.feed(&wanted[..=tail_start + i])?.to_vec());
            }
            Ok(out)
        };

    // Prime base prefix through Session (`prefill(base_len - 1)` + `decode(1)`).
    session = Session::new(session.into_lm()).unwrap();
    session.feed(&base_inputs).unwrap();
    mem_line("after base prefix");

    let mut history_expired = base_messages.clone();
    let mut history_when_full = base_messages.clone();
    type LogitDiff = (f64, f64, f32, usize, usize);
    struct ChainRecord {
        turn: usize,
        how: &'static str,
        kept: usize,
        replayed: usize,
        replay_ms: f64,
        wanted: Vec<Input>,
        replay_probes: Option<Vec<Vec<f32>>>,
        wf_prev: Option<Vec<Input>>,
        wf_wanted: Option<Vec<Input>>,
        cuts_snapshot: Vec<usize>,
    }
    struct TurnRow {
        turn: usize,
        how: &'static str,
        kept: usize,
        replayed: usize,
        replay_ms: f64,
        rebuild_ms: f64,
        when_full_ms: f64,
        diff: Option<LogitDiff>,
    }
    struct IdentityRow {
        turn: usize,
        chunks_vs_rebuild: LogitDiff,
        replay_vs_chunks: LogitDiff,
        bits_equal: bool,
    }
    let mut records = Vec::new();
    // Session::feed(&base_inputs) prefills `base_len - 1` then decodes `1` token.
    let mut saved_cuts = vec![base_len - 1, base_len];

    // True 5-turn consecutive chain on production Session: Turn 1 appends & checkpoints K_1;
    // Turns 2..=5 each restore K_{t-1} (never rebuilding from 0!), replay U_{t-1} tail +
    // A_{t-1} + U_t prefix, checkpoint K_t, feed E_t through `n - 1` for true TTFT, and probe
    // the last 5 positions from K_t via `Session::aside`.
    for (idx, rt) in ret_turns.iter().enumerate() {
        let t_num = idx + 1;
        let mut with_p = history_expired.clone();
        with_p.push(msg_with_passage(&rt.user, &rt.passage));
        let mut without_p = history_expired.clone();
        without_p.push(msg_plain(&rt.user));
        let p_with = render_inputs(&with_p, false, true);
        let p_without = render_inputs(&without_p, false, true);
        let k = common_prefix(&p_without, &p_with);
        assert!(k > 0 && k < p_with.len());

        let t0 = Instant::now();
        let _ = session.feed_saving(&p_with, Some(k)).unwrap();
        let replay_ms = t0.elapsed().as_secs_f64() * 1e3;
        let plan = *session.last_plan().unwrap();
        let how = if plan.rewind == 0 {
            "append"
        } else if plan.keep > 0 {
            "restore"
        } else {
            "rebuild"
        };
        if t_num == 1 {
            assert_eq!(how, "append");
        } else {
            assert_eq!(how, "restore", "turn {t_num} must restore previous checkpoint");
        }
        assert_eq!(session.lm().checkpoint_position(), Some(k));
        mem_line(&format!("turn {t_num} after {how}+save"));
        saved_cuts.push(k);

        // Untimed 5-position probes from the chain's newly saved K_t via Session::aside.
        let replay_probes = session.aside(|s| eval_probes_session(s, &p_with)).unwrap();
        assert_eq!(session.lm().checkpoint_position(), Some(k));

        // Capture WhenFull comparator inputs for Phase B.
        let wf_prev = render_inputs(&history_when_full, false, false);
        let mut wf_cur = history_when_full.clone();
        wf_cur.push(msg_with_passage(&rt.user, &rt.passage));
        let wf_wanted = render_inputs(&wf_cur, false, true);
        assert!(wf_wanted.starts_with(&wf_prev));

        records.push(ChainRecord {
            turn: t_num,
            how,
            kept: plan.keep,
            replayed: plan.prefill,
            replay_ms,
            wanted: p_with,
            replay_probes: Some(replay_probes),
            wf_prev: Some(wf_prev),
            wf_wanted: Some(wf_wanted),
            cuts_snapshot: saved_cuts.clone(),
        });

        // Advance cache through turn T's reply / tool rounds.
        with_p.extend(rt.after.clone());
        let after_inputs = render_inputs(&with_p, false, false);
        assert!(after_inputs.starts_with(session.inputs()));
        if after_inputs.len() > session.inputs().len() {
            session.feed(&after_inputs).unwrap();
        }

        // On Turn 2, exercise production Session::aside (normal and error-return paths) while checkpoint is live.
        if rt.has_aside {
            let side = Input::tokens(&tokenizer.encode("Side question: respond with ok."));
            session
                .aside(|s| {
                    mem_line("turn 2 aside entry (2 saves)");
                    s.feed(&side)?;
                    mem_line("turn 2 aside after side run");
                    Ok(())
                })
                .unwrap();
            assert_eq!(
                session.lm().checkpoint_position(),
                Some(k),
                "aside preserved persistent checkpoint"
            );
            let early: barz_gen::causal_lm::Result<()> = session.aside(|s| {
                s.feed(&side[..side.len() - 1])?;
                Err(Error::Invalid("simulated early exit".into()))
            });
            assert!(early.is_err());
            assert_eq!(
                session.lm().checkpoint_position(),
                Some(k),
                "early-exit aside preserved persistent checkpoint"
            );
            mem_line("turn 2 after aside (1 save)");
        }

        history_expired.push(msg_plain(&rt.user));
        history_expired.extend(rt.after.clone());
        history_when_full.push(msg_with_passage(&rt.user, &rt.passage));
        history_when_full.extend(rt.after.clone());
    }

    // == Turn 6 (no new passages): restores K_5 and drops checkpoint cleanly ==
    let mut t6_msgs = history_expired.clone();
    t6_msgs.push(msg_plain(
        "Summarize the maintenance values we just reviewed in one sentence.",
    ));
    let t6_wanted = render_inputs(&t6_msgs, false, true);
    // Run Turn 6's untimed 5-position probe from K_5 via Session::aside before consuming K_5,
    // so the post-drop memory reading below reflects zero persistent checkpoint.
    let t6_replay_probes = session.aside(|s| eval_probes_session(s, &t6_wanted)).unwrap();
    let t0 = Instant::now();
    let _ = session.feed(&t6_wanted).unwrap();
    let t6_replay = t0.elapsed().as_secs_f64() * 1e3;
    let t6_plan = *session.last_plan().unwrap();
    let t6_how = if t6_plan.rewind == 0 {
        "append"
    } else if t6_plan.keep > 0 {
        "restore"
    } else {
        "rebuild"
    };
    assert_eq!(t6_how, "restore", "turn 6 must restore K_5");
    assert!(
        session.lm().checkpoint_position().is_none(),
        "checkpoint dropped once consumed"
    );
    mem_line("turn 6 after restore+drop");

    records.push(ChainRecord {
        turn: 6,
        how: t6_how,
        kept: t6_plan.keep,
        replayed: t6_plan.prefill,
        replay_ms: t6_replay,
        wanted: t6_wanted.clone(),
        replay_probes: Some(t6_replay_probes),
        wf_prev: None,
        wf_wanted: None,
        cuts_snapshot: saved_cuts.clone(),
    });

    // == Turn 7: Fallback test (prefix before checkpoint changes: drop turn 0 + flip thinking) ==
    // Put a fresh checkpoint at K_1 first via Session, then change prefix before it to exercise mismatch fallback.
    let mut fb_session = Session::new(session.into_lm()).unwrap();
    fb_session.feed_saving(&t6_wanted, Some(k1)).unwrap();
    assert_eq!(fb_session.lm().checkpoint_position(), Some(k1));
    let mut fallback_msgs = history_expired.clone();
    fallback_msgs.remove(1);
    fallback_msgs.push(msg_plain("Confirm the current maintenance status."));
    let fallback_wanted = render_inputs(&fallback_msgs, true, true);
    let t0 = Instant::now();
    let _ = fb_session.feed(&fallback_wanted).unwrap();
    let fb_replay = t0.elapsed().as_secs_f64() * 1e3;
    let fb_plan = *fb_session.last_plan().unwrap();
    let fb_how = if fb_plan.rewind == 0 {
        "append"
    } else if fb_plan.keep > 0 {
        "restore"
    } else {
        "rebuild"
    };
    assert_eq!(fb_how, "rebuild", "changed prefix must fall back to full rebuild");
    assert_eq!(fb_plan.keep, 0);
    assert!(
        fb_session.lm().checkpoint_position().is_none(),
        "stale checkpoint must be dropped"
    );
    mem_line("turn 7 after fallback drop");

    records.push(ChainRecord {
        turn: 7,
        how: fb_how,
        kept: fb_plan.keep,
        replayed: fb_plan.prefill,
        replay_ms: fb_replay,
        wanted: fallback_wanted,
        replay_probes: None,
        wf_prev: None,
        wf_wanted: None,
        cuts_snapshot: Vec::new(),
    });

    // == Phase B: Comparators (fresh full rebuild, WhenFull TTFT, and T3/T6 same-chunk bit identity) ==
    let mut lm = fb_session.into_lm();
    let mut rows = Vec::new();
    let mut identity_rows: Vec<IdentityRow> = Vec::new();
    for rec in &records {
        let Some(replay_probes) = &rec.replay_probes else {
            rows.push(TurnRow {
                turn: rec.turn,
                how: rec.how,
                kept: rec.kept,
                replayed: rec.replayed,
                replay_ms: rec.replay_ms,
                rebuild_ms: rec.replay_ms,
                when_full_ms: 0.0,
                diff: None,
            });
            continue;
        };

        // Timed fresh full rebuild TTFT to `n - 1`.
        lm.truncate(0).unwrap();
        let rebuild_ms = time_ttft(&mut lm, &rec.wanted);

        // Untimed fresh full rebuild 5-position probes.
        lm.truncate(0).unwrap();
        let rebuild_probes = eval_probes(&mut lm, &rec.wanted);

        // WhenFull latency comparator (different prompt, pure append from turn t-1).
        let when_full_ms = match (&rec.wf_prev, &rec.wf_wanted) {
            (Some(prev), Some(wanted)) => {
                lm.truncate(0).unwrap();
                lm.prefill_inputs(prev).unwrap();
                time_ttft(&mut lm, wanted)
            }
            _ => 0.0,
        };

        // On Turn 3 (right after Turn 2's multi-round tool turn and `aside`) and Turn 6
        // (after all five chained checkpoints), verify exact `f32::to_bits` identity against
        // running the same prefill chunks from scratch with no checkpoints or `aside`.
        if rec.turn == 3 || rec.turn == 6 {
            lm.truncate(0).unwrap();
            let mut prev = 0;
            for &cut in &rec.cuts_snapshot {
                lm.prefill_inputs(&rec.wanted[prev..cut]).unwrap();
                prev = cut;
            }
            let same_chunks = eval_probes(&mut lm, &rec.wanted);
            let bits_equal = bit_identical(&same_chunks, replay_probes);
            assert!(
                bits_equal,
                "Turn {} replay must be f32::to_bits identical to same-chunk split",
                rec.turn
            );
            identity_rows.push(IdentityRow {
                turn: rec.turn,
                chunks_vs_rebuild: summarize_logits(&rebuild_probes, &same_chunks),
                replay_vs_chunks: summarize_logits(&same_chunks, replay_probes),
                bits_equal,
            });
        }

        rows.push(TurnRow {
            turn: rec.turn,
            how: rec.how,
            kept: rec.kept,
            replayed: rec.replayed,
            replay_ms: rec.replay_ms,
            rebuild_ms,
            when_full_ms,
            diff: Some(summarize_logits(&rebuild_probes, replay_probes)),
        });
    }

    println!("\n== Table 1: Full-rebuild split-prefill noise yardstick (last {n_p} positions) ==");
    println!("| split | mean KL | max KL | max |logit diff| | top-1 |");
    println!("|---|---|---|---|---|");
    println!("| split at K ({k1}) | {y_k_kl:.6} | {y_k_max:.6} | {y_k_diff:.4} | {y_k_top1}/{n_p} |");
    println!("| split at 2048 ({split_2048}) | {y_2k_kl:.6} | {y_2k_max:.6} | {y_2k_diff:.4} | {y_2k_top1}/{n_p} |");

    println!("\n== Table 2: Retrieval turn T overhead (median of 3 runs, ms) ==");
    println!(
        "  unsplit TTFT: {:.1} ms | split+checkpoint TTFT: {:.1} ms (extra render {:.2} ms)",
        median(&mut unsplit_ms),
        median(&mut split_ms),
        median(&mut extra_render_ms_list),
    );

    println!("\n== Table 3: Consecutive retrieval turns (T=1..=5) + restore-drop (T=6) + fallback (T=7) ==");
    println!(
        "| turn | path | kept | replayed | replay TTFT ms | rebuild TTFT ms | when-full ms | mean KL | max KL | max diff | top-1 |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for r in &rows {
        let (kl_mean, kl_max, diff_max, top1) = match r.diff {
            Some((m, mx, d, t, n)) => (
                format!("{m:.6}"),
                format!("{mx:.6}"),
                format!("{d:.4}"),
                format!("{t}/{n}"),
            ),
            None => ("-".into(), "-".into(), "-".into(), "-".into()),
        };
        println!(
            "| {} | {} | {} | {} | {:.1} | {:.1} | {:.1} | {} | {} | {} | {} |",
            r.turn,
            r.how,
            r.kept,
            r.replayed,
            r.replay_ms,
            r.rebuild_ms,
            r.when_full_ms,
            kl_mean,
            kl_max,
            diff_max,
            top1,
        );
    }

    println!("\n== Table 4: Save/restore bit-identity check (same prefill chunks without save/restore) ==");
    for id in &identity_rows {
        println!(
            "  T{} same-chunk split vs unsplit rebuild: mean KL {:.6} | max KL {:.6} | max diff {:.4} | top-1 {}/{}",
            id.turn,
            id.chunks_vs_rebuild.0,
            id.chunks_vs_rebuild.1,
            id.chunks_vs_rebuild.2,
            id.chunks_vs_rebuild.3,
            id.chunks_vs_rebuild.4,
        );
        println!(
            "  T{} replay vs same-chunk split:          mean KL {:.6} | max KL {:.6} | max diff {:.4} | top-1 {}/{} | f32::to_bits equal={}",
            id.turn,
            id.replay_vs_chunks.0,
            id.replay_vs_chunks.1,
            id.replay_vs_chunks.2,
            id.replay_vs_chunks.3,
            id.replay_vs_chunks.4,
            id.bits_equal,
        );
    }
}

#[cfg(not(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
)))]
fn main() {
    eprintln!("qwen4_snapshot_bench runs Qwen4 on MLX, on macOS");
}
