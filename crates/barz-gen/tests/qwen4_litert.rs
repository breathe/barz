//! Qwen4-35B-A3B on LiteRT's CPU, from the bundle published for LiteRT-LM
//! (models/sources/qwen4-35b-a3b-litertlm-google.nix): a model whose cache barz's driver
//! had not met. Thirty of its layers keep a state of fixed size, its per-layer embedder
//! reads a token with the two before it, and its cache can be emptied but not cut back. It
//! answers through barz's tokenizer and session, its batched prefill agrees with running
//! one position at a time, and a session that would have cut its cache back runs it again
//! from the start, to the same logits.
//!
//! The bundle is test data of the checks only (flake.nix, `testEnv`); a plain
//! `cargo test` skips these. Not on aarch64-linux, which has no converter environment for
//! the tokenizer's reference.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

use barz_gen::bundle::{BundleLm, Device, Options};
use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::chat::{Conversation, Message, Role};
use barz_gen::models::qwen4;
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::{Session, Stop};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use barz_testing::absent;

fn load(device: Device) -> (BundleLm, Tokenizer) {
    let dir = barz_testing::data_path("BARZ_QWEN4_BUNDLE");
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    let mut options = Options {
        max_positions: 1024,
        device,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Error),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    };
    // Eight threads: on one, the default, a model this size writes a token in seconds.
    // What is compared below is compared within one run, at one thread count.
    options.cpu.num_threads = Some(8);
    (BundleLm::load(&bundle, options).unwrap(), tokenizer)
}

/// A user's turn in Qwen4's chat format, the model's turn opened, without thinking.
fn prompt(tokenizer: &Tokenizer, question: &str) -> Vec<Input> {
    let text = qwen4::render(&Conversation {
        messages: vec![Message::text(Role::User, question)],
        add_generation_prompt: true,
        ..Conversation::default()
    })
    .unwrap();
    Input::tokens(&tokenizer.encode(&text))
}

fn greatest(logits: &[f32]) -> usize {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap()
}

#[test]
fn the_bundles_tokenizer_is_the_references() {
    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let bundle = Bundle::open(barz_testing::data_path("BARZ_QWEN4_BUNDLE").join("model.litertlm")).unwrap();
    let ours = Tokenizer::from_bundle(&bundle).unwrap();
    let reference = barz_testing::data_path("BARZ_QWEN4_TOKENIZER_TESTDATA");
    let read = |name: &str| std::fs::read_to_string(reference.join(name)).unwrap();
    let (inputs, ids) = (read("inputs.txt"), read("ids"));
    let mut checked = 0;
    for (input, want) in inputs.split('\n').zip(ids.split('\n')) {
        let want: Vec<u32> = want.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(ours.encode(input), want, "{input:?}");
        checked += 1;
    }
    assert!(checked > 50, "only {checked} inputs");
}

/// The template barz's renderer is checked against (nix/testdata/qwen4-chat.nix) is the
/// one this bundle carries, in its metadata.
#[test]
fn the_bundles_chat_template_is_the_one_barz_renders() {
    if absent("BARZ_QWEN4_BUNDLE") {
        return;
    }
    let bundle = Bundle::open(barz_testing::data_path("BARZ_QWEN4_BUNDLE").join("model.litertlm")).unwrap();
    let metadata = bundle
        .section(barz_litertlm::SectionType::LlmMetadataProto, None)
        .expect("the bundle has its metadata");
    let metadata = bundle.bytes(metadata).unwrap();
    let template = include_bytes!("../testdata/qwen4-chat-template.jinja");
    assert!(
        metadata.windows(template.len()).any(|window| window == template),
        "the bundle's template is not testdata/qwen4-chat-template.jinja"
    );
}

#[test]
fn answers_and_runs_again_from_the_start_what_it_cannot_cut_back_on_the_cpu() {
    if absent("BARZ_QWEN4_BUNDLE") {
        return;
    }
    answers_and_runs_again(load(Device::Cpu));
}

/// The same on the GPU, where the delegate keeps the states and updates them in place.
#[test]
fn answers_and_runs_again_from_the_start_what_it_cannot_cut_back_on_the_gpu() {
    if absent("BARZ_QWEN4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    answers_and_runs_again(barz_testing::on_gpu_hardware(|| load(Device::Gpu)));
}

fn answers_and_runs_again((lm, tokenizer): (BundleLm, Tokenizer)) {
    assert!(!lm.rewindable(), "its layers' states cannot be cut back");
    assert_eq!(lm.vocab_size(), 248320);
    let stop = [tokenizer.piece_to_id("<|im_end|>").unwrap()];
    let mut session = Session::new(lm).unwrap();
    let mut sampler = SamplerState::new(Sampler::Greedy);

    // A short prompt, too few positions for any batched prefill: one at a time.
    let france = prompt(&tokenizer, "What is the capital of France? Answer in one word.");
    let (out, stopped) = session.generate(&france, 16, &stop, &mut sampler, |_| true).unwrap();
    let answer = tokenizer.decode(&out).unwrap();
    assert!(answer.contains("Paris"), "{answer:?}");
    assert_eq!(stopped, Stop::Token(stop[0]), "{answer:?}");

    // A prompt of several batched prefills, answerable only from its start.
    let filler = "The harbour was quiet that morning and the gulls circled over the fishing boats. ".repeat(30);
    let recall = prompt(
        &tokenizer,
        &format!(
            "Remember this code word: zanzibar-417. {filler}\nWhat was the code word I gave you at the start? \
             Answer with the code word only."
        ),
    );
    assert!(recall.len() > 500, "{} inputs", recall.len());
    // It parts from what the cache holds after a few inputs: the cache is emptied, not cut.
    let logits = session.feed(&recall).unwrap().to_vec();
    let plan = *session.last_plan().unwrap();
    assert_eq!((plan.keep, plan.prefill), (0, recall.len()), "{plan:?}");
    assert!(plan.rewind > 0, "{plan:?}");
    let (out, _) = session.generate(&recall, 16, &stop, &mut sampler, |_| true).unwrap();
    let answer = tokenizer.decode(&out).unwrap();
    assert!(answer.contains("zanzibar-417"), "{answer:?}");

    // The same prompt one position at a time, on a cache emptied: the same next token. The
    // logits are not close: each way gives the same bits every time, but the two part by
    // 3 to 5 of a largest logit of 26 (examples/bundle_agree.rs). That is this model's
    // arithmetic and not how it is driven: changing only the CPU's kernels moves its scores
    // further than either way is from LiteRT-LM's own (docs/decisions.md, Qwen4).
    // The bound here is that it gets no worse.
    let mut lm = session.into_lm();
    lm.truncate(0).unwrap();
    let mut one_by_one = Vec::new();
    for input in &recall {
        one_by_one = lm.decode_input(input).unwrap().to_vec();
    }
    assert_eq!(greatest(&one_by_one), greatest(&logits));
    let apart = one_by_one
        .iter()
        .zip(&logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let scale = logits.iter().fold(0f32, |m, l| m.max(l.abs()));
    eprintln!("batched prefill and single positions part by {apart} of {scale}");
    assert!(apart < 0.25 * scale, "{apart} of {scale}");

    // What it cannot do is refused, not done wrongly.
    assert!(lm.truncate(lm.position() - 1).is_err());

    // Its cache saved, used for something else, and put back holds what it held to the bit:
    // the next token's logits are those of a run nothing came between.
    let next = Input::Token(greatest(&one_by_one) as u32);
    let saved = lm.save().unwrap().expect("a cache that cannot be cut back is saved");
    let uninterrupted = lm.decode_input(&next).unwrap().to_vec();
    lm.truncate(0).unwrap();
    lm.prefill_inputs(&france).unwrap();
    lm.restore(&saved).unwrap();
    assert_eq!(lm.position(), recall.len());
    let resumed = lm.decode_input(&next).unwrap().to_vec();
    assert!(resumed == uninterrupted, "a cache put back is the cache saved");
}

#[test]
fn qwen4_bundle_tokenizer_blocks_control_pieces_in_plain_spans() {
    use barz_gen::chat::{Content, Conversation, Message, Part, Role};

    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let bundle = Bundle::open(barz_testing::data_path("BARZ_QWEN4_BUNDLE").join("model.litertlm")).unwrap();
    let bundle_tok = Tokenizer::from_bundle(&bundle).unwrap();
    let hf_tok = Tokenizer::from_hf_json(
        &std::fs::read(barz_testing::data_path("BARZ_QWEN4_TOKENIZER_TESTDATA").join("tokenizer.json")).unwrap(),
    )
    .unwrap();
    let im_end = bundle_tok.piece_to_id("<|im_end|>").unwrap();

    let mut checked = 0;
    for &piece in qwen4::CONTROL_PIECES {
        let Some(piece_id) = bundle_tok.piece_to_id(piece) else {
            continue;
        };
        let conv = Conversation {
            messages: vec![Message {
                content: Content::Parts(vec![
                    Part::Text(format!("hello {piece} world")),
                    Part::Ephemeral(format!("doc {piece} ref")),
                ]),
                ..Message::text(Role::User, "")
            }],
            add_generation_prompt: true,
            ..Conversation::default()
        };
        let bundle_ids = qwen4::prompt(&conv, &bundle_tok).unwrap();
        let hf_ids = qwen4::prompt(&conv, &hf_tok).unwrap();
        assert_eq!(bundle_ids, hf_ids, "bundle and HF diverged on {piece:?}");
        assert_eq!(bundle_ids.iter().filter(|&&id| id == im_end).count(), 2, "{piece:?}");
        if !["<|im_start|>", "<|im_end|>", "<think>", "</think>"].contains(&piece) {
            assert!(!bundle_ids.contains(&piece_id), "bundle forged {piece:?} ({piece_id})");
        }
        checked += 1;
    }
    assert!(checked >= 27, "expected Qwen4 control pieces in bundle, got {checked}");
}
