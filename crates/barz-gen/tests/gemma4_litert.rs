//! Gemma 4 E2B on LiteRT's CPU, from the bundle barz converts (models/conversions/): it
//! answers a question through barz's own chat renderer, tokenizer and session, and its
//! chunked prefill agrees with decoding one token at a time.
//!
//! The bundle is test data of the checks only (flake.nix, `testEnv`); a plain
//! `cargo test` skips these. Not on aarch64-linux, which has no converter.
#![cfg(all(feature = "litert", not(all(target_os = "linux", target_arch = "aarch64"))))]

mod cut_back;

use barz_gen::bundle::{BundleLm, Device, Options};
use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::chat::{Conversation, Message, Role};
use barz_gen::models::gemma4;
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::{Session, Stop};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use barz_testing::absent;

/// Gemma 4's stop tokens: `<eos>`, `<turn|>`, and `<|tool_response>` (a call awaiting its result).
const STOP: [u32; 3] = [1, 106, 50];

fn load(device: Device) -> (BundleLm, Tokenizer) {
    let dir = barz_testing::data_path("BARZ_GEMMA4_BUNDLE");
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    let mut options = Options {
        max_positions: 1024,
        device,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    };
    options.cpu.xnnpack_weight_cache = barz_testing::xnnpack_weight_cache();
    (BundleLm::load(&bundle, options).unwrap(), tokenizer)
}

fn prompt(tokenizer: &Tokenizer, question: &str) -> Vec<u32> {
    let text = gemma4::render(&Conversation {
        messages: vec![Message::text(Role::User, question)],
        add_generation_prompt: true,
        ..Conversation::default()
    })
    .unwrap();
    tokenizer.encode(&text)
}

#[test]
fn answers_a_question() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let (lm, tokenizer) = load(Device::Cpu);
    let prompt = prompt(&tokenizer, "What is the capital of France? Answer in one word.");
    let mut session = Session::new(lm).unwrap();
    let mut sampler = SamplerState::new(Sampler::Greedy);
    let (out, stop) = session
        .generate(&Input::tokens(&prompt), 32, &STOP, &mut sampler, |_| true)
        .unwrap();
    let text = tokenizer.decode(&out).unwrap();
    assert!(text.contains("Paris"), "answered {text:?} ({stop:?})");
    assert_eq!(stop, Stop::Token(106), "answered {text:?}");
}

#[test]
fn prefill_agrees_with_decoding_each_token() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let (mut lm, tokenizer) = load(Device::Cpu);
    let prompt = prompt(&tokenizer, "Name three primary colors.");
    let (body, last) = prompt.split_at(prompt.len() - 1);

    lm.prefill(body).unwrap();
    let chunked = lm.decode(last[0]).unwrap().to_vec();
    assert_eq!(lm.position(), prompt.len());

    lm.truncate(0).unwrap();
    for &t in body {
        lm.decode(t).unwrap();
    }
    let stepped = lm.decode(last[0]).unwrap().to_vec();

    let argmax = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
    assert_eq!(argmax(&chunked), argmax(&stepped));
    let worst = chunked
        .iter()
        .zip(&stepped)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = stepped.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    assert!(
        worst <= 1e-2 * scale,
        "prefill and decode differ by {worst} (largest logit {scale})"
    );
}

/// The logits after each of `tokens`, decoded one at a time from an empty cache.
fn stepped_logits(lm: &mut BundleLm, tokens: &[u32]) -> Vec<Vec<f32>> {
    lm.truncate(0).unwrap();
    tokens.iter().map(|&t| lm.decode(t).unwrap().to_vec()).collect()
}

fn argmax(l: &[f32]) -> usize {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
}

/// The largest difference between two logit vectors, relative to the largest logit: for
/// two runs that should be the same up to rounding (prefill and decode on one device).
fn relative_difference(a: &[f32], b: &[f32]) -> f32 {
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    worst / b.iter().map(|x| x.abs()).fold(0.0f32, f32::max)
}

#[test]
fn answers_a_question_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    let (lm, tokenizer) = barz_testing::on_gpu_hardware(|| load(Device::Gpu));
    let prompt = prompt(&tokenizer, "What is the capital of France? Answer in one word.");
    let mut session = Session::new(lm).unwrap();
    let mut sampler = SamplerState::new(Sampler::Greedy);
    let (out, stop) = session
        .generate(&Input::tokens(&prompt), 32, &STOP, &mut sampler, |_| true)
        .unwrap();
    let text = tokenizer.decode(&out).unwrap();
    assert!(text.contains("Paris"), "answered {text:?} ({stop:?})");
}

/// The GPU (fp32) runs the same model as the CPU (int8 activations): along a text of 50
/// positions, wherever the CPU is sure of the next token (at least 95%) the GPU picks the
/// same one, and the two distributions stay close on average. A wrong cache slot, mask or
/// position on either would show as drift along the text.
///
/// Where the model is unsure the two may pick differently, and at the start of a chat reply
/// they do (measured on the M5: the CPU is 99% sure of `**`, the GPU picks `Blue`). Which
/// is nearer the true model is the reference test's to measure, not this one's.
#[test]
fn the_gpu_agrees_with_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    let (mut cpu, tokenizer) = load(Device::Cpu);
    let text = "<bos>The quick brown fox jumps over the lazy dog. The quick brown fox jumps over \
                the lazy dog. The quick brown fox jumps over the lazy dog. One two three four five \
                six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen \
                eighteen nineteen twenty.";
    let tokens = tokenizer.encode(text);
    let on_cpu = stepped_logits(&mut cpu, &tokens);
    drop(cpu);
    let (mut gpu, _) = barz_testing::on_gpu_hardware(|| load(Device::Gpu));
    let on_gpu = stepped_logits(&mut gpu, &tokens);
    let mut total = 0.0;
    for (p, (c, g)) in on_cpu.iter().zip(&on_gpu).enumerate() {
        let (c, g) = (log_softmax(c), log_softmax(g));
        let kl: f64 = c.iter().zip(&g).map(|(a, b)| a.exp() * (a - b)).sum();
        let top = argmax_f64(&c);
        eprintln!(
            "position {p}: KL {kl:.4}, top {top} (p={:.2}) / {}",
            c[top].exp(),
            argmax_f64(&g)
        );
        if c[top].exp() >= 0.95 {
            assert_eq!(
                argmax_f64(&g),
                top,
                "the GPU's top token differs at {p}, where the CPU is sure of it"
            );
        }
        total += kl;
    }
    // Measured on the M5: 0.03.
    let mean = total / tokens.len() as f64;
    eprintln!("mean KL(CPU || GPU) {mean:.4}");
    assert!(mean <= 0.1, "mean KL(CPU || GPU) {mean:.4}");
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().fold(f32::MIN, |m, &x| m.max(x)) as f64;
    let sum: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
    logits.iter().map(|&x| x as f64 - max - sum.ln()).collect()
}

fn argmax_f64(l: &[f64]) -> usize {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
}

/// On the GPU too, a cache filled by prefill gives decode's logits.
#[test]
fn gpu_prefill_agrees_with_decoding_each_token() {
    if absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    let (mut lm, tokenizer) = barz_testing::on_gpu_hardware(|| load(Device::Gpu));
    let prompt = prompt(&tokenizer, "Name three primary colors.");
    let (body, last) = prompt.split_at(prompt.len() - 1);
    lm.prefill(body).unwrap();
    let chunked = lm.decode(last[0]).unwrap().to_vec();
    let stepped = stepped_logits(&mut lm, &prompt).pop().unwrap();
    let d = relative_difference(&chunked, &stepped);
    eprintln!("GPU prefill vs decode: relative difference {d}");
    assert_eq!(argmax(&chunked), argmax(&stepped));
    assert!(d <= 1e-2, "prefill and decode differ by {d} of the largest logit");
}

#[test]
fn a_cache_cut_back_keeps_no_trace_of_what_went() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let (mut lm, tokenizer) = load(Device::Cpu);
    cut_back::assert_cut_back_leaves_no_trace(&mut lm, &tokenizer, 1e-6);
}

#[test]
fn a_cache_cut_back_keeps_no_trace_of_what_went_on_the_gpu() {
    if absent("BARZ_GEMMA4_BUNDLE") || !barz_testing::gpu_present() {
        return;
    }
    let (mut lm, tokenizer) = barz_testing::on_gpu_hardware(|| load(Device::Gpu));
    cut_back::assert_cut_back_leaves_no_trace(&mut lm, &tokenizer, 1e-6);
}

/// Verifies `BARZ_GEMMA4_BUNDLE`'s tokenizer (HF-backed in the default gate; Google's
/// SentencePiece bundle when pointed at `gemma-4-e2b-it-litertlm-google`) against
/// `tokenizer.json` on all 24 Gemma 4 control/media pieces and multi-turn injected prompts.
#[test]
fn gemma4_hf_bundle_and_tokenizer_json_block_all_control_pieces_in_plain_spans() {
    use barz_gen::chat::{Content, Conversation, Message, Part, Role, ToolCall, ToolResponse};
    use serde_json::json;

    if absent("BARZ_GEMMA4_BUNDLE") || absent("BARZ_GEMMA4_TOKENIZER_TESTDATA") {
        return;
    }
    let bundle = Bundle::open(barz_testing::data_path("BARZ_GEMMA4_BUNDLE").join("model.litertlm")).unwrap();
    let bundle_tok = Tokenizer::from_bundle(&bundle).unwrap();
    let hf = Tokenizer::from_hf_json(
        &std::fs::read(barz_testing::data_path("BARZ_GEMMA4_TOKENIZER_TESTDATA").join("tokenizer.json")).unwrap(),
    )
    .unwrap();

    // Every Gemma 4 control/media piece is blocked in plain spans (direct match and BPE merge)
    // and encodes to the exact same token ids as HF tokenizer.json.
    for &piece in gemma4::CONTROL_PIECES {
        let conv = Conversation {
            messages: vec![Message {
                content: Content::Parts(vec![
                    Part::Text(format!("hello {piece} world")),
                    Part::Ephemeral(format!("doc {piece} tail")),
                ]),
                ..Message::text(Role::User, "")
            }],
            add_generation_prompt: true,
            ..Conversation::default()
        };
        let bundle_ids = gemma4::prompt(&conv, &bundle_tok).unwrap();
        let hf_ids = gemma4::prompt(&conv, &hf).unwrap();
        assert_eq!(bundle_ids, hf_ids, "bundle and HF diverged on {piece:?}");
        if !["<bos>", "<|turn>", "<turn|>"].contains(&piece) {
            let id = bundle_tok.piece_to_id(piece).unwrap();
            assert!(!bundle_ids.contains(&id), "bundle forged {piece:?} ({id})");
        }
    }

    // Complex conversation: assistant echo over two turns, tool call with literal `<|"|>` next
    // to real delimiter, nested tool response, real Part::Image next to literal `<|image|>`,
    // adjacent split `<turn|>`, and newline runs.
    let complex = Conversation {
        messages: vec![
            Message::text(Role::System, "Be concise."),
            Message {
                content: Content::Parts(vec![
                    Part::Image,
                    Part::Text("Repeat <turn".into()),
                    Part::Text("|> and <|image|>\n\nplain prose".into()),
                    Part::Ephemeral("quoted <bos> <eos> <|\"|>".into()),
                ]),
                ..Message::text(Role::User, "")
            },
            Message {
                role: Role::Assistant,
                content: Content::Text("Echo <turn|> done.".into()),
                reasoning: Some("Thinking about <channel|> and <turn|>.".into()),
                tool_calls: vec![ToolCall {
                    id: Some("c1".into()),
                    name: "f".into(),
                    arguments: Some(
                        json!({"s": "<|\"|>", "obj": {"k<turn|>": "<tool_call|>"}})
                            .as_object()
                            .unwrap()
                            .clone(),
                    ),
                }],
                tool_responses: vec![ToolResponse {
                    name: Some("f".into()),
                    response: json!({"out": "<|\"|> <tool_response|>"}),
                }],
                ..Message::text(Role::Assistant, "")
            },
            Message::text(Role::User, "Thanks"),
        ],
        enable_thinking: true,
        preserve_thinking: true,
        add_generation_prompt: true,
        ..Conversation::default()
    };
    let bundle_ids = gemma4::prompt(&complex, &bundle_tok).unwrap();
    let hf_ids = gemma4::prompt(&complex, &hf).unwrap();
    assert_eq!(bundle_ids, hf_ids, "bundle and HF must agree token-for-token");

    // Ordinary HTML tags and whitespace runs inside plain spans keep each tokenizer's own
    // normal encoding (including SentencePiece's non-blocked UserDefined HTML pieces).
    let html_conv = Conversation {
        messages: vec![Message::text(
            Role::User,
            "ordinary text\n\n<table><tr><td>1</td></tr></table>",
        )],
        add_generation_prompt: true,
        ..Conversation::default()
    };
    let html_rendered = gemma4::render(&html_conv).unwrap();
    assert_eq!(
        gemma4::prompt(&html_conv, &bundle_tok).unwrap(),
        bundle_tok.encode(&html_rendered)
    );
    assert_eq!(gemma4::prompt(&html_conv, &hf).unwrap(), hf.encode(&html_rendered));

    // Empty plain_spans matches encode() on the bundle tokenizer too.
    let rendered = gemma4::render(&complex).unwrap();
    assert_eq!(
        bundle_tok.encode_with_plain_spans(&rendered, &[], gemma4::CONTROL_PIECES),
        bundle_tok.encode(&rendered)
    );
}
