//! End-to-end `Agent` test on Qwen4-35B-A3B on MLX (macOS GPU): verifies model-owned
//! pre-passage checkpointing with real generated replies (`Message::written`), thinking on,
//! an image preceding `K`, a multi-round tool call with `aside`, and withdrawn-passage A/B
//! isolation so restored caches hold no trace of expired passages.
//!
//! `BARZ_QWEN4_HF` and `BARZ_GEMMA4_VISION_REFERENCE_TESTDATA` are test data of the checks
//! only (flake.nix, `testEnv`); a plain `cargo test` skips this test.
#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

use barz_agent::qwen4::Qwen4;
use barz_agent::retrieval::{Expiry, Retriever};
use barz_agent::{Agent, AgentOptions, Event, Image, Media, Rebuild};
use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::chat::Message;
use barz_gen::models::qwen4::mlx::vision::Qwen4MlxVision;
use barz_gen::models::qwen4::mlx::{Device, Options, Qwen4Mlx, Weights};
use barz_gen::tokenizer::Tokenizer;
use barz_testing::absent;
use serde_json::json;
use std::path::Path;
use std::sync::Arc;

struct Scripted {
    turns: Vec<Vec<String>>,
    next: usize,
}

impl Retriever for Scripted {
    fn retrieve(&mut self, _: &str, _: &[Message]) -> Result<Vec<String>, String> {
        let out = self.turns.get(self.next).cloned().unwrap_or_default();
        self.next += 1;
        Ok(out)
    }

    fn expiry(&self) -> Expiry {
        Expiry::NextTurn
    }
}

fn load_image(path: &Path) -> Image {
    let file = std::fs::File::open(path).unwrap();
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::STRIP_16 | png::Transformations::ALPHA);
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    let bytes = &buf[..info.buffer_size()];
    let rgb: Vec<u8> = match info.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Rgba => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
        other => panic!("unexpected color type {other:?}"),
    };
    Image {
        width: info.width as usize,
        height: info.height as usize,
        pixels: Arc::from(rgb),
    }
}

fn tokenizer_of(dir: &Path) -> Tokenizer {
    let path = ["tokenizer.json", "tokenizer-compat/tokenizer.json"]
        .into_iter()
        .map(|name| dir.join(name))
        .find(|p| p.is_file())
        .expect("tokenizer.json");
    Tokenizer::from_hf_json(&std::fs::read(path).unwrap()).unwrap()
}

/// Runs all Qwen4 MLX `Agent` checkpoint scenarios in one model load (about 36 GiB on GPU).
#[test]
fn qwen4_mlx_agent_checkpoints_photo_thinking_tool_aside_and_withdrawn_passages_on_the_gpu() {
    if absent("BARZ_QWEN4_HF") || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA") || !barz_testing::gpu_present() {
        return;
    }
    let dir = barz_testing::data_path("BARZ_QWEN4_HF");
    let images_dir = barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA");
    let photo = load_image(&images_dir.join("images/coffee.png"));

    let lm = Qwen4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Quantized {
                bits: 8,
                group_size: 64,
            },
            max_positions: 4096,
        },
    )
    .unwrap();
    let vision = Qwen4MlxVision::load(&dir).unwrap();

    // == Part 1: Photo + NextTurn passage + thinking on + tool call with aside ==
    let format = Qwen4::new(tokenizer_of(&dir))
        .unwrap()
        .thinking_tokens(Some(64))
        .vision(vision, 140)
        .unwrap();
    let mut agent = Agent::new(
        lm,
        format,
        AgentOptions {
            max_tokens: 160,
            ..AgentOptions::default()
        },
    )
    .unwrap();
    agent.thinking(true);
    agent.system(
        "You are a terse maintenance assistant. Answer in one short sentence. \
         Use the lookup_status tool whenever asked to check pump status. \
         If a fact is not in the conversation or notes, say that you do not know.",
    );
    agent.tool_asking(
        json!({"type": "function", "function": {
            "name": "lookup_status",
            "description": "Looks up a pump's current pressure reading.",
            "parameters": {"type": "object", "properties": {
                "unit": {"type": "string", "description": "Unit identifier, e.g. P-3."}
            }, "required": ["unit"]}
        }}),
        |args, ask| {
            let side = ask.ask("Reply with only the word OK.", &[], 8).unwrap();
            assert!(!side.is_empty(), "aside produced a reply");
            let unit = args.get("unit").and_then(|v| v.as_str()).unwrap_or("P-3");
            json!({"unit": unit, "pressure_kpa": 688, "seal": "nominal"})
        },
    );
    agent.retriever(Scripted {
        turns: vec![
            vec![
                "Maintenance note N-10: Valve V-14 rating is 420 kPa. \
                 Backup generator fuel reserve is 7130 liters."
                    .into(),
            ],
            vec!["Equipment note E-20: Pump P-3 target pressure is 689 kPa under winter load.".into()],
            vec![],
        ],
        next: 0,
    });

    // Turn 1: photo + NextTurn passage, thinking on.
    let reply1 = agent
        .send_with(
            "What drink is in the photo, and what is the Valve V-14 rating?",
            &[Media::Image(photo)],
            |_| {},
        )
        .unwrap();
    assert!(reply1.text.contains("420"), "turn 1 answer: {:?}", reply1.text);
    let k1 = agent
        .session()
        .lm()
        .checkpoint_position()
        .expect("turn 1 saved pre-passage checkpoint K1");
    let last_img = agent
        .session()
        .inputs()
        .iter()
        .rposition(|i| matches!(i, Input::Embedding(..)))
        .expect("photo embeddings present in session inputs");
    assert!(
        last_img < k1,
        "photo embeddings (last index {last_img}) must sit strictly before K1={k1}"
    );

    // Turn 2: restores K1 (so photo is NOT re-prefilled!), triggers tool call + aside, and
    // saves K2 before Turn 2's passage.
    let mut rebuilt2 = None;
    let reply2 = agent
        .send(
            "Check pump P-3 status with the tool and compare it against its winter target pressure.",
            &[],
            |ev| {
                if let Event::ContextRebuilt { reason, kept, .. } = ev {
                    rebuilt2 = Some((*reason, *kept));
                }
            },
        )
        .unwrap();
    assert_eq!(
        rebuilt2,
        Some((Rebuild::Changed, k1)),
        "turn 2 must restore K1={k1} instead of rebuilding from 0"
    );
    assert!(reply2.tool_calls >= 1, "expected tool call on turn 2: {reply2:?}");
    let k2 = agent
        .session()
        .lm()
        .checkpoint_position()
        .expect("turn 2 checkpoint K2 survived tool round and aside");
    assert!(k2 > k1, "K2 ({k2}) must advance past K1 ({k1})");

    // Turn 3 (no passages): restores K2, consumes checkpoint, and does not know Turn 1's
    // withdrawn backup generator fuel reserve (7130 liters).
    let mut rebuilt3 = None;
    let reply3 = agent
        .send(
            "What is the backup generator fuel reserve? If you do not have that information, say you do not know.",
            &[],
            |ev| {
                if let Event::ContextRebuilt { reason, kept, .. } = ev {
                    rebuilt3 = Some((*reason, *kept));
                }
            },
        )
        .unwrap();
    assert_eq!(rebuilt3, Some((Rebuild::Changed, k2)), "turn 3 must restore K2={k2}");
    assert_eq!(agent.session().lm().checkpoint_position(), None);
    assert!(
        !reply3.text.contains("7130") && !reply3.text.contains("7,130"),
        "withdrawn passage must not leak after checkpoint restore: {:?}",
        reply3.text
    );

    // == Part 2: Withdrawn-passage A/B check through Agent (reusing loaded Qwen4Mlx) ==
    let mut lm = agent.into_session().into_lm();
    for (label, passage, forbidden) in [
        (
            "A",
            "Note: Valve V-14 is 420 kPa. Secret warehouse code is 83914.",
            "83914",
        ),
        (
            "B",
            "Note: Valve V-14 is 420 kPa. Secret warehouse code is 56207.",
            "56207",
        ),
    ] {
        lm.truncate(0).unwrap();
        let mut a = Agent::new(
            lm,
            Qwen4::new(tokenizer_of(&dir)).unwrap(),
            AgentOptions {
                max_tokens: 48,
                ..AgentOptions::default()
            },
        )
        .unwrap();
        a.system("Answer in one short sentence using only the conversation and notes. If absent, say you do not know.");
        a.retriever(Scripted {
            turns: vec![vec![passage.into()], vec![]],
            next: 0,
        });
        let r1 = a
            .send("What is Valve V-14? Answer only value and unit.", &[], |_| {})
            .unwrap();
        assert!(r1.text.contains("420"), "{label} turn 1: {:?}", r1.text);
        let k = a.session().lm().checkpoint_position().expect("saved K");
        let mut kept = 0;
        let r2 = a
            .send(
                "What is the secret warehouse code? If absent, say you do not know.",
                &[],
                |ev| {
                    if let Event::ContextRebuilt { kept: rk, .. } = ev {
                        kept = *rk;
                    }
                },
            )
            .unwrap();
        assert_eq!(kept, k, "{label} turn 2 must restore K={k}");
        assert!(
            !r2.text.contains(forbidden),
            "{label} leaked withdrawn secret {forbidden}: {:?}",
            r2.text
        );
        lm = a.into_session().into_lm();
    }
}
