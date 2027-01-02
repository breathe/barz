//! End-to-end `Agent` test on Gemma 4 12B 8-bit on MLX (macOS GPU): verifies `ToolGrammar`
//! with an image present, multi-round tool call reusing the cached image prefix, follow-up
//! turn reusing the cached image prefix, and explicit refusal of unsupported media (video).
#![cfg(all(
    feature = "mlx",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

use barz_agent::gemma4::Gemma4;
use barz_agent::{Agent, AgentOptions, Audio, Error as AgentError, Image, Media, Video};
use barz_gen::causal_lm::Input;
use barz_gen::models::gemma4::RenderOptions;
use barz_gen::models::gemma4::mlx::audio::Gemma4MlxAudio;
use barz_gen::models::gemma4::mlx::vision::Gemma4MlxVision;
use barz_gen::models::gemma4::mlx::{Device, Gemma4Mlx, Options, Weights};
use barz_gen::tokenizer::Tokenizer;
use barz_testing::absent;
use serde_json::json;
use std::path::Path;
use std::sync::{Arc, Mutex};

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

#[test]
fn gemma4_12b_mlx_agent_runs_tool_grammar_with_images_and_reuses_image_prefix_on_the_gpu() {
    if absent("BARZ_GEMMA4_12B_MLX_8BIT")
        || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA")
        || !barz_testing::gpu_present()
    {
        return;
    }
    let dir = barz_testing::data_path("BARZ_GEMMA4_12B_MLX_8BIT");
    let images_dir = barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA");
    let photo = load_image(&images_dir.join("images/coffee.png"));
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();

    let lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 2048,
        },
    )
    .unwrap();
    let render_options = RenderOptions::from_dir(&dir).unwrap();
    assert!(
        render_options.close_empty_thought,
        "12B model directory must enable close_empty_thought from chat_template.jinja"
    );
    let vision = Gemma4MlxVision::load(&dir, Device::Gpu, Weights::Stored).unwrap();
    let format = Gemma4::new(tokenizer, Some(Box::new(vision)), 140).render_options(render_options);
    let mut agent = Agent::new(
        lm,
        format,
        AgentOptions {
            max_tokens: 128,
            ..AgentOptions::default()
        },
    )
    .unwrap();

    agent.system(
        "You are a concise visual assistant. Whenever the user asks you to log or record an \
         object seen in an image, you MUST call the `record_item` tool with the item name, \
         then confirm in one short sentence.",
    );

    let recorded: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded_cb = recorded.clone();
    agent.tool(
        json!({
            "type": "function",
            "function": {
                "name": "record_item",
                "description": "Records the primary drink or object visible in the photo.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "item": {
                            "type": "string",
                            "description": "Short name of the main object or drink in the image."
                        }
                    },
                    "required": ["item"]
                }
            }
        }),
        move |args| {
            let item = args.get("item").and_then(|v| v.as_str()).unwrap_or("").to_string();
            recorded_cb.lock().unwrap().push(item.clone());
            json!({"status": "logged", "item": item, "ticket": 42})
        },
    );

    // Turn 1: image + grammar-constrained tool call + tool result reusing cached image prefix.
    let reply1 = agent
        .send_with(
            "Record the main drink shown in this image using the record_item tool, and tell me the ticket number.",
            &[Media::Image(photo.clone())],
            |_| {},
        )
        .unwrap();
    eprintln!("12B agent turn 1: {reply1:?}, recorded={:?}", recorded.lock().unwrap());
    assert!(
        reply1.tool_calls >= 1,
        "expected ToolGrammar tool call with image present: {reply1:?}"
    );
    let items = recorded.lock().unwrap().clone();
    assert!(!items.is_empty(), "tool callback was not invoked");
    let lower_item = items[0].to_lowercase();
    assert!(
        lower_item.contains("coffee") || lower_item.contains("espresso") || lower_item.contains("cup"),
        "expected coffee/cup in tool arg, got {:?}",
        items
    );
    assert!(
        reply1.text.contains("42"),
        "expected ticket number 42 in final answer, got {:?}",
        reply1.text
    );
    // The second round (after tool response) must reuse the cached image prefix (only rewinding
    // the model's generated tool-call stop/channel suffix, never back into the image).
    let plan1 = agent.session().last_plan().expect("plan after turn 1");
    let last_img = agent
        .session()
        .inputs()
        .iter()
        .rposition(|i| matches!(i, Input::Embedding(..)))
        .expect("image embeddings in session");
    eprintln!("12B agent turn 1 plan={plan1:?}, last_img={last_img}");
    assert!(
        plan1.keep > last_img,
        "tool result round must keep past image end ({last_img}): {plan1:?}"
    );

    // Turn 2: follow-up text turn reuses cached image prefix too.
    let reply2 = agent
        .send("Is there a saucer under the cup? Answer yes or no.", &[], |_| {})
        .unwrap();
    let plan2 = agent.session().last_plan().expect("plan after turn 2");
    eprintln!("12B agent turn 2: {reply2:?}, plan={plan2:?}");
    assert!(
        plan2.keep > last_img,
        "follow-up turn must keep past image end ({last_img}): {plan2:?}"
    );
    assert!(
        reply2.text.to_lowercase().contains("yes"),
        "expected yes for saucer in coffee.png, got {:?}",
        reply2.text
    );

    // Unsupported media (video) stays refused cleanly.
    let dummy_video = Video {
        frames: vec![photo],
        seconds: vec![0.0],
    };
    let err = agent
        .send_with("Describe this video.", &[Media::Video(dummy_video)], |_| {})
        .unwrap_err();
    assert!(
        matches!(err, AgentError::Format(ref msg) if msg.contains("no video")),
        "expected video refusal, got {err:?}"
    );
}

#[test]
fn gemma4_12b_mlx_agent_takes_audio_and_mixed_image_audio_and_reuses_prefix_on_the_gpu() {
    if absent("BARZ_GEMMA4_12B_MLX_8BIT")
        || absent("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA")
        || absent("BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA")
        || !barz_testing::gpu_present()
    {
        return;
    }
    let dir = barz_testing::data_path("BARZ_GEMMA4_12B_MLX_8BIT");
    let images_dir = barz_testing::data_path("BARZ_GEMMA4_VISION_REFERENCE_TESTDATA");
    let audio_dir = barz_testing::data_path("BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA");
    let photo = load_image(&images_dir.join("images/coffee.png"));
    let clip = Audio::from_wav_file(&audio_dir.join("clips/andrew_keen.wav")).unwrap();
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();

    let lm = Gemma4Mlx::load(
        &dir,
        Options {
            device: Device::Gpu,
            weights: Weights::Stored,
            max_positions: 2048,
        },
    )
    .unwrap();
    let render_options = RenderOptions::from_dir(&dir).unwrap();
    let vision = Gemma4MlxVision::load(&dir, Device::Gpu, Weights::Stored).unwrap();
    let audio = Gemma4MlxAudio::load(&dir).unwrap();
    let format = Gemma4::new(tokenizer, Some(Box::new(vision)), 70)
        .audio(Box::new(audio))
        .render_options(render_options);
    let mut agent = Agent::new(
        lm,
        format,
        AgentOptions {
            max_tokens: 96,
            ..AgentOptions::default()
        },
    )
    .unwrap();

    // Turn 1: mixed image + audio in one user turn.
    let reply1 = agent
        .send_with(
            "In one sentence, name the drink in the image and the speaker's name in the audio.",
            &[Media::Image(photo), Media::Audio(clip)],
            |_| {},
        )
        .unwrap();
    eprintln!("12B audio+image turn 1: {:?}", reply1.text);
    let lower1 = reply1.text.to_lowercase();
    assert!(
        lower1.contains("coffee") || lower1.contains("espresso") || lower1.contains("cup"),
        "expected drink from image, got {:?}",
        reply1.text
    );
    assert!(
        lower1.contains("andrew"),
        "expected speaker name Andrew from audio, got {:?}",
        reply1.text
    );

    let last_img = agent
        .session()
        .inputs()
        .iter()
        .rposition(|i| matches!(i, Input::Embedding(..)))
        .expect("vision embeddings in session");
    let last_aud = agent
        .session()
        .inputs()
        .iter()
        .rposition(|i| matches!(i, Input::CausalEmbedding(..)))
        .expect("causal audio embeddings in session");
    assert!(last_aud > last_img);

    // Turn 2: follow-up question reuses both the cached image and audio prefixes.
    let reply2 = agent
        .send(
            "Which U.S. state did the speaker mention? Answer in one word.",
            &[],
            |_| {},
        )
        .unwrap();
    let plan2 = agent.session().last_plan().expect("plan after turn 2");
    eprintln!(
        "12B audio+image turn 2: {:?}, plan={plan2:?}, last_aud={last_aud}",
        reply2.text
    );
    assert!(
        plan2.keep > last_aud,
        "follow-up turn must keep past audio end ({last_aud}): {plan2:?}"
    );
    assert!(
        reply2.text.to_lowercase().contains("california"),
        "expected California from audio, got {:?}",
        reply2.text
    );
}
