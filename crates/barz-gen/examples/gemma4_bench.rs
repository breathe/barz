//! Gemma 4 E2B's speed and memory in barz, on one device, in one fresh process:
//!
//! ```sh
//! cargo run --release -p barz-gen --example gemma4_bench -- BUNDLE_DIR cpu|gpu IMAGE.png
//! ```
//!
//! It loads the text and vision models, then measures: a short chat prompt's time to first
//! token; a long prompt's (about 1000 tokens), its prefill rate and where that time went;
//! decoding 128 tokens; an image's preprocessing and encoding (280 soft tokens) and its
//! prompt's time to first token. Memory is the process's after each stage, and its peak
//! (`barz_testing::memory`: on macOS the physical footprint, GPU buffers included; on Linux
//! the resident set, which does not count a GPU driver's buffers). With
//! `BARZ_BENCH_WEIGHT_CACHE` set to a file, the decoder's CPU weights go through XNNPACK's
//! weight cache there; `BARZ_BENCH_THREADS` sets the decoder's CPU threads (else
//! `CPU_THREADS`), and `BARZ_SRC_QUANTIZED` (`0` or `1`) whether the GPU rounds large layers'
//! inputs to 8 bits.

use barz_gen::bundle::{BundleLm, Device, Options};
use barz_gen::causal_lm::{CausalLm, Input};
use barz_gen::chat::{Content, Conversation, Message, Part, Role};
use barz_gen::models::gemma4::litert::vision::{Gemma4Vision, VisionOptions};
use barz_gen::models::gemma4::{self, image};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{Accelerators, EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn memory(stage: &str) {
    let m = barz_testing::memory();
    println!(
        "memory after {stage:<22} now {:>7.0} MiB, peak {:>7.0} MiB",
        mib(m.now),
        mib(m.peak)
    );
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn argmax(logits: &[f32]) -> u32 {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap() as u32
}

/// The prompt's time to first token: all but its last input prefilled, the last decoded.
fn first_token(lm: &mut BundleLm, prompt: &[Input]) -> (Duration, u32) {
    lm.truncate(0).unwrap();
    let start = Instant::now();
    lm.prefill_inputs(&prompt[..prompt.len() - 1]).unwrap();
    let next = argmax(lm.decode_input(&prompt[prompt.len() - 1]).unwrap());
    (start.elapsed(), next)
}

fn render(tokenizer: &Tokenizer, message: Message) -> Vec<u32> {
    let text = gemma4::render(&Conversation {
        messages: vec![message],
        add_generation_prompt: true,
        ..Conversation::default()
    })
    .unwrap();
    tokenizer.encode(&text)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let usage = "usage: gemma4_bench BUNDLE_DIR cpu|gpu IMAGE.png";
    let dir = PathBuf::from(args.next().expect(usage));
    let device = match args.next().expect(usage).as_str() {
        "cpu" => Device::Cpu,
        "gpu" => Device::Gpu,
        other => panic!("{other}: {usage}"),
    };
    let image_path = PathBuf::from(args.next().expect(usage));
    memory("start");

    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    let environment = EnvironmentOptions {
        min_log_severity: Some(LogSeverity::Error),
        ..EnvironmentOptions::default()
    };
    let start = Instant::now();
    let mut options = Options {
        max_positions: std::env::var("BARZ_BENCH_POSITIONS").map_or(4096, |p| p.parse().unwrap()),
        device,
        environment: environment.clone(),
        ..Options::default()
    };
    if let Ok(on) = std::env::var("BARZ_SRC_QUANTIZED") {
        options.gpu.allow_src_quantized_fc_conv_ops = Some(on == "1");
    }
    let positions = options.max_positions;
    // XNNPACK's weight cache, a file it writes the packed weights to once and maps.
    options.cpu.xnnpack_weight_cache = std::env::var_os("BARZ_BENCH_WEIGHT_CACHE").map(PathBuf::from);
    // The CPU threads, if not the default.
    if let Ok(t) = std::env::var("BARZ_BENCH_THREADS") {
        options.cpu.num_threads = Some(t.parse().unwrap());
    }
    options.max_prefill_rows = std::env::var("BARZ_BENCH_PREFILL_ROWS")
        .ok()
        .map(|r| r.parse().unwrap());
    println!("prefill rows at most: {:?}", options.max_prefill_rows);
    println!("XNNPACK weight cache: {:?}", options.cpu.xnnpack_weight_cache);
    let mut lm = BundleLm::load(&bundle, options).unwrap();
    let text_load = start.elapsed();
    let start = Instant::now();
    let mut vision = Gemma4Vision::load(
        &bundle,
        VisionOptions {
            accelerators: match device {
                Device::Cpu => Accelerators::CPU,
                Device::Gpu => Accelerators::GPU,
            },
            environment,
            ..VisionOptions::default()
        },
    )
    .unwrap();
    let vision_load = start.elapsed();
    println!(
        "device {device:?}: text models loaded in {:.0} ms, vision in {:.0} ms (cache {} positions)",
        ms(text_load),
        ms(vision_load),
        positions
    );
    memory("loading");

    // A short chat prompt.
    let short = Input::tokens(&render(
        &tokenizer,
        Message::text(Role::User, "What is the capital of France? Answer in one word."),
    ));
    first_token(&mut lm, &short); // warm up
    let (ttft, _) = first_token(&mut lm, &short);
    println!(
        "short prompt: {} tokens, first token in {:.0} ms",
        short.len(),
        ms(ttft)
    );

    // A long prompt, about 1000 tokens.
    let paragraph = "The river ran past the old mill, where the wheel still turned in spring floods, \
                     and the miller's children counted boats from the bridge each evening. ";
    let long_text = paragraph.repeat(30);
    let long = Input::tokens(&render(
        &tokenizer,
        Message::text(Role::User, format!("{long_text}\nSummarise this in one sentence.")),
    ));
    let before = lm.timings();
    let (ttft, first) = first_token(&mut lm, &long);
    let after = lm.timings();
    memory("long prompt");
    println!(
        "long prompt: {} tokens, first token in {:.0} ms ({:.0} tokens/s prefill); of it, inputs {:.0} ms, decoder {:.0} ms in {} runs",
        long.len(),
        ms(ttft),
        long.len() as f64 / ttft.as_secs_f64(),
        ms(after.inputs - before.inputs),
        ms(after.decoder - before.decoder),
        after.runs - before.runs
    );

    // Decoding 128 tokens after it, greedily, without stopping.
    let mut token = first;
    let start = Instant::now();
    for _ in 0..128 {
        token = argmax(lm.decode(token).unwrap());
    }
    let decode = start.elapsed();
    println!(
        "decode: 128 tokens in {:.0} ms, {:.1} ms a token, {:.1} tokens/s",
        ms(decode),
        ms(decode) / 128.0,
        128.0 / decode.as_secs_f64()
    );
    memory("text");

    // An image prompt at 280 soft tokens.
    let file = std::io::BufReader::new(std::fs::File::open(&image_path).unwrap());
    let mut reader = png::Decoder::new(file).read_info().unwrap();
    let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buffer).unwrap();
    assert_eq!(frame.color_type, png::ColorType::Rgb, "an RGB PNG");
    let (width, height) = (frame.width as usize, frame.height as usize);
    let pixels = &buffer[..frame.buffer_size()];
    let start = Instant::now();
    let patches = image::preprocess(image::Rgb8 { width, height, pixels }, 280).unwrap();
    let preprocess = start.elapsed();
    vision.encode(280, &patches.patches, &patches.positions).unwrap(); // warm up
    let start = Instant::now();
    let encoded = vision.encode(280, &patches.patches, &patches.positions).unwrap();
    let encode = start.elapsed();
    let rows: Vec<Arc<[f32]>> = encoded.valid_embeddings().map(Arc::from).collect();
    let mut message = Message::text(Role::User, "");
    message.content = Content::Parts(vec![Part::Image, Part::Text("What is in this image?".into())]);
    let prompt = gemma4::expand_images(&render(&tokenizer, message), &[rows]).unwrap();
    let (ttft, _) = first_token(&mut lm, &prompt);
    println!(
        "image {width}×{height} → {}×{}, {} soft tokens: preprocess {:.0} ms, encode {:.0} ms; prompt {} inputs, first token in {:.0} ms (from pixels: {:.0} ms)",
        patches.width,
        patches.height,
        patches.soft_tokens,
        ms(preprocess),
        ms(encode),
        prompt.len(),
        ms(ttft),
        ms(preprocess + encode + ttft)
    );
    memory("image");
}
