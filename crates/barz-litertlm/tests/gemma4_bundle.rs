//! barz-litertlm on the Gemma 4 E2B bundle barz converts (models/conversions/): its sections
//! read through the verified header, its tokenizer identical to the published one, and its
//! models compiled with their weights mapped from the bundle, the decoder reusing the
//! embedder's.
//!
//! The bundle is test data of the checks' shell only (flake.nix, `testEnv`); a plain
//! `cargo test` skips these. Not on aarch64-linux, which has no converter.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_litert::{Accelerators, CompiledModel, Environment, Error as LiteRtError};
use barz_litertlm::{Bundle, SectionType};
use std::path::PathBuf;

/// Whether this test's data is absent: the checks' shell sets it (flake.nix, `testEnv`), the
/// development shell does not, to stay light. A plain `cargo test` there skips the test, saying
/// so; `provable check` always runs it.
fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

fn bundle() -> Bundle {
    let dir = PathBuf::from(std::env::var("BARZ_GEMMA4_BUNDLE").expect("the checks' shell sets BARZ_GEMMA4_BUNDLE"));
    Bundle::open(dir.join("model.litertlm")).unwrap()
}

const EMBEDDER: &str = "tf_lite_embedder";
const DECODER: &str = "tf_lite_prefill_decode";

/// The embedding of `token`, from an embedder compiled with its weights mapped.
fn embed(compiled: &CompiledModel, token: i32) -> Vec<f32> {
    let mut input = compiled.input_buffer(0, 0).unwrap();
    let mut output = compiled.output_buffer(0, 0).unwrap();
    input.write::<i32>().unwrap()[0] = token;
    compiled.run(0, &[&input], &mut [&mut output]).unwrap();
    output.read::<f32>().unwrap().to_vec()
}

fn compile_embedder(bundle: &Bundle, env: &Environment, accelerators: Accelerators) -> CompiledModel {
    let model = bundle.model(env, EMBEDDER).unwrap();
    CompiledModel::with_external_weights(model, accelerators, &bundle.external_weights(EMBEDDER)).unwrap()
}

#[test]
fn reads_every_section() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let bundle = bundle();
    assert_eq!(bundle.version, (1, 9, 0));
    assert_eq!(bundle.sections.len(), 14);
    let count = |kind| bundle.sections.iter().filter(|s| s.kind == kind).count();
    assert_eq!(count(SectionType::TfliteModel), 6);
    assert_eq!(count(SectionType::TfliteWeights), 5);
    assert_eq!(count(SectionType::HfTokenizerZlib), 1);
    assert_eq!(count(SectionType::LlmMetadataProto), 1);
    assert_eq!(count(SectionType::ExecutorMetadataProto), 1);
    for model in [
        DECODER,
        EMBEDDER,
        "tf_lite_per_layer_embedder",
        "tf_lite_vision_encoder",
        "tf_lite_vision_adapter",
    ] {
        assert!(
            bundle.section(SectionType::TfliteModel, Some(model)).is_some(),
            "{model}"
        );
        assert!(
            bundle.section(SectionType::TfliteWeights, Some(model)).is_some(),
            "{model}'s weights"
        );
    }
    // The decoder can name its own weights and the embedder's, which it shares.
    let groups: Vec<_> = bundle
        .external_weights(DECODER)
        .groups
        .into_iter()
        .map(|g| g.name)
        .collect();
    assert!(groups.contains(&"tflite_weights".to_string()));
    assert!(groups.contains(&"tflite_weights:tf_lite_embedder".to_string()));
}

#[test]
fn holds_the_published_tokenizer() {
    if absent("BARZ_GEMMA4_BUNDLE") || absent("BARZ_GEMMA4_TOKENIZER_TESTDATA") {
        return;
    }
    let published = PathBuf::from(std::env::var("BARZ_GEMMA4_TOKENIZER_TESTDATA").unwrap()).join("tokenizer.json");
    let inflated = bundle().hf_tokenizer_json().unwrap().expect("an HF tokenizer section");
    assert!(
        inflated == std::fs::read(published).unwrap(),
        "the bundle's tokenizer differs from the published one"
    );
}

#[test]
fn embeds_with_weights_mapped_from_the_bundle() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let bundle = bundle();
    let env = Environment::new().unwrap();
    let embedder = compile_embedder(&bundle, &env, Accelerators::CPU);
    let (bos, turn) = (embed(&embedder, 2), embed(&embedder, 105));
    assert_eq!(bos.len(), 1536);
    assert!(bos.iter().chain(&turn).all(|x| x.is_finite()));
    assert!(
        bos.iter().any(|&x| x != 0.0),
        "a zero embedding: the weights were not read"
    );
    assert_ne!(bos, turn, "two tokens, one embedding");
    assert_eq!(embed(&embedder, 2), bos, "the same token embeds the same");
}

/// The GPU reads mapped weights through the runtime's weight loader, a C++ object it calls
/// into, so its accelerator must be built from the runtime's own source. With v2.4.2's
/// accelerators (built in October, before the loader's methods stopped returning
/// absl::Status) this crashed inside the accelerator; LiteRT is now pinned where its
/// accelerators were rebuilt (nix/litert/sources.nix).
///
/// On Linux, Google's prebuilt WebGPU accelerator of the same commit crashed here too, so the
/// flake builds that one from the runtime's source (nix/litert/webgpu), with weights
/// converted on the GPU, without which its delegate refuses mapped weights.
///
/// Linux needs a GPU device (/dev/dri). Without one, as inside a provable check, Vulkan
/// offers only Mesa's llvmpipe, whose largest storage buffer binding (128 MiB) is smaller
/// than the embedding table (192 MiB), so the delegate cannot place it and the test skips.
/// `examples/gpu_embed.rs` shows the device chosen, with LiteRT's debug log.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn embeds_on_the_gpu_as_on_the_cpu() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    if cfg!(target_os = "linux") && !std::path::Path::new("/dev/dri").exists() {
        eprintln!("skipped: no GPU device (/dev/dri), and llvmpipe cannot hold the embedding table");
        return;
    }
    let bundle = bundle();
    let env = Environment::new().unwrap();
    let cpu = embed(&compile_embedder(&bundle, &env, Accelerators::CPU), 2364);
    let gpu = embed(
        &compile_embedder(&bundle, &env, Accelerators::GPU | Accelerators::CPU),
        2364,
    );
    let worst = cpu.iter().zip(&gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let scale = cpu.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    assert!(
        worst <= 1e-2 * scale,
        "GPU differs from CPU by {worst} (largest value {scale})"
    );
}

#[test]
fn compiles_the_decoder_with_the_embedders_weights_shared() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let bundle = bundle();
    let env = Environment::new().unwrap();
    let decoder = bundle.model(&env, DECODER).unwrap();
    CompiledModel::with_external_weights(decoder, Accelerators::CPU, &bundle.external_weights(DECODER)).unwrap();
}

#[test]
fn does_not_compile_without_its_weights() {
    if absent("BARZ_GEMMA4_BUNDLE") {
        return;
    }
    let bundle = bundle();
    let env = Environment::new().unwrap();
    let model = bundle.model(&env, EMBEDDER).unwrap();
    let err = CompiledModel::new(model, Accelerators::CPU).err();
    assert!(
        matches!(err, Some(LiteRtError::Status { .. })),
        "compiled without its weight file: {err:?}"
    );
}
