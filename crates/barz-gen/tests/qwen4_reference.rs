//! Qwen4-35B-A3B on LiteRT, from Google's published LiteRT-LM bundle
//! (models/sources/qwen4-35b-a3b-litertlm-google.nix), measured against transformers in
//! float32 on Alibaba's published weights (nix/testdata/qwen4-reference.nix).
//!
//! Teacher-forced, through `reference::measure`: every token of all seven texts decoded one
//! at a time (`all decoded`), the long text prefilled but for its last 64 tokens, and each
//! text prefilled to four cuts through it. KL against the float reference is over the
//! reference's top 64 tokens plus one residual bucket (a lower bound of full-vocab KL);
//! within-bundle prefill against decode (`Paths`) is KL over the whole vocabulary.
//!
//! macOS only: `BARZ_QWEN4_REFERENCE_TESTDATA` is built on macOS beside the 114 GB float
//! weights. GPU runs in the gate (`tests-gpu`); CPU takes ~13 min and is `#[ignore]` so it
//! can be reproduced by hand (`--ignored --nocapture`). `--nocapture` prints the tables.
#![cfg(all(
    feature = "litert",
    any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64"))
))]

mod reference;

use barz_gen::bundle::{BundleLm, Device, Options};
use barz_gen::tokenizer::Tokenizer;
use barz_litert::{EnvironmentOptions, LogSeverity};
use barz_litertlm::Bundle;
use reference::{Measured, Text, absent, assert_paths, measure, reference};

fn inputs() -> Option<(Vec<Text>, Bundle, Tokenizer)> {
    if absent("BARZ_QWEN4_BUNDLE") || absent("BARZ_QWEN4_REFERENCE_TESTDATA") {
        return None;
    }
    let texts = reference(&barz_testing::data_path("BARZ_QWEN4_REFERENCE_TESTDATA"));
    let dir = barz_testing::data_path("BARZ_QWEN4_BUNDLE");
    let bundle = Bundle::open(dir.join("model.litertlm")).unwrap();
    let tokenizer = Tokenizer::from_bundle(&bundle).unwrap();
    Some((texts, bundle, tokenizer))
}

fn options(device: Device) -> Options {
    let mut options = Options {
        max_positions: 1024,
        device,
        environment: EnvironmentOptions {
            min_log_severity: Some(LogSeverity::Warning),
            ..EnvironmentOptions::default()
        },
        ..Options::default()
    };
    options.cpu.num_threads = Some(8);
    options
}

// Measured on the M5 Mac (Apple M5 Metal GPU, twice — identical to every printed digit —
// and CPU with 8 XNNPACK threads) on Google's published LiteRT-LM bundle
// (`models/sources/qwen4-35b-a3b-litertlm-google.nix`) against transformers in float32 on
// Alibaba's published weights (`BARZ_QWEN4_REFERENCE_TESTDATA`, top-64 + residual-bucket KL;
// within-bundle prefill vs decode `Paths` is full-vocabulary KL over 28 cuts):
//
//   GPU (88–91 s, 18.0–18.1 GiB peak):
//     chat 0.812 / 0.2449 (max 5.203 @22), prose 0.808 / 0.2050, rust 0.925 / 0.0534,
//     french 0.855 / 0.1773, japanese 0.864 / 0.1609, arithmetic 0.924 / 0.0749,
//     long 0.809 / 0.2325; long (prefilled, last 64) 0.875 / 0.1626 / ppl 1.0120;
//     prefilled at 4 cuts (28 pos) 0.893 / 0.1447 / ppl 1.4308;
//     all decoded (3,074 tok) 0.850 / 0.1737 / ppl 1.0526;
//     Paths (prefill vs decode): top-1 0.964, mean KL 0.011009, max KL 0.112666.
//
//   CPU 8 threads (778 s, 5.9 GiB peak):
//     all decoded 0.845 / 0.1753 / ppl 1.0535 (worst text prose 0.784, chat 0.2499);
//     long (prefilled, last 64) 0.828 / 0.1614 / ppl 1.0055;
//     prefilled at 4 cuts 0.893 / 0.1324 / ppl 1.4664;
//     Paths: top-1 0.929, mean KL 0.007602, max KL 0.081566.
//
// Both GPU and CPU reach comparable top-1 to MLX 4-bit groups of 64 (0.850 / 0.141 / ppl
// 1.068) with higher mean KL than MLX 4-bit groups of 32 (0.865 / 0.119 / ppl 1.045);
// similar aggregate scores on CPU and GPU weaken a Metal-delegate-only explanation (both
// share Google's bundle, int8 cache and barz's driver). Two identical runs bound variance on
// this Mac alone; the bounds below leave headroom for another macOS, Metal or LiteRT version
// while still catching a broken mask, bad weights or prefill regression, and hold on CPU too.
/// The least top-1 agreement over all decoded positions.
const MIN_TOP1_ALL: f64 = 0.82;
/// The largest mean KL(ref || barz) over all decoded positions, in nats.
const MAX_MEAN_KL_ALL: f64 = 0.22;
/// The largest perplexity ratio over all decoded positions.
const MAX_PPL_RATIO_ALL: f64 = 1.12;
/// The least top-1 agreement of any one text or prefilled slice.
const MIN_TOP1: f64 = 0.75;
/// The largest mean KL(ref || barz) of any one text or prefilled slice, in nats.
const MAX_MEAN_KL: f64 = 0.35;
/// The largest perplexity ratio of any one full text.
const MAX_PPL_RATIO: f64 = 1.25;
/// The largest perplexity ratio of the long text's prefilled tail (64 positions).
const MAX_PPL_RATIO_TAIL: f64 = 1.15;
/// The largest perplexity ratio of the 28 prefilled cut positions (small sample).
const MAX_PPL_RATIO_CUTS: f64 = 1.80;
/// Within-bundle prefill vs decode (`Paths`, full-vocabulary KL over 28 cuts).
const MIN_PATHS_TOP1: f64 = 0.85;
const MAX_PATHS_MEAN_KL: f64 = 0.04;
const MAX_PATHS_MAX_KL: f64 = 0.30;

fn assert_within(measured: &Measured) {
    assert_paths(&measured.paths, MIN_PATHS_TOP1, MAX_PATHS_MEAN_KL, MAX_PATHS_MAX_KL);
    let (all, texts) = measured.rows.split_last().unwrap();
    for (name, _, m) in texts {
        assert!(
            m.top1() >= MIN_TOP1,
            "{name}: top-1 agreement {:.3} < {MIN_TOP1}",
            m.top1()
        );
        assert!(
            m.mean_kl() <= MAX_MEAN_KL,
            "{name}: mean KL {:.4} > {MAX_MEAN_KL}",
            m.mean_kl()
        );
        let max_ppl = if name.contains("last ") {
            MAX_PPL_RATIO_TAIL
        } else if name.contains("cuts") {
            MAX_PPL_RATIO_CUTS
        } else {
            MAX_PPL_RATIO
        };
        assert!(
            m.ppl_ratio() <= max_ppl,
            "{name}: perplexity ratio {:.4} > {max_ppl}",
            m.ppl_ratio()
        );
    }
    let all = &all.2;
    assert!(
        all.top1() >= MIN_TOP1_ALL,
        "all decoded: top-1 agreement {:.3} < {MIN_TOP1_ALL}",
        all.top1()
    );
    assert!(
        all.mean_kl() <= MAX_MEAN_KL_ALL,
        "all decoded: mean KL {:.4} > {MAX_MEAN_KL_ALL}",
        all.mean_kl()
    );
    assert!(
        all.ppl_ratio() <= MAX_PPL_RATIO_ALL,
        "all decoded: perplexity ratio {:.4} > {MAX_PPL_RATIO_ALL}",
        all.ppl_ratio()
    );
}

#[test]
fn next_token_distributions_on_the_gpu_match_the_reference() {
    let Some((texts, bundle, tokenizer)) = inputs() else {
        return;
    };
    if !barz_testing::gpu_present() {
        return;
    }
    let start = std::time::Instant::now();
    let mut lm = barz_testing::on_gpu_hardware(|| BundleLm::load(&bundle, options(Device::Gpu)).unwrap());
    let measured = measure(&mut lm, &texts, &tokenizer);
    let mem = barz_testing::memory();
    eprintln!(
        "gpu short reference in {:.1} s, {:.1} GiB peak",
        start.elapsed().as_secs_f64(),
        mem.peak as f64 / (1u64 << 30) as f64
    );
    assert_within(&measured);
}

#[test]
#[ignore = "takes ~13 min on CPU; run by hand with --ignored --nocapture"]
fn next_token_distributions_on_the_cpu_match_the_reference() {
    let Some((texts, bundle, tokenizer)) = inputs() else {
        return;
    };
    let start = std::time::Instant::now();
    let mut lm = BundleLm::load(&bundle, options(Device::Cpu)).unwrap();
    let measured = measure(&mut lm, &texts, &tokenizer);
    let mem = barz_testing::memory();
    eprintln!(
        "cpu short reference in {:.1} s, {:.1} GiB peak",
        start.elapsed().as_secs_f64(),
        mem.peak as f64 / (1u64 << 30) as f64
    );
    assert_within(&measured);
}
