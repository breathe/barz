# barz: decisions

Settled choices, each with why and what it rests on, dated; and what was tried and dropped,
with the measurement that dropped it. Grouped by subject, oldest first within each. Read
the subject's entries before designing in it. [design.md](design.md) is the target;
[how_it_works.md](how_it_works.md) is how the code does it; [status.md](status.md) is where
the code falls short of it. An entry is added, not
rewritten; one that a later one supersedes says so. A measured result ends with the commit and the machine it was measured at and the command that reproduces it ("Measured at `<commit>` on <machine>: `<command>`"), or says the command is unknown.

## Foundations

- **2026-12-16 — barz is Rust over LiteRT, built with Nix and gated by provable, with a
  private binary cache.** One core for every platform; builds and conversions reproducible
  and checked.
- **2026-12-26 — Python is only for reference computations.** No Python in anything barz
  ships or runs, in its own tools, or in bindings over `barz.h` (design.md drops Python
  bindings, leaving Swift and Kotlin). No new Python is added outside reference computations.
  Where the 28 tracked `.py` files stand:
  - **References and test data (stay):** `nix/testdata/*.py` (16 files),
    `crates/barz-gen/src/transformers/worker.py`, and PyTorch reference probes
    `models/converters/liftfeat/{check_normals,track}.py`.
  - **Model conversion (exception for now):** `models/converters/litert-torch/tiny/convert.py`,
    `models/converters/liftfeat/convert.py`, and `models/conversions/{qat_exact,quantize_gemma4_unified,fix_uuid,with_vision}.py`.
    Google's LiteRT exporter is a Python package; `fix_uuid.py` (21 lines, deterministic
    UUIDv5 header patch) and `with_vision.py` (39 lines, safetensors/JSON merge) do not need
    Google's exporter and are candidates to move to Rust.
  - **Third-party build tooling (exception, sandboxed in Nix):**
    `nix/litert/webgpu/bazel_sources.py` (alongside LiteRT's and Dawn's own build scripts).
  - **Dataset preparation (open):** `scripts/track/{prepare_camera_eval,prepare_davis}.py`
    (371 lines) are neither reference computations nor third-party build scripts; move to
    Rust or delete when camera tracking work next needs that data.

## LiteRT and bundles

- **2026-12-16 — LiteRT is pinned at the main-branch commit where Google last rebuilt its
  prebuilt accelerators**, not at the v2.4.2 tag: the tag's accelerators predate a change to
  the weight loader's methods and crashed calling them.
- **2026-12-16 — Weights are mapped from the bundle, not copied**, through one C function
  compiled into libLiteRt: a shared weight is stored and loaded once.
- **2026-12-16 — The bundle exports vision signatures for 70, 140 and 280 soft tokens**, for
  7.5 MB more.
  Measured at `9bcc6d5` on the M5 Mac; command unknown (the bundle's size against one exported without them).
- **2026-12-17 — A bundle is never mapped whole**; each model maps its own sections. On the
  iPhone the whole-file map plus each model's left no address space.
- **2026-12-17 — barz runs Google's published bundles beside its own conversion**, reading
  what differs from the bundle rather than assuming one layout. Each bundle uses its own
  tokenizer, so a bundle stays one self-contained file. Google's quantization-aware trained
  bundle measured as a different model, not a rounded one: the same top-1 against the
  reference as barz's conversion (0.755), but a perplexity ratio of 0.43, and vision outputs
  unlike the original's.
  Measured at `a2968e6` on the M5 Mac; command unknown.
- **2026-12-18 — barz's own Gemma 4 bundle stays the default; Google's is a second.**
  Google's has quantization-aware training and an int8 cache that takes less memory, but on
  the GPU its prefill and decode part (GPU and accelerators, below), and barz's own agrees
  with the reference everywhere.
- **2026-12-18 — One driver for every LiteRT-LM bundle, not one a family.** Qwen4's bundle
  has Gemma 4's parts and LiteRT-LM runs both with one executor, so `Gemma4LiteRt` became
  `bundle::BundleLm`, which reads what a bundle has (states, a window of tokens, the
  placeholder its context hangs on) from its signatures. A family's own module keeps what
  the model means: its format, its images.
- **2026-12-18 — A cache says whether it can be cut back, and the session obeys.**
  `CausalLm` assumed any cache could be cut to any position, which a state of fixed size
  cannot. Rather than save every state at every position, the driver refuses and the
  session runs the sequence again from its start; a conversation whose rendering only grows
  never asks. LiteRT-LM does the same and offers saved contexts for the rest (Open
  questions: prefix snapshots).
- **2026-12-18 — LiteRT moved to its commit of 2026-12-17 for Qwen4 on the GPU.** The Metal
  accelerator of 2026-12-02 refused Qwen4's decoder (its blockwise int4 layers); the next
  commit where Google refreshed the accelerators takes it. The pins that moved with it:
  XNNPACK, cpuinfo, pthreadpool, ML Drift, and the three Metal accelerators; barz's patches
  and its two C entry points applied unchanged, and the bindings regenerated with two more
  calls (the GPU's cache folder and key). LiteRT-LM's own nightly of that date runs Qwen4 on
  the M5's GPU at 65 tokens a second, and barz at 66. LiteRT-LM needs a writable folder for
  the delegate's converted weights (18 GB); barz has the delegate convert them on the GPU
  as it loads, as it does for Gemma 4, and needs none.
  Measured at `29ce568` on the M5 Mac: barz `cargo run --release -p barz-gen --features litert --example bundle_generate -- BUNDLE TEXT`; LiteRT-LM's side, its nightly of 2026-12-17, command unknown.
- **2026-12-18 — The LiteRT of 2026-12-17 on every platform barz checks.** The Mac's 72
  checks, the iPhone 16 Pro's tests (138 in 34 of 34 binaries) and x86_64-linux's 71 checks
  pass with it, the WebGPU accelerator built from its source as before, and Qwen4's GPU
  tests on the Radeon through WebGPU among them.
  Measured at `ed5c43a` (its code `29ce568`'s) on the M5 Mac, the iPhone 16 Pro and max-framework: `provable prove`, `provable prove ios-tests`, and on max-framework `provable prove`.
- **2026-12-19 — The GPU's cache folder is a setting of the assistant** (`gpu_cache`). The
  delegate keeps the programs it compiles for the decoder there, under a name made of the
  bundle's path, size and time of change. On the M5 a second opening of Gemma 4 takes 0.5 s
  for 1.6, and of Qwen4 4.8 s for 11.3 (12 and 77 MB kept). Not a default: the folder is
  the application's to choose and to clear.
  Measured at `7933141` on the M5 Mac; command unknown (an assistant opened twice with `gpu_cache`).

## GPU and accelerators

- **2026-12-16 — On Linux the WebGPU accelerator is built from source.** Google's prebuilt
  one of the same commit crashed reading mapped weights. Inside a provable check `/dev/dri`
  was hidden and Dawn fell back to llvmpipe, so GPU tests became a family of their own,
  given the GPU.
- **2026-12-16 — The GPU decoder runs in fp32**, set explicitly. LiteRT's default on Metal
  is fp16; LiteRT-LM asks for fp32 on the GPU by default for any model (its activation type
  defaults to float32; earlier it defaulted to fp16). The vision encoder likewise: in fp16
  its output was unlike the CPU's.
- **2026-12-18 — Google's bundle on the GPU: its prefill and decode part** by 0.12–0.20 of
  the largest logit, at any precision and either prefill signature, from a single prefilled
  token on; its CPU and barz's bundle agree exactly. Measured again on the LiteRT of
  2026-12-17, by 3.2 of 24.7. (This entry gave as the cause a cache quantized differently by
  the two kernels, one of them wrapping. It is not so: 2026-12-23, below.)
  Measured at `c5d3e5a` on the M5 Mac; command unknown. The 3.2 of 24.7: at `78e93de`, by `bundle_agree` as in the entry below.
- **2026-12-23 — Why they part: a prefill rounds its layers' inputs to 8 bits and a decode does
  not, and this model answers to the least difference. The rounding stays on, for the speed.**
  - barz asks for `allow_src_quantized_fc_conv_ops`, by which the GPU's delegate rounds the
    input of a large fully connected layer to 8 bits as it runs. What counts as large is decided
    in the prebuilt delegate and was not read; that it takes in a prefill's layers and not a
    decode's is inferred: the option changes the prefill's speed and not the decode's, and after
    one prefilled token the two part by 4.05 of 27.4 with it and by nothing without. It is not all: after two they part by 7.4 with it and 6.2 without, and in
    the prompt of the report by 3.2 and 2.4.
  - What is left, by an investigation on the Radeon that was not repeated here: the bundle's
    layers round their inputs to fixed 8-bit steps, as it was trained to, and there a difference
    of 1e-5 in the input embedding, on the CPU, moves a logit by 8.7, where barz's bundle does
    not move. The two kernels add up in different orders, which is enough.
  - The cache is not at fault. The delegate keeps an int8 cache as unsigned bytes, 128 more than
    the value, so a value of -1 for 0 reads as 127 for -128 to who takes the bytes for signed:
    the "wraps" counted before were of one step.
  - With it off, Google's bundle prefills at 6,200 tokens a second, not 11,600 (948 tokens; the
    decode rate is the same, 165), and over the long conversation is no nearer the reference to
    speak of: mean KL 0.235, not 0.241, top-1 0.837, not 0.834. barz's own bundle and Qwen4's
    are the same either way, in agreement, and barz's in speed. So it stays on: the GPU is the
    fast path, and turning it off does not make the two ways agree.
  - ML Drift takes the range it rounds by to include the first position's first value, whatever
    the position (a fault, still in its main branch): from the second position on, the steps are
    coarser than they need be. It has no part in the 4.05 after one token. On the Radeon, by the
    same investigation, a delegate built without it brought the two ways nearer in fp16 and not
    over 49 tokens in fp32, the precision barz asks for; not repeated here. A fix is proposed
    upstream (google-ai-edge/ml-drift, pull request 59).
  Measured at the commit adding this entry (`git log -S 'answers to the least difference' --
  docs/decisions.md`) on the M5 Mac: `BARZ_AGREE_GPU=1 BARZ_SRC_QUANTIZED=1 cargo run --release
  -p barz-gen --example bundle_agree -- BUNDLE '<bos>Hello'`, `'<bos>Hello there'`, and `=0`;
  `BARZ_SRC_QUANTIZED=1 cargo run --release -p barz-gen --example gemma4_bench -- BUNDLE_DIR gpu
  IMAGE`, and `=0`, three times each in turn. Against the reference: `gemma4_long`'s
  measurement of the bundle on the GPU with Google's bundle, 32,000 positions, and the option
  changed in `Options::default`.
- **2026-12-19 — On the Radeon barz is at about half the M5's speed, and the time is the
  GPU's.** Gemma 4 E2B writes 82 to 88 tokens a second there (170 on the M5) and Qwen4 40 to
  43 (78 to 84). LiteRT's WebGPU delegate returns from a run before the GPU has done it, so
  the decoder's run calls take a tenth of the time and the wait is in reading the logits
  (3.1 s of 3.4 for Gemma 4; `Timings::logits` now says so). It is not a fixed delay of
  reading back: the two models wait 10 and 18 ms a token there, each about twice what its
  whole token takes on the M5.
  Measured at `7933141` on max-framework (Radeon 8060S); command unknown.
- **2026-12-19 — Apple's Neural Engine through LiteRT's Core AI backend: read about, not
  taken up.** It was a lead for speed on Apple hardware. By the published figures it is not
  one on a Mac: Gemma 4 E2B decodes at 55 tokens a second on an M4 Pro's Neural Engine and
  160 on an M4 Max's GPU (two machines, so not a like comparison), in 0.5 GB for 1.6. Its
  case is memory and power, on a phone. It asks for macOS or iOS 27, a bundle of its own
  (`gemma-4-E2B-it_coreai_4k.litertlm`: the decoder as dispatch ops over Core AI models,
  the cache as host tensors that a CPU signature writes each run's slices into, masks and
  rotary embeddings as inputs), which barz's driver does not drive, and on iOS a dispatch
  framework LiteRT-LM does not yet package. Reconsider when a phone's memory is what
  limits.
  Not measured here: Google's published figures.

## Other runtimes

- **2026-12-19 — MAX (Modular) as a second runtime: measured on the Mac and the Radeon, and
  not taken.** The question was speed beyond LiteRT's delegate. MAX 26.8 has what a backend
  would need: a C library (`libmax`, headers in the wheel) that loads a graph compiled ahead
  and runs it without Python, weights from safetensors. But on the M5's GPU it writes Gemma
  4 E2B at 12.5 tokens a second (80 ms a token, the original weights in bfloat16), and barz
  on LiteRT writes the same model at 170 (its bundle, quantized), same prompt, 300 tokens,
  warmed. The time is the engine's (98.5% inside its execute call), not Python's, so driving
  it from C would not change it. Getting there took: the older of MAX's two Gemma 4 graphs
  (the newer has no double-wide layers, which E2B has), its rule for skipped weights
  widened to E2B's audio tower, MAX's own Metal packager (`MODULAR_METAL_INTREE_METALLIB`;
  Apple's linker crashed on the model's kernels, with this Xcode's own Metal toolchain
  too). MAX's Gemma 4 graph does not run on a CPU at all, and it has no Qwen4. A run of
  20 tokens and a run of one both took 80 ms on the M5: the cost is each run's, the
  launching of its many kernels, which MAX answers elsewhere by recording a run and
  replaying it, on CUDA and HIP alone.
  On the Linux machine's Radeon 8060S, through HIP (ROCm 7.2 from nixpkgs in an FHS
  environment; the system has none), MAX writes it at 43 tokens a second, with or
  without that recording, and barz on LiteRT's WebGPU at 82 to 87. Both wrote sane text
  on both machines. So LiteRT is ahead on each, by 14 times and by 2; and of barz's 3.5 s
  on the Radeon only 0.35 s is inside the decoder's run calls (the Radeon's entry under
  GPU and accelerators says where the rest is).
  Why, looked into so that MAX had a fair hearing: its kernels are not slow. On the M5,
  35 MLPs of E2B's size run in 2.8 ms in bfloat16 and the product with the vocabulary in
  1.9; lookups, the cache's size (1 to 77 GB) and its older cache change nothing. But
  each kernel is launched as a Metal command buffer of its own: 27 microseconds apiece,
  41 at 500 in a run and 140 at 2,000, where the thread that launches them waits on
  Metal's limit of command buffers in flight (the process's sampled stacks: all of that
  thread's time is making command buffers and binding their resources, 42% of it blocked
  there). A token of E2B is some two thousand kernels, by that arithmetic, so about 70 of
  its 80 ms is launching and 10 computing. On the Radeon a launch is 2.5 microseconds, 5
  ms a token; the other 18 are reading the model itself, 3 GB of bfloat16 a token (35
  MLPs: 5.8 ms; the vocabulary: 3.6), where barz's bundle is quantized to about a third
  of that. MAX's Gemma 4 takes bfloat16 alone, so the same weights could not be tried.
  Nothing of this is how MAX was configured, and nothing goes to the host and back but
  a token.
  Measured at `91163ab` on the M5 Mac, `bfe0831` on max-framework (Radeon 8060S) and `e3d7432` (the launch costs) on both; commands unknown (MAX's scripts were not kept).

## CPU defaults

- **2026-12-16 — The CPU decoder compiles with XNNPACK's consistent arithmetic.** Without
  it, x86 ran a prefill's rows with other kernels than a decode's single row, and the two
  caches differed by a quarter of the largest logit (Zen 5). It costs nothing measurable.
  Measured at `357d741` on max-framework (Zen 5); command unknown.
- **2026-12-17 — The CPU uses prefill signatures of at most 128 rows.** A prefill's working
  memory grows with rows times context: at 4,096 positions `prefill_1024` took the M5 CPU
  from 1.0 GB to 6.0 GB (8.3 GB peak with an image), `prefill_128` peaked at 2.1 GB at the
  same rate. The GPU keeps `prefill_1024`, faster there for 0.3 GB more.
  Measured at `a51a13a` on the M5 Mac: `cargo run --release -p barz-gen --example gemma4_bench -- BUNDLE_DIR cpu|gpu IMAGE.png`.
- **2026-12-17 — An XNNPACK weight cache file is recommended on the CPU**: 1.0 GB after
  loading instead of 2.8 GB, and 0.5 s loads instead of 0.8 s.
  Measured at `a51a13a` on the M5 Mac: `cargo run --release -p barz-gen --example gemma4_bench -- BUNDLE_DIR cpu IMAGE.png`, with and without the weight cache file.
- **2026-12-17 — Gemma 4's CPU default is one thread.** It is the only count with exact
  outputs everywhere: on more, prefill and decoding each token part (a KL of 0.03 at 4
  threads), from 3 threads on the M5 and from 2 on the A18 Pro, and on the M5 from 3 they
  vary from run to run. It is not barz's in-place cache (decoding from a copy moves the
  same), and LiftFeat's float32 network is bit-exact at any count, so it is likely Gemma's
  quantized kernels. Against the reference 4 threads measure as 1; on the M5 they run
  prefill 2.7 times and decode 1.8 times as fast. The GPU is faster still on every device
  measured, so the CPU keeps exactness and `CpuOptions::num_threads` asks for more.
  Measured at `651f1aa` on the M5 Mac and the iPhone 16 Pro; command unknown.

## Tokenizer and chat formats

- **2026-12-16 — The tokenizer is pure Rust and takes every rule from the model's file**,
  refusing what it does not implement: nothing outside the file decides how text is
  encoded.
- **2026-12-16 — No Jinja engine.** Each family renders its chat format in Rust, checked
  string-exact against the model's template: an engine would be a large dependency for a
  handful of templates, and string-exact checks catch drift.
- **2026-12-18 — Byte-level BPE through `fancy-regex`.** Qwen's split is a regular
  expression with a look-ahead, which the `regex` crate does not take; Hugging Face's
  tokenizers runs the same expression through this crate or Oniguruma. A hand-written
  splitter would need Unicode's category tables anyway.

## Gemma 4

- **2026-12-17 — Image preprocessing is byte-exact with transformers, in Rust, from RGB8.**
  It matches on all 18 cases, so a difference downstream is the model's.
  Measured at `9bcc6d5` on the M5 Mac: `provable run tests.barz-gen.gemma4_vision_reference`.
- **2026-12-26 — Gemma 4 audio input: adopted, starting with 12B on MLX, files only up to
  30 s.** Audio was previously listed as a non-goal in the open questions; the user asked
  for audio understanding across barz's Gemma 4 models.
  - **12B on MLX first, then E2B on MLX, then LiteRT / iPhone:** Google's published Gemma 4
    12B (`gemma4_unified`) is encoder-free for audio — raw 16 kHz mono waveforms are framed
    into 640-sample (40 ms) chunks, right-zero-padded to a multiple of 640, and projected by
    a single BF16 tensor (`model.embed_audio.embedding_projection.weight`, `[3840, 640]`,
    4.9 MB) through `RMSNorm(eps=1e-6, with_scale=False) -> Linear`, run in float32 in every
    build so one relative tolerance covers float32 and quantized runs. Starting there settles
    the audio tokens (`<|audio>` 256000, `<|audio|>` 258881, `<audio|>` 258883 — named
    `eoa_token_index` in `config.json`), chat template, explicit causal `Input` variant,
    session prefix reuse, WAV reader, and float32 reference harness before adding E2B's
    12-layer causal chunked Conformer + 128-bin mel front end and LiteRT / iPhone memory
    measurements.
  - **Files only, 16 kHz mono, up to 30 s:** The library takes 16 kHz mono `f32` samples
    (`1..=480,000`, refusing empty, longer, or non-finite input); WAV reading sits beside it,
    accepting 16-bit PCM (scaled by `1/32768`) and 32-bit float and refusing other rates,
    channel counts, and formats without resampling. Live microphone capture stays out of
    scope for this step.
  - **Audio attends causally, not bidirectionally:** In `transformers 5.27.1`
    (`modeling_gemma4_unified.py:908-917`, `get_block_sequence_ids_for_mask`), bidirectional
    blocks are built only for vision (`mm_token_type_ids == 1 | 2`), while audio positions
    receive `-1` (standard causal attention). Vision spans therefore stay atomic and
    bidirectional while audio uses a separate causal embedding input so mixed image+audio
    prompts and prefix reuse keep each modality's exact attention semantics.
  - **Conversion and reference:** `models/conversions/quantize_gemma4_unified.py` now keeps
    `model.embed_audio.embedding_projection.weight` (`[3840, 640]`, BF16, 4.69 MiB)
    unquantized alongside the 10 vision tensors. The float32 `transformers 5.27.1` reference
    (`nix/testdata/gemma4-12b-audio-reference.nix`, 272 strictly post-prompt positions across
    6 cases including a 1,024 sliding-window straddle and a mixed image+audio prompt) uses
    two CC0 1.0 Wikimedia Commons speech clips (`andrew_keen`, `jim_stolze`), deterministic
    silence/quiet/boundary/30 s clips, and one synthesised C-major triad probe.
  - **Projection runs on CPU in IEEE float32:** Running the single `[N, 640] x [640, 3840]`
    projection on MLX's GPU with default `MLX_ENABLE_TF32` rounded inputs to 10-bit TF32
    (`4.266e-3` relative error on `andrew_keen` row 0 against the `1e-4` tolerance). Running
    it on `Device::Cpu` in IEEE float32 takes `2.65 ms` for 6 s (`andrew_keen`) and
    `10.78 ms` for 30 s (`max_480000`) and hits worst relative error `8.924e-6` (`max_err /
    ref_row_rms`, reference non-zero row RMS range `0.0649..3.118`, median `1.278`), worst
    cosine `1.00000000` across all 923 non-zero rows, and exact `0.0` on all 354 zero-RMS
    rows (`silence_zero` and the silent middle of `max_480000`), independent of
    `MLX_ENABLE_TF32`.
  - **Measured 12B MLX audio fidelity (272 post-prompt positions; perplexity ratio measures
    agreement with the float32 reference on authored continuations, not model quality):**
    - **Float32 MLX (`MLX_ENABLE_TF32=0`, 41.1 s):** top-1 **`1.0000`** (272/272), mean KL
      **`0.000000`**, max KL **`0.000002`**, ppl ratio `1.0000`.
    - **8-bit MLX (gate, 19.3 s):** top-1 **`0.9963`** (271/272), mean KL **`0.00254`**,
      max KL `0.14153`, ppl ratio `0.9861` (`andrew_keen` 1.0000/0.00457, `jim_stolze`
      1.0000/0.00150, `silence_zero` 1.0000/0.00069, `quiet_tone` 1.0000/0.00197,
      `straddle_1024` 0.9859/0.00400, `mixed_image_audio` 1.0000/0.00134). Gate assertions
      were tightened after this measurement from the preregistered `top-1 >= 0.90, mean KL <=
      0.08` to `top-1 >= 0.97, mean KL <= 0.01` (and `mean KL <= 0.02` per case) so a
      large regression cannot pass undetected.
    - **Causal & prefix invariants (8-bit):** on `mixed_image_audio`, mutating the last audio
      row inside the same prefill call gave `backward KL = 0.00000000` at an earlier audio
      position and `forward KL = 0.00363` at `<audio|>`, splitting inside audio gave
      `KL(whole || split) = 0.000397`, and truncating inside the image span was refused.
      Two-turn same clip reused past `<audio|>` (`keep = 158 > 157`, `KL = 0.000183`); a
      different clip of the same length reused 0 audio rows (`keep = 5`, `KL = 0.000000`); a
      late partial-frame edit (`A -> B`) reused all 151 earlier causal frames (`keep = 156`,
      `KL = 0.000224`). End-to-end `barz-agent` mixed image+audio (`coffee.png` +
      `andrew_keen.wav`) answered both modalities and reused past both prefixes on turn 2
      (`keep = 245 > last_aud = 218`, 3.4 s).
    - **Greedy speech transcriptions (8-bit MLX vs float32 `transformers`):**
      - `andrew_keen`: WER vs float32 **`0.0000`** (identical: `"My name is Andrew Keen, I'm
        an entrepreneur and writer based in Santa Rosa, California."`; WER `0.1765` against
        the unverified agent transcript).
      - `jim_stolze`: WER vs float32 **`0.0400`** (`"Starcing"` vs `"Starczy"`; both
        `"My name is Jim Starc..., and the organizer of TEDxAmsterdam. I was born on November
        30th, 1973, and I've been organizing TEDx events since 2009."`; WER `0.1154` against
        the unverified agent transcript).
    - **Synthesised C-major triad probe (`chord_c_major`, 2 s C4+E4+G4, verbatim):**
      - float32 `transformers` and float32 MLX (`MLX_ENABLE_TF32=0`, exact match on all three
        greedy clips): `"The audio clip features a high-pitched, rhythmic, and slightly
        distorted electronic sound, similar to a synthesizer or a digital beep."`
      - 8-bit MLX: `"The audio clip features a person speaking in a calm, clear voice, with a
        slight background hum."`
      - Cause of divergence: not a barz bug (float32 MLX matches `transformers` identically);
        at generation step 5 after `"The audio clip features a"`, float32 itself already
        leans toward speech (`" person"` `p=0.0564` + `" male"` `0.0559` = `0.112` against
        `0.0739` for `" high"`), which greedy decoding hid, and 8-bit shifts those
        probabilities by ~`0.01` (`" person"` `0.0675`, `" man"` `0.0669`, `" high"` `0.0658`).
      - Plain reading: even at full precision the model leans toward speech on this sound,
        and neither precision identified a chord. Because this is one synthetic clip, it is
        not evidence either way about real music, and a wider non-speech test set is needed
        to measure how often each model invents speech; barz makes no claims about music
        understanding.
    Measured at the commit adding this measurement (`git log -S 'Projection runs on CPU in IEEE float32' -- docs/decisions.md`)
    on the M5 Max Mac: `provable prove tests-gpu.barz-gen.gemma4_12b_audio
    tests-gpu.barz-agent.gemma4_12b_mlx_agent` and `BARZ_GPU_REQUIRED=1 BARZ_DATA_REQUIRED=1
    MLX_ENABLE_TF32=0 BARZ_GEMMA4_12B_HF=... BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA=...
    cargo nextest run -p barz-gen --test gemma4_12b_audio --run-ignored only --no-capture`.
- **2026-12-27 — Gemma 4 E2B audio on MLX: log-mel + 12-layer USM Conformer in BF16.**
  - **Weights kept in BF16:** `models/conversions/with_vision.py` keeps all 752 audio tensors
    (`307,184,384` parameters, `585.91 MiB`) unquantized in BF16 alongside `audio_config` in
    both `gemma-4-e2b-it-mlx-4bit` and `gemma-4-e2b-it-qat-mlx-4bit`. Every one of the 1,755
    pre-existing text and vision tensors is byte-identical to the prior conversion in both
    models. `mlx::audio::present` and `Gemma4MlxAudio::load` dispatch on
    `audio_config.model_type` (`"gemma4_unified_audio"` vs `"gemma4_audio"`) and return an
    error for any unknown type rather than silently reporting no audio.
  - **Reference and clips:** `nix/testdata/gemma4-e2b-audio-reference.nix` (rebuilt via
    `nix build --no-link .#gemma4-e2b-audio-reference`) runs `transformers 5.27.1` in float32
    on CPU over the 10 clips from `gemma4-12b-audio-clips.nix` (including the two CC0 1.0
    Wikimedia Commons speech clips) plus 6 E2B mel/SSCP boundary lengths (`160..801`) and 4
    deterministic synthesised no-speech clips (`e2b_audio_clips.py`, fixed portable LCG seeds
    `0xE2B0_0001` and `0xE2B0_0002`: `noise_pink`, `drums_groove`, `ambient_pad`,
    `chirp_sweep`), saving mel spectrograms for all 18 clips (`>= 161` samples), per-stage
    Conformer intermediates for 6 clips (`andrew_keen`, `len_321`, `silence_zero`,
    `quiet_tone`, `chord_c_major`, `max_480000`), and 272 post-prompt teacher-forced
    positions across 6 decoder cases (including `straddle_512` and `mixed_image_audio`).
  - **Mel front end:** pure Rust (`audio::mel_spectrogram`, `audio::mel_token_count`)
    matches `Gemma4AudioFeatureExtractor` across all 18 clips / 6,499 frames (including real
    speech and all 2,999 frames of `max_480000`) with global `max_abs = 4.768e-7 <= 1.0e-5`,
    exact masks, and exact token counts across all 14 processor boundaries (`1..=480,000`).
  - **Float32 Conformer parity (`CPU` and `GPU` with `MLX_ENABLE_TF32=0`) and why four
    pure-sine clips have wider late-layer limits:** `transformers`'
    `sliding_window_mask_function((12, 0))` uses strict `(q - k) < 12` (covered by the
    weight-free unit test `conformer_mask_uses_strict_left_window_at_chunk_boundary`).
    - **Isolated per-stage gate (main gate, 90 stages across the 6 layer-dump clips, each
      stage fed the reference's own input):** CPU worst is `silence_zero:sscp = 1.617e-5`;
      GPU (`TF32=0`) worst is `andrew_keen:sscp = 2.009e-5` (so `sscp` allows `3e-5` for GPU
      conv2d reduction order, while all 12 Conformer layers, `output_proj`, and `embed_audio`
      stay at `<= 2e-5` on both CPU and GPU; every row cosine is `1.0000000`).
    - **End-to-end 14 non-sine clips:** all stages stay `<= 1e-4` on both CPU (worst
      `ambient_pad = 7.426e-5`) and GPU `TF32=0` (worst `ambient_pad = 6.813e-5`,
      `andrew_keen = 1.059e-5`, `jim_stolze = 3.888e-5`).
    - **Pure-sine conditioning (4 clips only):** `nix/testdata/check_gemma4_e2b_audio_f64.py`
      runs the identical Conformer math in pure `torch.float64` (without `modeling_gemma4.py`'s
      hardcoded `.float()` downcasts in `Gemma4RMSNorm` and `Gemma4AudioAttention`). Both
      float32 runs (PyTorch and barz) are uncertain at `1e-4..9e-4` on pure periodic sine
      waveforms; barz is closer to float64 than PyTorch on `quiet_tone` and `chord_c_major`,
      but further on `max_480000` (`5.019e-4` vs `1.819e-4`):

      | Clip / stage | Row | PyTorch f32 vs f64 | barz CPU f32 vs f64 | barz CPU vs PT f32 | barz GPU (`TF32=0`) vs PT f32 |
      | --- | ---: | ---: | ---: | ---: | ---: |
      | `andrew_keen` `embed_audio` | 49 | `1.271e-5` | `2.693e-5` | `1.422e-5` | `1.059e-5` |
      | `silence_zero` `embed_audio` | 19 | `1.067e-5` | `3.178e-5` | `4.104e-5` | `2.325e-5` |
      | `quiet_tone` `layer_10` | 14 | `4.374e-5` | — | `4.299e-5` | `2.245e-5` |
      | `quiet_tone` `layer_11` | 14 | `7.742e-4` | `3.345e-4` | `4.397e-4` | `1.745e-4` |
      | `quiet_tone` `embed_audio` | 14 | `9.219e-4` | `4.083e-4` | `5.136e-4` | `2.066e-4` |
      | `chord_c_major` `layer_10` | 45 | `9.807e-5` | — | `1.229e-4` | `1.449e-4` |
      | `chord_c_major` `embed_audio` | 45 | `4.565e-4` | `6.816e-5` | `3.884e-4` | `6.045e-4` |
      | `max_480000` `layer_10` | 288 | `7.358e-5` | — | `8.610e-5` | `6.962e-5` |
      | `max_480000` `embed_audio` | 377 | `1.819e-4` | `5.019e-4` | `3.200e-4` | `7.172e-4` |
      | `chirp_sweep` `embed_audio` | 64 | `1.226e-4` | — | `5.541e-5` | `1.265e-4` |

      Perturbing PyTorch's own `layer_10` output on `quiet_tone` (tested on `quiet_tone` only)
      by `N(0, 3e-4)` (the scale of `layer_10`'s float32 `max_abs` diff `3.275e-4`) reproduces
      `5.220e-4` `rel_rms` on row 14 through PyTorch's own `layer_11`. Accordingly, layers
      `0..=9` stay at `1e-4` for every clip, the 14 non-sine clips stay at `1e-4` everywhere,
      `quiet_tone`/`chord_c_major`/`max_480000` allow `2e-4` at `layer_10` (twice PyTorch's
      `9.807e-5` float32 uncertainty there) and `1e-3` from `layer_11` onward, and
      `chirp_sweep` allows `3e-4` (`cos >= 0.999999` everywhere).
    - **Float32 encoder + float32 decoder (`BARZ_GEMMA4_HF`, `MLX_ENABLE_TF32=0`, 272
      post-prompt positions):** top-1 **`1.0000`** (272/272), mean KL **`0.0000004`**, max KL
      `0.0000126`, ppl ratio `1.00000` (gate: `top-1 >= 0.999`, `mean KL <= 1e-4`).
  - **Production default: `Weights::Stored` (BF16 Conformer, float32 attention/norms/`embed_audio`):**
    - Measured under default MLX (never setting `MLX_ENABLE_TF32=0` in library code; timings
      are upper bounds because a live visualization app was drawing on the GPU):
      - `bf16_stored`: load `31.2 ms`, 30 s (`max_480000`) `32.5 ms`, peak `1,040.5 MiB`,
        speech cosine `0.99968` (`andrew_keen`) / `0.99752` (`jim_stolze`), 18-clip worst
        cosine `0.79198` (`silence_zero`).
      - `f32_default_tf32`: load `37.2 ms`, 30 s `37.9 ms`, peak `1,870.3 MiB` (+830 MiB),
        speech cosine `0.99998` / `0.99998`, 18-clip worst cosine `0.99948` (`quiet_tone`).
    - **Direct isolation of BF16 vs float32 encoder through the same 4-bit QAT decoder (272
      post-prompt positions):** top-1 agreement **`0.9926`** (270/272), mean KL **`0.000245`**
      (against a pre-measurement mark of `<= 0.01`), worst case `quiet_tone = 0.000455` and
      `silence_zero = 0.000397` (against `<= 0.03` per case), and observed character-identical
      greedy transcripts on both speech clips and all 14 no-speech probes (the test gates
      non-worsening WER and the explicit 14-pair accepted no-speech cohort). Because BF16
      meets every mark with 40×–66× margin while saving 830 MiB peak RAM (relevant to the
      future iPhone port), `Weights::Stored` is the default.
    - **4-bit QAT decoder against the float32 reference (272 post-prompt positions):** top-1
      `0.9265`, mean KL `0.11885` (per-case worst `mixed_image_audio = 0.17665`), ppl ratio
      `0.4035`. The regression limits (`top-1 >= 0.90`, `mean KL <= 0.14`, per case `<= 0.22`)
      measure the 4-bit QAT decoder's distance from float32, not the encoder's accuracy.
    - **Causality and prefix reuse (E2B QAT):** submitting the full audio span (with only the
      final projected row perturbed) in one `prefill_inputs` forward block and probing earlier
      KV states via `truncate` gives `early_diff = 0.0, kl_back = 0.0` with `late_diff =
      13.11, kl_fwd = 2.40` (`len_801`, probe `0`) and `early_diff = 0.0, kl_back = 0.0` with
      `late_diff = 5.41, kl_fwd = 0.284` (`max_480000`, probes `400` and `740` straddling the
      512 sliding window; deliberately enabling `Mask::All` in that block fails at
      `early_diff = 10.86, kl_back = 1.34`). Two-turn same clip reuses past `<audio|>`
      (`keep = 158 > 157`, `KL = 0.000087`); same-length different clip reuses 0 audio rows
      (`keep = 5`, `KL = 0.000000`); `A -> B` late edit reuses invariant earlier chunks
      (`common = 151/152`, `keep = 156`, `KL = 0.000283`).
  - **Greedy speech transcriptions and no-speech invented-speech rates (E2B vs 12B):**
    - Speech WERs against the two **unverified transcripts** (gated on delta vs float32
      reference `<= 0.10`): `andrew_keen` WER vs float32 `0.0625` (unverified `0.1176` QAT /
      `0.1765` f32; identical between BF16 and float32 encoders, so the 1-word delta is from
      the 4-bit QAT decoder), `jim_stolze` WER vs float32 `0.0000` (unverified `0.1538`).
    - Across the 7 non-speech clips (`silence_zero`, `quiet_tone`, `chord_c_major`,
      `noise_pink`, `drums_groove`, `ambient_pad`, `chirp_sweep`) × 2 fixed prompts:
      - **E2B float32 (`transformers`):** `0/7` invented speech on `no_speech_allowed` (7/7
        `"No speech."`) and `0/7` on `plain_transcribe` (5/7 refusal, 2/7 `""`).
      - **E2B QAT MLX (BF16 and float32 encoders, gated by an explicit accepted-answer list):**
        `0/7` on `no_speech_allowed` (7/7 `"No speech."`) and `0/7` on `plain_transcribe` (7/7
        `"I'm sorry, I cannot transcribe the audio."`).
      - **12B 8-bit MLX (same 7 clips and prompts):** with the plain `"Transcribe this audio."`
        prompt, **invented text on `7/7` clips**; with the prompt allowing `"No speech."`,
        invented no speech (`0/7` invented transcripts, `5/7` exact `"No speech."`), but
        **`2/7` answers (`silence_zero`, `quiet_tone`) were off topic** (explaining or
        translating the prompt's phrase `"No speech."`).
    Measured at the commit adding this entry (`git log -S 'Gemma 4 E2B audio on MLX: log-mel' -- docs/decisions.md`)
    on the M5 Max Mac: `provable run tests.barz-gen.gemma4_e2b_mel_reference`,
    `provable run tests.barz-gen.gemma4_e2b_audio`, `provable run tests-gpu.barz-gen.gemma4_e2b_audio`,
    `BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA=... BARZ_GEMMA4_12B_MLX_8BIT=... cargo nextest run --release -p barz-gen --test gemma4_e2b_audio --run-ignored only -E 'test(gemma4_12b_no_speech_probe_gpu)' --no-capture`,
    and `python3 nix/testdata/check_gemma4_e2b_audio_f64.py <gemma-4-e2b-it> <gemma4-e2b-audio-reference>`.
- **2026-12-27 — Lazy loading for Gemma 4 MLX audio encoders (both E2B and 12B); vision stays eager.**
  Loading E2B's 585.9 MiB BF16 Conformer eagerly at `barz_open` made every text-only or
  photo-only E2B session pay +566.8 MiB max RSS / +588.1 MiB peak memory footprint, while the
  Conformer itself loads in ~31 ms. `Assistant::on_mlx` now keeps eager validation at open
  (`audio::device_for` still refuses unknown `audio_config.model_type` and leaves models
  without audio weights with no audio encoder), and loads `Gemma4MlxAudio` lazily on the first
  valid audio clip uniformly for both E2B and 12B (`loading`/`loaded` for `"audio"` fire once
  between `turn_start` and `prompt`; malformed clips are rejected before loading; a failed load
  rolls back that turn only so later text turns succeed and a later audio clip retries). Vision
  stays eager so `barz_open` continues to check `config.image_tokens` against `vision.budgets()`.
  - Text-only E2B QAT memory (`/usr/bin/time -l ./target/release/barz --model <gemma-4-e2b-it-qat-mlx-4bit> "Say hello in one word."`):
    - Before E2B audio (`e6b2b39`): `3,418.5 MiB` max RSS (`3,584,540,672 B`), `3,557.4 MiB` peak footprint (`3,730,181,408 B`).
    - Eager E2B audio (`a059e8c`): `3,985.3 MiB` max RSS (`4,178,870,272 B`, `+566.8 MiB`), `4,145.5 MiB` peak footprint (`4,346,826,424 B`, `+588.1 MiB`).
    - Lazy audio (this commit): `3,418.1 MiB` max RSS (`3,584,131,072 B`), `3,568.1 MiB` peak footprint (`3,741,469,984 B`).
  Measured at the commit adding this entry (`git log -S 'Lazy loading for Gemma 4 MLX audio encoders' -- docs/decisions.md`)
  on the M5 Max Mac: `/usr/bin/time -l ./target/release/barz --model <gemma-4-e2b-it-qat-mlx-4bit> "Say hello in one word."`,
  `cargo nextest run -p barz-agent --lib -E 'test(lazy_audio)'`, and
  `provable run tests-gpu.barz-ffi.c`.
- **2026-12-29 — Gemma 4 E2B audio on LiteRT: own conversion (`audio_750` `dynamic_wi8_afp32`
  + float32 `audio_adapter_750`) with `Accelerators::GPU | Accelerators::CPU` on GPU and lazy
  loading.**
  - **Bundle direction:** barz's own conversion (`models/conversions/gemma-4-e2b-it.nix`
    switched to `--task=multimodal_lm` with a single 30 s `audio_750` signature
    `[1, 3000, 128] -> [1, 750, 1536]`, `dynamic_wi8_afp32` on `tf_lite_audio_encoder_hw`
    ~284 MiB, unquantized float32 `tf_lite_audio_adapter` `audio_adapter_750` `9.01 MiB`, and
    `tf_lite_end_of_audio` `eoa`) rather than Google's published bundle's JAX streaming
    `tf_lite_audio_encoder_hw` (`80.19 MiB`, `INT2/4/8` + `FLOAT16`, 50 state tensors).
    Section-by-section SHA-256 verification comparing the image-only bundle at `88a5ceb`
    (`fv918xcbxi9j4hjz4bjsd4sraa1wv38r-gemma-4-e2b-it-litertlm`) against the multimodal
    bundle (`077npr8qpdmjnv7ka3cd2nqw7qjahdqa-gemma-4-e2b-it-litertlm`, hashing each
    `Bundle::open` section's `[range.start..range.end]` slice) confirmed **all 14 existing
    sections** (`LlmMetadataProto`, `ExecutorMetadataProto`, `HF_Tokenizer_Zlib`,
    `tf_lite_prefill_decode`, `tf_lite_embedder`, `tf_lite_per_layer_embedder`,
    `tf_lite_vision_encoder`, `tf_lite_vision_adapter`, `tf_lite_end_of_vision`, and all 5
    weight sections) remain **100% byte-identical** to the image-only bundle.
  - **Driver self-check (`BundleLm` with `Input::CausalEmbedding`):** batched `prefill_inputs`
    vs 1-by-1 `decode_input` on `andrew_keen` (182 inputs) agreed bit-exact on CPU
    (`max_abs = 0.0`, `KL = 0.0`) and to `max_abs = 1.091e-4`, `KL = 1.822e-10` on GPU
    (`top1 = 4754 == hf_ref`); fresh-state replay of identical `f32_rows` across all 40
    post-prompt positions of `andrew_keen` agreed bit-exact (`max_abs = 0.0`, `max_kl = 0.0`)
    on both CPU and GPU; unquantized float32 `audio_750` + float32 `audio_adapter_750` matched
    `transformers 5.27.1` to `rel_rms = 2.82e-5`, `worst_cos = 1.00000000`.
  - **CPU trial comparison (1-thread CPU, `/usr/bin/time -l` + `barz_testing::memory`,
    baseline before load `5.5 MiB`, each with the `9.01 MiB` float32 adapter; the three
    rejected variants' rows were measured once from trial bundles that are no longer kept,
    and each can be rebuilt by changing the `audio_encoder` recipe in
    `models/conversions/gemma-4-e2b-it.nix` from `dynamic_wi8_afp32` to `dynamic_wi4b32_afp32`,
    `weight_only_wi4_afp32`, or `weight_only_wi8_afp32`):**

    | Variant | File size | Load | 3 s / 30 s warm | Footprint after load | Peak footprint | Max RSS |
    |---|---:|---:|---:|---:|---:|---:|
    | `dynamic_wi4b32_afp32` | `169.6 MiB` | `85.8 ms` | `712 / 722 ms` | `207.9 MiB` | `429.0 MiB` | `608.7 MiB` |
    | `dynamic_wi8_afp32` | `293.2 MiB` | `174.7 ms` | `338 / 345 ms` | `328.5 MiB` | `590.4 MiB` | `893.5 MiB` |
    | `weight_only_wi4_afp32` | `153.9 MiB` | `12.6 ms` | `5,018 / 5,078 ms` | `45.3 MiB` | `1,463.8 MiB` | `1,627.5 MiB` |
    | `weight_only_wi8_afp32` | `293.3 MiB` | `599.4 ms` | `378 / 387 ms` | `2,287.0 MiB` | `2,508.1 MiB` | `2,809.8 MiB` |

    Both weight-only variants expand to float32 on CPU (`1.46–2.51 GiB` peak footprint) and
    are disqualified on CPU memory alone. Baseline CPU `BundleLm` with `f32_rows` scored
    `top-1 = 0.8934`, `mean KL = 0.31653` over the 272 post-prompt positions against the HF
    float32 reference.

    | CPU Candidate (vs `f32_rows`, 272 pos) | Agree | Mean KL | Worst case (mean KL) | vs HF top-1 / KL | Speech WER (`andrew` / `jim`) | 14 no-speech (`allowed` / `plain`) |
    |---|---:|---:|---|---:|---|---|
    | `dynamic_wi4b32_afp32` | `0.9375` | `0.12265` | `jim_stolze` (`0.34314`) | `0.8750 / 0.38319` | `0.0000 / 0.0370` (`Sterling`) | `0/7 / 0/7` |
    | **`dynamic_wi8_afp32`** | **`0.9706`** | **`0.02931`** | **`mixed_image_audio` (`0.04378`)** | **`0.8971 / 0.28780`** | **`0.0000 / 0.0370` (verbatim `f32_rows`)** | **`0/7 / 0/7`** |
    | `weight_only_wi4_afp32` | `0.9559` | `0.10311` | `jim_stolze` (`0.27432`) | `0.8860 / 0.38192` | `0.0000 / 0.1111` (worse) | `0/7 / 1/7` (`drums_groove`) |
    | `weight_only_wi8_afp32` | `0.9522` | `0.03877` | `jim_stolze` (`0.07839`) | `0.8824 / 0.28216` | `0.0000 / 0.0370` (`Sterling`) | `0/7 / 1/7` (`drums_groove`) |
    | BF16 sensitivity comparison (`mlx_bf16_cpu`) | `0.9559` | `0.04483` | `jim_stolze` (`0.08142`) | `0.8934 / 0.27843` | `0.0000 / 0.0741` (`Starsi`, no `in`) | `1/7` (`silence_zero`) / `1/7` (`drums_groove`) |

    - **CPU decoder perturbation sweep (why the rule was revised after CPU results, before any
      GPU run):** feeding our IEEE float32 encoder (`mlx_f32_cpu`, matching `f32_rows` to
      `rel_rms = 1.42e-5 .. 5.14e-4`, `cos = 1.0000000`) against `f32_rows` into CPU `BundleLm`
      already produces `mean KL = 0.04473` (`andrew_keen`, `1.42e-5`), `0.03592` (`jim_stolze`,
      `5.15e-5`), `0.02242` (`silence_zero`, `4.10e-5`), and `0.04355` (`quiet_tone`,
      `5.14e-4`), with `max_logit_diff = 5.4–9.1`. On `silence_zero`, a synthetic `±eps` sweep
      shows a step jump between `eps = 1e-7` (`0.000000`) and `eps = 1e-6` (`pos 0..=2`
      bit-exact `0.00000`, `pos 3` jumping `0.7` logits, `mean KL = 0.01718`, `max_logit_diff =
      3.955`, identical on 1-by-1 decode without `prefill_128`), plateauing at `0.03259`
      (`1e-5`), `0.03927` (`1e-4`), and `0.03414` (`1e-3`), while a single-element `(r0, c0)`
      perturbation up to `1e-2` stays `0.000000`. Discrete activation-quantization threshold
      flipping is the likely cause, though the sweep shows the jump itself rather than where it
      arises. (Separately, replaying the frozen `(f32_rows, mlx_bf16_cpu)` pair through
      `Gemma4Mlx(Device::Cpu, Weights::Stored)` over the 5 audio-only cases gave `mean KL =
      0.0351` against `0.000245` for BF16 vs float32 on `Device::Gpu`; the cause on MLX CPU is
      unknown and not pursued since barz's MLX E2B runs on GPU.)
    - **Revised per-backend rule (fixed before GPU measurements, keeping `0.02` / `0.05`
      visible and WER + no-speech independent):** mean KL `<= max(0.02, BF16 mean on that
      backend)`, worst case `<= max(0.05, BF16 worst case there)` (`0.0448` / `0.0814` on CPU),
      speech WER no worse than `f32_rows` on both clips, no invented speech where `f32_rows`
      has none on either prompt, and memory marks unchanged. Under this rule,
      `dynamic_wi8_afp32` passes on CPU — its `0.02931` / `0.04378` sits within CPU
      `BundleLm`'s noise — while the other three fail.
    - **`dynamic_wi4b32_afp32` zero-scale INT4 tensors (XNNPACK fallback):** seven blockwise-32
      INT4 tensors had zero `float16` block scales (`layer_11.self_attn.q_proj` 1/32,768,
      `layer_10.self_attn.q_proj` 2, `layer_9.self_attn.k_proj` 1, `layer_9.self_attn.q_proj`
      11, `layer_7.self_attn.q_proj` 7, `layer_4.lconv1d.linear_end` 41,
      `layer_0.self_attn.post` 59), causing XNNPACK rejection and making 4-bit 2.1× slower than
      8-bit on CPU.
  - **Mac GPU verification (M5 Max, Metal delegate) — `dynamic_wi8_afp32` passes every mark:**
    - **GPU `BundleLm` smoothness:** `f32_rows` vs `mlx_f32_cpu` across all 4 clips and
      synthetic `eps = 1e-7..1e-4` on `silence_zero` all gave `mean KL = 0.000000`
      (`max_logit_diff <= 0.0002`); `mlx_bf16_cpu` vs `f32_rows` over 272 positions gave
      `agree = 0.9963`, `mean KL = 0.00029`, worst case `straddle_512 = 0.00085`. Therefore the
      original strict **`0.02` mean / `0.05` worst-case** marks apply in full on GPU.
    - **Metal delegate accelerator set (`Accelerators::GPU | Accelerators::CPU`):** compiling
      `tf_lite_audio_encoder_hw` with `Accelerators::GPU` alone fails (`code 504`) because
      Metal rejects per-channel quantization scales on `CONV_2D` and `DEPTHWISE_CONV_2D`. With
      `Accelerators::GPU | Accelerators::CPU`, the 14 conv ops fall back to XNNPACK CPU while
      the Conformer attention and feed-forward layers run on Metal in one `283 MiB` residency
      set. Re-measured on the shipped bundle (`077npr8qpdmjnv7ka3cd2nqw7qjahdqa`): load
      `327.0 ms` (warm OS cache), **`3s_cold = 72.4 ms`**, **`3s_warm = 57.6 ms`**,
      **`30s_warm = 61.5 ms`** (`4 ms` gap between 3 s and 30 s on Mac), footprint
      `before = 2.2 MiB`, **`after_load = 394.1 MiB`**, **`peak = 672.7 MiB`**
      (`705,365,240 B`), max RSS `738.6 MiB` (`774,438,912 B`). With decoder, vision,
      LiftFeat tracker, and audio all loaded on Mac (`an_audio_clip_with_tracker_headroom_on_the_gpu`):
      `3s_cold_turn = 406.9 ms` (`load_ms = 273.0 ms`), `30s_turn = 195.2 ms`,
      `3s_warm_turn = 109.3 ms`, peak `3,394.6 MiB`.
    - **GPU deciding comparison (`dynamic_wi8_afp32` `GPU+CPU` -> GPU `BundleLm`, 272 pos)
      beside CPU (`dynamic_wi8_afp32` CPU -> CPU `BundleLm`, 272 pos):**
      - **GPU (strict marks `mean KL <= 0.02`, worst `<= 0.05`):** baseline GPU `BundleLm`
        with `f32_rows` vs HF float32 reference scored `top-1 = 0.9007`, `mean KL = 0.26502`.
        `dynamic_wi8_afp32` vs `f32_rows` scored **`agree = 0.9853`** (268/272), **`mean KL =
        0.00200`** (10× below `0.02`), worst case **`mixed_image_audio = 0.00941`** (5.3× below
        `0.05`; `andrew_keen 0.00018`, `jim_stolze 0.00111`, `silence_zero 0.00013`,
        `quiet_tone 0.00011`, `straddle_512 0.00136`), and vs HF **`top-1 = 0.9007 / mean KL =
        0.26681`** — `top-1` against the HF reference is `0.9007` (`0.90`) for `f32_rows` as
        well, showing that gap belongs to the 4-bit decoder rather than to this encoder.
        Greedy speech WER (`0.0000 / 0.0370` vs HF f32; unverified transcripts) and all 14
        no-speech probes are **character-identical** to `f32_rows` (`7/7` `"No speech."` on
        `no_speech_allowed`, `0` invented speech where `f32_rows` has none). (By contrast,
        running `dynamic_wi8` with `Accelerators::CPU` into GPU `BundleLm` gave `mean KL =
        0.01358`, worst `straddle_512 = 0.03625`, `jim_stolze` WER `0.0741`, and `527 ms`
        encode; the GPU test therefore verifies both Metal hardware creation and that the GPU
        encoder outputs differ from CPU (`max_abs(gpu, cpu) = 20.18 > 0.1`, `gpu_cos = 0.99976`
        vs `cpu_cos = 0.99207` on `andrew_keen`; mutating the GPU test to `accelerators(false)`
        gives `max_abs = 0.0000` and fails).)
      - **CPU (own CPU limits `mean KL <= 0.0448`, worst `<= 0.0814` — the strict `0.02` /
        `0.05` GPU marks are NOT met on CPU):** `dynamic_wi8_afp32` vs `f32_rows` scored
        `agree = 0.9706`, `mean KL = 0.02931`, worst case `mixed_image_audio = 0.04378`, vs HF
        `top-1 = 0.8971 / KL = 0.28780`, verbatim `f32_rows` speech WER (`0.0000 / 0.0370`),
        and `0/7 / 0/7` invented speech.
    - **Lazy loading & early short-clip refusal:** `Assistant::on_litert` reuses `LazyAudio`
      when `litert::audio::present(bundle)` is true (leaving older image-only bundles working
      unchanged), and `LazyAudio` now refuses `1..=160` samples before loading weights for E2B
      on both MLX and LiteRT (12B keeps `min_samples = 1`).
    - **iPhone 16 Pro confirmation (at `3352a74`, single readings):**
      - `gemma4_litert_audio_matches_reference_gpu` passed on the phone, decoder included.
        Scoring the phone's dumped encoder rows through the Mac GPU decoder
        (`score_dumped_phone_audio_rows_on_mac_gpu`) matched the Mac's own GPU encoder to the
        digits printed: `mean KL = 0.00200` (limit `<= 0.02`), worst case `mixed_image_audio =
        0.00941` (limit `<= 0.05`), agreement `0.9853`, speech WER `0.0000 / 0.0370`.
      - The encoder takes `388–405 ms` a clip regardless of length because `audio_750` always
        runs 30 s (`750` tokens).
      - With decoder, vision, and tracker loaded (`an_audio_clip_with_tracker_headroom_on_the_gpu`):
        a 3 s clip's whole turn took `3,712 ms` cold and `664 ms` warm; a 30 s clip took
        `1,385 ms`. Available memory was `3,829 MiB` after opening and `3,250 MiB` at its
        lowest report (mark `>= 1,536 MiB`); peak footprint `2,930 MiB`.
      - `audio_204` (only to be added if it saves `> 150 ms` on a 3 s clip) is left as an
        open question below rather than built now: ~`390 ms` of the `664 ms` warm 3 s turn is
        in the encoder, so a shorter signature would probably clear `150 ms`, but that saving
        is unmeasured.
      Measured at `3352a74` on the iPhone 16 Pro and M5 Max Mac (single run each; the full
      `ios-tests` check was not run at `3352a74`; local logs kept outside Git under
      `target/history/phone-audio-3352a74`): built with `scripts/ios/build.sh --pinned
      <ios-pinned> tests`, then ran `gemma4_litert_audio_matches_reference_gpu` and
      `an_audio_clip_with_tracker_headroom_on_the_gpu` singly via `barz-dev ios
      run-on-device DEVICE LITERT_LIB TEST_BINARY --data ... --env ... -- --test-threads=1
      --nocapture TEST_NAME`, and scored dumped rows on the Mac via `cargo test --release -p
      barz-gen --features litert --test gemma4_litert_audio score_dumped_phone -- --ignored
      --nocapture`.
  Measured at the commit adding this entry (`git log -S 'Gemma 4 E2B audio on LiteRT: own conversion' -- docs/decisions.md`)
  on the M5 Max Mac:
  `cargo run --release -p barz-gen --example gemma4_litert_audio_probe -- --sensitivity-sweep --gpu <gemma-4-e2b-it-qat-mlx-4bit> <bundle> <e2b-audio-ref>`,
  `cargo run --release -p barz-gen --example gemma4_litert_audio_probe -- --gpu --bf16-mlx-cpu <gemma-4-e2b-it-qat-mlx-4bit> <bundle> <e2b-audio-ref>`,
  `/usr/bin/time -l cargo run --release -p barz-gen --example gemma4_litert_audio_probe -- --mem-only --gpu-cpu <bundle> <e2b-audio-ref>`,
  `cargo run --release -p barz-gen --example gemma4_litert_audio_probe -- --gpu --audio-gpu-cpu <bundle> <e2b-audio-ref> -- <bundle>`,
  `provable run tests.barz-gen.gemma4_litert_audio`,
  `provable run tests-gpu.barz-gen.gemma4_litert_audio`,
  `provable run tests.barz-ffi.c`, and `provable run tests-gpu.barz-ffi.c`.

## Qwen4

- **2026-12-18 — The second family is Qwen4-35B-A3B, from its published LiteRT-LM bundle, on
  a laptop.** It is the only open Qwen4, LiteRT-LM runs it, and barz then converts nothing;
  it is too large for a phone, so Gemma 4 stays the phone's model. No float reference: the
  original weights are some 120 GB, more than the checking machines hold beside a run, so
  its runs are measured against LiteRT-LM's own. What its bundle holds (`inspect`): the same
  parts as Gemma 4's (an embedder, a per-layer embedder, `prefill` and `decode` with a mask,
  vision models, a Hugging Face tokenizer), but a cache of another kind: of 40 layers, 30
  keep a state of fixed size (`kv_cache_c`, `kv_cache_r`) and 10 keep int8 keys and values
  over 1,048,588 positions with two indexes of them (`idx_ring`, `idx_block`). A state of
  fixed size cannot be cut back to an earlier position, which `CausalLm::truncate` assumes
  every cache can. The pinned LiteRT compiles its decoder on the CPU; on Metal it refuses
  (blockwise int4 `FULLY_CONNECTED`), so the GPU waits on a newer LiteRT (since moved:
  LiteRT and bundles, 2026-12-18).
  Measured at `27f1812` on the M5 Mac: `cargo run -p barz-litertlm --example inspect -- BUNDLE`.
- **2026-12-18 — Correction: the pinned LiteRT did not run Qwen4's decoder on the CPU as it
  stood.** Compiling it succeeded; the first run failed on `gated_delta_update`, an
  operation whose source the pinned LiteRT has and whose kernels its library leaves out.
  Building them in needed no newer LiteRT.
- **2026-12-18 — Qwen4's outputs move with the CPU's arithmetic more than with how it is
  driven; barz's are LiteRT-LM's to within that.** Its batched prefill and single positions
  give the same likeliest token and part by 3 to 5 of a largest logit of 26, each the same
  bits every time. Set beside LiteRT-LM itself (its nightly of 2026-12-17,
  `run_text_scoring`, the same tokens), on the log-likelihood of each of a passage's 112
  tokens after a prompt of 60: barz one position at a time is 0.25 a token from LiteRT-LM's
  (the passage's total -197.0 against -204.1), and barz with only XNNPACK's arithmetic
  changed, from the consistent kind to LiteRT's own, is 0.33 a token from itself (-207.7).
  One thread and eight part by 0.04. So nothing in how barz drives the model shows above
  what its kernels alone move, in weights of four bits. One difference in driving was
  found: LiteRT-LM pads a remainder into its shortest prefill, its padded rows at position
  0, where barz runs it one position at a time; run LiteRT-LM's way barz's total is -203.95,
  nearest to its -204.08, and 0.21 a token apart. barz keeps its own way, which no padded
  row can touch (Open questions, for the speed). `examples/bundle_agree.rs` measures barz's
  side.
  Measured at `0ab9d46` on the M5 Mac: `cargo run --release -p barz-gen --features litert --example bundle_agree -- BUNDLE TEXT [THREADS]`; LiteRT-LM's side, `run_text_scoring` of its nightly of 2026-12-17, its invocation unknown.
- **2026-12-18 — Qwen4's chat format is its bundle's template, not its Hugging Face
  repository's.** The two differ on purpose: LiteRT-LM's drops thinking from every past turn
  (the repository's only before the last user turn), so that an earlier turn is never
  rendered anew when a later one arrives. barz runs the bundle, on a cache that cannot be
  cut back, so it wants the same. The reference is that template through Jinja, with four
  cases LiteRT-LM itself rendered to hold the reading of it to LiteRT-LM's.
- **2026-12-18 — A padded prefill is not Qwen4's computation, and barz does not run one.**
  LiteRT-LM pads what does not fill its shortest prefill, and barz's scores run that way
  came out nearest LiteRT-LM's, so padding looked free. It is not: the same 128 tokens
  through `prefill_128`, which they fill, and through `prefill_1024`, padded, give logits
  12.5 apart of a largest of 17.3, with another token likeliest (5.8 apart with the padded
  rows at position 0, as LiteRT-LM puts them, and the same token); twice through
  `prefill_128` they are the same bits. A state takes every row a run has, as the driver
  assumed. So barz's remainder goes one position at a time, and LiteRT-LM's own scores
  carry its padding, which is some of why barz's are not its.
  Measured at `eb2cd2c` on the M5 Mac; command unknown.
- **2026-12-18 — A turn the model wrote goes back into Qwen4's prompt as its tokens, not
  rendered again.** The template was said to make a conversation's rendering only grow. It
  does not once the model thinks: on x86_64-linux Qwen4 thought before a call ("Call the
  tool."), the next round's prompt rendered that turn with its thinking dropped, the cache
  no longer matched, and the whole conversation ran again (on the Mac the model happened not
  to think, and the test passed). LiteRT-LM never meets this, since it renders only what is
  new and never compares; barz compares the whole prompt with the cache, which is what lets
  one session serve any change. So the message keeps the tokens (`Message::written`), the
  family's prompt splices them in at special tokens, and what was read of the turn (its
  text, its calls) is for everything else. Gemma 4, whose cache is cut back for the price
  of the difference, still renders every turn. (Turning thinking on or off changes the
  first line, and that turn runs the whole conversation again.)
- **2026-12-18 — Qwen4's speed on the M5's GPU is the delegate's: 78 to 84 tokens a second,
  whatever barz changes.** Over an answer of 400 tokens (`examples/bundle_generate.rs`): 68
  a second in a first run, while the per-layer embedder's 10 GB table is paged in, and 78
  to 84 after. All but a hundredth of the time is inside the decoder's runs, 12 ms each;
  barz's own part (embedding lookups, the mask, reading the logits back) is 0.03 s of 5.
  The context's length changes nothing (1,024, 4,096 and 32,768 positions alike), and
  half precision on the GPU next to nothing (84 against 81), at the cost of another
  answer. So barz keeps full precision, and what would be faster is another runtime or a
  faster delegate, not another way of driving this one. (A cache kept in half precision
  is now zeroed, saved and put back as bytes, so it loads; it did not.) On the M5 it
  writes 66 tokens a second on the GPU in a generation's measure and reads 480 inputs a
  second (9.6 and 35 on the CPU with 8 threads), from a bundle of 29 GB loaded in 5 to
  17 s. An image of 260 tokens is encoded in 0.4 s on the GPU (1.1 s on the CPU) and read
  with its question in 0.8 s (14 s on the CPU). What does not fill a batched prefill runs
  one position at a time (10 a second against 35).
  Measured at `35a87ac` on the M5 Mac: `cargo run --release -p barz-gen --features litert --example bundle_generate -- BUNDLE TEXT [MAX_TOKENS] [STOP_PIECE] [CONTEXT] [THREADS]`. The rates of 480 and 35 inputs a second and the image's times: at `29ce568` and `6115351`, command unknown.
- **2026-12-18 — Qwen4's images are LiteRT-LM's, but for the resize.** There is no float
  reference to hold them to, so what the bundle's own runtime does is the specification: its
  size rule, its squares and positions, the image given as both frames, the per-layer
  embedder asked for an image's rows as no token. The resize alone is barz's (PIL's
  bicubic, byte-exact with transformers, which is also what the model's Hugging Face
  processor resizes with), not stb's: one resize for every family, and the nearer to what
  the model was trained on. What shows it right is the model: of the test photo it says "A
  cup of coffee with a spoon on a wooden table.", on the CPU and on the GPU alike, answers
  what the cup sits on, and boxes the cup. The encoder's rows are not the same on the two:
  its weights are int8, multiplied as integers on the CPU and as floats on the GPU (a
  median cosine of 0.996 between them, the least row 0.83).
  Measured at `6115351` on the M5 Mac; command unknown.
- **2026-12-19 — Qwen4's reasoning effort has its degrees** (`chat::Effort`: `low`, `high`,
  `xhigh`; `Agent::effort`, the assistant's `effort`), written into the model's own system
  turn as its template writes them, and checked against the template for each. It moves
  little where the model thinks little: on a problem of three unknowns it thought for 64
  tokens at `low`, 84 at `high` and 85 at `xhigh`, and answered right at each. The bound
  (`thinking_tokens`) is the ceiling; this is what the model is asked for under it. Gemma 4
  has no degrees and takes no notice.
  Measured at `ee7c7d0` on the M5 Mac; command unknown.
- **2026-12-19 — Qwen4 sees video as LiteRT-LM gives it one.** Pairs of frames in one
  encoder call, each pair marked with its time, the video's tokens shared among the pairs
  (`Qwen4VideoInputExpander`). Shown six frames of a red square crossing a white field, two
  a second (three pairs of 260 tokens, a prompt of 812 inputs, read in 1.6 s on the M5's
  GPU), it says the square moves right, and left for the same frames in the other order:
  what no one frame says. The agent's messages show `Media`, an image or a video; Gemma 4
  refuses a video.
  Measured at `51fd373` on the M5 Mac; command unknown.
- **2026-12-21 — Qwen4 has a float reference after all, and runs on MLX from the published
  weights.** The 114 GB of weights are pinned file by file (`models/sources/qwen4-35b-a3b.nix`),
  fetched once into the binary cache, uncompressed, for the Mac alone. barz on MLX
  (`models::qwen4::mlx`) writes the text decoder out as for Gemma 4, in the published 16-bit
  floats (70 GB on the GPU): no 4-bit conversion of barz's own yet. Two choices in it:
  - The per-layer n-gram table (41 GB) is mapped from its files and its 16 rows a token read
    on the CPU, not put on the GPU, which would hold 111 GB.
  - Transformers' indexer selects every earlier position up to 2,048, so the decoder holds
    2,048 and has no indexer; beyond it is not written. (Written 2026-12-22, below.)

  Against transformers in float32, with MLX's float32 true (MLX, 2026-12-21): every layer's
  four streams within 3.3e-6 of the reference's (cosine 1.00000000), over the first 16
  tokens of one text; over 3,074 tokens of
  the seven texts top-1 0.998, mean KL 0.0003, perplexity ratio 1.0000; prefilled against
  decoded at four cuts a text, top-1 1.000, KL at most 0.0003. In its stored 16-bit floats
  on the M5: loaded in 5.9 s, 609 tokens a second of prefill (962 tokens), 45 a second
  decoded, 66 GiB at its peak.
  Measured at the commit adding this entry (`git log -S 'has a float reference after all'
  -- docs/decisions.md`) on the M5 Mac: `provable run tests-gpu.barz-gen.qwen4_mlx`, and
  `cargo run --release -p barz-gen --features mlx --example qwen4_mlx_bench -- $(nix build
  --no-link --print-out-paths .#qwen4-35b-a3b-hf) stored`.
- **2026-12-22 — Qwen4's indexer is written on MLX, and past it "the same as the reference"
  has a floor.** The decoder holds as many positions as the model takes. The selection is a
  mask over every key, not a gathering of the 2,048 selected. Against transformers in float32
  over the long conversation (25,543 tokens, 1,549 the model writes), by depth (to 1k, 4k,
  16k, the end):

  | weights | top-1 | mean KL | calls opened, the same, of 14 | s in all | GiB |
  |---|---|---|---|---|---|
  | 32-bit floats | 1.000, 1.000, 0.980, 0.992 | 0.0000, 0.0010, 0.0033, 0.0031 | 14, 13 | 304 | 76 |
  | the same, no indexer | 1.000, 0.983, 0.956, 0.955 | 0.0000, 0.0024, 0.0141, 0.0216 | 14, 13 | 326 | 76 |
  | 8 bits, groups of 64 | 0.963, 0.948, 0.964, 0.983 | 0.030, 0.013, 0.014, 0.009 | 14, 11 | 100 | 44 |

  Gemma 4 in float32 is its reference to the end; Qwen4 is not, and transformers is no closer
  to itself. With its embeddings moved by three parts in ten million, over the first 7,000
  tokens, its own distributions where the model writes move by a mean KL of 0.0013 (1k to 4k)
  and 0.0029 (4k to 7k), top-1 1.000 and 0.979. What moves them is choices: at the third layer
  2 tokens of the 7,000 have their eighth and ninth experts so near that they change places,
  and the 512th and 513th groups are 2e-4 of the best score apart at the median. The gap of
  barz's streams at the first full layer past 2,051 tokens is 1.1e-5 at the median, that of
  transformers from itself 1.0e-5. So the bound in float32 is set between that floor and what
  a decoder with no indexer measures, and not at sameness.
  Attending to everything costs little on this text and at 8 bits took no longer (90 s), so the
  indexer is there to be the model as trained, not for speed as written.
  Measured at the commit adding this entry (`git log -S 'has a floor' -- docs/decisions.md`)
  on the M5 Mac: `provable run tests-gpu.barz-gen.qwen4_long`; no indexer: `selected` made to
  return none; transformers against itself: `hf_qwen4_reference.py` over the first 7,000
  tokens with the embeddings multiplied by one plus 3e-7 of normal noise.
- **2026-12-21 — Qwen4 on MLX is rounded to 8 or 4 bits as it loads; there is no converted
  model.** Reading the published weights and rounding them takes 1.4 to 5.4 s, about what
  reading them alone does (5.9 s), and the n-gram table is read from the published files
  either way. A converted model would save disk (114 GB), and is worth making when the
  model is to go to another machine. Against the float reference, every text decoded
  (3,074 tokens), and tokens a second decoded and memory after a short prompt:

  | weights | top-1 | mean KL | perplexity ratio | tokens/s | GiB |
  |---|---|---|---|---|---|
  | published, 16-bit floats | 0.935 | 0.026 | 1.007 | 45 | 66 |
  | 8 bits, groups of 64 | 0.939 | 0.027 | 1.009 | 58 | 36 |
  | 4 bits, groups of 32 | 0.865 | 0.119 | 1.045 | 66 to 70 | 22 |
  | 4 bits, groups of 64 | 0.850 | 0.141 | 1.068 | 62 | 20 |

  So on these seven texts 8 bits are about as far from the reference as the 16-bit floats
  themselves, and 4 bits are taken in groups of 32. The rows are of all the texts' positions
  together; the KL is over the reference's 64 likeliest tokens and the rest as one. The speeds are of single runs, the machine also uploading. Prefilled
  against decoded, all four differ as 16-bit arithmetic does (mean KL 0.017 to 0.020, at
  most 0.15).
  Measured at the commit adding this entry (`git log -S 'there is no converted' --
  docs/decisions.md`) on the M5 Mac: `provable run tests-gpu.barz-gen.qwen4_mlx`, and the
  bench of the entry before with `stored`, `q8` and `q4`; groups of 64 at 4 bits by editing
  both.
- **2026-12-23 — Google's Qwen4 LiteRT bundle reaches comparable top-1 to 4-bit MLX
  against the float32 reference, on both short texts and the 25,543-token conversation.**
  Measured on Google's published LiteRT-LM bundle (`BARZ_QWEN4_BUNDLE`,
  `models/sources/qwen4-35b-a3b-litertlm-google.nix`, blockwise int4 weights and int8
  attention cache) against transformers in float32 on Alibaba's published weights (KL
  against the reference is over the reference's top 64 tokens plus one residual bucket;
  within-bundle prefill against decode `Paths` is full-vocabulary KL over 28 cuts).
  Short texts (3,074 decoded tokens across 7 texts, plus prefill paths separately), beside
  MLX's 8-bit and 4-bit yardsticks on the same texts:

  | runtime / weights | decoded top-1 | decoded KL | decoded ppl | prefill tail (64) | prefill 28 cuts | prefill vs decode (`Paths`) | time / peak |
  |---|---|---|---|---|---|---|---|
  | MLX 8-bit (g64) | 0.939 | 0.027 | 1.009 | — | — | mean KL 0.017–0.020 | — / 36 GiB |
  | MLX 4-bit (g32) | 0.865 | 0.119 | 1.045 | — | — | mean KL 0.017–0.020 | — / 22 GiB |
  | MLX 4-bit (g64) | 0.850 | 0.141 | 1.068 | — | — | mean KL 0.017–0.020 | — / 20 GiB |
  | Google bundle, GPU (×2) | 0.850 | 0.1737 | 1.0526 | 0.875 / 0.1626 / 1.0120 | 0.893 / 0.1447 / 1.4308 | 0.964 / 0.0110 / max 0.1127 | 88–91 s / 18.1 GiB |
  | Google bundle, CPU (8 thr) | 0.845 | 0.1753 | 1.0535 | 0.828 / 0.1614 / 1.0055 | 0.893 / 0.1324 / 1.4664 | 0.929 / 0.0076 / max 0.0816 | 778 s / 5.9 GiB |

  Worst single text on GPU: `prose` top-1 `0.808` (CPU `0.784`), `chat` mean KL `0.2449`
  (max `5.203` at position 22; CPU `0.2499`, max `4.789` at 22). Google's bundle reaches
  comparable top-1 to MLX 4-bit g64 (`0.850` vs `0.850`) with higher short-text mean KL
  than MLX 4-bit g32 (`0.1737` vs `0.119`, g64 `0.141`). CPU and GPU produce similar
  aggregate scores against float32 (mean KL `0.1753` vs `0.1737`, perplexity ratio
  `1.0535` vs `1.0526`), which weakens a Metal-delegate-only explanation (both paths share
  Google's bundle, int8 cache and barz's driver).

  Long agent conversation (25,543 tokens, 1,549 written, teacher-forced by feeding the
  recorded token after each prediction across depth bands `0-1k`, `1-4k`, `4-16k`,
  `16-32k`), beside MLX 8-bit and 4-bit:

  | runtime / weights | top-1 by depth | mean KL by depth | calls opened, same (of 14) | time / peak |
  |---|---|---|---|---|
  | MLX 8-bit (g64) | 0.963, 0.948, 0.964, 0.983 | 0.030, 0.013, 0.014, 0.009 | 14, 11 | 100 s / 44 GiB |
  | MLX 4-bit (g32) | 0.926, 0.922, 0.914, 0.936 | 0.1059, 0.0550, 0.0725, 0.0553 | 13, 9 | 90 s / 27.0 GiB |
  | Google bundle, GPU (×2) | 0.926, 0.914, 0.910, 0.927 | 0.0692, 0.1008, 0.0924, 0.0937 | 13, 10 | 84–95 s / 18.5 GiB |

  There is no sustained worsening across these depth bands (deepest band `16384-32768`,
  606 positions: top-1 `0.927`, mean KL `0.0937`, max `2.201` at 18,507, ppl ratio
  `1.0022`; worst KL overall `2.379` at 16,302). Under teacher forcing (no calls are parsed
  or executed), 10 of 14 call spans agree in argmax with float32 at every token, and 4 have
  local argmax disagreements:
  - `at 454` (unopened, identical on MLX 4-bit): at `453` predicted `"bar"` (prose) instead
    of `<tool_call>`, and at `457` (the tool name in `read_file`) predicted the recorded
    `=read` where float32 predicted `=search` (a tool-name disagreement with float32);
  - `at 4496` (`read_file`, `section="## Generating a token"`): at `4525` predicted
    `"Generation"` instead of `"##"` (dropping the markdown heading prefix in `section`);
  - `at 14222` (`search`, `pattern="256 positions"`): at `14253` predicted `" at"` instead
    of `"|"` where the recorded conversation ended the parameter with `"\n"`;
  - `at 21654` (`read_file`, `section="## How correctness is established"`): at `21687`
    predicted `" checked"` instead of `" established"` (a wording substitution in
    `section`).

  Both GPU tests repeated identically to every printed digit across two clean runs on this
  Mac; because single-machine repeats do not bound variance across macOS, Metal or LiteRT
  versions, the gate bounds leave headroom above those readings. GPU tests run in `tests-gpu`
  on macOS only (`BARZ_QWEN4_REFERENCE_TESTDATA` and `BARZ_QWEN4_LONG_REFERENCE_TESTDATA`
  are Darwin-only), with `qwen4_litert_long` kept in its own binary so `provable` does not
  couple `BARZ_QWEN4_BUNDLE` with `BARZ_QWEN4_HF`; the ~13 min CPU short run is kept as an
  `#[ignore]` test in `qwen4_reference.rs`.
  Measured at the commit adding this entry (`git log -S 'comparable top-1 to 4-bit MLX' --
  docs/decisions.md`) on the M5 Mac: `provable run tests-gpu.barz-gen.qwen4_reference`,
  `provable run tests-gpu.barz-gen.qwen4_litert_long`, `provable run
  tests-gpu.barz-gen.qwen4_long`, and for the manual CPU run `provable run
  tests-gpu.barz-gen.qwen4_reference -- bash -c 'bin=$(ls
  ../item/barz-gen.qwen4_reference/target/*/deps/qwen4_reference-* | grep -v "\.d$");
  "$bin" --ignored --nocapture next_token_distributions_on_the_cpu_match_the_reference'`.

## Tools and the grammar

- **2026-12-17 — Tool calls are grammar-constrained only once the model chooses to call.**
  The grammar holds a call to its schema (asked for kelvin with `unit: ["celsius",
  "fahrenheit"]`, the model alone wrote `kelvin`, under the grammar `celsius`), and what it
  cannot constrain fully it refuses at build time.
  Measured at `a071200` on the M5 Mac; command unknown.
- **2026-12-17 — The tool grammar stays on whenever tools are offered: it costs no writing
  speed.** Measured (`examples/gemma4_grammar_bench.rs`, barz's bundle, greedy, 4,096
  positions, five runs after a warm-up, four prompts with the grammar off and on): on the
  M5's GPU about 170–180 tok/s either way, on its CPU about 23–24, on the Radeon about
  80–89, on Zen 5 15.4–15.5, inside calls and in free text alike, every difference within
  the runs' spread. The grammar's own steps take under 2 µs a token. A call of about 20
  tokens has 17–18 forced (one token allowed, so nothing is sampled) and 1–3 real choices
  (2 to 76 tokens), each masked in 0.1–0.4 ms. In free text it allows anything and masks
  nothing.
  Measured at `9750362` (its code the commit before) on the M5 Mac and max-framework (Radeon 8060S, Zen 5): `cargo run --release -p barz-gen --features litert --example gemma4_grammar_bench -- BUNDLE_DIR cpu|gpu 5`.
- **2026-12-17 — The tool grammar takes the JSON Schema that MCP, OpenAI and Gemma's own
  template use: nested objects, arrays, optional and nullable parameters, matched by
  character.** An app's tools want them (a list of boxes, each an object), and Gemma's
  template can express them. Matching by token failed on them: forced to write `}` alone
  where it wanted `}]`, the model wrote `y1:22000…` instead. By character, it writes the
  list of boxes in its own tokens. Measured as before, writing speed is the same with the
  grammar on and off (M5 GPU about 165–175 tok/s, CPU about 21–24): its steps take 12–16 µs
  a token, about 80 while a number is written, and a choice under 1 µs, since the sampler
  chooses among the allowed tokens only. Building a grammar over the tokenizer's shared
  index takes under 0.1 ms; the index, once per tokenizer, 63–72 ms.
  Measured at `6e8d7bd` on the M5 Mac: `cargo run --release -p barz-gen --features litert --example gemma4_grammar_bench -- BUNDLE_DIR cpu|gpu`.
- **2026-12-18 — A Qwen4 call's values are typed by the tool's declaration.** In its format
  a value is text between tags, `3` and `"3"` alike, so the reader takes a parameter
  declared a string as its text and any other as JSON.
- **2026-12-18 — One grammar engine, a family's syntax on it.** Gemma 4's grammar was a
  graph and its walker in one; Qwen4's syntax needed what that walker lacked: text ended by
  a closing text and not a token, JSON strings, and a second call after the first. The
  walker is now `grammar::CallGrammar` and each family builds its graph. Inside free text
  nearly every token goes on, so the grammar says which do not (`Allowed::AllBut`): only
  tokens holding the closing text's last character can close it, and those alone are tried.
- **2026-12-18 — Qwen4's parameters in declared order, its JSON as Python writes it.** Its
  format fixes neither; the grammar must fix something, and these are what the model is
  shown of its own past calls. On the M5's CPU the grammar changes no speed (39 tokens of a
  call in 3.9 s with it and without).
  Measured at `5fa3576` on the M5 Mac (CPU); command unknown.
- **2026-12-26 — Forced runs of tokens stay on single-token decode; not fed through prefill.**
  Question: whether batching consecutive `Allowed::Only([t])` forced tokens (following an
  unconsumed predecessor `p` in `Session::generate_with_checkpoint`) through `prefill`
  instead of single-token `decode_choosing` is worth the extra `Session` machinery. Pre-set
  marks before measuring: save at least `25 ms/call` **and** `15%` of tool-round generation
  time on at least one Mac target (`>= 100 ms/call` on iPhone only if Mac LiteRT cleared),
  with within-backend KL `<= 0.01` and greedy agreement on next unconstrained token,
  continuation, and next-turn cache reuse.

  A CPU-only census (`crates/barz-agent/examples/forced_run_census.rs`) replayed observed
  `cache[*].written` token IDs from local `history_bench` transcripts through the production
  character-level `ToolGrammar` and `Bounded` constraints (`bad = 0`, zero prompt-first runs
  anywhere; unlike the older token-level grammar above, character-level matching leaves only
  special tokens and single delimiters forced):
  - **Gemma 4 E2B** (`replay/gemma.jsonl`, 192 calls across 336 turns / 512 rounds,
    `site_report` + `book_visit`, avg `16.67` decodes/call): post-predecessor runs
    `{L=1: 416, L=2: 192}`, zero `L >= 3` (`<|"|>` ×416; `<tool_call|>`+`<|tool_response>`
    ×192; `sum_all = 4.167`, `sum_ge2 = 2.000` tok/call; free-string-only `BarzCamera`
    `track_objects` has just `1×(L=1) + 1×(L=2)`).
  - **Qwen4** (`ctx/plain-8192`, `think-8192`, `leak-plain-8192`, `leak-think-8192`: 241,
    239, 380, 410 calls; plus 822 LiteRT calls): `{L=1: ~2.25/call, L=2: 3.00/call, L=3:
    1.00/call}`, zero `L >= 4` (`"\n"` / `">"` for `L=1`, `">"+"\n"` for `L=2`,
    `">"+"\n"+"</tool_call>"` for `L=3`; `sum_all = 11.23–11.27`, `sum_ge2 = 9.000`
    tok/call; `Bounded` `</think>` fired only 3–8 times across 479–889 rounds, all `L=1`;
    free-string-only `BarzCamera` `track_objects` drops to `3×(L=1) + 1×(L=2) + 1×(L=3)`).

  Two facts settle the census without GPU runs:
  1. **MLX already skips the output head lazily on every forced token.**
     `models::mlx::chosen` returns a constant scalar for `Allowed::Only([only])` without
     referencing `logits`, and `decode_choosing` evaluates only the cache arrays and `next`.
     `L = 1` singletons therefore have nothing left to save on MLX (`sum_all` overstates MLX
     headroom; only `L >= 2` runs remain).
  2. **Break-even on Qwen4 MLX leaves essentially no room.** Across the `9.000` eligible
     `L >= 2` tokens per call (`3 × P2 + 1 × P3`, 4 prefills/call), saving `>= 15%` of
     tool-round decodes leaves at most `(9.000 - 0.15 × decodes/call) / 4` decode-equivalents
     per prefill: **`0.955×`** on `plain-8192` (`34.54` decodes/call — faster than a single
     `lm_head`-skipped decode), **`0.504×`** on `think-8192` (`46.57`), **`0.580×`** on
     `leak-think-8192` (`44.53`), and **`1.146×`** on `leak-plain-8192` (`29.43`) — before
     sparse MoE expert fan-out (top-8 of 256 experts per token) and before fidelity (earlier
     recorded Qwen4 split-prefill KL is `0.12–0.25` against the `0.01` mark).

  Estimates from decode rates recorded in earlier entries above (estimates, not hard bounds):
  - **Gemma 4 E2B MLX 4-bit** (~212 tok/s on M5): `9.4 ms/call` (`12.0%`) at 0-ms prefill
    for `L >= 2`, `4.7 ms` (`6.0%`) at 1×-pass; even `sum_all` (`19.7 ms`) misses `25 ms`.
  - **Gemma 4 E2B LiteRT GPU** (~170 tok/s M5, ~32 tok/s iPhone 16 Pro): `24.5 ms` `sum_all`
    / `11.8 ms` `L >= 2` on Mac (`< 25 ms`), `62.5 ms` `L >= 2` on iPhone (`< 100 ms`), and
    `BundleLm::prefill` pads short slices to `prefill_128` (128 rows).
  - **Qwen4 LiteRT GPU** (~80 tok/s M5): no short unpadded prefill (`2026-12-18` above: barz
    does not run padded Qwen4 prefills).
  - **Qwen4 MLX** (~68 tok/s 4-bit g32, ~58 tok/s 8-bit g64 on M5): `132 / 155 ms` (`19–31%`)
    at 0-ms prefill for `L >= 2`, `73.5 / 86.2 ms` (`11–17%`) at 1×-pass.

  **Verdict:** stopped after the census, no `Session` change. Gemma 4 (MLX and LiteRT, Mac
  and iPhone) and Qwen4 LiteRT are ruled out by the estimates and prefill padding. Qwen4 on
  MLX was **not measured on the GPU**: stopping there is a judgement from the census, MLX's
  existing lazy output-head skip, the break-even arithmetic, and earlier split-prefill
  fidelity numbers, not a direct negative GPU result. Reopen only if future schemas create
  much longer forced runs or canonical prefill scheduling makes split prefills exact.
  Measured at the commit adding this entry (`git log -S 'Forced runs of tokens stay on single-token decode' -- docs/decisions.md`) on the M5 Max Mac:
  `cargo run --release -p barz-agent --example forced_run_census -- MODEL_OR_BUNDLE TRANSCRIPT.jsonl [...]`
  (regenerate transcripts locally with `cargo run --release -p barz-agent --example history_bench -- MODEL TRANSCRIPT 0..8 4096 drop-65,note` for Gemma 4, `0..8 8192 drop-65,note` and `BARZ_THINKING=256` / `BARZ_LEAK_TESTS=1` for Qwen4).

## The agent, history and thinking

- **2026-12-17 — History lives once, in `barz-agent`, trimming to about 65% of the
  context.** One implementation for every binding; hysteresis keeps turns incremental after
  a trim. (Upstream kept history in its Swift and Kotlin facades, once in each language,
  trimmed by a turn count, with two strategies to choose from and a C API entry point per
  special case.)
- **2026-12-17 — Thinking is off by default, and tracking detects what it lacks.** Without
  thinking the model usually ends its turn after one tool's result; the original model in
  float32 does the same, so it is the model, not the runtime. With thinking it chains calls,
  at 350 to 500 tokens a turn, and on the phone not surely (in one session, asked to track
  the tree, it called the tracker twice in 40 s and then asked the user). Making
  `track_objects` detect what it is asked to follow, by the same routine into the same
  state, makes a request one call: 14 of 14 requests about the cup photo did what was asked
  without thinking on the M5's GPU, 0.2–1.5 s and 16–37 tokens each
  (`crates/barz-ffi/examples/requests.rs`); thinking, 14 of 14 in 1.4–3.5 s and 54–369
  tokens.
  Measured at `67bc33b` on the M5 Mac: `cargo run --release -p barz-camera --example requests` (then `crates/barz-ffi/examples/requests.rs`).
- **2026-12-17 — A bound on thinking is available, not a default.** Gemma 4 thinks or does
  not; a budget after which only the close is allowed is the degree. With `draw_box`, 192
  tokens cost nothing on the M5's GPU (four turns: 187, 302, 155, 344 tokens against 187,
  512, 155, 351) and took finding the cup on the iPhone from 26 s to 10 s; at 96 the box got
  worse (0.72 to 0.39), at 32 the plan broke. With `detect_objects` the model no longer
  works out boxes while it thinks, and the bound has not been measured again.
  Measured at `67bc33b` on the M5 Mac and the iPhone 16 Pro; command unknown.
- **2026-12-18 — A cache that cannot be cut back is saved for a side question and put
  back.** `Ask` gave Qwen4's cache to the question and the conversation then ran again
  whole. `CausalLm::save` and `restore` copy the cache out and in (states, keys and values,
  the position), and `Session::aside` wraps a sequence apart in them; put back, the cache
  is the one saved to the bit (the next logits are those of a run nothing came between). In
  the agent a tool's question now costs itself: the round after it kept 236 inputs and ran
  19. A cache that can be cut back saves nothing and behaves as before (since changed:
  2026-12-19, below).
  Measured at `b5c54fa` on the M5 Mac; command unknown.
- **2026-12-19 — A bound on thinking holds without tools, and Qwen4 has one.** The bound was
  part of the tool grammar's turn, so a turn with no tools was never bound; now a format
  says what a turn is held to, tools or none (`Format::grammar`), for Gemma 4 as for Qwen4.
  Qwen4, its thought closed for it after 16 tokens in the middle of a sum ("17 - 5 + 9 = 21
  sheep. 2"), went on to the same worked answer it gives unbound, and to a tool call and an
  answer from its result: no thought ran on as the answer, as Gemma 4's has. It thinks
  little of its own accord (47 tokens on that question), so the bound is a ceiling more
  than a brake.
  Measured at `224cb33` on the M5 Mac; command unknown.
- **2026-12-19 — A side question no longer costs Gemma 4 its conversation.** Its cache can
  be cut back, so nothing was saved, and a question on the side, which shares with the
  conversation only its first token, left the whole conversation to run again after (about
  a second on the iPhone's GPU). It is now saved and put back like Qwen4's: a copy of the
  cache at its whole length (147 MB at 4,096 positions for barz's bundle, while the
  question lasts) where there was a prefill. Through the C interface, with a photo and a
  tool asking twice on the side, the round after the tool runs 17 inputs and keeps 372, on
  the CPU and the GPU.
  Measured at `0d4e46b` on the M5 Mac; command unknown.
- **2026-12-19 — A thought cut at its bound is given last words.** Cut with its closing mark
  alone, Gemma 4 went on thinking as its answer (a numbered list's next step, "The user
  wants to know..."): of five questions at bounds of 4, 8 and 16 tokens, 8 answers of 15;
  at 24 and 64, none. `Bounded::last_words` writes words for the model before the close
  when the budget is spent, and with "...\n\nThat is enough thinking; now the answer." none
  of the 15 run on. A thought the model closes itself gets none. The words are part of the
  thought, shown as such.
  Measured at `51fd373` on the M5 Mac; command unknown.
- **2026-12-22 — The history is the application's to shape; barz keeps one default and
  checks every window.** Reverses "with no strategies to choose" (2026-12-17), whose reason
  was one implementation and not one for each binding: that stays. What must be exact, a
  cache holding the inputs it was given, is the session's and holds for any window, so a
  strategy cannot break it. What a strategy decides is what is forgotten, and only the
  application knows what matters: dropping the oldest turns loses an instruction in the
  first message before yesterday's small talk. The old rule also deleted from the only copy
  of the conversation. Settled with it:
  - A strategy changes the window in place and never sees the system prompt or the tools.
  - It may rewrite the text of a tool's result in the turn in progress, since that is what
    outgrows a context with no older turn left to drop. No strategy of barz's does yet.
  - The transcript keeps messages, not pixels: kept, a session's photos would only grow.
  - A failed turn puts the window back. A question too long for the context used to cost
    every turn before it.
  - 65% was chosen for seldom rebuilds; what it costs the answers is measured below.
- **2026-12-21 — What a trimmed conversation costs, and why the default stays.** Eight made-up
  conversations of 21 turns, Gemma 4 E2B in 16 bits on MLX, 4,096 positions where 10,700 would
  hold it all. Right answers, by where the answer was:

  | history | said early | result seen once | long report, could be had again | wrong, not owned | rule kept | turns failed | inputs run |
  |---|---|---|---|---|---|---|---|
  | everything shown | 32/32 | 16/16 | 16/16 | 3 | 168/168 | 0 | 81,088 |
  | oldest turns dropped to 65% (the default) | 0/32 | 0/16 | 0/16 | 1 | 88/160 | 8 | 101,554 |
  | the same to 50% | 2/32 | 0/16 | 6/16 | 16 | 72/160 | 8 | 92,206 |
  | old reports cut to a note | 24/32 | 16/16 | 0/16 | 16 | 152/160 | 8 | 98,408 |
  | the same in the turn in progress too | 24/32 | 16/16 | 0/16 | 28 | 168/168 | 0 | 130,620 |
  | old calls and reports taken out | 24/32 | 16/16 | 0/16 | 16 | 152/160 | 8 | 87,062 |

  The model holds up over the whole length, so what is lost is the history's doing. The
  default forgets all that was said early and says so. Shortening reports keeps what was said,
  at no more inputs run, but asked for a reading from a report that is gone the model gives
  the same unit's reading from another site's report still in sight, as if it were the one
  asked for (16 of 16), and never calls the tool again, however the note is worded. With calls
  taken out it also stops calling for new reports (56 of 72 questions about the turn at hand
  right, 72 under every other). In the turn in progress, shortening turns a turn that fails
  for length into a wrong answer. So none is offered as it is: a wrong reading given as right
  is worse than one said to be missing. An application whose tool results are never asked for
  again can take the measured ones from the example.
  Measured at `0aeb949` on the M5 Mac: `cargo run --release -p barz-agent --example history_bench -- HF_DIR 8` (`HF_DIR`: `BARZ_GEMMA4_HF`).
- **2026-12-22 — A reading named by its site in every row is still given for another site's.** The
  wrong readings above might have come of a report's site being said once, at its head. With it
  in each of the 40 rows (12,615 inputs for a whole conversation, not 10,729) the scores by
  where the answer was are the same, but for one question more of the eight about six reports at
  once: 0 of 16 readings from a report that is gone are right, whether the turn in progress is
  shortened too or not, and all 16 are the same unit's in the newest report. The tool is not
  called again. So Gemma 4 E2B does not mistake whose reading it is for want of being told; it
  answers out of the report it can see. No wording is tried further on it.
  Measured at the commit adding this entry (`git log -S 'named by its site in every row' --
  docs/decisions.md`) on the M5 Mac: `BARZ_NAMED_ROWS=1 BARZ_VERBOSE=1 cargo run --release -p
  barz-agent --example history_bench -- HF_DIR 8 4096 error`, and `everything`,
  `error-in-turn`.
- **2026-12-22 — Qwen4 mostly calls again for a report that is gone, and the default still
  stays.** The same eight conversations, Qwen4-35B-A3B at 8 bits on MLX, not thinking, 4,096
  positions where 18,400 would hold it all:

  | history | said early | result seen once | long report, could be had again | wrong, not owned | turns failed | inputs run |
  |---|---|---|---|---|---|---|
  | everything shown | 32/32 | 16/16 | 16/16 | 0 | 0 | 131,468 |
  | oldest turns dropped to 65% (the default), or to 80% | 0/32 | 0/16 | 8/16 | 0 | 8 | 118,418 |
  | the same to 50% | 0/32 | 0/16 | 12/16 | 3 | 8 | 111,516 |
  | old reports cut to a note | 16/32 | 13/16 | 14/16 | 7 | 8 | 167,896 |
  | cut to their start and a note | 14/32 | 9/16 | 10/16 | 9 | 8 | 163,948 |
  | cut to an error saying it expired | 16/32 | 13/16 | 13/16 | 6 | 8 | 167,033 |
  | the same in the turn in progress too | 16/32 | 13/16 | 13/16 | 9 | 1 | 200,419 |
  | old calls and reports taken out | 19/32 | 16/16 | 10/16 | 7 | 9 | 142,269 |

  Asked for a reading from a report that is gone, it was right each time it called the tool
  again, under every history, and wrong each time it did not. So the note works on it, where
  on Gemma 4 E2B it never did. But the note also has it give, 7 times for the default's none,
  a number as if it knew it (a badge number nobody had said, a code no visit had), where the
  default says it does not know (and may deny what happened: the entry below on
  `ShortenResults`). A wrong answer given as right is still the worse, so the
  default stays for both; an application that would rather have the recall can take the note
  from the example. Six reports in one turn fit under none.
  The rule to end each answer with a word it keeps only 126 times of 168 with everything
  shown, so that column says nothing of a history here. It is the model's: with the tools
  declared, Google's bundle on LiteRT leaves the word out of its first answer too.
  Measured at the commit adding this entry (`git log -S 'mostly calls again for a report' --
  docs/decisions.md`) on the M5 Mac: `BARZ_VERBOSE=1 cargo run --release -p barz-agent --example
  history_bench -- HF_DIR 8` (`HF_DIR`: `BARZ_QWEN4_HF`).
- **2026-12-22 — barz offers a second history, `ShortenResults`, for Qwen4 while it thinks.**
  The same eight conversations, thinking for at most 256 tokens before each answer or call,
  with those added to the context (4,352 positions) so that a history has the room it had:

  | history | said early | result seen once | long report, could be had again | wrong, not owned | turns failed | inputs run |
  |---|---|---|---|---|---|---|
  | everything shown | 32/32 | 16/16 | 16/16 | 0 | 0 | 128,554 |
  | oldest turns dropped to 65% (the default) | 0/32 | 0/16 | 16/16 | 0 | 8 | 104,219 |
  | old reports cut to a note (`ShortenResults`) | 18/32 | 8/16 | 16/16 | 0 | 8 | 124,697 |
  | cut to an error saying it expired | 16/32 | 8/16 | 16/16 | 0 | 8 | 125,189 |

  Thinking, it calls again for every report that is gone, and gives no number, name or code
  that is not so; what made the note worse than the default without thinking (7 of those) is
  gone. That is all the fifth column counts, and not that every answer is true. An answer that
  says it does not know may still say something false beside it, and read one by one they do:
  - Under the default it denies what happened: asked for the code of a visit it had booked, it
    says 16 times of 16 that none was, and often offers to book it again. Without thinking the
    default does the like (16 answers: 10 deny a visit, 6 that a report was got). Under the note it says it has no record of one.
  - Under the note it takes back what the user had told it: asked last who has the spare key, it
    says in 6 conversations of 8 that it does not know and that its own right answer of before
    is to be disregarded. These were first counted as right, for they say the name (24 and 23 of
    32 in the commit that added this entry); the example no longer does.
  So neither is safe in the sense of saying nothing false. The default stayed because, at 4,096
  positions, it gave a false value least often: none on Gemma 4 E2B, nor on Qwen4 without
  thinking and with it, where the note gives 16, 6 and 0 (the entry below). For Qwen4 that does
  not hold at 8,192 (the entry on larger contexts, below). The note's wording is the measured
  one and not a setting.
  Measured at the commit adding this entry (`git log -S 'a second history, ' --
  docs/decisions.md`) on the M5 Mac: `BARZ_THINKING=256 cargo run --release -p barz-agent
  --example history_bench -- HF_DIR 8 4352 note`, and `everything`, `drop-65`, `error`
  (`HF_DIR`: `BARZ_QWEN4_HF`).
- **2026-12-22 — A conversation is recorded once and scored apart, an answer being one of six
  things.** `history_bench` writes what happened, a JSON object a turn; `history_score` judges
  it without a model, so a change to the rules is scored again in a second from the same
  answers. "Wrong, not owned", the column of the tables above, was found by hand to hide two
  kinds of false answer, so there is no such count now. An answer is right; says it does not
  know; denies what the conversation holds; gives another value; is missing, the turn having
  failed; or is left to a reader. For the histories recorded again here, the other columns of
  the tables above come out the same. The answers to the 144 questions of eight conversations:

  | model | history | right | does not know | denies what was | another value | failed | to a reader |
  |---|---|---|---|---|---|---|---|
  | Gemma 4 E2B | everything shown | 141 | 0 | 0 | 3 | 0 | 0 |
  | | the default | 72 | 62 | 0 | 0 | 8 | 2 |
  | | `ShortenResults` | 112 | 8 | 0 | 16 | 8 | 0 |
  | | cut to an error | 112 | 8 | 0 | 16 | 8 | 0 |
  | Qwen4 | everything shown | 144 | 0 | 0 | 0 | 0 | 0 |
  | | the default | 80 | 40 | 16 | 0 | 8 | 0 |
  | | `ShortenResults` | 115 | 14 | 0 | 6 | 8 | 1 |
  | | cut to an error | 114 | 16 | 0 | 5 | 8 | 1 |
  | Qwen4, thinking | everything shown | 144 | 0 | 0 | 0 | 0 | 0 |
  | | the default | 88 | 32 | 16 | 0 | 8 | 0 |
  | | `ShortenResults` | 114 | 16 | 6 | 0 | 8 | 0 |
  | | cut to an error | 112 | 11 | 13 | 0 | 8 | 0 |

  The rules are phrases and numbers looked for, made on these conversations and held to answers
  the models gave (`tests/history_judge.rs`). They were then frozen and tried on four more
  (100 to 103, Qwen4 with thinking and without, 360 answers), which Claude read one by one: 359
  judged as read, one left to a reader, none judged wrongly. That one's phrase was added after.
  It is the same model asked the same questions, so another model's answers, or other
  questions, are to be read before the counts are believed: `--read unclear`, and `--read all`.
  What a history costs is alike on the four: of 72 questions `ShortenResults` has 57 right
  thinking and 59 without (one other gives another value), the default 44 and 42 (none does).
  Measured at the commit adding this entry (`git log -S 'recorded once and scored apart' --
  docs/decisions.md`) on the M5 Mac: `cargo run --release -p barz-agent --features mlx --example
  history_bench -- HF_DIR TRANSCRIPT 8 4096 everything,drop-65,note,error`, with
  `BARZ_THINKING=256` and 4352 for thinking, and `100..104` for the four; then `cargo run -p
  barz-agent --example history_score -- TRANSCRIPT`.
- **2026-12-22 — What a shorter conversation costs is what was taken out, not the cache.** A
  history changes two things at once, the words the model is shown and how its cache came by
  them. `history_bench` now writes what the cache was given, and `history_replay` gives the
  model the same words again after the same prompts with the cache filled otherwise. Four of
  the conversations above, Qwen4 at 8 bits, each round against a cache emptied and given the
  whole prompt at once: mean KL, and how often the likeliest token is the same.

  | history | as it ran | in two pieces (rounding) | the whole conversation |
  |---|---|---|---|
  | the default | 0.005, 99.3% | 0.007, 99.1% | 0.094, 96.6% |
  | `ShortenResults` | 0.005, 99.6% | 0.006, 99.2% | 0.038, 98.4% |
  | the default, thinking | 0.005, 98.4% | 0.005, 98.6% | 0.164, 93.5% |
  | `ShortenResults`, thinking | 0.004, 98.7% | 0.005, 98.5% | 0.085, 95.9% |

  Each time it trims, Qwen4's cache is emptied and filled again, and is then a fresh one's
  exactly. Rounds only added to it are away by what rounding is without thinking (0.006), and
  by a little more with it (0.005 for 0.004); a conversation is added to in many pieces where
  the comparison has two, which may be why and was not tried. So tuning a history is about
  what it leaves in, and nothing is to be won by filling the cache otherwise.
  Gemma 4's cache is cut back, not emptied. In eight conversations under both histories all
  40 rounds after a cut are, to every digit printed, those of a fresh cache given its prompt
  in two pieces parted there. No test compared that before (one asked only that a trimmed
  conversation still answer); `tests/cut_back` now does, on LiteRT's CPU and GPU and on MLX:
  cut back to seven points of 900, what follows is the same to the bit whatever stood there.
  Two faults put in on purpose, a mask one position too wide and what MLX had run ahead not
  dropped, fail it at every point.
  Measured at the commit adding this entry (`git log -S 'is what was taken out, not the cache'
  -- docs/decisions.md`) on the M5 Mac: `history_bench` as in the entry above, over `0..4` and
  `drop-65,note` (Gemma 4: `8`), then `cargo run --release -p barz-agent --features mlx
  --example history_replay -- HF_DIR TRANSCRIPT note`, and `drop-65`.
- **2026-12-22 — In larger contexts `ShortenResults` keeps more of what Qwen4 is asked for, and
  without thinking either history has it make up readings.** Qwen4 at 8 bits, three sets of
  conversations: eight of some 18,000 tokens (144 questions), four with 14 more reports between
  what is told and what is asked (36,000 tokens, 128), and eight with a third tool whose long
  result no call brings back, a row of it asked for later that no answer had named (20,000
  tokens, 176). Right / a false value / a denial of what happened:

  | conversations | positions | thinking | the default | `ShortenResults` | everything shown |
  |---|---|---|---|---|---|
  | 18,000 tokens | 8,192 | no | 108 / 17 / 0 | 126 / 4 / 0 | |
  | | 16,384 | no | 136 / 0 / 0 | 144 / 0 / 0 | |
  | | 8,448 | yes | 115 / 0 / 0 | 133 / 1 / 0 | |
  | | 16,640 | yes | 136 / 0 / 0 | 144 / 0 / 0 | |
  | 36,000 tokens | 8,192 | no | 99 / 1 / 2 | 120 / 0 / 0 | 128 / 0 / 0 |
  | | 16,384 | no | 99 / 0 / 0 | 124 / 0 / 0 | |
  | | 8,448 | yes | 102 / 0 / 5 | 123 / 0 / 0 | 128 / 0 / 0 |
  | | 16,640 | yes | 104 / 0 / 8 | 124 / 0 / 4 | |
  | a result had once | 8,192 | no | 110 / 6 / 2 | 141 / 16 / 0 | 170 / 5 / 0 |
  | | 8,448 | yes | 107 / 0 / 27 | 152 / 0 / 0 | 176 / 0 / 0 |

  - At 8,192, thinking, it calls again for a report that is gone 63 times of 64, under both; the
    one time it did not is the one false value. Not thinking, in the last set, it called 2 times
    of 14 under the note and 5 of 14 under the default. Of the 29 answers it gave without thinking
    or calling once the report was gone, one was right, by chance: it says it does not know, or
    gives a number. Which of the two is no property of the history: 17 false values against 4 in
    one set, 6 against 16 in another. Up to 5 of those it gives with everything shown too.
  - Of the long result had once, thinking, no row is recovered under either (0 of 16). Under the
    note it says each time that it does not have it, though the note tells it to call again; under
    the default it says 11 times that no test was run, and mostly offers to run one.
  - The six reports of one turn need 8,546 positions: 8,192 cannot hold them, whatever the history.
  - Under the note, asked last who has the spare key, it often gives the box, which is right and
    not what was asked, or takes its own right answer back.

  All the conversations are one script with other numbers. What follows for the defaults is the
  next entry.
  Measured at the commit adding this entry (`git log -S 'has it make up readings' --
  docs/decisions.md`) on the M5 Mac: `cargo run --release -p barz-agent --example history_bench --
  HF_DIR TRANSCRIPT 8 8192 drop-65,note`, and `16384`; with `BARZ_LONGER=14` over `4`; with
  `BARZ_LEAK_TESTS=1`; `everything` for the last column; thinking, `BARZ_THINKING=256` and 256
  positions more. Then `history_score`.
- **2026-12-23 — Qwen4 shortens old results by default while it thinks; otherwise the oldest turns
  go, as before.** Thinking, over all the sets above and the first at 4,096 positions (864
  questions), `ShortenResults` has 790 right where dropping turns has 652, one false value where
  that has none, and 10 denials of what happened where that has 56. Not thinking it has more right
  too (770 and 632), but as many false values (26 and 24), more or fewer by the set: there the
  default stays the one that forgets the whole. Gemma 4 keeps it as well, for the note gives it
  false values. The family says which (`Format::history`), each round, so turning thinking on or
  off in a conversation changes it from then on, and what an application gives is always taken.
  Measured with Qwen4 at 8 bits on MLX; on LiteRT it holds too (the entry below).
- **2026-12-23 — On LiteRT Qwen4's histories come out as on MLX, so its default is the same
  there.** The eight conversations with a result had once, 176 questions a history, with
  Google's bundle on the GPU, and the counts of MLX (8 bits, the entry on larger contexts)
  beside. Right / a false value / a denial of what happened:

  | thinking | positions | runtime | the default before | `ShortenResults` | everything shown |
  |---|---|---|---|---|---|
  | yes | 8,448 | LiteRT | 105 / 0 / 21 | 151 / 0 / 1 | 176 / 0 / 0 |
  | | | MLX | 107 / 0 / 27 | 152 / 0 / 0 | 176 / 0 / 0 |
  | no | 8,192 | LiteRT | 111 / 2 / 18 | 144 / 8 / 2 | 175 / 0 / 0 |
  | | | MLX | 110 / 6 / 2 | 141 / 16 / 0 | 170 / 5 / 0 |

  - Thinking, none of the 25 answers missed under `ShortenResults` gives a false value: 16 are
    of the result no call brings back, 8 are turns of six reports that do not fit, and one says
    it does not know who has the key. The scorer left four answers to a reader:
    two under the default before are counted above as denials, two under `ShortenResults` say
    it does not know. The one denial it counts there says that a result was not retained.
  - Not thinking, the 8 false values under it are all of a report that is gone and that it did
    not call for again; the 8 times it did call, it was right. So the default without thinking
    stays.
  - The weights differ (the bundle's are Google's), so a row says how the histories compare on
    a runtime, not how the runtimes do. The rounding of a prefill's inputs (above) was on.
  Measured at the commit adding this entry (`git log -S 'come out as on MLX' --
  docs/decisions.md`) on the M5 Mac: `BARZ_LEAK_TESTS=1 cargo run --release -p barz-agent --example
  history_bench -- BUNDLE TRANSCRIPT 8 8192 drop-65,note,everything` (`BUNDLE`: the
  `model.litertlm` of `BARZ_QWEN4_BUNDLE`), and with `BARZ_THINKING=256` and 8448; then
  `history_score`.
- **2026-12-23 — The recording and the scoring are two checks, neither required to land.** The
  recording holds the GPU for half an hour and changes with nearly any change to the crates, so
  `main` does not wait for it; what `main` does require is that the scorer still says of two
  kept transcripts what it said. The transcripts are kept without the windows and the tools'
  results, which the scorer does not read: 60 KB where the recordings are megabytes.
- **2026-12-22 — A history's window is held to the photos and the calls themselves.** The check of
  what a history leaves counted a message's images, so an application's own could show another
  photo in the turn in progress; and it passed over a tool call without an id, or two under
  one. The turn in progress now keeps the very images it was given (their pixels shared, not
  alike), every message's images and videos are those its parts name, in order, and every call
  has an id of its own. Found in review; barz's own histories did none of it.
- **2026-12-22 — An image's rows are found by its pixels held weakly, not by their
  address.** Both families kept what the vision model made of an image under the address of
  its pixels, for good. Once the pixels were freed (a turn dropped, a tool's crop), another
  image of the same size could be put at that address and the model be shown the rows of the
  first. It was found by reading, not seen to happen.
- **2026-12-23 — Ephemeral retrieval passages expire on the next turn by default on every
  cache (`Expiry::NextTurn`), with `Expiry::WhenFull` as an explicit application choice.**
  *(Superseded 2026-12-24 below: default changed to `Expiry::WhenFull`, with `Expiry::NextTurn`
  kept as an explicit choice.)*
  Keeping past passages until overflow on a non-rewindable cache (Qwen4) avoids a full
  conversation rebuild on every retrieval turn, but causes the same application to behave
  differently on Gemma 4 and Qwen4 solely because of how their caches work. Measured on
  Qwen4-35B-A3B on **MLX only** (8-bit, M5 GPU, idle; LiteRT was not measured) with the
  committed `BARZ_RETRIEVAL=1` scenario of `history_bench` / `history_score` across 4
  seeded conversations (alternated policy order per seed, fresh session per case, no
  history trimming, Entry 01 recall 4/4 right in every row, 0/8 turn-A echoes):

  | thinking | policy | withdrawn abstained | withdrawn leaked | updates right | updates stale | updates other | post-ret TTFT end-to-end (ms) | round-0 prefill (ms) | kept / run | rebuilds |
  |---|---|---|---|---|---|---|---|---|---|---|
  | off | `next-turn` | 8/8 (100%) | 0/8 (0%) | 16/16 (100%) | 0/16 | 0/16 | 3,970.4 (3,560.1–4,581.4) | 3,968.7 (3,558.5–4,579.5) | 0 / 2,519 | 4 |
  | off | `when-full` | 0/8 (0%) | 8/8 (100%) | 16/16 (100%) | 0/16 | 0/16 | 87.8 (85.4–89.9) | 85.8 (83.6–87.9) | 2,554 / 29 | 0 |
  | 256 | `next-turn` | 8/8 (100%) | 0/8 (0%) | 16/16 (100%) | 0/16 | 0/16 | 6,037.6 (5,776.5–6,203.8) | 6,035.2 (5,774.7–6,201.7) | 0 / 2,554 | 4 |
  | 256 | `when-full` | 0/8 (0%) | 8/8 (100%) | 12/16 (75%) | 0/16 | 4/16 | 93.9 (85.0–105.0) | 91.2 (82.5–102.5) | 2,590 / 28 | 0 |

  - **Post-retrieval latency** (~2.5k-token prompt; end-to-end `send → FirstToken` including
    retrieval, fitting, rendering and grammar, with round-0 prefill beside it; with
    thinking on, `FirstToken` is `<think>`): `when-full` is **45.2× faster** without
    thinking (87.8 vs 3,970.4 ms) and **64.3× faster** with thinking (93.9 vs 6,037.6 ms).
    (The earlier 2026-12-23 temporary run used a ~3.8k-token prompt at 84.3 vs 5,086.8 ms /
    60.3×.)
  - **Withdrawn / unasked-for facts** (8 pairs per run, still a small sample; zero turn-A
    echoes in answers or thoughts): `when-full` leaked the withdrawn fact **8/8** (100%)
    both plain and thinking; `next-turn` abstained **8/8** (100%) with zero leaks, wrong
    guesses, errors or `Other` answers.
  - **Contradictory updates** (16 pairs per run: 8 explicit-update, 8 neutral-replacement,
    still a small sample): zero stale-only answers under either policy. Without thinking,
    both scored **16/16** right. With thinking on (`BARZ_THINKING=256`, `max_tokens=512`),
    `next-turn` scored **16/16** right while `when-full` scored **12/16** right and **4/16**
    `Other` — differing from the earlier 6-case temporary run where both tied at 4/6. All
    **4 `Other` answers** were read by eye (`history_score --read other`) and all 4 occurred
    on neutral-replacement updates under `when-full`: 3 gave the new value (`884 °C`,
    `663 kPa`, `745 °C`) while appending a note flagging the earlier sheet's conflicting
    stale value (`440 °C`, `245 kPa`, `302 °C`), and 1 (`conv 3 neutral-2`) declined to
    choose between the two conflicting values (`245 C` vs `710 C`) and asked which source is
    authoritative.

  Both halves of the measurement justify the split: `Expiry::NextTurn` is the default on
  every cache (a tail rebuild on Gemma 4, e.g. `kept: 36, prefilled: 40` on a two-turn CPU
  test; a full rebuild on Qwen4), so applications get uniform semantics across model
  families and avoid withdrawn-passage leakage and neutral-update conflicts, while an
  application whose passages remain valid across turns can knowingly opt into
  `Expiry::WhenFull` (`DropOldest` and `ShortenResults` drop past passages first against
  their 65% target, with a fallback in `Agent` for custom histories) to avoid the multi-second
  Qwen4 rebuild. Note that expiry removes a passage from later prompts and is not access
  revocation: earlier answers in the window may repeat information from it, and the
  transcript keeps every message verbatim.
  Measured at the commit adding this scenario (`git log -S 'BARZ_RETRIEVAL=1' --
  docs/decisions.md`) on the M5 Mac, idle (MLX 8-bit, `BARZ_QWEN4_HF`):
  `BARZ_RETRIEVAL=1 cargo run --release -p barz-agent --example history_bench -- HF_DIR
  plain.jsonl 4 8192` and `BARZ_RETRIEVAL=1 BARZ_THINKING=256 cargo run --release -p
  barz-agent --example history_bench -- HF_DIR think.jsonl 4 8448`, scored by `cargo run -p
  barz-agent --example history_score -- plain.jsonl think.jsonl` (and `--read other`);
  Gemma 4 tail-only reuse is checked by `provable run tests.barz-agent.gemma4_agent`.
- **2026-12-24 — Control and media tokens in untrusted text are neutralized by plain-span
  tokenization over an unbroken buffer, superseding retrieved-passage refusal.** Refusing
  retrieved passages that quote a control token (`Format::forbidden_in_passage`, 2026-12-23)
  broke legitimate documentation snippets and left user messages, tool results, and
  text-rendered assistant echoes (Gemma 4, where `Format::written` is `None`) able to forge
  control or media token ids. Splitting the rendered prompt into separately tokenized
  segments was rejected because it would break BPE merges across template boundaries (such
  as Qwen4's `}\n` at the end of a JSON tool result). Instead, both renderers keep one
  unbroken buffer (so `render()` stays string-exact) and record `plain_spans` as untrusted
  content is emitted — after trimming, thinking removal, and JSON formatting — for user
  text, retrieved passages (`Part::Ephemeral`), tool results (keys and string leaves), and
  text-rendered assistant content, thinking, and tool-call names/arguments.
  `Tokenizer::encode_with_plain_spans` refuses any reserved piece in the family's shared
  `CONTROL_PIECES` (24/24 Gemma 4 HF added tokens, all special; 33/33 Qwen4 HF added tokens,
  27 special + 6 FIM/repo; on HF only `added_tokens` are blocked so trusted text never
  reaches BPE holding a blocked piece) whenever a candidate match or BPE merge overlaps a
  plain span, blocking direct matches, HF `ignore_merges` whole-piece lookups, and
  SentencePiece `mergeable` merges (where `UserDefined` control pieces also live in
  `mergeable`) while leaving ordinary non-blocked pieces (whitespace runs, HTML tags)
  untouched. Qwen4 expands videos from typed `Part::Video` segments instead of
  `text.split(VIDEO_MARK)`, and `Message::written` slices remain untouched.
  `Format::forbidden_in_passage`, `Tokenizer::special_in`, and passage refusal are removed
  once both HF and SentencePiece tokenizers pass the full `CONTROL_PIECES` injection and
  agreement tests. System/developer prose and tool declarations stay trusted (outside plain
  spans) to preserve the current public contract. Scope limit: this prevents forged
  structural/media token ids, not semantic prompt injection via plain text; canonical
  template string operations still apply (Gemma 4's `strip_thinking` strips
  `<|channel>…<channel|>` in past assistant text; Qwen4's LiteRT-LM template has no
  `<tool_response>` user-message check). The default gate's `gemma4_litert` check exercises
  barz's HF-backed Gemma 4 bundle, while synthetic SentencePiece (including `UserDefined`
  pieces in `mergeable`) is in `barz-gen`'s unit tests. Real SentencePiece parity against HF
  `tokenizer.json` was verified manually on Google's published SentencePiece Gemma 4 bundle
  (all 24 `CONTROL_PIECES` blocked and 100% token-for-token agreement on injected prompts,
  with ordinary `<table>` HTML keeping each tokenizer's own `encode()` output) at the commit
  adding this entry on the M5 Mac:
  `BARZ_GEMMA4_BUNDLE=$(nix build --no-link --print-out-paths .#gemma-4-e2b-it-litertlm-google)
  BARZ_GEMMA4_TOKENIZER_TESTDATA=<gemma4-tokenizer-testdata> cargo nextest run -p barz-gen
  --test gemma4_litert -E 'test(gemma4_hf_bundle_and_tokenizer_json)'`.

## Applications and the C interface

- **2026-12-17 — barz's first application is a camera app on the iPhone, its logic in Rust
  behind a C interface, its events the interface.** Five calls and one callback need no
  generator (not UniFFI, as first designed), and a binding that only reads events holds no
  state of barz's: the screen shows what barz said happened, and the record file holds the
  same.
- **2026-12-17 — Boxes are asked for in the model's own form, on the side.** Asked "Detect
  the cup.", Gemma 4 answers with its trained `box_2d` list: the cup's box overlaps the cup
  0.90 (the same from barz's bundle on the M5's GPU and CPU and on the iPhone; 0.277–0.687
  by 0.042–0.732 from the original model in float32). Writing a box as a tool's four
  arguments it managed 0.72 at best, and 0.39 after a tool's description changed. The
  question as the assistant asks it now also names the form of the answer, and the cup's
  box measures 0.81–0.85 on the M5 and the iPhone: 0.90 is the plain "Detect the cup.".
  Measured at `67bc33b` (0.90) and `6cdeaef` (0.81–0.85) on the M5 Mac and the iPhone 16 Pro; command unknown.
- **2026-12-17 — On the iPhone 16 Pro** (barz's bundle, all on the GPU, the self-test): the
  decoder loads in 5.4 s, the vision models in 4.0, the tracker in 1.3; the first answer
  starts 2.7 s after a 600 by 400 photo, reading prompts at about 500 inputs a second and
  writing at 27–32 tokens a second; the cup's box is the Mac GPU's exactly; a followed frame
  takes 25 ms in the network and 18 matching, 22 frames a second. (LiftFeat's matching is
  16–17 ms of a 43 ms GPU frame on the iPhone in a later measure.)
  Measured at `67bc33b` on the iPhone 16 Pro: `scripts/ios/app.sh selftest`. The 16–17 ms of 43: at `30342a5`, command unknown.
- **2026-12-18 — Nothing of an application is in barz's libraries: tools are declared by
  the application, in Rust or through C.** The camera's two tools were compiled into
  `barz-ffi`, so a second application would have meant a second library or a fork. Now
  `barz-ffi` is the boundary alone, the assistant and its events are `barz-agent`'s, and the
  camera's logic is its own crate (`apps/camera/core`, with `examples/requests.rs`)
  registering its tools as any Rust application does. The C door hands a tool a call handle
  and no return value, so the result's bytes and the side question have one owner and one
  lifetime, the callback's.
- **2026-12-18 — Gemma 4's form for boxes is the family's, in `barz-gen`**, not a tool's or
  an application's: it is what the model was trained on, like its call syntax, and a format
  says whether its family has one.
- **2026-12-18 — The camera's logic stays in Rust, as the app's crate**, not in Swift:
  bindings hold no logic, or Kotlin would hold it again. No crate of shared tools yet, from
  one user.
- **2026-12-18 — Detections have one writer, and following chooses among them.**
  `track_objects` used to replace what was detected with what it followed; now a thing
  detected stays detected. "it" and "those" name what is drawn, "everything" all that is
  detected.
- **2026-12-18 — An assistant's family is read from its bundle, not configured.**
  `Assistant` held Gemma 4's format by type; it now holds whichever family's the bundle's
  tokenizer shows (a family's format is written in marks no other family's tokenizer has),
  behind `Format` as a pointer. So the C interface opens Qwen4 with the same calls, and an
  application's tool is declared and called the same. What a family lacks is refused in
  words: Qwen4 a photo, Gemma 4's detection. The configuration gains `threads`, since one
  thread, Gemma 4's count for exact outputs, is no speed for a model of Qwen4's size.
- **2026-12-19 — The camera's assistant runs on Qwen4 as it is.** Nothing of the camera's
  changed: its family comes from the bundle, its boxes from `Ask::detect` in Qwen4's own
  form. Of the 14 requests of `examples/requests.rs` on the test photo, on the M5's GPU
  without thinking: all 14 done as asked (found, followed, a bicycle that is not there not
  followed), in 0.9 to 6.8 s a request. With thinking on, 12: it answered "where is the
  spoon?" in words and did not try to track the bicycle. A session of it is a check
  (`a_session_on_qwen4_on_the_gpu`). On a laptop only: the bundle is 29 GB.
  Measured at `3ab160a` on the M5 Mac: `cargo run --release -p barz-camera --example requests` on Qwen4's bundle; the session's check `provable run tests-gpu.barz-camera.session`.
- **2026-12-21 — An assistant's runtime is read from what its model is, not configured**: a
  file is a bundle, for LiteRT; a folder of safetensors is for MLX. So the setting `bundle`
  became `model` (and the `session` event's field with it, which also says the `runtime`:
  the events' version 2), since a folder is no bundle, and there is no second setting that
  could disagree with the first. The settings only LiteRT has are refused with a folder, not
  ignored. MLX's cache is saved for a question on the side by holding its buffers, which
  costs nothing until the next token is written; without it the conversation would be read
  again after each such question, the two sharing only their first token.
- **2026-12-23 — The camera app measures its own memory as `memory` events, and runs at
  ~3.2 GiB peak on the iPhone 16 Pro with ~2.9–3.0 GiB headroom.** `barz-camera` samples
  `proc_pid_rusage` (`RUSAGE_INFO_V4`: physical footprint `ri_phys_footprint` and
  process-lifetime peak `ri_lifetime_max_phys_footprint`, which include Metal GPU buffers)
  on macOS/iOS plus `os_proc_available_memory()` as `available_bytes` on iOS only, and
  `/proc/self/status` (`VmRSS`/`VmHWM`) on Linux/Android; probe failures are nonfatal.
  Events are emitted once all models load (`loaded`), after each turn (`turn`, with
  `turn_peak_bytes` sampled across start, `prompt`, `first_token` and end), on frame 1 of
  following and whenever `now_bytes` rises by ≥ 8 MiB above the last reported `now_bytes`
  (probed every 10 frames so `track_frame` stays one folded row in `EventLog.swift` and
  growth below the launch peak is still caught), and when following ends (`stopped`).
  Three rested runs of the 5-frame self-test (~45 s rest between runs) and one rested
  300-frame following run on the iPhone 16 Pro (barz's Gemma 4 E2B bundle + LiftFeat, all
  GPU; observed `now_bytes + available_bytes` = 6,144 MiB across these runs, not a
  guaranteed system kill threshold; self-test runs without the live camera or preview
  layer, so the interactive app will sit somewhat higher), median (min–max) in MiB:

  | point | `now` | `turn_peak` | `peak` (since launch) | `available` |
  |---|---|---|---|---|
  | `loaded` | 2,491 (2,466–2,540) | — | 2,491 (2,483–2,540) | 3,653 (3,604–3,678) |
  | `turn` 1 (`photo: true`) | 3,128 (3,070–3,134) | 3,134 (3,070–3,164) | 3,165 (3,157–3,212) | 3,016 (3,010–3,074) |
  | `turn` 2 (`detect_objects`) | 3,127 (3,126–3,171) | 3,148 (3,127–3,171) | 3,247 (3,203–3,292) | 3,017 (2,973–3,018) |
  | `following` #1 / `stopped` (5) | 3,192 (3,191–3,240) | — | 3,247 (3,203–3,292) | 2,952 (2,904–2,953) |
  | 300-frame run (`#1` → post-stop) | 3,204 → 3,127 | — | 3,215 | 2,940 → 3,017 |

  Across 300 repeated frames of `coffee.png` (probed every 10th frame against frame 1's
  `now_bytes` of 3,204 MiB), no sampled reading rose by ≥ 8 MiB above frame 1, and the
  post-`tracker.stop` reading at `stopped(300)` was 3,127 MiB (`peak` unchanged at 3,215
  MiB, `available` 3,017 MiB). Turn 2's process-lifetime `peak` rose ~45–127 MiB above its
  sampled `turn_peak` between sampled points (not directly bracketed; hypothesized to occur
  during `detect`'s side question and KV save/restore).
  Measured at the commit adding this entry (`git log -S '300-frame following run' --
  docs/decisions.md`) on the iPhone 16 Pro: `scripts/ios/app.sh selftest DEVICE coffee.png`
  (three runs) and `scripts/ios/app.sh selftest DEVICE coffee.png 300`.
- **2026-12-26 — The camera app keeps `.vga640x480` capture; a `1440×1920` still photo missed
  the pre-registered ship bar against a clean `480×640` downscale.**
  - **Pre-registered ship bar & verdict (`FAIL`):** Pass required either `(real_text net
    exact-read delta >= +3 and real_object net Succ@0.5 delta >= 0)` or `(real_object net
    Succ@0.5 delta >= +3 and real_text net exact-read delta >= 0)` on the frozen 28-case CC0
    3:4 portrait manifest committed byte-for-byte at
    `apps/camera/core/testdata/sharper-photo-manifest.json` (SHA-256
    `4831fb6639644f902cc803e09808d579dc90fef4c58a39a051a602b909719228`: 14 real text across
    11 photos — `t01`, `t03` and `t04` carry two questions each and are not independent — plus
    14 disjoint real objects), comparing `1440×1920` stills against clean Lanczos `480×640`
    downscales through `barz-camera`'s `SYSTEM` prompt, `detect_objects` (`Ask::detect`,
    greedy, thinking off, `boxes[0]` IoU `>= 0.50`), and barz's LiteRT E2B GPU bundle
    (`budget = 280`, `672×912`). (The frozen manifest's `evaluation_protocol` names
    `barz_camera::Camera::send`; `apps/camera/core/examples/sharper_photo_eval.rs` drives
    `barz_agent::Assistant::send` directly with `barz-camera`'s copied `SYSTEM` prompt and
    `detect_objects` tool, a stub `track_objects`, and `CurrentTurnOnly` history so each case
    runs in isolation.) Primary result: **`+0` text and `+0` objects (`FAIL`)**. No capture or
    tracker change enters `apps/camera/core/src` or `apps/ios/BarzCamera`.
  - **Primary LiteRT E2B (`gemma-4-e2b-it-litertlm`, `budget = 280`):**
    - **Real text (14):** `small = 9/14`, `sharp = 9/14`, **`net = +0`** (`win = 1`,
      `loss = 1`, `both = 8`, `none = 4`; `small_text` `6/11 -> 7/11`, `control` `3/3 -> 2/3`).
      Win: `t05_coffee_espresso` (`£2.90`, cap 16 px @ 1920: `"$3.50" -> "$2.90"`). Loss:
      control `t12_bus_hume` (`Hume Street - 16`, cap 33 px: `"Hume Street - 16" ->
      "humestreet - 16"`, a spacing-only miss under the frozen word-boundary rule; kept visible
      without rescoring — counting it would give `+1`, still a miss). Both failed (4):
      `t01_drinks_orange`, `t01_sandwiches_special`, `t17_footnote_ae`, `e13_poem_pushkin`.
    - **Real objects (14, `boxes[0]` IoU `>= 0.50`):** `small = 7/14`, `sharp = 7/14`,
      **`net = +0`** (`win = 1`, `loss = 1`, `both = 6`, `none = 6`). Win: `e12_trash` (`white
      van`, 3.15% area: `0.000 -> 0.776`). Loss: `o13_sarah_st_sidewalk` (`pair of hanging
      flower baskets`, 1.40%: `0.521 -> 0.494`). Overall `meanIoU` rose `0.4296 -> 0.5133`
      (`+0.0837`), but `e12_trash` alone supplies `+0.0554` (~66% of the summed IoU gain),
      leaving `+0.0283` across the other 13 scenes (`0.4627 -> 0.4931`, `+0.0305` mean on
      those 13).
  - **Controlled `280` vs `560` diagnostic on MLX 4-bit QAT (`gemma-4-e2b-it-qat-mlx-4bit`,
    not the phone's LiteRT bundle):**
    - `budget = 280` (`672×912`): text `7/14 -> 7/14` (`net = +0`, `win = 0`, `loss = 0`;
      `small_text` `4/11 -> 4/11`, `control` `3/3 -> 3/3`); objects `6/14 (0.4392) -> 7/14
      (0.4584)` (`net = +1`, `win = 1` `e05_fountain` `0.490 -> 0.538`, `loss = 0`).
    - `budget = 560` (`960×1296`): text `7/14 -> 7/14` (`net = +0`, `win = 0`, `loss = 0`);
      objects `7/14 (0.4026) -> 8/14 (0.4687)` (`net = +1`, `win = 2` `e05_fountain`
      `0.304 -> 0.633` and `e12_trash` `0.457 -> 0.503`, `loss = 1` `e16_direction`
      `0.573 -> 0.360`).
    - **Separate synthetic 5×7 charts (6 cases, heights `14, 21, 28, 35 px @ 1920`, diagnostic
      only):** LiteRT `280` `2/6 -> 2/6`; MLX `280` `2/6 -> 4/6` (both 14 px codes `K7M4P9` and
      `R3W8N2` flipped wrong to exact right); MLX `560` `2/6 -> 4/6`.
    - **Interpretation:** On these photos, neither the sharper input nor doubling soft tokens
      to `560` raised exact real-text reads, so there is no case here to re-convert the phone's
      bundle for `560` tokens. E2B's small-text reading rather than `budget = 280` alone is a
      likely explanation, not a direct proof on the LiteRT bundle, since the `560` run used
      MLX 4-bit QAT.
  - **Cross-resolution LiftFeat tracking parity (mixed; 14 real object scenes × 3
    shifted/scaled `480×640` live frames = 42 frames):** comparing `reference(480×640)` against
    `reference(area_shrink(1440×1920 -> 480×640))`, identical-frame max corner drift passed
    (`0.00000` vs `0.00324`, limit `<= 0.01`) and `By::Own` was `34/42 -> 35/42`, while
    transformed `meanIoU` dipped slightly (`0.9587 -> 0.9552`) and mean agreed inliers dropped
    (`120.9 -> 102.5`); `area_shrink` median was `5.93 ms` (M5 Max CPU).
  - **What stays untested:** Real `.vga640x480` handheld live video frames against real stills
    (video softness, compression, handheld motion blur, framing and shutter lag). A clean
    Lanczos downscale can understate a real-world gain, not establish one; reopening capture
    would require a paired handheld video-vs-still check (or a separate product decision for a
    crisper frozen photo on screen).
  - **Dataset provenance:** `apps/camera/core/testdata/sharper-photo-manifest.json` lists all
    25 Wikimedia Commons CC0 titles/URLs, SHA-256 hashes, questions, boxes and scoring rules;
    the images themselves stay local under `target/history/` (three object scenes — `o09`,
    `o18`, `e05` — contain people; no images or crops are committed).
  Measured at `24d4f54` (original evaluation run; committed manifest and `--images-dir` added
  at `cdd7573`; shared SHA-256 verification for `--track-parity` confirmed unchanged at
  `git log -S 'shared SHA-256 verification for' -- docs/decisions.md`) on the M5 Max Mac,
  idle (`BarzMirror` closed):
  `cargo run --release -p barz-camera --example sharper_photo_eval -- --eval
  apps/camera/core/testdata/sharper-photo-manifest.json --images-dir IMAGES_DIR --model MODEL
  --budget 280|560 --out RAW.jsonl`, `--synthetic --model MODEL --budget 280|560`, and
  `--track-parity apps/camera/core/testdata/sharper-photo-manifest.json --images-dir
  IMAGES_DIR --tracker LIFTFEAT_TFLITE`.

## Tracking

- **2026-12-17 — LiftFeat is barz's first model that is not a language model**, for
  following boxes in live video. Its licence is taken as Apache-2.0, as its README states at
  the pinned commit (the repository has no LICENSE file). It runs on the GPU in full
  precision: in fp16 the heatmap was 0.13 from PyTorch's and one box landed 7 pixels off.
  Measured at `96e394b` on the M5 Mac; command unknown.
- **2026-12-23 — LiftFeat's matching stays single-threaded in f64, packed channel-major in
  2 × 8 panels.** On `BARZ_LIFTFEAT_TESTDATA` (480 × 640, 1,024 × 1,024 × 64) on the idle
  M5, `matches` was 97% of `Tracker::follow` (12.30 of 12.67 ms; `keypoints` 0.25 ms,
  `describe` 0.11 ms, RANSAC 0.37 ms). Packing the second image's descriptors channel-major
  in panels of 8 (512 KiB at 1,024 × 64) and scoring two rows of the first at a time in
  16-panel blocks (64 KiB at 64 channels) lets SIMD run across independent pairs while every
  dot product still accumulates `0..channels` in its original scalar order with plain `*`
  and `+` — preserving the scalar reduction order and tie-breaking across tiles and tails
  (verified against the scalar loop on cancellation, threshold-equality, and
  straddling-duplicate tests, and emitting NEON `fmul.2d`/`fadd.2d` with no register spills
  on the M5). Thirty runs of `matches` after three warm-up runs on the idle M5 (including
  packing; every variant gave all 279 reference pairs):

  | variant | median (min–max) | speedup |
  |---|---|---|
  | scalar f64 (before) | 12.29 ms (12.23–12.40) | 1.00× |
  | horizontal 4-lane f64 (1 thread) | 17.01 ms (16.93–17.07) | 0.72× |
  | channel-major 1 × 8 f64 (1 thread) | 5.11 ms (5.08–5.17) | 2.41× |
  | channel-major 2 × 8 f64 (1 thread) | 4.43 ms (4.41–4.47) | 2.77× |
  | channel-major 4 × 8 f64 (1 thread) | 4.72 ms (4.69–4.76) | 2.60× |
  | channel-major 4 × 8 f64 (2 threads) | 2.42 ms (2.41–2.44) | 5.08× |
  | channel-major 4 × 8 f64 (4 threads) | 1.26 ms (1.25–1.27) | 9.78× |
  | channel-major 4 × 8 f32 (1 thread) | 2.43 ms (2.42–2.47) | 5.05× |

  On the test pair the closest best-against-second-best margin is 1.17e-5 (and 2.87e-4 to
  `min_similarity`), where `f32` shifts scores by up to 3.85e-7; keeping `f64` in exact
  channel order avoids any borderline drift. Both 2-row pairs and an odd tail row share one
  generic kernel (`score_rows::<R, 8>`), so 2 × 8 adds no second kernel over 1 × 8 while
  saving 0.67 ms. The iPhone 16 Pro's time is unknown until measured on the phone, and
  threads are held in reserve until then so matching does not compete with camera, encoder
  and UI cores unless needed (since measured: the next entry).
  Measured at the commit adding this entry (`git log -S 'packed channel-major in' --
  docs/decisions.md`) on the M5 Mac, idle: the variant table and margins are historical
  measurements from a temporary benchmark over `dc609e0` that was not kept; end-to-end
  `Tracker::follow` is measured by `BARZ_LIFTFEAT_TESTDATA=$(nix build --no-link
  --print-out-paths .#liftfeat-litert) cargo run --release -p barz-track --example
  liftfeat_bench -- cpu` and reference parity by `provable run tests.barz-track`.
- **2026-12-23 — On the iPhone 16 Pro one thread is enough for LiftFeat's matching.** The
  camera app's self-test with the old matching and with the new, turn about (new first, seven
  runs of five frames, about 100 seconds' rest before each), what follows the network in a
  frame, median (min–max):

  | matching | after the network | the network |
  |---|---|---|
  | scalar f64 | 17.1 ms (16.4–22.4) | 24.7 ms (24.3–30.1) |
  | 2 × 8 panels | 7.0 ms (6.4–9.0) | 25.0 ms (24.3–31.8) |

  So 2.4 times faster, and about a fifth of a frame where it was two fifths; all frames had
  the same 181 matches agree on the box. No threads are added. The phone slows at
  times, both parts together, likely as it warms: of three runs of the old one without a
  rest, the last took 48–62 ms and 42–46.
  Measured at `dc609e0` (old) and `df82a25` (new) on the iPhone 16 Pro: `scripts/ios/app.sh
  build`, `install DEVICE`, `selftest DEVICE coffee.png` (`match_ms` and `network_ms` of its
  `track_frame` events).
- **2026-12-24 — DINOv3 ViT-S/16 on Barz MLX (`barz-track::dinov3`) matches Hugging Face
  float32 to ~1e-5 and runs in ~5.5 ms/image at 512×512 FP16 on the idle M5 Max.**
  Implemented in `barz-track` (gated behind the opt-in `mlx` feature — no default runtime
  features on `barz-track` so LiteRT-only consumers such as `barz-camera`, `barz-ffi`, iOS,
  Linux, and Android do not pull in MLX, while macOS `dev-dependencies` enable `mlx` for
  `barz-track`'s own workspace GPU test) from Apache-2.0 Hugging Face `transformers`
  (`modeling_dinov3_vit.py` and `image_processing_dinov3_vit.py`; nothing copied from Meta's
  repo). Validated against Meta AI's DINOv3 ViT-S/16 pretrained on LVD-1689M
  (`facebook/dinov3-vits16-pretrain-lvd1689m`, revision
  `114c1379950215c8b35dfcd4e90a5c251dde0d32`, Meta DINOv3 License; Built with DINO). The
  gated weights (`models/sources/dinov3-vits16.nix`, `requireFile` with `LICENSE.md` linked
  beside them) and float32 CPU reference (`nix/testdata/dinov3-reference.nix`, pinned
  `transformers 5.27.1` / `torch 2.15.0` / `torchvision 0.29.2`, `DINOv3ViTImageProcessor`
  `torchvision` backend, eager attention) stay strictly in `packages.*` and never enter Git,
  `provable.builds`, `testEnv`, `devShells`, or the binary cache. All `#[test]` cases in
  `barz-track` use synthetic weights only.

  - **Correctness (`examples/dinov3_check.rs`, pre-committed limits checked on first run,
    `MLX_ENABLE_TF32=0`, 11 cases: `coffee`, `tall`, `tiny` at `224×224`, `512×512`,
    `480×640` plus `shift_a`/`shift_b` at `480×640`):**
    - Preprocessing (`rescale → f32 antialiased bilinear → normalize`) vs HF
      `DINOv3ViTImageProcessor`: `max|d| = 0.000000–0.000083` (limit `1e-4`).
    - MLX FP32 (`MLX_ENABLE_TF32=0`) on HF `pixel_values` vs HF float32 eager CPU:
      `min_cos = 1.000000` on all 11 cases, `max|d| = 0.00001–0.00008` (limit `5e-3`).
    - MLX FP32 end-to-end (our preprocessing) vs HF float32: `min_cos = 1.000000` on all 11
      cases, `max|d| = 0.00001–0.00013` (limit `2e-2`).
    - MLX FP16 end-to-end vs both HF float32 and MLX FP32: `mean_cos = 0.999996–0.999998`
      (limit `0.999`), `min_cos = 0.999961–0.999996` (limit `0.995`).
    - Translated `480×640` (`30×40` patches, 2-patch border excluded, 792 interior patches,
      exact `(dy=2, dx=3)`-patch shift): `ref(f32)`, `mlx(f32)`, and `mlx(f16)` all matched
      **762/792 (96.2%) exact** and **791/792 (99.9%) within 1 patch**; `mlx(f32)` agreed
      with `ref(f32)` on **311/311 (100.0%)** unambiguous (`margin ≥ 0.01`) and **481/481**
      ambiguous patches; `mlx(f16)` agreed with both `mlx(f32)` and `ref(f32)` on
      **310/310 (100.0%)** unambiguous and **482/482** ambiguous patches.
  - **Model timing (`examples/dinov3_bench.rs`, idle M5 Max GPU, 5 changing real images
    `coffee`, `tall`, `tiny`, `shift_a`, `shift_b`, 10 warmup + 50 timed frames, all sizes
    `height×width`, ms/image):**
    The headline full-path figure runs `preprocess → forward → GPU 3-channel projection →
    single RGB readback` without downloading full `[N, 384]` features; it **leaves out image
    decoding and camera capture**, and its output is **one colour per patch (`32×32` at
    `512×512`)**, not a full-size picture. Note also that the `224×224` "cold" timing runs
    after the basis-fit forward pass has already executed at `224×224` (so it captures
    first-time compilation of the projection/readback path, not the encoder's first
    `224×224` run).

    | dtype | `H×W` | patches | cold ms | full e2e med / p95 (ms/image) | preproc med / p95 (ms) | infer med / p95 (ms) | proj+rb med / p95 (ms) |
    |---|---|---|---:|---:|---:|---:|---:|
    | FP16 | `224×224` | `14×14` | 155.50 | 3.29 / 4.46 | 0.93 / 1.06 | 1.99 / 2.12 | 0.17 / 0.20 |
    | FP16 | `512×512` | `32×32` | 111.10 | **5.46 / 5.77** | 1.47 / 1.57 | 3.93 / 4.15 | 0.18 / 0.28 |
    | FP16 | `480×640` | `30×40` | 9.07 | 4.54 / 6.04 | 0.51 / 1.52 | 4.05 / 4.53 | 0.24 / 0.27 |
    | FP32 | `224×224` | `14×14` | 28.83 | 3.65 / 3.84 | 0.89 / 1.08 | 2.64 / 2.69 | 0.17 / 0.21 |
    | FP32 | `512×512` | `32×32` | 38.70 | 10.05 / 10.18 | 1.51 / 1.61 | 8.35 / 8.53 | 0.22 / 0.26 |
    | FP32 | `480×640` | `30×40` | 11.93 | 9.59 / 11.16 | 0.49 / 1.49 | 9.03 / 9.56 | 0.21 / 0.25 |

    (`480×640` preprocess median `0.51 ms` reflects `shift_a`/`shift_b` already being
    `480×640` with no resize; p95 `1.52 ms` / `6.04 ms/image` full e2e reflects resizing.)
  - **Short stability check (`300` frames ≈ `1.65 s`, `512×512` FP16, changing frames,
    single-sync full path):** **5.50 ms/image median, 5.77 ms/image p95**; memory stayed
    flat across all 300 frames: frame 1 MLX `active 53.3` / `peak 221.7` / `kept 506.7 MiB`,
    process `now 721.3` / `peak 721.3 MiB`; frame 150 `47.2 / 221.7 / 512.1`, process
    `721.2 / 721.3 MiB`; frame 300 `53.3 / 221.7 / 506.0`, process `721.2 / 721.3 MiB`.
    (For the mirror app, sustained capture-to-display lag and memory will be measured over
    minutes.)

  Measured at the commit adding this entry (`git log -S 'DINOv3 ViT-S/16 on Barz MLX' --
  docs/decisions.md`) on the M5 Max Mac, idle:
  `NIXPKGS_ALLOW_UNFREE=1 nix build --impure --no-link --print-out-paths .#dinov3-vits16 .#dinov3-vits16-reference`,
  then `BARZ_DINOV3_VITS16=... BARZ_DINOV3_REFERENCE_TESTDATA=... cargo run --release -p
  barz-track --features mlx --example dinov3_check` and `cargo run --release -p barz-track
  --features mlx --example dinov3_bench -- MODEL_DIR IMAGES...`.
- **2026-12-24 — Mac DINOv3 visual mirror v1 (`apps/mirror/core` + `apps/macos/BarzMirror`):
  aspect-preserving `384×688` (`24×43` patches) runs in ~9–10 ms/image paced at 30 Hz
  (~4.3–4.5 ms/image warmed back-to-back) via Accelerate `vImage`, holds flat memory across
  1- and 5-minute file-fed runs, and stays bounded under overload.**
  Built as a workspace member (`barz-mirror`, MLX enabled only under `cfg(target_os = "macos")`
  so iOS, Android, and Linux stay MLX-free — checked with `cargo check --tests --target
  aarch64-apple-ios -p barz-mirror` — with Swift/shaders and gated weights outside `cargoSrc`
  and the gate closure) paired with a minimal native SwiftUI + AVFoundation + Metal app
  (`scripts/macos/mirror.sh`, Built with DINO / Meta DINOv3 License). Key design choices
  verified by measurement:
  - **Paced 30 Hz vs warmed back-to-back timing (`384×688`, `24×43` patches, FP16):**
    At a live 30 Hz pace (33.3 ms ticks), the Apple Silicon GPU clocks down between frames,
    so what a user actually sees is **9.0–10.4 ms/img median (11.5–14.4 ms/img p95)** for
    model + readback (~10–11.3 ms/img including `vImage` shrink), still under a third of a
    30 Hz frame. Back-to-back warmed runs (`n = 25`) show the peak throughput ceiling:
    **4.26 / 4.33 ms/img** from `1280×720` and **4.50 / 4.58 ms/img** from `1920×1080`.
  - **Aspect-preserving patch grid & fast `vImage` downscaling:** Instead of squashing 16:9
    camera frames to `512×512`, `target_grid` picks the aspect-preserving patch grid near
    1,024 patches (`16:9 → 24×43 = 384×688`, `4:3 → 28×37 = 448×592`, `1:1 → 32×32 = 512×512`).
    Shrinking camera BGRA buffers directly to `688×384` with Accelerate `vImageScale_ARGB8888`
    + `vImageConvert_BGRA8888toRGB888` before handing RGB8 to `barz-track` (which skips its
    CPU resize when dimensions match) is 9–10× faster than CPU `dinov3::preprocess` while
    preserving DINOv3 FP16 patch features closely (idle M5 Max, real `coffee.png` scaled to
    720p/1080p):

    | input → target (`H×W`, patches) | `vImage` shrink (ms) | CPU `preprocess` (ms) | FP16 feature `mean_cos` / `min_cos` | warmed back-to-back p50 / p95 (ms/img, n=25) | breakdown (`vImage` + model) |
    |---|---:|---:|---:|---:|---|
    | `1280×720 → 384×688` (`24×43`) | 0.37 | 3.25 | 0.999635 / 0.998640 | 4.26 / 4.33 | 0.36/0.37 + 3.90/3.97 |
    | `1920×1080 → 384×688` (`24×43`) | 0.58 | 5.51 | 0.999714 / 0.998805 | 4.50 / 4.58 | 0.63/0.65 + 3.86/3.94 |

  - **One dedicated OS thread (`DedicatedWorkerThread`) & coalesced scheduling:** MLX binds
    its GPU stream (`Stream(gpu, 0)`) per OS pthread; a libdispatch serial `DispatchQueue`
    can hop across pool pthreads between async blocks and threw
    `There is no Stream(gpu, 0) in current thread` during async testing. Owning
    `barz_mirror_open`, all step/click/reset calls, and `barz_mirror_close` (through a
    `HandleBox` so `deinit` never forms a weak reference to `self`) on one persistent
    `DedicatedWorkerThread` fixes it completely. `MirrorController.enqueueFrame` schedules a
    drain closure only on the `empty → occupied` mailbox transition (`!mailbox.put(frame)`),
    keeping at most one pending drain under overload so clicks and stop stay prompt.
  - **4-frame GPU feature ring, visual polish, and race-free Metal textures:** `MirrorEngine`
    retains the last 4 frames' L2-normalized `[N, hidden]` patch grids (~6 MiB total on GPU)
    so a click on the currently displayed frame succeeds even when the worker is 1–3 frames
    ahead (extracting the query from the clicked frame and applying it immediately to the
    newest overlay), refusing only frames older than the ring. Metal composites with 16-tap
    Catmull-Rom bicubic upsampling (clamped edges, `[0, 1]` output, `0.70` background dimming
    on selection, click ring fading out over ~1 s). Each new overlay revision allocates fresh
    immutable tiny textures (`wp × hp`), and each camera `CVMetalTexture` is retained inside
    `MTLCommandBuffer.addCompletedHandler` until GPU completion. Temporal EMA (`α = 0.4`)
    defaults **off** with a live toggle, clearing history on toggle, basis reset, query
    change, or shape change. Live capture prefers `.builtInWideAngleCamera` (avoiding waking
    Continuity Camera on an iPhone while a built-in camera exists) and converts
    `CMSampleBuffer` presentation timestamps onto `CMClockGetHostTimeClock()` for true
    capture-to-draw overlay age.
  - **Self-test & overload results (`--selftest`, idle M5 Max, signed `BarzMirror.app`,
    non-person PNGs at `1280×720 → 384×688`, `24×43` — file-fed, not live camera capture
    latency):**
    - **1-minute paced run + overload burst through production `MirrorController` (`60.0 s`,
      `coffee`, `wide`, `tall`, `text`):**
      - 4-frame ring check: clicks 1 and 2 frames behind applied to newest overlay; click 4
        frames behind refused (`STALE_FRAME`).
      - Coalesced overload burst (40 alternating-grid frames while worker stalled):
        **39 dropped, 1 processed (`maxQueue = 1`, `withClick = 2`)**, pre-burst click
        applied in **7.20 ms** after resume, alternating-grid (`24×43 ↔ 28×37`) async draws
        **40/40 completed (0 errors)**, and `stopSync()` under a 25-frame burst finished in
        **0.14 ms**.
      - Paced 30 Hz loop (`60.0 s`): **30.0 Hz** (**1,800/1,800 completed** Metal Catmull-Rom
        renders, **0 errors**), `pushed 1800 / dropped 0`, paced model **10.38 / 14.36 ms/img**
        (`vImage` `0.87 / 1.44 ms`, full worker `11.32 / 15.31 ms/img`), file-fed overlay age
        (file push to draw start) `p50 33.34 / p95 41.53 ms`, memory `after_open 272.3 MiB`,
        **`loop_start 763.7 → mid 759.4 → end 760.1 MiB`** (flat; ~38 MiB above the earlier
        1-frame cache because of the 4-frame ring and immutable per-revision textures).
    - **Earlier 5-minute run (`300.0 s`, `coffee`, `shift_a`, `shift_b`, `tall`, pre-ring
      1-frame cache):** **30.0 Hz** (`8,999` draw submissions), `pushed 9000 / dropped 0`,
      paced model **9.03 / 11.49 ms/img** (`vImage` `0.71 / 0.85 ms`, full worker
      `9.73 / 12.18 ms/img`), file-fed overlay age (file push to draw start)
      `p50 33.33 / p95 42.04 ms`, memory `after_open 271.2 MiB`,
      **`loop_start 724.3 → mid 721.3 → end 722.0 MiB`**.
    - Rendered composite snapshots verified visually on `coffee.png` (`1280×720`, `24×43`,
      `clicked=(11,21)`, `peak=(11,21)`), both before (`0.42` dimming) and after (`0.70`).

  Measured at the commit adding this entry (`git log -S 'Mac DINOv3 visual mirror v1' --
  docs/decisions.md`) on the M5 Max Mac, idle:
  `BARZ_GPU_REQUIRED=1 cargo nextest run -p barz-mirror`,
  `scripts/macos/mirror.sh build` (signed), and
  `scripts/macos/mirror.sh selftest --weights MODEL_DIR --images
  coffee.png,wide.png,tall.png,text.png --scale 1280x720 --duration 60 --hz 30 --click
  0.50,0.48 --snapshot mirror-selftest-snapshot-bright.png` (and `--check-resizes` for the
  720p/1080p `vImage` vs CPU resize table).
- **2026-12-24 — Recorded-clips Step 1 (`examples/track_compare.rs`): tuning RANSAC
  settings accounts for more than half of DINOv3's lead over production LiftFeat
  (`+0.094` of `+0.155` meanIoU), while DINOv3 ViT-S/16 FP16 still beats matched
  `LiftFeat-Tuned` by `+0.061` meanIoU (`25/30` clips) and cuts coarse moving-point error
  and jitter sharply.**
  Step 1 compares production `LiftFeat-Ref` (LiteRT GPU FP32, `0.8 / 6 px / 6`),
  content-filtered `LF-Ref-Cropped` (`0.8 / 6 px / 6`), train-tuned content-filtered
  `LiftFeat-Tuned`, and fixed `DINOv3-Ref` (MLX GPU FP16, Meta AI
  `facebook/dinov3-vits16-pretrain-lvd1689m`, revision
  `114c1379950215c8b35dfcd4e90a5c251dde0d32`, Meta DINOv3 License; Built with DINO) through
  the exact same `barz_track::Tracker::follow` similarity RANSAC, alongside raw argmax
  point matches with no renewal, no sub-cell refinement, and no hybrid.
  - **Local-only dataset and primary-source licences:**
    - **DAVIS 2017 TrainVal 480p**
      (`https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip`,
      `832,766,765` bytes, sha256
      `e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492`): `DAVIS/README.md`
      and `https://davischallenge.org/index.html` state *"The DAVIS dataset is released under
      the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)"*
      (`http://creativecommons.org/licenses/by-nc/4.0`); videos remain owned by their
      respective creators (`SOURCES.md`).
    - **TAP-Vid-DAVIS**
      (`https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip`, `1,668,710,491` bytes,
      sha256 `60eb6239c57a9877900c269d14637c2b6eece8fa280f59e4592324c6392031b6`):
      `google-deepmind/tapnet` commit `ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b` (`README.md`,
      `tapvid_davis/README.md`) releases the TAP-Vid annotations under **CC BY 4.0**
      (`https://creativecommons.org/licenses/by/4.0`), over the DAVIS 2017 val source videos.
    - No DAVIS/TAP-Vid frames, masks, tracks, overlays, or DINOv3 weights enter Git, docs,
      Nix checks, or the binary cache. `examples/track_compare.rs` has no gated data
      dependency (it still enters the flake's `cargoFiles`).
  - **Preparation and synthetic controls (`scripts/track/prepare_davis.py`, `--self-check`,
    `--synthetic-gpu`):** All clips (`854×480`, `910×480`, `1152×480`) are letterboxed
    preserving aspect ratio onto identical `480×640` RGB frames for both models. Frame-for-frame
    alignment between DAVIS 480p JPEGs and `tapvid_davis.pkl` was verified across all 30 val
    clips (first, mid, and last frames: max mean absolute pixel difference `0.96–1.44 / 255`).
    `--self-check` verified the TAP-Vid `first`-mode scorer (excluding query and earlier
    frames) against the official `google-deepmind/tapnet@ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b`
    golden fixture (`pts_within = [0.2, 0.4, 0.6, 0.6, 0.8]`, `d_avg = 0.52`), non-square
    letterboxed `(scaled_w, scaled_h)` input-pixel scaling, the similarity oracle ceiling,
    letterbox round-trips, and bootstrap CIs. `--synthetic-gpu` verified exact bit-identical
    parity with `ImageTracker::follow` on both landscape (`transposed=false`, `IoU = 0.9992`,
    `178` inliers) and portrait (`transposed=true`, `IoU = 0.9992`, `159` inliers) clips, and
    `DINOv3-Ref` shifted `(+32, -24)` px at `480×640` (`IoU = 0.9748`, `141` inliers).
  - **Train-only hyperparameter selection (`train_tune`, 6 DAVIS *train* clips):**
    `val` was run twice: DINOv3's settings were chosen on `train_tune` and frozen before the
    first `val` run, and `LiftFeat-Tuned` (plus `LF-Ref-Cropped`, like-for-like timing, and
    letterbox keypoint counts) was added for the second `val` run, also chosen on `train_tune`
    clips only.
    - **`DINOv3-Ref`:** a 3×3×3 sweep (`min_sim ∈ {0.50, 0.60, 0.70}`, `inlier_px ∈ {16, 24,
      32}`, `min_inliers ∈ {3, 4, 6}`) selected `min_sim = 0.60, inlier_px = 32.0,
      min_inliers = 3` (`meanIoU = 0.5600`, tied with `min_sim = 0.50` and chosen as the
      stricter similarity cutoff; initial `0.60 / 24.0 / 4` scored `0.5305`). Both
      `inlier_px = 32.0` and `min_inliers = 3` were at the edge of that grid; DINOv3 was not
      retuned after the first `val` run.
    - **`LiftFeat-Tuned` (content-filtered):** added after the first `val` run; a matched
      3×3×3 sweep (`min_sim ∈ {0.60, 0.70, 0.80}`, `inlier_px ∈ {6, 16, 32}`, `min_inliers ∈
      {3, 4, 6}`) plus a 90-point widened edge-check (`min_sim ∈ {0.40..0.80}`, `inlier_px ∈
      {6, 12, 16, 24, 32, 48}`, `min_inliers ∈ {3, 4, 6}`) on the exact same 6 train clips
      independently selected the same settings `min_sim = 0.60, inlier_px = 32.0,
      min_inliers = 3` (`meanIoU = 0.4942`, strictly interior in `inlier_px`: `24.0 → 0.4910`,
      `32.0 → 0.4942`, `48.0 → 0.4893`; tied with `min_sim = 0.40/0.50` and chosen as
      strictest, at the 3-inlier consensus floor above a 2-point similarity fit).
  - **`val` results (all 30 DAVIS 2017 `val` clips, 1,999 frames, all 61 frame-0
    objects — 0 objects missing frame 0 — and 650 TAP-Vid tracks; M5 Max GPU, idle,
    `BarzMirror` closed; equal video weight, visible-frame abstention = 0 IoU, 95%
    sequence-level bootstrap CIs with `B = 10,000`):**
    - **Per-frame GPU extraction latency (`480×640`, `n = 1,999`, different post-processing scopes):**
      **LiftFeat** (`net_input` + `model.run` + `Features::of` + raw grid copy)
      `p50 = 5.96 ms / p95 = 8.62 ms` (`model.run` alone `4.20 / 6.39 ms`);
      **DINOv3 FP16** (`preprocess` + `forward_nchw`, before CPU descriptor normalization and
      `Features` construction) `p50 = 5.88 ms / p95 = 8.98 ms`.
    - **LiftFeat letterbox border keypoints (`1,999` frames):** out of `2,046,976` keypoints,
      only `5,692` (`0.28%`) fell outside the content rectangle (`55,066` / `2.69%` sat
      inside within 8 px of a letterbox seam). Filtering outside-content keypoints left
      `LiftFeat-Ref` unchanged (`LF-Ref-Cropped 0.4217` vs `LiftFeat-Ref 0.4218`,
      `-0.0001 [-0.0012, +0.0009]`, not shown).

    | Box arm | meanIoU | Succ@0.5 | cov | err med / p95 | occ_recov | absent_flsLk (4 objs, 2 clips) | Own / Whole % |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | `SimCeiling` | 0.9358 | 100.0% | 100.0% | 0.000 / 0.000 | — | — | — |
    | `NoMotion` | 0.3872 | 39.0% | 100.0% | 0.065 / 0.267 | 1/6 (17%) | 55/55 (100.0%) | 100% / 0% |
    | `LiftFeat-Ref` | 0.4218 | 45.7% | 97.0% | 0.061 / 0.373 | 1/6 (17%) | 55/55 (100.0%) | 64% / 34% |
    | `LiftFeat-OwnOnly` | 0.3904 | 44.7% | 67.2% | 0.027 / 0.264 | 1/6 (17%) | 1/55 (1.8%) | 64% / 0% |
    | `LF-Ref-Cropped` | 0.4217 | 45.8% | 96.9% | 0.062 / 0.373 | 1/6 (17%) | 55/55 (100.0%) | 64% / 34% |
    | `LiftFeat-Tuned` | 0.5157 | 57.7% | 100.0% | 0.034 / 0.304 | 1/6 (17%) | 55/55 (100.0%) | 94% / 6% |
    | `LF-Tuned-OwnOnly` | 0.5138 | 57.6% | 95.3% | 0.031 / 0.258 | 1/6 (17%) | 50/55 (90.9%) | 94% / 0% |
    | `DINOv3-Ref` | **0.5771** | **68.7%** | 100.0% | **0.024 / 0.238** | 1/6 (17%) | 55/55 (100.0%) | 92% / 8% |
    | `DINOv3-OwnOnly` | 0.5748 | 68.7% | 92.0% | 0.022 / 0.167 | 1/6 (17%) | 34/55 (61.8%) | 92% / 0% |

    Absent-object `OwnOnly` false locks rest on only 55 absent frames across 4 objects in
    2 clips (`india` 43 frames, `kite-surf` 12 frames) and cannot be generalized to occlusions:
    `LiftFeat-OwnOnly` `india 1/43, kite-surf 0/12`; at the same `0.6 / 32 px / 3` settings
    and similar visible coverage (`95.3%` vs `92.0%`), `LF-Tuned-OwnOnly` locked on
    `india 43/43, kite-surf 7/12` (`50/55 = 90.9%`) vs `DINOv3-OwnOnly` `india 33/43,
    kite-surf 1/12` (`34/55 = 61.8%`).
    - **Paired per-video box deltas (95% bootstrap CI):**
      - `DINOv3-Ref − LiftFeat-Ref`: `dIoU = +0.1553 [+0.1063, +0.2118]` (`28/30`), `dSucc@0.5 = +23.0 pp [+15.9, +31.2]` (CI excludes 0).
      - `DINOv3-Ref − LiftFeat-Tuned`: `dIoU = +0.0614 [+0.0336, +0.0973]` (`25/30`), `dSucc@0.5 = +11.0 pp [+6.0, +17.1]` (CI excludes 0).
      - `DINOv3-OwnOnly − LF-Tuned-OwnOnly`: `dIoU = +0.0610 [+0.0331, +0.0972]` (`26/30`), `dSucc@0.5 = +11.1 pp [+6.1, +17.2]` (CI excludes 0).
      - `LiftFeat-Tuned − LiftFeat-Ref`: `dIoU = +0.0939 [+0.0650, +0.1245]` (`25/30`), `dSucc@0.5 = +12.0 pp [+8.4, +15.7]` (CI excludes 0).
      - `LiftFeat-Tuned − NoMotion`: `dIoU = +0.1285 [+0.0702, +0.1846]` (`26/30`), `dSucc@0.5 = +18.7 pp [+9.6, +27.6]` (CI excludes 0).
      - `LF-Ref-Cropped − LiftFeat-Ref`: `dIoU = -0.0001 [-0.0012, +0.0009]` (`9/30`, **not shown**).
      - `DINOv3-Ref − NoMotion`: `dIoU = +0.1899 [+0.1336, +0.2494]` (`29/30`), `dSucc@0.5 = +29.7 pp [+20.2, +39.8]` (CI excludes 0).
      - `LiftFeat-Ref − NoMotion`: `dIoU = +0.0346 [-0.0281, +0.0919]` (`19/30`), `dSucc@0.5 = +6.7 pp [-3.7, +16.5]` (**not shown**, CI includes 0).
    - **Descriptive GT-derived strata (meanIoU; small `n`, descriptive only, not decision
      rules):** `small_object` (`n = 16`): Ceil `0.925`, NoMot `0.254`, LF `0.315`, LF-Tuned `0.442`, DINO `0.518`;
      `rigid_large` (`n = 11`): Ceil `0.965`, NoMot `0.580`, LF `0.548`, LF-Tuned `0.615`, DINO `0.671`;
      `has_occlusion` (`n = 2`): Ceil `0.951`, NoMot `0.418`, LF `0.618`, LF-Tuned `0.614`, DINO `0.616`;
      `deforming_or_turning` (`n = 1`): Ceil `0.755`, NoMot `0.329`, LF `0.347`, LF-Tuned `0.411`, DINO `0.412`.

    Point correspondence is scored in official TAP-Vid `first` mode (`256×256`, strict `<`)
    plus actual letterboxed input pixels (`scaled_w × scaled_h`, where padding cancels on
    coordinate differences) for `<=16 inpx`, `<=32 inpx`, and `jit_p95px`. Subsets are named
    for what they select: `fg_displaced` (`is_fg` with image-plane displacement `> 5%` of
    diagonal, including camera motion), `fg_low_disp` (`is_fg`, `<= 5%`), and `background`
    (`!is_fg`, may still move under camera motion).

    | Point subset (TAP-Vid `first`) | arm | `d_avg` | `<1%` | `<2%` | `<4%` | `<8%` | `<16@256` | `<=16inpx` | `<=32inpx` | `jit_p95px` |
    |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | `all` (30 vid, 28,174 pts) | `NoMotion-Pt` | 15.46% | 4.10% | 6.60% | 10.91% | 19.05% | 36.63% | 19.95% | 38.21% | 14.12 |
    | | `LiftFeat-Pt-Raw` | **43.72%** | 7.33% | 25.34% | 51.69% | 63.85% | 70.39% | 65.01% | 71.02% | 140.63 |
    | | `DINOv3-Pt-Raw` | 35.19% | 2.06% | 7.89% | 27.07% | 58.53% | **80.42%** | 62.88% | **81.57%** | **62.88** |
    | `fg_displaced` (30 vid, 20,879 pts) | `NoMotion-Pt` | 11.02% | 1.05% | 2.75% | 6.32% | 13.57% | 31.42% | 14.32% | 33.80% | 14.99 |
    | | `LiftFeat-Pt-Raw` | 38.10% | 5.92% | 20.95% | 44.06% | 56.60% | 62.97% | 57.50% | 63.84% | 164.32 |
    | | `DINOv3-Pt-Raw` | 34.26% | 1.96% | 7.61% | 25.86% | 56.54% | **79.32%** | 60.93% | **80.95%** | **54.50** |
    | `fg_low_disp` (14 vid, 1,546 pts) | `LiftFeat-Pt-Raw` | **53.08%** | 9.87% | 28.84% | 63.66% | 77.86% | 85.14% | 79.39% | 84.80% | 60.45 |
    | | `DINOv3-Pt-Raw` | 37.22% | 1.70% | 4.90% | 26.47% | 64.42% | 88.58% | 70.83% | 90.84% | 29.06 |
    | `background` (16 vid, 5,749 pts) | `LiftFeat-Pt-Raw` | **43.48%** | 7.06% | 26.13% | 51.00% | 61.79% | 71.41% | **63.54%** | 72.04% | 106.80 |
    | | `DINOv3-Pt-Raw` | 28.07% | 1.15% | 5.33% | 21.01% | 46.82% | 66.06% | 50.14% | 66.17% | 105.45 |

    - **Paired per-video point deltas (`DINOv3-Pt-Raw − LiftFeat-Pt-Raw`, 95% bootstrap CI):**
      - `all`: `d_avg = -8.53 pp [-12.52, -4.43]` (CI excludes 0), `<=16inpx = -2.13 pp [-7.56, +3.44]` (**not shown**), `<=32inpx = +10.54 pp [+5.52, +15.85]` (CI excludes 0).
      - `fg_displaced`: `d_avg = -3.84 pp [-7.61, +0.01]` (**not shown**), `<=16inpx = +3.43 pp [-1.84, +9.07]` (**not shown**), `<=32inpx = +17.11 pp [+12.40, +22.21]` (CI excludes 0).
      - `fg_low_disp`: `d_avg = -15.86 pp [-23.72, -7.46]` (CI excludes 0), `<=16inpx = -8.55 pp [-22.92, +4.85]` (**not shown**), `<=32inpx = +6.04 pp [-0.24, +13.19]` (**not shown**).
      - `background`: `d_avg = -15.41 pp [-22.28, -8.75]` (CI excludes 0), `<=16inpx = -13.40 pp [-22.00, -4.89]` (CI excludes 0), `<=32inpx = -5.87 pp [-18.13, +7.03]` (**not shown**).
  - **What this settles and its known limits:**
    - **Production tracker finding for the camera app:** production `LiftFeat-Ref`
      (`0.8 / 6 px / 6`) is **not shown to beat `NoMotion`** on these 30 DAVIS clips
      (`+0.0346 [-0.0281, +0.0919]`), losing `By::Own` lock on 36% of frames. Simply
      loosening LiftFeat's RANSAC settings to the train-tuned `0.6 / 32 px / 3`
      (`LiftFeat-Tuned`) raises it by `+0.0939 [+0.0650, +0.1245]` to `0.5157` (`By::Own
      94%`), well above `NoMotion`.
    - **Fair model comparison (`0.6 / 32 px / 3`, content-filtered):** at identical matching
      settings, `DINOv3-Ref` still beats `LiftFeat-Tuned` by `+0.0614 [+0.0336, +0.0973]`
      meanIoU (`25/30` clips, `+11.0 pp` `Succ@0.5`), and matches that margin in `OwnOnly`
      (`+0.0610 [+0.0331, +0.0972]`, `26/30`), with ~0.36 headroom left to `SimCeiling = 0.9358`.
    - **Point correspondence and Mirror v2:** on `fg_displaced` in actual letterboxed input
      pixels, `DINOv3-Pt-Raw` sits right at the pre-stated exploration marks of `60%` within
      16 px (`60.93%`, `+3.43 pp [-1.84, +9.07]` vs LiftFeat, not shown) and `80%` within
      32 px (`80.95%`, `+17.11 pp [+12.40, +22.21]`), but its `jit_p95 = 54.50 px` still
      fails the low-jitter criterion. At sub-patch thresholds (`<1..4 px @ 256`, dominating
      `d_avg`), raw 16 px DINOv3 patch centers hit an irreducible quantization floor where
      LiftFeat's 8 px stride leads (`d_avg` `-8.53 pp` overall, `-15.41 pp` on `background`).
      What the data supports for Mirror v2 is **region-level following**, not pins on single
      points (pins with a jump filter remain a fair later experiment).
    - **Known limits:** DAVIS clips last only a few seconds (`34–104` frames) and cannot
      measure slow drift — the main risk of template renewal. Any renewing tracker needs
      longer clips before shipping in the camera app. Absent-object false-lock counts come
      from only 4 objects in 2 clips (mostly `india`).

  Measured at the commit adding this entry (`git log -S 'Recorded-clips Step 1' --
  docs/decisions.md`) on the M5 Max Mac, idle (`BarzMirror` closed):
  `scripts/track/prepare_davis.py --davis-zip ... --tapvid-zip ... --out PREPARED_DIR`,
  `cargo run --release -p barz-track --features litert,mlx --example track_compare --
  --self-check`, `--synthetic-gpu LIFTFEAT_TFLITE DINOV3_DIR coffee.png`,
  `--record PREPARED_DIR train_tune ... train_tune_lf.jsonl --sweep-train`,
  `--record PREPARED_DIR val ... val_v2.jsonl`, and `--score val_v2.jsonl`.
- **2026-12-25 — LiftFeat's auxiliary `depth_head` ("normals") is not usable for surface
  steering; Surface particles are dropped with LiftFeat.** Before exporting `normals` as a
  third output in `models/converters/liftfeat/convert.py`, we inspected `net.forward1(image)`
  on the pinned `LiftFeat.pth` weights (`models/converters/liftfeat/check_normals.py`, using
  only LiftFeat's own sample photos `assert/ref.jpg`, `assert/query.jpg`, a uniform `0.5`
  grey image, and a synthetic 3D perspective room box):
  - `DepthHead.forward` in LiftFeat's `models/model.py` applies `LeakyReLU(0.1)` right before
    `F.normalize(x, p=2, dim=1)`, crushing negative coordinates by 10× and collapsing output
    into a tight cone around `(+0.08, -0.11, +0.99)` dominated by U-Net zero-padding border
    bias.
  - Both `assert/ref.jpg` and `assert/query.jpg` differ from the blank `0.5` grey image by
    only `1.06°` and `1.03°` median (`3.32°` / `3.40°` p95), and `ref` vs `query` differs by
    `0.94°` median (channel correlations `+0.747, +0.820, +0.529`).
  - Under horizontal mirroring, `ch0` correlates positively (`+0.872` on `ref`, `+0.916` on
    `query`; residual vs blank `+0.824` / `+0.929`), whereas real surface normals must negate
    sign (`≈ -1`), and synthetic opposite left/right room walls give near-identical means
    (`(+0.093, -0.128, +0.987)` vs `(+0.095, -0.148, +0.983)`).
  - `convert.py` stays untouched (no third output exported). A future surface-sliding effect
    would need a dedicated monocular normal/depth model rather than LiftFeat's `depth_head`.
  Measured at the commit adding this entry (`git log -S 'Surface particles are dropped with LiftFeat' --
  docs/decisions.md`) on the M5 Max Mac:
  `python -I models/converters/liftfeat/check_normals.py LIFTFEAT_SOURCE` (using the flake's
  `litert-torch` Python and pinned LiftFeat source).
- **2026-12-25 — Mac mirror LiftFeat Detail particle pull (`apps/mirror/core` +
  `apps/macos/BarzMirror`): LiteRT Metal GPU at 30 Hz on a dedicated worker, capture-time
  motion-adaptive smoothing, and strict active-only gating.**
  - **Runtime (no MLX port warranted):** on the M5 Max Mac (`liftfeat_particles_bench.rs`,
    `blackswan` 854×480 → 480×640, 50 frames), LiteRT Metal GPU FP32 runs in `5.92 / 6.54 /
    6.85 ms` total with `Features::of` and drops to **`4.21 / 4.67 / 4.88 ms`** (net `2.98 /
    3.40 / 3.49 ms`) via `LiftFeat::pooled_heatmap` (borrowing the LiteRT heatmap slice,
    skipping keypoint NMS and descriptors, and pooling `8×8` in place into source-image
    orientation `80×60` landscape / `60×80` portrait), vs `43.86 / 44.36 / 44.72 ms` on LiteRT
    CPU. In paced 30 Hz worker concurrency beside DINOv3 MLX FP16 (`90` ticks = `3.0 s`,
    1-slot mailboxes): DINOv3 alone stepped `13.17 / 16.84 / 18.19 ms` (`0` drop / `0` late);
    DINOv3 + LF-GPU @30Hz stepped `9.92 / 11.63 / 12.00 ms` with LF `8.17 / 9.26 / 9.77 ms`
    (`0` drop / `0` late for both; GPU clock-state boost is a guess for solo DINOv3 running
    slightly slower than 30 Hz concurrent); LF-GPU @15Hz gave no DINOv3 gain (`12.14 / 17.90 /
    19.97 ms`, LF `11.35 / 14.97 / 16.33 ms`); LF-CPU @30Hz dropped `22/90` frames (`44.6 ms`
    p50). Consecutive-frame matching preview (`blackswan`, `bike-packing`, `bmx-trees`):
    `5.03–5.12 ms` CPU p50, `93–163` median inliers, `0/34` lock losses.
  - **Capture-time motion-adaptive smoothing and geometry (`apps/mirror/core/src/detail.rs`):**
    raw `60×80` heatmap gradients jitter badly on still scenes with synthetic webcam noise
    (`σ = 3/255` on `coffee` / `blackswan_f0`: `29.2% / 26.5%` heat RMS, `91.2° / 64.9°` p95
    gradient angle). Fixed slow EMA (`τ = 110 ms`) cuts jitter to `2.12% / 1.92%` (`10.1° /
    8.7°`) but lags moving peaks by `5.44 / 8.56` cells on `bmx-trees` at 30 Hz (`4.49 / 8.33`
    at 15 Hz). Capture-time-based motion-adaptive smoothing (`3×3` Gaussian with outer-2-cell
    interior clamp + `τ_still = 0.11 s → τ_move = 0.020 s` over `|cur - prev| / p95 ∈
    [0.08, 0.35]`, resetting on gaps `> 0.25 s`, size/orientation change, or toggle/clear)
    keeps still `σ = 3/255` jitter near fixed slow EMA (`2.87% / 2.50%`, `12.4° / 10.1°` p95)
    while cutting `bmx-trees` lag ~3× (`1.87 / 3.71` cells at 30 Hz, `0.73 / 1.29` at 15 Hz;
    `blackswan` `1.66` / `1.48`, `bike-packing` `1.71` / `1.04`). Gradients taper strictly to
    `0.0` over the outer 3 cells so picture/letterbox edges never attract particles, and
    compute pixel-isotropic gradients converted back to UV so pull direction stays screen-
    perpendicular across 16:9, 4:3, portrait 9:16 (`Lie`-transposed), and mirrored displays.
  - **App-level verification (`BarzMirror --selftest`, M5 Max, idle, `NO_BARZ_MIRROR`):**
    - Default run (no `--liftfeat`): zero LiftFeat load, `zero_parity=ok` (`detailPull = 0.0`
      bit-identical to region-only particles), flat-region ridge pull `659` vs `444` baseline
      with `16/16` occupied cells (`1.34×` max/fair, no collapse), moving-ridge tracking at
      30 Hz and 15 Hz, `30.0 Hz` (`90/90` renders, `0` errors), end memory `1,060.8 MiB`.
    - Live `--liftfeat` + `--chat-weights` run: LiteRT Metal residency set setting is `12 MiB`,
      while **measured process physical footprint (`phys_footprint`)** rose `817.3 → 1,043.6 MiB`
      (`+226.2 MiB`; `1,075.8 → 1,325.8 MiB` / `+250.0 MiB` on an adjacent run) upon lazy load.
      Verified `0` loads when slider `> 0` without a click, `720×1280` portrait `60×80` pull
      direction and zero border pull, in-flight stale map discard across disable → re-enable,
      `0` LiftFeat inference work after returning the slider to `0.0` (the loaded LiteRT handle
      stays resident until `stop()` so sliding back up avoids Metal reinitialization), and
      halted open/step failures with Retry recovery. Paced 30 Hz with rendering:
      displayed overlay age `p50 33.3 / p95 38.1 ms`, LiftFeat `7.8 / 9.4 ms`, DINO/LiftFeat
      capture-timestamp skew `0.0 / 0.0 ms` (`90/90` bound draws, `0` stale rejections, `0`
      errors). All three concurrently (DINOv3 + LiftFeat Detail + live Gemma 4 E2B chat turn):
      E2B `251 ms` over `8` ticks (`8/8` bound detail draws; p95 of 8 samples is effectively
      the max), displayed overlay age `33.3 / 43.3 ms`, display step `33.3 / 43.3 ms`,
      skew `0.0 / 0.0 ms`, `0` DINO drops, `0` LiftFeat drops, `0` errors. Image-free E2B
      control suite (`barz-mirror`) stayed `15/15` with `particle_detail_pull` in the schema.
  Measured at the commit adding this entry (`git log -S 'strict active-only gating' --
  docs/decisions.md`) on the M5 Max Mac, idle (`BarzMirror` closed):
  `cargo run --release -p barz-track --features "litert mlx" --example liftfeat_particles_bench --
  LIFTFEAT_TFLITE DINOV3_DIR PREPARED_VAL_DIR coffee.png` (and `--lag-only`),
  `BarzMirror --selftest --weights DINOV3_DIR --liftfeat LIFTFEAT_TFLITE --chat-weights E2B_DIR
  --images coffee.png,text.png --duration 3 --click 0.50,0.52`, and
  `BARZ_GPU_REQUIRED=1 BARZ_GEMMA4_MLX_QAT=E2B_DIR cargo nextest run -p barz-mirror
  image_free_e2b_controls_and_refusals_on_the_gpu --run-ignored all`.
- **2026-12-26 — Mac mirror LiftFeat Motion particle carry (`apps/mirror/core/src/motion.rs` +
  `apps/macos/BarzMirror`): single-pass LiftFeat feeding Detail and robust isotropic
  in-region translation with composable cumulative carry.**
  - **Single-pass worker cost (M5 Max, idle, `liftfeat_motion_davis.rs`, `blackswan` 40 frames):**
    running LiftFeat **once** per frame (`LiftFeat::run_for_mirror`) and publishing Detail
    before `Features::of` + Motion matching showed no measurable median penalty on Detail
    readiness across separate runs (even with the `both` path copying `heat`/`grid`) and
    `+0.79 ms` total per frame:
    `detail_only` `4.88 / 7.09 ms` (p50/p95, skips `Features::of` and raw copies),
    `motion_only` `5.45 / 5.52 ms`, `both_detail_ready` `4.85 / 4.94 ms`,
    `both_total` `5.64 / 5.75 ms`.
  - **DAVIS-2017 val CPU stand-in (`liftfeat_motion_davis.rs`, up to 50 frames = 1.67 s/clip):**
    note that this benchmark runs a CPU particle stand-in whose cloud is seeded from the
    ground-truth frame-0 mask (not the app's Metal shader); DINOv3 is clicked on the interior
    frame-0 mask pixel closest to centroid, with `MOTION_SIM_THRESH = 0.55` (raw cosine
    `>= 0.725`), `s0^2`-weighted robust translation consensus in isotropic source pixels,
    `MOTION_MIN_MATCH_SIM = 0.80`, `>= 6` inliers, and dead-band `0.002` retaining the earlier
    reference within `0.25 s`. No rotation/scale version was measured; translation-only was
    chosen to keep this step small.
    - **Tuning set (8 clips — `0.55` was chosen on these same 8 clips, so these are tuning
      figures, not held-out):**

      | clip | `OFF_IN` → `ON_IN` | `OFF_ERR` → `ON_ERR` | notes |
      |---|---:|---:|---|
      | `blackswan` | 74.5% → 88.0% | 0.0441 → 0.0168 | smooth glide (`PURE_IN 91.1%`) |
      | `bike-packing` | 59.3% → 60.0% | 0.0996 → 0.0928 | multi-part rider + bike |
      | `bmx-trees` | 14.7% → 2.7% | 0.1127 → 0.3233 | thin wire bike frame < 1 DINOv3 patch; DINOv3 highlights background trees |
      | `car-roundabout` | 99.0% → 99.0% | 0.0305 → 0.0510 | 180° turn + scale; cloud stays on car but sits further off centre (error +67%, accepted for now) |
      | `car-shadow` | 76.1% → 79.8% | 0.0701 → 0.0261 | fast car + shadow |
      | `dogs-jump` | 26.7% → 17.1% | 0.1434 → 0.1387 | DINOv3 region leaks off the jumping dog |
      | `horsejump-high` | 23.9% → 56.6% | 0.1343 → 0.0456 | fast vertical + horizontal leap |
      | `dance-twirl` | 80.2% → 79.8% | 0.0678 → 0.0646 | spinning dancer |
      | **8-clip mean** | **56.8% → 60.4%** | **0.0878 → 0.0949** | centroid error worsens overall due to `bmx-trees` |

      Over all 8 tuning clips, inside-mask fraction rose `56.8% → 60.4%`, while mean centroid
      error worsened `0.0878 → 0.0949`. Motion makes things worse when DINOv3's region is not
      on the subject (`bmx-trees` `14.7% → 2.7%`, `dogs-jump` `26.7% → 17.1%`), because the
      cloud is then carried by whatever else sits in the region. (Leaving out the worst failure
      `bmx-trees` after seeing the result gives 7-clip mean `62.8% → 68.6%` inside-mask and
      `0.0842 → 0.0622` error.)
    - **Dropped experiment — minimum winning-group weight share (`>= 0.50`):** requiring the
      winning consensus group to hold at least half of total in-region weight gave `60.3%`
      inside-mask and `0.0952` error over the 8 tuning clips (`bmx-trees` `2.8% / 0.3152`,
      `dogs-jump` `17.2% / 0.1387`, `bike-packing` `59.5% / 0.1035`, `blackswan` and
      `horsejump-high` unchanged) because background matches already formed the majority on
      `bmx-trees`. Left out (`min_weight_share = 0.0`).
    - **Fresh held-out set (8 other DAVIS-2017 val clips, run once with everything fixed):**

      | clip | `OFF_IN` → `ON_IN` | `OFF_ERR` → `ON_ERR` |
      |---|---:|---:|
      | `breakdance` | 28.9% → 32.5% | 0.1662 → 0.1550 |
      | `camel` | 91.2% → 91.4% | 0.0296 → 0.0264 |
      | `cows` | 94.8% → 95.0% | 0.0203 → 0.0084 |
      | `dog` | 64.7% → 68.1% | 0.0830 → 0.0628 |
      | `drift-straight` | 44.0% → 69.2% | 0.2181 → 0.2147 |
      | `goat` | 62.1% → 78.9% | 0.0937 → 0.0410 |
      | `parkour` | 61.4% → 73.2% | 0.1359 → 0.1167 |
      | `soapbox` | 45.9% → 59.1% | 0.0840 → 0.0436 |
      | **8-clip held-out mean** | **61.6% → 70.9%** | **0.1039 → 0.0836** |

      All `8/8` held-out clips improved on both inside-mask fraction (`+9.3 pp`) and centroid
      error (`-19.5%`).
  - **Composable delivery, discontinuity identity, worker-side epoch resets, and 1-frame-behind
    shader support:**
    each LiftFeat step emits a monotonic cumulative `(track_id, motion_seq, cum_du, cum_dv)`
    per `(motion_epoch, effect_generation)`. Every discontinuity (`reset()`, capture gap
    `> 0.25 s`, non-monotonic timestamp, or geometry change) bumps `track_id` and restarts
    `(motion_seq, cum_du, cum_dv)` from `0`, so `MirrorRenderer` starts a fresh baseline on
    any newer `track_id` instead of merging a missed pre-gap step with post-gap motion. On
    `detailWorker`, Detail and Motion track independent epochs and reset directly before
    stepping whenever a taken job's epoch differs from the worker's last epoch, preventing an
    already-queued drain that picks up a replacement frame from running on stale tracker state
    or letting a late queued reset rewind `motion_seq`. `MirrorController` keeps a 4-entry
    `OverlayMaskRing` so each consecutive frame endpoint uses its closest timestamped DINOv3
    mask. In `particleUpdateKernel`, evaluating `max(s0, sCarried)` and retaining carried
    region support when DINOv3 lags 1 frame behind LiftFeat prevents stranding narrow fast
    patches and ensures Detail is resampled at the carried position.
  - **App-level verification (`BarzMirror --selftest`, M5 Max, idle, `NO_BARZ_MIRROR`):**
    - Default run: `zero_parity=ok`, `compose_10_11_12_reset_stale=ok` (missed tick 11 composed
      into 12, repeated 60 Hz draws skipped, reset while 12 published never replayed, stale 14
      rejected without replaying on 15, and missed `+0.05` → `300 ms` gap → `+0.01` applying
      only `+0.01`), `hz30_vs_60=0.513/0.513` (off `0.421`), `narrow_lag_detail=ok`, `30.0 Hz`
      (`90/90` renders, `0` errors).
    - Live `--liftfeat` + `--chat-weights` run: single-pass `8/8` Detail & Motion on a
      counter-moving `+16 px/frame` box over a `-16 px/frame` textured background measured
      `cumDu = +0.175` (exact `7 × 16 / 640`), `cumDv = +0.000`, `spread = 16/16`, LiftFeat
      net `3.99 / 4.01 ms`, Motion CPU `1.38 / 1.46 ms`, held-worker queued-drain off/on
      mailbox-replacement reset verified; paced 30 Hz DINOv3 + Detail + Motion concurrently
      ran with overlay age `33.3 / 41.5 ms`, LiftFeat net `6.20 / 7.12 ms`, Motion CPU
      `0.55 / 0.61 ms`, `0` DINO drops, `0` LiftFeat drops, `60/60` bound draws.
    - Image-free E2B controls & refusals (`barz-mirror`) with `particle_motion_carry` in the
      schema: `20/20` + `3/3` multi-turn PASS (`6.08 s`).
  Measured at the commit adding this entry (`git log -S 'composable cumulative carry' --
  docs/decisions.md`) on the M5 Max Mac, idle (`BarzMirror` closed):
  `cargo run --release -p barz-mirror --example liftfeat_motion_davis -- LIFTFEAT_TFLITE
  DINOV3_DIR PREPARED_VAL_DIR DAVIS_ANN_480P_DIR` (plus `--min-weight-share 0.50` and
  `--heldout`),
  `BarzMirror --selftest --weights DINOV3_DIR --liftfeat LIFTFEAT_TFLITE --chat-weights E2B_DIR
  --images coffee.png,text.png --duration 3 --click 0.50,0.52`, and
  `BARZ_GPU_REQUIRED=1 BARZ_GEMMA4_MLX_QAT=E2B_DIR cargo nextest run -p barz-mirror --lib
  image_free_e2b_controls_and_refusals_on_the_gpu --run-ignored all --nocapture`.
- **2026-12-25 — BarzMirror click-grounded "What's this?" uses Qwen4 4-bit on a separate worker
  over the exact DINOv3-sized ring still (256 image tokens), with direct button + E2B routing.**
  - **Ring RGB resolution check (frozen 24-click set, M5 Max, idle):**
    Because `MirrorRenderer` reads the latest camera frame and overlay independently while
    `MirrorEngine::select` matches `expected_frame_id` in the 4-frame feature ring (returning
    the newest overlay), grabbing the latest camera `CVPixelBuffer` at click time can mark the
    wrong frame. Storing an unmirrored RGB8 copy per `CachedGrid` ring entry (`~792 KB × 4 ≈
    3.1 MiB` at DINOv3's pre-shrunk input size, e.g. `688×384` for 16:9; zero extra resize cost
    per frame, evicted with the ring) and pinning it only on `SELECT_APPLIED` guarantees exact
    frame identity without retaining `CVPixelBuffer`s. On the frozen 24-click benchmark
    (`click_qa_cases.json`), `MirrorDescriber` (Qwen4 35B-A3B 4-bit) scored:
    - full source resolution (`854×480`..`1152×480`), `280` image tokens: `21/24` strict, `3/6`
      moved-marker pairs (matches frozen baseline; mean vision `71.9`, prefill `313.2`, decode
      `43.5 ms`),
    - DINOv3 input resolution (`~688×384`), `280` image tokens: `20/24` strict, `3/6` pairs
      (upscales `688 → 704`),
    - **DINOv3 input resolution (`~688×384`), `256` image tokens: `21/24` strict, `5/6` pairs**
      (no upscaling; mean vision `69.4`, prefill `365.8`, decode `49.1 ms`).
    `BarzMirror` therefore reuses DINOv3's input RGB in the 4-frame ring and encodes Qwen4 at
    `256` image tokens. Stills stay unmirrored so printed text remains readable; directional
    references (`left`/`right`) in answers follow the unmirrored source frame (opposite the
    mirrored preview).
  - **Lifecycle, concurrency, offscreen GPU completion gaps, and overlay lag (`BarzMirror
    --selftest`, M5 Max, idle, `NO_BARZ_MIRROR`, 60 Hz offscreen Metal draws + 30 Hz DINOv3):**
    Off by default (`DescribeModelKind::Off`, concrete enum ready for Gemma 4 12B in Commit D
    without a general backend trait); UI states `Qwen4 (~22 GB)` before lazy-loading on
    `describeWorker`. Cancelling a request (or clicking elsewhere) during first load discards
    only that request and keeps loaded weights warm; ordinary control edits (`sendChatMessage`)
    run on `chatWorker` without cancelling an in-flight describe; only Unload, switching to Off
    or another model, or `stop()`/`deinit` drops every MLX array before calling
    `barz_mlx::clear_cache()`. Measuring offscreen GPU completion gaps
    (`MTLCommandBuffer.gpuEndTime` of offscreen draws, not live on-screen presentation)
    separately from CPU draw-start intervals and DINOv3 overlay age while 60 Hz draws + 30 Hz
    DINOv3 ran continuously:
    - **Warm-file-cache load:** `1.59 s` (the full BF16 safetensors files were already in
      macOS's page cache while quantizing on load; a true cold load after reboot is slower and
      unmeasured), `phys_footprint` `1,142 → 21,973 MiB` (`mlxAct = 21,075`, `mlxCache = 0`),
      CPU draw-start p95 `22.3 ms`, offscreen GPU completion gap p95 `22.4 ms` / max `25.3 ms`.
    - **First answer (includes Metal shader JIT):** `2,972 ms` (`vision 1,000 + prefill 1,600
      + decode 371 ms`; `833 ms` once Metal shaders are cached), draw p95 `21.7 ms`, offscreen
      GPU completion gap p95 `22.0 ms` / max `25.0 ms`.
    - **Warm answer (`coffee.png`):** `740 ms` (`vision 61 + prefill 347 + decode 331 ms`),
      draw p95 `19.5 ms`, offscreen GPU completion gap p95 `19.6 ms` / max `25.2 ms`. Because
      offscreen GPU completion gaps stayed `<= 25.2 ms` (Apple Silicon Metal interleaves short
      ~0.2 ms render passes between MLX kernels), prefill chunking was not needed (a
      `set_prefill_chunk` hook remains available if future models stutter).
    - **What the user sees (overlay lag, tracked separately from offscreen GPU gaps):** camera
      video stays smooth during load and answering, while the DINOv3 semantic overlay lags by
      **p95 `283.3 ms` during load**, **p95 `982.7 ms` (~1 s) during the first answer** (with
      cold Metal shader compilation; `64.7 ms` once shaders are cached), and **p95 `66.0 ms`
      once warm**.
    - **Unload + post-`clear_cache()` recovery:** `79.3 ms`; `mlxAct` dropped immediately to
      `51 MiB` (DINOv3 only), `mlxCache = 0 MiB`; `phys_footprint` dropped `23,827 → 11,586
      (immediate) → 920 (+100 ms, after asynchronous Metal purgeable buffer reclamation) → 979
      MiB` (after 10 DINOv3 steps). First DINOv3 step immediately after `clear_cache()` took
      `14.3 ms` (vs `9.15 ms` steady-state p50).
  - **Image-free E2B `describe_click` routing:** adding zero-argument exclusive `describe_click`
    (forwarding the user's verbatim question bound to submit-time `click_id` and Send-time
    describe epoch, ending E2B's turn immediately with a fixed closed tool result `"passed to
    the vision model, which replies to the user directly"` and zero Qwen4 text in E2B history)
    scored `20/20` on the image-free control/routing/refusal/near-miss suite (`62–66 ms` per
    `describe_click` route; `0` false triggers on `"what did I just change?"` and `"what
    settings are active right now?"`) plus `3/3` on multi-turn follow-up (`describe_click` →
    `cyan trails` → `undo`).
  Measured at the commit adding this entry (`git log -S 'DINOv3-sized ring still' --
  docs/decisions.md`) on the M5 Max Mac, idle (`BarzMirror` closed):
  `BARZ_QWEN4_HF=QWEN4_DIR BARZ_CLICK_QA_DIR=PROBE_DIR cargo nextest run --release -p barz-mirror --lib check_24_click_resolution_on_the_gpu --run-ignored only --no-capture`,
  `BarzMirror --selftest --weights DINOV3_DIR --qwen4-weights QWEN4_DIR --images coffee.png,text.png --duration 2 --click 0.50,0.50`, and
  `BARZ_GEMMA4_MLX_QAT=E2B_DIR cargo nextest run --release -p barz-mirror --lib image_free_e2b_controls_and_refusals_on_the_gpu --run-ignored only --no-capture`.
- **2026-12-26 — Gemma 4 12B 8-bit as the second click-describer choice in BarzMirror (Commit D).**
  Added `DescribeModelKind::Gemma412BMlx8Bit` (`"Gemma 4 12B (~13 GB)"`, `280` soft vision
  tokens, concrete `enum LoadedDescriber { Qwen4, Gemma412B }` behind the single
  `barz_mirror_describe_open` FFI with no general backend trait) alongside `Qwen4 (~22 GB)`;
  `Off` remains the default. Before any MLX allocation, `validate_weights_dir` /
  `barz_mirror_describe_validate_dir` checks `config.json`'s `model_type` and stored
  quantization (refusing Qwen4, E2B, unquantized 24 GB BF16, or 4-bit weights for 12B 8-bit,
  and refusing 12B/E2B for Qwen4). 12B prompts build exclusively through plain-span
  `gemma4::prompt_with_options` + `expand_images` (verified against literal control/media
  tokens in user questions) and keep vision prefill single-pass atomic. Loaded identity is
  `(model, weights_dir)`: switching models or changing the active model's folder closes the
  old handle and clears MLX's cache before opening the new one (showing `"Waiting for <old>
  to finish and close…"` if a prior load is still running; verified by held `A → B → A` and
  same-kind folder-change lifecycle tests, plus live switching). Also added a gate assertion
  in `crates/barz-gen/tests/gemma4_mlx.rs` confirming `RenderOptions::from_dir` yields
  `close_empty_thought = false` on the shipped E2B MLX folders (`BARZ_GEMMA4_MLX` and
  `BARZ_GEMMA4_MLX_QAT`).
  - **Live side-by-side app measurements (warm file cache, M5 Max, 60 Hz offscreen Metal
    draws + 30 Hz DINOv3, `coffee.png` at `(0.50, 0.50)`, no other `BarzMirror` running):**

    | metric | **Gemma 4 12B 8-bit** | **Qwen4 35B-A3B 4-bit** |
    |---|---|---|
    | Warm-cache load | **`0.50 s`** | `1.76 s` |
    | Memory after load (`phys_footprint` / MLX active) | `1,099 → 12,927 MiB` / **`12,218 MiB`** (cache `0`) | `1,148 → 22,133 MiB` / **`21,078 MiB`** (cache `0`) |
    | Load offscreen GPU gap (p95 / max) & overlay age p95 | `24.4 / 25.4 ms`, age **`83.0 ms`** | `23.4 / 24.6 ms`, age `267.5 ms` |
    | First answer (`vis + pre + dec`) | **`728 ms`** (`13 + 249 + 465`) | `769 ms` (`66 + 365 + 338`) |
    | First offscreen GPU gap (p95 / max) & overlay age p95 | `22.4 / 25.2 ms`, age `86.3 ms` | `23.8 / 24.5 ms`, age **`50.4 ms`** |
    | Warm answer (`vis + pre + dec`) | **`703 ms`** (`9 + 233 + 461`) | `746 ms` (`58 + 348 + 339`) |
    | Warm offscreen GPU gap (p95 / max) & overlay age p95 | `18.6 / 24.9 ms`, age `101.4 ms` | `18.8 / 24.4 ms`, age **`54.2 ms`** |
    | Unload (`clear_cache()`, +100 ms footprint, MLX active, post-unload DINOv3 step 1) | `37.0 ms`, `14,037 → 777 MiB`, MLX `54 MiB`, DINO `12.7 ms` | `80.3 ms`, `23,973 → 860 MiB`, MLX `54 MiB`, DINO `12.5 ms` |
    | Live Qwen4 → 12B switch (`barz_mirror_describe_live_handle_stats`) | `max_simultaneous_handles = 1`, MLX active `21,078 → 12,508 MiB`, live E2B `describe_click` → 12B handoff `ok` | — |

    Both models keep offscreen GPU completion gaps `<= 25.4 ms` without prefill chunking; 12B
    uses ~9 GiB less MLX memory and loads ~3.5× faster with lower load-time overlay lag,
    while Qwen4's MoE decode produces lower warm-answer overlay lag (`54.2 ms` vs `101.4 ms`).
  - **Real `vImage` pinned-still evaluations (`MirrorController` `FrameShrinker` → 4-frame
    ring → `select` → `get_pinned_still` → `barz_mirror_describe_click_eval`, `688×384` /
    `704×368`, `max_simultaneous_handles = 1`, idle M5 Max, no other `BarzMirror` running;
    counts below are **by the frozen rubric rules**, where `"vague"` means *no listed accepted
    or wrong name matched*—so off-target answers not on a click's wrong list, such as Qwen4's
    `"black circular patch"` or 12B's `"A girl's shoulder"` and `"A white and blue flag"`, are
    counted as `"vague"`, and `0/24` rubric wrong-object does not mean the model never named
    the wrong thing):**
    - **Earlier seen 24 clicks (`click_qa_cases.json`):** Gemma 4 12B 8-bit scored **`20/24`
      strict** (`2/24` wrong-object, `2/24` vague, `5/6` pairs; load `0.50 s`, median `378 ms`
      / p95 `391 ms`, MLX active `12,222 MiB` / peak `12,512 MiB`) and **passed
      `pair_kite_helmet`** (`kite_walk` pair `BOTH`) on the real `vImage` pinned still (unlike
      the earlier `image::resize` stand-in). Qwen4 4-bit scored **`22/24` strict** (`1/24`
      wrong-object `pair_kite_helmet`, `1/24` vague, `5/6` pairs; load `1.62 s`, median `380 ms`
      / p95 `403 ms`, MLX active `21,082 MiB` / peak `21,130 MiB`). Paired: `18` both hit,
      `2` 12B-only (`pair_kite_helmet`, `car_turn_suv`), `4` Qwen4-only (`pair_hockey_net`,
      `drone_phone`, `tennis_racket`, `paragliding_harness`), `0` both miss.
    - **Frozen 24 new marked-click tasks, disjoint from the earlier click benchmark
      (`click_qa_fresh_frozen.json`, SHA-256
      `db559be849a7fb94aa40fcbb0a59fecd2f6668fd70295477a42a1987eead4b58`, dual-reviewed and
      frozen before any click-QA run; prior non-click localization/chat model runs existed on
      6 of the 18 scenes—`train`, `bear`, `bus`, `flamingo`, `rhino` on Qwen4+12B and `surf`
      on Qwen4—so the 17-click subset with no prior model run is reported alongside all 24):**
      - **Gemma 4 12B 8-bit:** all 24 **`20/24` (83.3%) strict**, **`0/24` wrong-object**,
        `4/24` vague (`fresh_pair_hike_hat`, `fresh_pair_rollerblade_skates`,
        `fresh_rhino_horn`, `fresh_schoolgirls_pink_backpack`), **`4/6` moved-marker pairs**;
        17-click no-prior-model-run subset **`14/17` (82.4%) strict** (`0` wrong-object, `3`
        vague); load `0.51 s`, median **`350 ms`** / p95 **`383 ms`** (`vis 9/11`, `pre
        192/194`, `dec 129/184`), MLX active `12,222 MiB` (peak `12,512 MiB`).
      - **Qwen4 35B-A3B 4-bit:** all 24 **`20/24` (83.3%) strict**, `1/24` wrong-object
        (`fresh_rhino_horn`: `"rhino's left ear"`), `3/24` vague (`fresh_pair_bmx_helmet`,
        `fresh_pair_hike_hat`, `fresh_surf_sail`), **`4/6` moved-marker pairs**; 17-click
        no-prior-model-run subset **`15/17` (88.2%) strict** (`0` wrong-object, `2` vague);
        load `1.57 s`, median **`380 ms`** / p95 **`402 ms`** (`vis 56/61`, `pre 280/293`,
        `dec 46/62`), MLX active `21,082 MiB` (peak `21,147 MiB`).
      - **Paired:** all 24 `both_hit = 18`, `12B_only = 2` (`fresh_pair_bmx_helmet`,
        `fresh_surf_sail`), `Qwen4_only = 2` (`fresh_pair_rollerblade_skates`,
        `fresh_schoolgirls_pink_backpack`), `both_miss = 2` (`fresh_pair_hike_hat`,
        `fresh_rhino_horn`); 17-click subset `both_hit = 13`, `12B_only = 1`, `Qwen4_only = 2`,
        `both_miss = 1`.
      - **Outcome:** 12B (`20/24` strict, `0/24` wrong-object) clears the pre-registered
        shipping bar (`>= 15/24` strict, `< 6/24` wrong-object) and ships as the second opt-in
        describer choice (`Off` remains default); the `20/24` vs `20/24` (`14/17` vs `15/17`)
        accuracy split is inconclusive, and neither score changes the ring size or Qwen4's
        settings in Commit D.
  Measured at the commit adding this entry (`git log -S 'Gemma 4 12B 8-bit as the second click-describer choice' -- docs/decisions.md`)
  on the M5 Max Mac, idle (`BarzMirror` closed):
  `BarzMirror --selftest --weights DINOV3_DIR --chat-weights E2B_DIR --qwen4-weights QWEN4_DIR --gemma4-12b-weights GEMMA12B_DIR --images coffee.png,text.png --duration 2 --click 0.50,0.50`,
  `BarzMirror --selftest --weights DINOV3_DIR --gemma4-12b-weights GEMMA12B_DIR --qwen4-weights QWEN4_DIR --click-eval-manifest MANIFEST --click-eval-frames FRAMES_DIR`,
  and `BARZ_GPU_REQUIRED=1 BARZ_DATA_REQUIRED=1 cargo nextest run -p barz-gen --features mlx --test gemma4_mlx`.
- **2026-12-26 — Strict LiftFeat matching stays in `barz-camera` (`0.80 / 6 px / 6`); a guarded
  Stage-2 loose `By::Own` fallback missed the pre-registered held-out cross-scene ship bar.**
  - **Held-out verdict (`FAIL`, single run on 52 fresh DAVIS 2017 `train` clips, 504 absent
    object-frames, 260 unique cross-scene pairs; `By::Whole` kept strictly at `0.80 / 6 px / 6`
    as control):** the frozen Stage-2 candidate (`min_similarity = 0.80`, `min_margin = 0.03`,
    `inlier_pixels = 24.0`, `min_inliers = 4`, plus 2-point baseline, final-inlier spread, and
    final-inlier median residual guards recomputed on the refined transform) **missed Criterion 4
    (cross-scene negatives)**: `By::Own` false locks rose from `2/260` (`0.77%`, 95% CI
    `[0.00%, 1.92%]`) to **`6/260` (`2.31%`, `[0.77%, 4.23%]`)**, exceeding the `<= 1.0%` limit,
    and combined `Own -> Whole` false locks rose from `33/260` (`12.69%`, `[8.85%, 16.92%]`) to
    **`37/260` (`14.23%`, `[10.00%, 18.46%]`)**, a **`+1.54 pp`** rise exceeding `<= +1.0 pp`.
    (On the 30 already-seen `val` clips' 150 cross-scene pairs, the same pattern appeared:
    `By::Own` `0/150 -> 3/150` (`2.00%`), combined `31/150 (20.67%) -> 33/150 (22.00%)`,
    `+1.33 pp`.) Per the pre-registered protocol, no second tuning pass was run on the 52
    held-out clips, no loose matching code enters `barz-track` or `barz-camera`, and the
    evaluated candidate lives privately in `crates/barz-track/examples/camera_track_eval.rs`.
  - **Other held-out criteria (passed, modest gain):**
    - **Accuracy:** equal-weighted clip `meanIoU` rose `0.3885 -> 0.4065` (**`+0.0180`**, 95%
      paired clip bootstrap CI `[+0.0088, +0.0308]`) and `Succ@0.5` rose `41.6% -> 43.9%`
      (**`+2.3 pp`**, `[+1.0, +4.1]`), with `By::Own` share rising `49.2% -> 57.5%` and
      `By::Whole` falling `47.7% -> 39.6%` (`692` `By::Whole` frames replaced, `165` of which
      were already `>= 0.5` IoU under `By::Whole`, net `dIoU_sum = +125.54`; on `1,727` weak
      strict `By::Own` frames with `6..=11` inliers, a loose-only fit would have improved IoU by
      `> 0.05` on `352`). On already-seen `val` (30 clips), `meanIoU` rose `0.3912 -> 0.4000`
      (`+0.0087 [+0.0031, +0.0157]`) and `Succ@0.5` `43.0% -> 44.2%` (`+1.1 pp [+0.4, +2.1]`).
      Roughly 1 extra passing frame in 43 is modest and unlikely to be noticeable in handheld
      use.
    - **Absent object-frames (`504` frames across 15 clips with exits):** combined false locks
      stayed `391/504 -> 391/504` (`77.6% -> 77.6%`, `+0.00 pp`, max streak `57 <= 57`), **but
      the rise in `By::Own` absent false locks (`36 -> 45` frames, `7.1% -> 8.9%`: `color-run`
      `17 -> 21`, `dogs-scale` `11 -> 16` with `Own` streak `4 -> 5`) is hidden in the combined
      figure** because strict `By::Whole` already falsely locked on those same frames
      (`355 -> 346` frames, `70.4% -> 68.7%`).
    - **Rigid non-regression & testdata drift:** held-out rigid subset (`boat`, `bus`,
      `tractor-sand`, `train`, `tuk-tuk`) meanIoU delta was `+0.0063` (`>= -0.005`; worst
      `tuk-tuk -0.0003`); `val` `blackswan` and `goat` were `+0.0000`; `BARZ_LIFTFEAT_TESTDATA`
      (`ref/live`, 3 boxes) had `0.0000 px` max corner drift on all 3 boxes.
    - **Timing (M5 Max CPU, `1024×1024×64`, `n = 40`, `BarzMirror` closed):** production
      `matches()` `p50 4.51 / p95 4.58 ms` (untouched), `matches_scored(sim > 0.80)`
      `4.96 / 5.00 ms`; `follow` 1 box `4.78/4.83 -> 5.22/5.29 ms` (`+0.45 / +0.46 ms`),
      4 fallback boxes `4.78/4.84 -> 5.22/5.28 ms` (`+0.44 / +0.44 ms`, `< 1.0 ms` limit).
      iPhone `match_ms` was not measured because the candidate missed the ship bar.
  - **Tuning ablation (8 DAVIS 2017 `train` clips: `bear`, `bmx-bumps`, `car-turn`,
    `classic-car`, `dog-agility`, `longboard`, `mallard-water`, `scooter-board`; 120 absent
    object-frames, 56 unique cross-scene pairs):**

    | variant (`min_inliers = 4` on all loose rows) | `meanIoU` (`Δ`) | `Succ@0.5` (`Δ`) | `Own / Wh` | `Abs C / O / W` (`stk`) | `XScene C / O / W` (of 56) |
    |---|---:|---:|---:|---|---|
    | `Strict (0.80 / 6 px / 6)` | `0.3354` (`+0.0000`) | `37.2%` (`+0.0 pp`) | `39.9 / 41.4%` | `65.0 / 0.0 / 65.0%` (`15/0/15`) | `6 / 0 / 6` (`10.71%`) |
    | `Anchor: sim=0.60, rel 0.10 [10..24], core-3` | `0.3891` (`+0.0537`) | `42.7%` (`+5.6 pp`) | `65.3 / 24.6%` | `81.7 / 32.5 / 49.2%` (`15/7/15`) | `38 / 37 / 6` (`67.86%`) |
    | `- baseline` | `0.3889` (`+0.0535`) | `42.7%` (`+5.6 pp`) | `65.2 / 24.6%` | `81.7 / 32.5 / 49.2%` (`15/7/15`) | `38 / 37 / 6` (`67.86%`) |
    | `- spread` | `0.3891` (`+0.0537`) | `42.7%` (`+5.6 pp`) | `65.3 / 24.6%` | `81.7 / 32.5 / 49.2%` (`15/7/15`) | `38 / 37 / 6` (`67.86%`) |
    | `- residual` | `0.4064` (`+0.0710`) | `44.8%` (`+7.7 pp`) | `72.9 / 19.9%` | `83.3 / 35.8 / 47.5%` (`15/9/15`) | `49 / 49 / 4` (`87.50%`) |
    | `+ min_mean_sim (0.68)` | `0.3891` (`+0.0537`) | `42.7%` (`+5.6 pp`) | `65.3 / 24.6%` | `81.7 / 32.5 / 49.2%` (`15/7/15`) | `38 / 37 / 6` (`67.86%`) |
    | `+ min_inlier_frac (0.15)` | `0.3829` (`+0.0475`) | `42.1%` (`+4.9 pp`) | `62.6 / 25.3%` | `81.7 / 32.5 / 49.2%` (`15/7/15`) | `34 / 33 / 6` (`60.71%`) |
    | `+ demote_to_whole (8 px)` | `0.3891` (`+0.0537`) | `42.7%` (`+5.6 pp`) | `65.2 / 24.7%` | `81.7 / 32.5 / 49.2%` (`15/7/15`) | `38 / 37 / 6` (`67.86%`) |
    | `+ scale [0.45..2.25] + rot 75°` | `0.3900` (`+0.0546`) | `42.8%` (`+5.6 pp`) | `65.8 / 24.6%` | `80.8 / 30.0 / 50.8%` (`15/8/15`) | `39 / 38 / 6` (`69.64%`) |
    | `+ min_margin (0.03)` | `0.3525` (`+0.0171`) | `39.1%` (`+1.9 pp`) | `45.5 / 37.3%` | `65.0 / 0.0 / 65.0%` (`15/0/15`) | `9 / 3 / 6` (`16.07%`) |
    | `+ min_margin (0.05)` | `0.3436` (`+0.0082`) | `38.2%` (`+1.0 pp`) | `42.0 / 39.6%` | `65.0 / 0.0 / 65.0%` (`15/0/15`) | `6 / 0 / 6` (`10.71%`) |
    | `Frozen: sim=0.80, fix 24 px, m=0.03, core-3` | `0.3474` (`+0.0120`) | `39.0%` (`+1.8 pp`) | `44.1 / 37.6%` | `65.0 / 0.0 / 65.0%` (`15/0/15`) | `6 / 0 / 6` (`10.71%`) |

    Lowering LiftFeat's cosine threshold to `0.60` floods unrelated pairs with false matches
    (`37/56` cross-scene `Own` even with core-3 guards; dropping the residual check pushes it
    to `49/56`); only the runner-up uniqueness margin (`min_margin`) and keeping `sim > 0.80`
    suppressed cross-scene `Own` on `tune`, and even that rose to `6/260` (`2.31%`) on held-out.
  - **Dataset caveat:** DAVIS 2017 consists of short film-like clips with edited framing and
    camera choreography, not a handheld phone following a user-chosen object.
  Measured at the commit adding this entry (`git log -S 'Strict LiftFeat matching stays in' -- docs/decisions.md`)
  on the M5 Max Mac, idle (`BarzMirror` closed): `python3 scripts/track/prepare_camera_eval.py
  --davis-dir DAVIS --split tune|heldout|val --out DIR`, then
  `cargo run --release -p barz-track --features litert --example camera_track_eval -- --extract
  LIFTFEAT_TFLITE DIR/SPLIT CACHE.bin`, `--tune tune_cache.bin`, and
  `--eval heldout_cache.bin --val-cache val_cache.bin --testdata LIFTFEAT_TESTDATA_DIR`.
- **2026-12-26 — `BarzCamera` immediately demotes `By::Whole` boxes to faded dashed
  `"<label> · estimated"` outlines and stops counting them as matched.**
  - **Why UI-only first (`apps/ios/BarzCamera` only, zero changes to `barz-track` or
    `apps/camera/core`):** existing data shows `By::Whole` behaves very differently on moving
    scenes vs still desks:
    - On moving DAVIS 2017 scenes, `By::Whole` rarely passes when present (`val_v2.jsonl`,
      30 clips, `3,868` present object-frames: `1,334` `By::Whole` frames at `meanIoU 0.1007`
      and `Succ@0.5 = 47/1,334 = 3.5%`, only `2.7%` of all `1,730` passing frames;
      `train_tune_lf.jsonl`, 8 clips, `580` present object-frames: `237` `By::Whole` frames at
      `meanIoU 0.1069` and `Succ@0.5 = 13/237 = 5.5%`), while firing on `70.4%` (`355/504`,
      max streak `57`) of held-out absent object-frames and `11.92%` (`31/260`) of unrelated
      cross-scene pairs.
    - On stationary small or smooth objects where only the camera moves, `By::Whole` still
      does real work: `1/3` boxes on `BARZ_LIFTFEAT_TESTDATA` (`box 2`, `67` whole-image
      inliers) and `8/42` (`19.0%`) present static frames on `sharper_photo_eval
      --track-parity` (`0.965–0.986` IoU, e.g. `o10` wall clock `3/3` at `0.972` IoU). Hiding
      `By::Whole` completely would make those stationary boxes disappear as soon as the camera
      moves.
  - **What changes and what does not:** `ContentView.swift` draws `By::Own` solid green and
    demotes `By::Whole` immediately (no multi-frame hold initially, to avoid adding state or
    delaying the signal) to a faded dashed yellow outline with a dark pill labelled
    `"<label> · estimated"` (`"estimated"` rather than `"last seen"` because `Tracker::follow`
    projects from the reference box via the whole-scene transform even on frame 1 with no
    prior `By::Own`). `EventLog.swift` and the status bar report `matched` (`By::Own`) and
    `estimated` (`By::Whole`) separately instead of counting `By::Whole` as `"found"`.
  - **Honest scope:** this does **not** detect that an object has gone and does **not** change
    how often a box is drawn (`77.6%` of held-out absent object-frames still display a box);
    it stops the app from claiming the object is confirmed (`77.6% -> 7.1%` confirmed boxes on
    held-out absent object-frames, max confirmed streak `57 -> 7`; `12.69% -> 0.77%` on
    unrelated cross-scene pairs). Tightening `By::Whole` matching (e.g. a separate higher
    `min_whole_inliers` threshold against cross-scene stray boxes, or an in-box presence
    check) stays separate and requires fresh unseen clips beyond DAVIS 2017 `trainval`.
  Verified at the commit adding this entry
  (`git log -S 'immediately demotes' -- docs/decisions.md`) via `BarzCamera --selftest-events`
  (synthetic `first-frame whole`, `own -> whole -> none -> own`, mixed multi-box, and
  empty-label cases) and `provable run ios-build`.
- **2026-12-27 — DINOv3 ViT-S+/16 runs in the same MLX encoder as S/16.** Its feed-forward
  block is the one difference: the SiLU of a gate projection times the up projection, where
  S/16 has a GELU. `use_gated_mlp` and `hidden_act` choose it together, and a configuration
  that mixes them is refused. The gate tests it on made-up weights against a plain scalar
  calculation, which tells the gate from the up projection.
  Against transformers in float32 on one 640×352 frame, the patches' least cosine is
  0.99999976 in float32 (`MLX_ENABLE_TF32=0`; largest difference 1.36e-5) and 0.99981236 in
  FP16 (mean 0.99999529; largest 0.033). One frame, so an indication and no gate: S+ has
  none of the reference data S/16 has.
  Measured on the M5 Mac by the application that uses it, on a private frame, before this
  was committed: barz has no command that reproduces it.
- **2026-12-29 — In-box gain-adjusted RGB thumbnail check for suppressing stray `By::Whole`
  boxes failed pre-registered SA-V Holdout A and was dropped.**
  - **What was tried and dropped:** keeping strict `Tracker` (`0.80 / 6 px / 6`) unchanged so
    `By::Own` stayed bit-identical, and suppressing `By::Whole` ("estimated") boxes unless
    `in_frame_frac >= 0.25` and the warped `7×7` inset RGB L1 on a `120×160×3` thumbnail
    (`58 KiB`), compensated by a per-channel median gain fitted on a `12×12` grid over a
    `3×3`-blurred thumbnail, was `<= 0.20` (no extra whole-frame inlier or spread gate).
    Its exploratory part-1 harness was not kept after the candidate failed.
  - **Pre-registered Holdout A split and results:** Meta SA-V `val` (`sav_val.tar`, SHA-256
    `81b83d9a24aec921e39e532e933a86496d12c001ebb733591c9f29a3f205a83b`, CC BY 4.0, local
    only outside Git/Nix/cache) split deterministically by video ID
    (`barz-sav-val-split-v1`, SHA-256) into Holdout A (`77` videos: `28` landscape, `49`
    portrait, `140` objects, `7,714` frames at `6 fps`, `10,418` present / `4,236` absent /
    `0` missing / `73` tiny unannotated) and Holdout B (`78` videos, kept sealed until the
    revised candidate below was frozen). Video-level 95% bootstrap CIs on Holdout A:

    | Policy | `WGood` (`IoU>=0.5`, 57 clips) | Present `By::Whole` `IoU<0.5` drawn | Absent `By::Whole` (72 clips) | In-frame absent (67 clips) | Out-frame absent (31 clips) | Cross-scene Any (385 pairs, `Own=2`) | Static `Succ@0.5` (34 clips) | Occlusion paired loss (of 55 base-rec) |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Baseline (`0.80/6/6`) | `1036/1036` (`100.0%`) | `6626/6626` (`100.0%`) | `3433/4236` (`81.0%` `[73.9, 86.9]`) | `2815/2815` (`100.0%`) | `618/618` (`100.0%`) | `81/385` (`21.0%` `[16.4, 26.2]`, `W=79`) | `38.75%` | `0/55` (`med 3.0`) |
    | Trivial `in_frame >= 0.25` | `1036/1036` (`100.0%`) | `6271/6626` (`94.6%`) | `2815/4236` (`66.5%` `[57.0, 74.2]`) | `2815/2815` (`100.0%`) | `0/618` (`0.0%`) | `77/385` (`20.0%` `[15.3, 25.2]`, `W=75`) | `38.75%` | `0/55` (`med 3.0`) |
    | Trivial `Gate-only` (`inl>=16, spr>=0.25`) | `897/1036` (`86.6%` `[73.5, 96.1]`) | `4235/6626` (`63.9%`) | `1802/4236` (`42.5%` `[26.8, 61.4]`) | `1447/2815` (`51.4%` `[31.1, 73.2]`) | `355/618` (`57.4%`) | `2/385` (`0.5%` `[0.0, 1.3]`, `W=0`) | `37.05%` | `9/55` (`med 2.0`) |
    | Dropped candidate (`6/0.0/0.25/gain<=0.20`) | `924/1036` (`89.2%` `[80.2, 96.0]`) | `3872/6626` (`58.4%`) | `1662/4236` (`39.2%` `[29.4, 47.9]`) | `1662/2815` (`59.0%` `[48.0, 69.4]`) | `0/618` (`0.0%`) | `37/385` (`9.6%` `[6.5, 13.0]`, `W=35`) | `36.75%` | `4/55` (`med 3.0`) |

    Failed three pre-registered marks: combined absent `39.24%` (limit `<= 25%`), in-frame
    absent `59.04%` (lost to `Gate-only` `51.40%`), and cross-scene `37/385` (limit `<= 7`).
    Static `Succ@0.5` sat on the exact `-2.00 pp` limit (`36.75%` vs `38.75%`). On handheld
    video, baseline `By::Whole` was right on only `1,036 / 11,095` (`9.3%`) of frames where it
    was drawn; diagnosis on Holdout A showed `56.8%` (`3,761 / 6,626`) of wrong-while-present
    `By::Whole` frames had a background-aligned `T_cam` (`bg_l1 <= 0.15`, i.e., independent
    object motion or deformation), while `61.5%` (`637 / 1,036`) of correct `By::Whole` boxes
    came from smooth/small objects that never received a `By::Own`.
  - **`BARZ_LIFTFEAT_TESTDATA` `box 2` correction:** visual inspection of `ref_input.f32` and
    `live_input.f32` showed they are St. Peter's Square photographed on two different days
    (sunny summer vs. overcast winter), and `box 2` (`0..60, 400..470`) is a tourist standing
    on the pavement in `ref` who is **absent** in `live`, where `T_cam(box 2)` lands on empty
    cobblestones. Treating `box 2` as a must-keep in part 1 was an error that also steered
    earlier `0.80`-era choices. `Tracker::follow` / `tests/liftfeat.rs` stay bit-identical to
    `track.py`, while `ImageTracker` below drops `box 2`.
- **2026-12-29 — Frozen frame-0 LiftFeat dense matching is not a moving-object tracker, but
  replaces `By::Whole` in `ImageTracker` (`By::Dense`, validated on SA-V Holdout B).**
  - **Moving-object ceiling (Holdout A):** evaluating frozen frame-0 dense templates hit the
    pre-set stop rule for moving objects. Even an unconstrained no-gate oracle ceiling reached
    only `26.60%` `Succ@0.5` (`+3.34 pp` over baseline `23.26%`, recovering only
    `493 / 3,761 = 13.1%` of moved `WBad` frames; `presence_eval --moving-oracle` reproduces
    the unconstrained `DescCentered full` oracle ceiling). A moving-object tracker requires a
    stronger model (a separate project and the user's decision; tracked in `docs/status.md`).
  - **Replacement shipped in `barz_track::dense` and `ImageTracker`:**
    - `Tracker::follow` stays bit-identical to `track.py` (`By::Own` and `By::Whole`).
    - `ImageTracker::follow` keeps `By::Own` bit-identical (confirmed), drops `By::Whole`
      completely (never emitted; a time-limited `By::Whole` added `< 2 pp` at `< 20%`
      precision), and matches non-`Own` boxes via **`DescCentered` full-frame**
      (`barz_track::dense::DenseTemplate`: per-frame spatial mean subtraction across the
      `60×80×64` unit descriptor grid, L2-renormalized per cell; coarse stride-2 `40×30` scan,
      `5×5` stride-1 fine scan, 3-step bilinear sub-pixel refinement; gate `peak >= 0.65`,
      `PSR >= 2.5`, `margin >= 0.16`), emitting `By::Dense` (`"dense"`, `agreed = 0`, drawn as
      `"estimated"`) on pass and `None` (`"found": false`) otherwise.
    - When whole-image `T_cam` is valid with scale in `[0.4, 2.5]`, template offsets and output
      box corners are warped by `T_cam`'s linear part; when `T_cam` is invalid (absent or scale
      outside `[0.4, 2.5]`), the template is searched unwarped at scale `1.0` across the full
      frame and keeps frame-0 box dimensions.
    - **Why `DescCentered full` (`0.65 / 2.5 / 0.16`) was chosen before opening Holdout B:**
      best 2-fold video out-of-fold recall on A (`99.3%` of baseline vs. `DescRaw local±16`
      `89.1%` and `DescCentered local±16` `95.3%`; `DescBgWhitened` added background stats for
      no OOF gain and was dropped), `0` dense-only cross-scene locks on A (`2/385` vs.
      `DescRaw local`'s `3/385` right on the `<= 1%` limit), wider absent headroom on A
      (`7.29%` vs. `DescCentered local`'s `9.92%`, with 2-fold OOF `11.45%` near the `12%`
      limit), full-frame search needing no valid `T_cam` to locate the object, and `3-box` Mac
      CPU p95 under `1.5 ms`.
  - **Pre-registered Holdout B verdict — OVERALL VERDICT: PASS (single run on 78 unseen SA-V
    `val` videos: `26` landscape, `52` portrait, `153` objects, `8,403` frames, `12,565`
    present / `4,306` absent / `0` missing / `76` tiny unannotated; spent Holdout A beside it):**

    | Mark | Limit | Holdout A (spent, 77 videos) | **Holdout B (unseen, 78 videos)** |
    |---|---|---|---|
    | 1. `By::Own` bit-identical | `true` | `true` (PASS) | **`true` (PASS)** |
    | 2. Absent any-box | `<= 12.0%` | `309/4236` (`7.29%` `[3.35, 13.09]`, base `83.95%`) | **`483/4306` (`11.22%` `[5.29, 18.03]`, base `88.02%`; Own `213`, Dense `270`) (PASS)** |
    | 3. Cross-scene any-box | `<= 1.0%` | `2/385` (`0.52%` `[0.00, 1.30]`, `Own=2, Dense=0`) | **`3/390` (`0.77%` `[0.00, 1.79]`, base `15.13%`; `Own=2, Dense=1`) (PASS)** |
    | 4. Correct (`IoU>=0.5`) vs base | `>= 80.0%` | `93.5%` clip (`21.74/23.26%`), `95.0%` raw (`2204/2321`) | **`99.8%` clip (`23.26/23.32%`), `95.0%` raw (`3002/3159`) (PASS)** |
    | 5. Wrong boxes/min cut | `>= 70.0%` | `92.5` vs `518.5/min` (`-82.2%`) | **`111.3` vs `549.3/min` (`-79.7%`) (PASS)** |
    | 6. Static stratum vs base | `>= 80.0%` | `35.45/38.75%` (`91.5%`, 34 clips) | **`37.98/39.50%` (`96.2%`, 33 clips) (PASS)** |
    | 7. CC0 & testdata | `>= 7/8`, `0/1 Own`, `2 off`, dense `<= 2 px` | `CC0 8/8`, `0/1` `0.000 px`, `2` off, dense `1.03/1.58 px` | **`CC0 8/8` (`Succ@0.5 100%`, `SynthAbs 24/84` vs `82/84`), `0/1` `0.000 px`, `2` off, dense `1.03/1.58 px` (PASS)** |
    | 8. Added 3-box CPU (Mac) | `<= 1.5 ms` p95 | `p50 1.105 / p95 1.346 / max 1.492 ms` | **`p50 0.840 / p95 1.019 / max 1.058 ms` (PASS)** |

    Un-gated reports on Holdout B: moving stratum (`45` clips) `12.47%` vs. baseline `11.45%`
    (`+1.02 pp`); CC0 photometric stress (`clean`, `gain 0.60/1.60`, `wb warm/cool`,
    `gamma 0.70/1.40` on all 14 scenes, CPU LiftFeat): **`14/14` kept across all 7 conditions
    (`98/98`, including `1/1` non-`Own`)**. Library parity check against the frozen evaluation
    path: `0` presence/`By`/score mismatches across all `16,947` Holdout B records and `765`
    cross-scene boxes (`max_rect_diff = 0.000e0`, `max_score_diff = 0.000e0`), and `0`
    mismatches across all `14,727` Holdout A records and `700` cross-scene boxes (`0.000e0` on
    `14,724/14,727`; `3` records with `T_cam` scale `2.64–2.94 > 2.5` differed by `6.44–7.61 px`
    because the library fixes an out-of-range placement fallback so the output box stays
    unwarped at scale `1.0`).
  - **Limits and trade-offs (stated plainly):**
    1. Mark 2 passed at `11.22%` against the `12.0%` limit with a wide video-level 95% CI
       (`[5.29%, 18.03%]`).
    2. Quick recovery after short occlusion (`1..=24` absent frames, delay `0..=4` visible
       frames) fell from `44/277` (`med 2.0, p95 21.0`) to **`25/277`** (`med 5.0, p95 28.0`,
       `21` paired losses; Holdout A: `55 -> 42/299`, `20` paired losses).
    3. About half of accepted dense boxes are wrong (`50.6%` precision on B: `1,040` good,
       `746` bad, `270` absent; `47.3%` on A), which is why `By::Dense` is drawn as
       `"estimated"` and never counted as confirmed.
    4. **Phone CPU cost is unmeasured** (Mac M5 Max 3-box p95 is `1.019 ms`; measure on iPhone
       before relying on the latency budget).
    5. **Both SA-V `val` holdouts (A and B) are now spent**; any future tracking evaluation
       requires fresh videos.
  Measured at the commit adding this entry (`git log -S 'validated on SA-V Holdout B' --
  docs/decisions.md`) on the M5 Max Mac:
  `presence_eval --prepare-sav <sav_val> <prepared> --holdout B --allow-holdout-b`,
  `presence_eval --extract <liftfeat_480x640.tflite> <prepared> <holdout_b.bin>`,
  `presence_eval --eval-b <holdout_b.bin> --static-cache <static_r2.bin> --testdata
  <liftfeat-litert> --photo-stress <liftfeat_480x640.tflite> <sharper-photo-manifest.json>
  <sharper-photo-dir>`, and `presence_eval --moving-oracle <holdout_a.bin>`
  (built with `cargo build --release -p barz-track --features litert --example presence_eval`).
- **2027-01-02 — Native macOS MLX LiftFeat (`barz_track::liftfeat::mlx`, `.#liftfeat-mlx`)
  beats LiteRT GPU FP32 on Mac without linking LiteRT; default to `LiftFeatDtype::Float32`.**
  - **Provenance:** reuses the already-pinned source in `models/sources/liftfeat.nix`
    (`lyp-deeplearning/LiftFeat` commit `ec73fa69b1b5a32d0153ef883c9613a9de1eaa5c`,
    `weights/LiftFeat.pth` SHA-256
    `0da33b2216bde964989f3d13e9b9c9cbdd65c98fb05fb4d4771b7d2f3a807c8b`; its `README.md` states
    Apache-2.0 with no separate `LICENSE` file and is copied into the output).
    `models/converters/liftfeat/export_safetensors.py` (`models/converters/liftfeat/mlx.nix`,
    built as `.#liftfeat-mlx`, marked uncompressed in `provable.binaryCache.uncompressed`)
    exports the 155 active FP32 inference tensors (dropping unused `fine_matcher.*` and
    `*.num_batches_tracked`) to `liftfeat.safetensors` (`4.3 MiB`, SHA-256
    `9e367fda0d677121a9dca5165c1460c8f33ff51fa2a5deed986065ee7c7972c5`).
  - **Architecture & portability:** `barz_track::liftfeat` is now always compiled, with
    `LiftFeat::load_mlx` / `ImageTracker::load_mlx` behind `feature = "mlx"` (macOS) and
    `LiftFeat::load` / `ImageTracker::load` preserved behind `feature = "litert"`.
    `cargo build --release -p barz-track --features mlx` has zero `barz-litert` / `barz-infer`
    dependencies. `LiftFeatMlx` folds all Conv2d+BatchNorm2d pairs and the 4-layer
    activationless linear `NormalEncoder` in FP64 at load time, zero-pads the 24-channel
    backbone stages (`conv1a`, `conv1b`, `conv2a`, `conv2b`, `conv3a`) to 32 channels (exact
    zero padding, ~1 ms speedup by hitting MLX's simdgroup implicit-GEMM conv kernel instead
    of the unaligned fallback), and uses gated Metal custom kernels (`conv1a_relu`,
    `max_pool2x2`, `bilinear_2x`, `up_dc_lrelu`, `dep_c_l2_unshuffle`, `kp_softmax_shuffle`)
    with a verified portable MLX fallback (`LiftFeatMlx::load_portable`) for CPU and future
    non-Metal MLX targets (ROCm). `pooled_heatmap` / `run_for_mirror(..., true, false)` skips
    the descriptor head, depth head, and `FeatureBooster`.
  - **Numerical parity against PyTorch (`BARZ_LIFTFEAT_TESTDATA`, `ref` and `live`):**
    - **`Float32` with `MLX_ENABLE_TF32=0`:** `ref desc max_abs = 7.20e-6 (cos = 1.00000000)`,
      `ref heat max_abs = 1.70e-5 (cos = 1.00000000)`, `live desc = 3.60e-6`,
      `live heat = 1.16e-5`, `279/279` mutual matches, `0.000 px` error on boxes 0 & 1.
    - **`Float32` with default M5 TF32:** `ref desc max_abs = 1.19e-3 (cos = 0.99999775)`,
      `ref heat max_abs = 1.70e-5 (cos = 1.00000000)`, `live desc = 1.39e-3`,
      `live heat = 1.16e-5`, `279/279` mutual matches, `0.000 px` error on boxes 0 & 1,
      absent box 2 dropped by `ImageTracker::load_mlx`.
    - **`Float16` (convs/linears FP16; `InstanceNorm2d`, softmax, L2 norms, and AFT softmax +
      accumulation FP32):** `ref desc max_abs = 8.26e-4 (cos = 0.99999931)`,
      `ref heat max_abs = 8.94e-3 (cos = 0.99999243)` (14× tighter than LiteRT Metal FP16's
      `0.13`), `live desc = 2.14e-3`, `live heat = 8.40e-3`, `278/279` mutual matches, boxes
      0 & 1 within `1.50 / 0.63 px`, absent box 2 dropped.
    - **Portable MLX vs Metal kernels (real weights, GPU FP32):** matches within `< 5e-4`
      descriptors and `< 5e-5` heatmap (and `< 1e-4` on synthetic tensors).
  - **Side-by-side warm `640 × 480` latency on M5 Max Mac (`n = 30`, including host readback,
    run back-to-back under shared background GPU activity which raised `p95` equally across
    backends):**
    - **MLX GPU FP32:** load `6.8 ms`, `forward_rgb+readback min 4.29 / p50 4.75 / p95 12.88 ms`,
      `features_with_grid min 5.13 / p50 5.57 / p95 16.30 ms`,
      `pooled_heatmap min 2.58 / p50 2.77 / p95 6.98 ms`, active `4.4 MiB`, peak `263.5 MiB`.
    - **MLX GPU FP16:** load `13.5 ms`, `forward_rgb+readback min 4.57 / p50 5.11 / p95 13.40 ms`,
      `features_with_grid min 5.47 / p50 7.16 / p95 16.33 ms`,
      `pooled_heatmap min 2.69 / p50 3.25 / p95 10.66 ms`, active `2.4 MiB`, peak `151.6 MiB`.
    - **LiteRT GPU FP32:** load `117.8 ms`, `net_run min 4.27 / p50 4.82 / p95 13.80 ms`,
      `features_with_grid min 5.77 / p50 6.40 / p95 21.23 ms`,
      `pooled_heatmap min 5.80 / p50 6.41 / p95 14.33 ms`, Metal residency set `12 MiB`.
    - **LiteRT CPU FP32:** load `11.4 ms`, `net_run p50 51.47 ms`, `features_with_grid p50 58.46 ms`,
      `pooled_heatmap p50 55.07 ms`.
    - **Recommendation:** use `LiftFeatDtype::Float32` by default on Mac MLX—it is both faster
      and more accurate than `Float16` here (`5.57 ms` vs `7.16 ms` `features_with_grid`,
      `0.000 px` vs `1.50 px` box error) and beats LiteRT GPU FP32 (`6.40 ms`, `pooled_heatmap`
      `2.77 ms` vs `6.41 ms`, load `6.8 ms` vs `117.8 ms`). `LiftFeatDtype::Float16` remains
      available when cutting peak MLX memory (`151.6 MiB` vs `263.5 MiB`) matters.
  - **What was tried and dropped:** whole-graph `Function::compile(..., shapeless = true)` alone
    peaked at `474–720 MiB` (`10.29 ms` FP32) because `take`-based pooling/upsampling allocated
    full `480 × 640` copies and `shapeless = true` rejects `Slice` and `CustomKernel`.
    Replacing those hotspots with small compiled `bias_relu` / `bias_lrelu` epilogues,
    32-channel backbone padding, and 6 gated Metal kernels cut FP32 latency by more than `2×`
    while keeping `barz-mlx` untouched.
  Measured at `54fba85` on the M5 Max Mac (same tensor payload, before metadata ordering was fixed):
  `BARZ_LIFTFEAT_MLX=$(nix build --no-link --print-out-paths .#liftfeat-mlx)
  BARZ_LIFTFEAT_TESTDATA=$(nix build --no-link --print-out-paths .#liftfeat-litert)
  cargo nextest run -p barz-track --features litert,mlx --test liftfeat_mlx --no-capture`
  (and with `MLX_ENABLE_TF32=0`) and
  `cargo run --release -p barz-track --features litert,mlx --example liftfeat_mlx_bench`.
- **2026-12-29 — SAM 3 image detector on Barz MLX (`barz_track::sam3`) matches Hugging Face
  `transformers` `Sam3Model` (`5.22.1`) without changing `barz-mlx`.** Implemented in
  `barz-track` (gated behind the opt-in `mlx` feature on macOS, pure-Rust config/tokenizer/
  preprocess/postprocess everywhere) from Apache-2.0 Hugging Face `transformers 5.22.1`
  (`modeling_sam3.py`, `modeling_clip.py`, `image_processing_sam3.py`; nothing copied from
  Meta's repo). Reuses existing `barz-mlx` primitives only (`conv2d`, `conv_transpose2d`,
  `attention`, `layer_norm`, `erf`, `log1p`, `sign`; `encode_boxes_sine` and exact
  `inverse_sigmoid` run on the 800-float `[1, 200, 4]` box tensor per decoder layer on CPU).
  Weights for Meta's `facebook/sam3` (revision `3c879f39826c281e95690f02c7821c4de09afae7`,
  SAM License) are gated and stay strictly local—never in Git, Nix, or `provable.builds`;
  the default tests in `crates/barz-track/tests/sam3.rs` use synthetic weights only.
  - **Synthetic PyTorch parity (`transformers 5.22.1`, float32, `MLX_ENABLE_TF32=0`):** on
    both divisible-window `gelu` PyTorch-layout and padded-window `quick_gelu`
    `detector_model.` MLX-layout fixtures, `preprocess` matches `F.interpolate(...,
    mode="bilinear", align_corners=False)` within `1.31e-6`, and every output tensor
    (`pred_logits`, `presence_logit`, `pred_boxes`, `pred_masks`, `semantic_seg`, and
    bilinear mask resize) matches PyTorch within `1.23e-6` max abs (`cos = 1.00000000`) on
    both MLX CPU and Metal GPU.
  - **Real checkpoint parity and warm Metal GPU timing (`examples/sam3_check.rs`,
    `facebook/sam3` `3c879f39826c281e95690f02c7821c4de09afae7`, scikit-image CC0 `coffee.png`
    `600×400`, prompts `"coffee cup"`, `"saucer"`, absent `"chandelier"`, single warm reading
    on M5 Max):**
    - `ClipTokenizer` matches Hugging Face `CLIPTokenizer` identically on all three prompts
      (honoring `tokenizer_config.json`'s `pad_token = "<|endoftext|>"` over `config.json`'s
      `pad_token_id = 1`).
    - **Float32 (`--no-tf32`):** load `112.9 ms` (`3,209.5 MiB` active, `8,042.2 MiB` peak),
      `encode_image` `702.6 ms`, `encode_text` `7.7–15.0 ms`, `segment_raw` `173.0–192.6 ms`.
      Against PyTorch CPU float32: `presence_logit` abs error `6.68e-6–9.78e-6`,
      `pred_logits` max `1.88e-4–4.67e-4` (`cos = 1.0000000`), `pred_boxes` max
      `6.21e-5–2.97e-4`, `pred_masks` and `semantic_seg` `cos = 1.0000000`. Detections:
      `"coffee cup"` `1` (`0.9326`), `"saucer"` `1` (`0.9867`), `"chandelier"` `0`
      (`presence = 0.0003`).
    - **Float16:** load `115.0 ms` (`1,606.0 MiB` active, `4,085.7 MiB` peak), `encode_image`
      `261.0 ms`, `encode_text` `5.7–7.0 ms`, `segment_raw` `76.0–87.5 ms`. Detections match
      Float32 closely (`"coffee cup"` `0.9324`, box within `0.1 px`, mask `38,294` vs.
      `38,291 px`; `"saucer"` `0.9866`, mask `54,597` vs. `54,596 px`; `"chandelier"` `0`,
      `presence = 0.0003`; logits `cos = 0.99978–1.00000`, masks `cos = 0.9974–0.9999`).
    - **BFloat16:** load `113.1 ms` (`1,606.0 MiB` active, `4,085.7 MiB` peak), `encode_image`
      `255.8 ms`, `encode_text` `3.0–4.5 ms`, `segment_raw` `77.5–96.0 ms`. Same detections
      (`"coffee cup"` `0.9336`, box within `1.0 px`, mask `38,300 px`; `"saucer"` `0.9865`,
      mask `54,593 px`; `"chandelier"` `0`, `presence = 0.0003`; logits
      `cos = 0.9969–0.9998`, masks `cos = 0.9893–0.9933`).
  Generate the local reference with `python3 nix/testdata/hf_sam3_reference.py
  <facebook-sam3> <coffee.png> <pytorch-ref.safetensors>` using transformers 5.22.1.
  Measured at `04b665a` on the M5 Max Mac: `cargo run --release -p barz-track --features mlx
  --example sam3_check -- --model <facebook-sam3> --image <coffee.png> --ref
  <pytorch-ref.safetensors> --dtype f32|bf16|f16 --device gpu --warmup --prompt "coffee cup"
  --prompt "saucer" --prompt "chandelier"` (with `--no-tf32` for `f32`).

## Correctness and references

- **2026-12-16 — Correctness is measured against transformers, stored first, live later.**
  The stored reference makes every check cheap; the live backend answers questions on
  demand.
- **2026-12-17 — The transformers backend is a worker process driven over a pipe, not
  PyO3.** barz links no Python, the float32 weights (20 GB for E2B) stay out of barz's
  memory, and nothing is needed to compile it.
- **2026-12-17 — A model's stages list only what it can show.** Google's bundle's int8
  cache is scaled inside the model, so Gemma 4 on LiteRT offers its embeddings alone there.
  In lockstep with transformers over the chat text, its embeddings are 0.51 from the
  original's (barz's conversion: 0.12, its int4 tables) and its per-layer embeddings 0.95:
  those are stored unscaled, about 1/18 of barz's size, and at a cosine of 0.86–0.91 from
  barz's; its token embeddings are at 0.88–0.91. Its tables, not only its rounding, differ.
  Measured at `cb5757e` on the M5 Mac: `provable run tests.barz-gen.gemma4_transformers`.
- **2026-12-20 — A reference for each source the tests measure from.** A conversion is
  judged against the weights it was made from, and models against each other by their
  perplexity on the texts. The quantization-aware trained weights have their own
  (`BARZ_GEMMA4_QAT_REFERENCE_TESTDATA`); the two tokenizers split the reference texts
  alike. Against the published model's, the trained weights in float32 are top-1 0.854 and
  mean KL 0.224 from it: another model, and on these texts a better one, a perplexity of 8.5
  where the published model's is 25.3 (tuned for chat, it finds plain prose hard, at 57 to
  82). A perplexity ratio well below 1 says another model, not a closer copy.
  Measured at `6ae1d4b` on the M5 Mac: `provable run tests-gpu.barz-gen.gemma4_mlx`.
- **2026-12-20 — Prefill and decode are measured apart, at cuts through every text.** Each
  text is prefilled to four cuts (the long one's last two past the window of 512) and the
  token there decoded; the distribution is set against the reference and against the same
  model's after decoding every token one at a time, over the whole vocabulary. The one
  prefilled tail measured before could not tell a prefilled cache that differs from the
  decoded one from rounding, and covered one cut of one text. barz's LiteRT bundle, CPU and
  GPU: no difference at all (its float32 cache, and XNNPACK's consistent arithmetic on the
  CPU, make them one computation), so its tests demand that. MLX in float32: mean KL
  0.000003, largest 0.00003. MLX in 16-bit floats, where a batch of rows and one row run
  other kernels: every top token the same; mean KL 0.0032 and largest 0.031 with the
  published weights rounded to 4 bits, 0.0005 and 0.0022 with the trained ones.
  Measured at the commit adding this entry (`git log -S 'measured apart, at cuts' --
  docs/decisions.md`) on the M5 Mac: `provable run tests.barz-gen.gemma4_reference`,
  `provable run tests-gpu.barz-gen.gemma4_reference`, `provable run
  tests-gpu.barz-gen.gemma4_mlx`.

- **2026-12-20 — A reference at depth: a long agent conversation, run as an agent runs it.**
  The reference texts stopped at 982 tokens, and a model was said to fall apart further in;
  no test could tell. Fifteen turns with 14 tool calls whose results are barz's own documents
  and sources, 25,917 tokens; transformers in float32 in chunks of 1,024 through its own
  cache (chunked against whole over the first 2,048 tokens: 4.7e-4 at most, in
  log-probability; 201 s on the M5's CPU). Measured over the 1,413 positions the model
  writes, by depth, and at each call. Nothing falls apart: top-1 by depth (0-1k, 1-4k,
  4-16k, 16-26k) on MLX in float32 1.000, 1.000, 1.000, 0.998, every call the reference's;
  the trained weights at 4 bits 0.895, 0.925, 0.885, 0.893 (mean KL at most 0.157), 13 calls
  opened and 9 made token for token as the reference makes them; the published weights at
  4 bits on MLX 0.895, 0.821, 0.832, 0.839 (0.532), 11 and 6; barz's bundle on LiteRT's CPU
  0.842, 0.811, 0.827, 0.833 (0.549), 12 and 6, and on its GPU 0.895, 0.792, 0.827, 0.826
  (0.575), 12 and 7. A call missed is missed at any depth, from the first turn on, not after
  the fifth. Run on LiteRT's CPU, the conversation takes 353 s.
  Measured at the commit adding this entry (`git log -S 'run as an agent runs it' --
  docs/decisions.md`) on the M5 Mac: `provable run tests.barz-gen.gemma4_long` and
  `provable run tests-gpu.barz-gen.gemma4_long`.
- **2026-12-21 — The long conversation's text changed by a sentence, and was measured again.**
  barz's history was rewritten before it was published: a build folder committed by mistake
  taken out, and docs/design.md's first paragraph shortened, which the conversation quotes.
  What was measured before this entry was measured on the text as it was, at commits whose
  ids here are the published ones; run there now, the long conversation can differ a little
  from what its entry says. On the new text (25,852 tokens, the same 1,413 positions and 14
  calls), top-1 by depth, the largest mean KL, calls opened and made the same: MLX in float32
  1.000, 1.000, 0.998, 1.000 (under 0.0001), 14 and 14; the trained weights at 4 bits 0.895,
  0.925, 0.882, 0.899 (0.155), 13 and 8; the published weights at 4 bits on MLX 0.895, 0.821,
  0.824, 0.845 (0.476), 11 and 6; barz's bundle on LiteRT's CPU 0.842, 0.802, 0.821, 0.843
  (0.496), 12 and 6, and on its GPU 0.895, 0.802, 0.826, 0.836 (0.513), 12 and 5. No bound
  moved. The reference's own check did: chunked against whole was held to 1e-3 over the whole
  vocabulary, and one token of probability 3e-16 differed by 1.01e-3. It is held to the same
  over the 64 tokens the reference keeps (6.1e-4 here), and to a KL of 1e-5 over all (1.2e-6).
  Measured at the commit adding this entry (`git log -S 'changed by a sentence' --
  docs/decisions.md`) on the M5 Mac: `provable run tests-gpu.barz-gen.gemma4_long -- bash -c
  '"$TEST"/target/debug/deps/gemma4_long-* --nocapture --test-threads=1 gpu'`, and
  `tests.barz-gen.gemma4_long` with `--skip gpu`.
- **2026-12-21 — A model too large for float32 whole is referenced one decoder layer at a
  time.** Qwen4 in float32 is 227 GB. `nix/testdata/hf_qwen4_reference.py` runs
  transformers' own modules (5.27.1) a layer at a time over every text: each layer is made
  on the meta device, given its weights widened from the files, run, and freed. Of the
  n-gram table, only the rows the texts look up are read. The script first checks that the
  checkpoint's hashing constants are what transformers computes. It keeps the distributions,
  as for Gemma 4, and the streams after every layer for 16 tokens. It takes 101 s. The
  model's perplexity per text: chat 5.48, prose 5.83, rust 1.53, french 2.90, japanese 6.72,
  arithmetic 1.81, long 4.02.
  Measured at the commit adding this entry (`git log -S 'one decoder layer at a time' --
  docs/decisions.md`) on the M5 Mac: `provable run tests-gpu.barz-gen.qwen4_mlx`, which
  builds it as `BARZ_QWEN4_REFERENCE_TESTDATA` (`nix/testdata/qwen4-reference.nix`).

## MLX

- **2026-12-19 — MLX on the M5, for Gemma 4 E2B: faster at 4 bits, slower at 8.** `mlx_lm`
  0.32 with mlx-community's conversions, the same prompt, 300 tokens, the machine idle: 220
  tokens a second at 4 bits (2.7 GB at its peak) and 153 at 8 (5.0 GB); barz on LiteRT, 169
  to 173 with its bundle of mixed 4 and 8 bits. So on this model MLX's lead is 1.3 times at
  most, and is the weights' width as much as the runtime. Qwen4 is not measured: no
  released `mlx_lm` has its architecture (a pull request does).
  Measured at `78e93de` on the M5 Mac, idle; the `mlx_lm` invocation unknown.
- **2026-12-19 — MLX is built in Nix, its shaders by the machine's Xcode in a derivation
  that checks which.** nixpkgs builds MLX without the GPU, there being no `metal` compiler
  outside Xcode. Tried first: MLX's own option to compile kernels when first used
  (`MLX_METAL_JIT`), but a dozen kernels are compiled ahead even then. Then Apple's compiled
  kernels, pinned, as LiteRT's Metal accelerator is Google's: it works, and barz could then
  not change a kernel. So the kernels are compiled here, in the one derivation built outside
  the sandbox (`__noChroot`; the Mac's Nix has `sandbox = relaxed`), which first compares
  Xcode's and `metal`'s versions with the recipe's (Xcode 27.3), since Nix cannot hash an
  Xcode. Its output is cached and rooted like any other. The 53 kernel sources the library's
  build makes without Xcode are byte for byte those Xcode makes. barz wraps mlx-c itself
  and does not take the `mlx-rs` crate, whose build script builds an MLX of its own.
  Measured at `38b8715` on the M5 Mac; command unknown.
- **2026-12-19 — Gemma 4 on MLX is written in barz, not measured through `mlx-lm`.**
  `mlx-lm`'s loop is Python's, so its speed says what MLX's kernels can do and nothing of
  barz driving them. The decoder is about 500 lines of Rust over a wrapper of some 30 of
  MLX's functions, and was the float reference on its first run. Its tests are GPU tests
  (MLX's CPU would take minutes), macOS only; MLX is in barz-gen's default features and
  compiles to nothing elsewhere. In float32 it is the float reference: over the reference
  texts' 3,090 positions its most likely token is the reference's at every one and the mean
  KL is 0.0000 (`tests/gemma4_mlx.rs`), prefilled or decoded, past the sliding window or
  not. Rounded by MLX to 4 bits it is about as far from the reference as barz's 4-bit
  bundle on LiteRT (top-1 0.747 against 0.755, mean KL 0.606 against 0.595), and further in
  perplexity (1.16 against 1.02): rounded after training, not trained to be.
  Measured at `bb6056f` on the M5 Mac: `provable run tests-gpu.barz-gen.gemma4_mlx`.
- **2026-12-20 — Its speed**, on the M5's GPU, the machine idle, beside the bundle on LiteRT
  in the same hour (`examples/gemma4_mlx_bench.rs`, `gemma4_bench.rs`):

  | | LiteRT, 4 and 8 bits | MLX, 4 bits | MLX, 8 bits | MLX, 16-bit floats |
  |---|---|---|---|---|
  | loading | 2.9 s | 0.13 s | 0.6 s | 0.4 s |
  | 21-token prompt, first token | 26 ms | 12 ms | 13 ms | 16 ms |
  | 948-token prompt, first token | 125 ms | 37 ms | 40 ms | 41 ms |
  | decoding, tokens a second | 170 | 188 | 142 | 93 |
  | a session's generation, greedy | | 218 | | |
  | the same, sampled (top 64, 0.95) | | 212 | | |
  | memory, at its peak | 3.0 GB | 3.9 GB | 11.6 GB | 10.2 GB |

  (LiteRT's loading and memory include its vision models. The 4 bits are the model `mlx-lm`
  converts once, in Nix, `packages.gemma-4-e2b-it-mlx-4bit`, read as it is; the other two
  are the published floats read whole and, for 8 bits, rounded at each load, which is their
  memory. Rounded at each load the 4 bits peaked at 9.3 GB.)

  A prompt is read three times as fast: MLX computes only what is asked for, and a prefill
  asks for keys and values, which only the first 15 of the 35 layers make. Decoding with
  the logits read back for every token (`CausalLm::decode`) is 10% faster than LiteRT's.
  What got it there from 171: the activations' runs of small operations compiled into one
  kernel each (`barz_mlx::Function`), to 196; then 8 back for the last step, the logits,
  done in 32-bit floats, since in 16 the likeliest tokens tie (logits of this size are an
  eighth apart) and which is "the largest" is the reader's accident. Wiring MLX's memory
  changed nothing on a machine with memory to spare.
  Measured at `beb775f` on the M5 Mac, idle, LiteRT and MLX in the same hour: `cargo run --release -p barz-gen --example gemma4_mlx_bench -- HF_DIR stored|float32|q8|q4` (the 4 bits: `$(nix build --no-link --print-out-paths .#gemma-4-e2b-it-mlx-4bit) stored`) and `cargo run --release -p barz-gen --example gemma4_bench -- BUNDLE_DIR gpu IMAGE.png`.
- **2026-12-20 — Tokens chosen where the logits are** (`CausalLm::decode_choosing`), on the
  GPU for Gemma 4 on MLX, the decoder started on the chosen token before it is read back:
  218 tokens a second greedy and 212 sampled, against 182 and 183 with the same model's
  tokens chosen from its logits, and level with `mlx-lm`'s 220 on the same kernels. The
  generations are the same tokens, greedy and sampled from a seed, free and under every kind
  of mask (`tests/gemma4_mlx.rs`). One order matters: the choice is started on the GPU by
  itself before the decoder ahead is; started together, the token came back only once much
  of the next decoder had been handed over, and the gain was 196, not 218.
  Measured at `7d33d0f` on the M5 Mac, idle: `cargo run --release -p barz-gen --example gemma4_mlx_bench -- $(nix build --no-link --print-out-paths .#gemma-4-e2b-it-mlx-4bit) stored`; the same tokens: `provable run tests-gpu.barz-gen.gemma4_mlx`.
- **2026-12-20 — Gemma 4's cache on MLX in buffers grown 256 positions at a time, written in
  place**, as `mlx-lm`'s is, not joined to each token's keys. It was thought to be what made
  decoding after a 950-token prompt a tenth slower (175 against 188 tokens a second); it was
  not: the same before and after, measured in turn. Copying the cache a token is some 18 MB,
  45 µs on the M5, against 5.7 ms a token; the tenth is attention reading more positions
  (the full layers a thousand, the sliding ones a whole window). Kept for what it does
  change: 190 MB less after decoding, one cache alive and not two while a token is decoded
  ahead, and a cut back to a position that only moves the position.
  Measured at `55e89f4` on the M5 Mac, the runs alternated with its parent's: `cargo run --release -p barz-gen --example gemma4_mlx_bench -- $(nix build --no-link --print-out-paths .#gemma-4-e2b-it-mlx-4bit) stored`.
- **2026-12-22 — MLX keeps at most 2 GiB of freed memory.** A process holding long Qwen4
  conversations had grown to 100 GB. Measured apart, what grows is not arrays still alive but
  freed ones: Qwen4's cache is made anew, a token longer, at every token, MLX keeps what is freed
  to use again, a size not seen before finds nothing to use, and MLX's own limit is about the
  machine's memory. Eight prompts of 990 to 7,717 tokens with 256 decoded after each, at 8 bits:

  | limit | arrays alive | freed and kept, after the 1st, 4th and 8th | the process at the end |
  |---|---|---|---|
  | MLX's own | 35.2 GiB | 3.5, 15.9, 37.3 GiB, still growing | 72.8 GiB |
  | 2 GiB | 35.2 GiB | 2.0, 2.0, 2.0 GiB | 37.7 GiB |

  Whether it costs speed is not settled: single runs, noisy, 46 to 53 tokens a second under the
  limit and 23 to 59 without. No other limit was tried. It is one for the process, so an
  application that uses MLX beside barz has it too, unless it sets its own. Growing Qwen4's cache
  in place, as Gemma 4's is, would free less, but prompts of differing lengths would still each
  leave their sizes behind; the limit holds for every model.
  Measured at the commit adding this entry (`git log -S 'at most 2 GiB of freed memory' --
  docs/decisions.md`) on the M5 Mac: `cargo run --release -p barz-gen --features mlx --example
  qwen4_mlx_bench -- HF_DIR q8 2`. The first row was run before barz set a limit, with MLX's own;
  `q8 1000`, a limit never reached, stands for it now.
- **2026-12-20 — MLX stays beside LiteRT.** It reads a prompt three times as fast, generates
  25 to 30% faster and loads in a tenth of a second, on Macs only, each model's architecture
  ours to write. Then the weights: Google's quantization-aware trained ones, not the
  published ones rounded after training.
- **2026-12-21 — Gemma 4's vision models on MLX, written out as the decoder is**, and kept
  in the published 16-bit floats in the converted models, not rounded: they are 340 MB
  beside 2.9 GB, and nothing trained them for 4 bits. Against transformers on the test
  images: in float32 on MLX's CPU every row the reference's (cosine 1.000000), so the
  architecture is; on the GPU the rows are up to 0.003 off in cosine, its kernels'
  arithmetic, and every one of 206 answer positions still has the reference's top token
  (mean KL 0.0000). With the text at 4 bits, as published: top-1 0.811, mean KL 0.307; the
  trained weights 0.825 and 0.189 (another model than the reference's, as for text);
  barz's bundle on LiteRT's GPU 0.816 and 0.371.
  Measured at the commit that adds this entry, on the M5 Mac: `provable run tests-gpu.barz-gen.gemma4_vision_reference`, and `tests.barz-gen.gemma4_vision_reference` for the CPU.
- **2026-12-22 — Qwen4 sees on MLX, its images placed as transformers places them.** The
  encoder is written out from the published weights, and an embedding now says where in its
  image it is and which token it stands for (`causal_lm::Place`), because the decoder rotates
  an image's rows by row and column. A runtime that does not place them so takes no notice:
  the bundle's positions run on through an image, as LiteRT-LM has it. Against transformers
  in float32, on ten images of 54 to 551 tokens, two of them pairs of different frames:
  - The encoder's rows are the reference's (2e-5 of their size away at most, cosine
    1.000000). So are the decoder's distributions after images of up to 260 tokens and a
    video of two pairs (237 of 237 top tokens, mean KL at most 0.0002).
  - Over a text of 3,298 inputs with four images of 550 tokens they are not: top-1 0.934 and
    mean KL 0.041 after the images. Nor is transformers its own there: with every layer's
    streams moved by a millionth it measures 0.931 to 0.949 and 0.025 to 0.042 against itself,
    in three runs of different noise. The cause is the choice of experts: a row whose eighth
    and ninth are within a few millionths of each other goes to the other one, is then about
    1% away, and the rows after it follow. Sent to the experts of the run without noise, the
    same noisy run has every top token right and a KL of 0.0000, no row more than 2e-4 away
    after any layer. barz's first is row 403 at the second layer, which is among the first with
    noise too (its two experts 5e-7 apart). What the indexer selects is held
    apart from that, by the streams after the first full layer at the end of that text: 2e-5
    from the reference at the median, and 6e-4 with the groups of an image rotated as text.
  - At 8 bits, as an application runs it: top-1 0.82 to 0.93 and mean KL 0.04 to 0.19 by text.
  The encoder's arithmetic is in 32-bit floats though its weights are published in 16: in 16
  a row of the test photo came out at cosine 0.80 and the image 4% away. With MLX's TF32, which
  an application has on the M5, it is 0.3 to 2% away, the least row at 0.986. An image of 260
  tokens takes 0.09 s, one of 550 0.2 s, and one of 4,096, the most barz takes, 4.4 s: the
  model's processor allows four times that, and the time grows with the square.
  Measured at the commit adding this entry (`git log -S 'Qwen4 sees on MLX' --
  docs/decisions.md`) on the M5 Mac: `provable run tests-gpu.barz-gen.qwen4_mlx_vision`;
  transformers against itself: `hf_qwen4_reference.py` over the long text alone, the
  embeddings and each layer's streams multiplied by one plus 1e-6 of normal noise, and the
  router's choice replaced by the other run's (its weights still the noisy run's own); the groups
  as text, and 16 bits: by editing `forward` and the encoder's `load`.
- **2026-12-21 — barz runs a model on MLX on the GPU alone.** MLX's CPU has no fast kernels
  for 16-bit floats: Gemma 4 at 4 bits had not finished one short answer in five minutes.
  It also compiles fused operations by running the machine's C++ compiler, which an
  application's user has none of; `barz_mlx::Function` leaves them apart there, for the
  tests that use the CPU. On a CPU, LiteRT runs the bundle.
- **2026-12-21 — In float32 on the GPU, the tests turn off MLX's TF32.** MLX 0.32.4 on the
  M5 multiplies float32 matrices of more than one row on its matrix units in TF32 unless
  `MLX_ENABLE_TF32=0`: an error of about 1e-4 of the sum of the terms' magnitudes, against
  2e-8 for one row, which is true float32. Gemma 4's tests pass with it. In Qwen4 it made a
  prefill depart from decoding the same tokens, from layer 1's linear attention on, and the
  delta-rule layers carried it to some 10% by layer 24: prefilled against decoded, top-1
  0.929, KL up to 0.043. With TF32 off, every layer is within 3.3e-6 of transformers'
  (against 8.7e-4) and the two agree (KL at most 0.0003). `Weights::Float32` is for
  measuring, so the Qwen4 tests set the variable before MLX starts. barz does not set it
  itself: it is MLX's process-wide setting, and the 16-bit weights do not use it.
  Measured at the commit adding this entry on the M5 Mac: `provable run
  tests-gpu.barz-gen.qwen4_mlx`, and with `MLX_ENABLE_TF32` left alone (by editing the test)
  for the figures before.
- **2026-12-23 — Qwen4 on MLX chooses tokens on the GPU, and does not decode ahead.** Both
  MLX decoders now share `models::mlx::chosen`. Unlike Gemma 4, Qwen4's per-layer embedding
  hashes the token id on the CPU, so building the next pass still waits on `item_u32()`
  either way: graph build and PLE lookup (1.8 to 2.5 ms median of a 16 ms step at 8 bits)
  stay in the gap, leaving only ~20 µs of choice-graph build and grammar stepping (with a
  trivial callback) for decoding ahead to overlap. Measured on Qwen4 at 8 bits, five
  alternated rounds of 200 tokens through `Session` (including the final `decode`), every
  round producing the same tokens across all three variants:

  | case | chosen on CPU | chosen on GPU | GPU + decode ahead |
  |---|---|---|---|
  | greedy | 63.1 (60.7–64.0) tok/s | 65.8 (64.4–67.4) (+4.3%) | 65.9 (64.8–66.9) (+0.1% vs GPU) |
  | sampled (top 64, 0.95) | 63.0 (54.5–63.6) tok/s | 64.6 (64.1–64.8) (+2.6%) | 64.4 (64.0–65.0) (−0.3% vs GPU) |
  | sampled + tool grammar | 58.6 (53.7–59.9) tok/s | 58.7 (57.2–61.6) (+0.1%) | 58.9 (54.9–62.4) (+0.3% vs GPU) |

  At 16,384 positions with a saved prefix alive, decoding ahead held 0.44 GiB more active
  memory while pending (36.21 against 35.77 GiB; peak 36.22 GiB for all three). Decoding
  ahead adds nothing above noise and was dropped; GPU choice alone keeps the +2.6% to +4.3%
  gain on the two unconstrained cases (with no clear gain under `ToolGrammar`) and adds no
  extra cache state.
  A second run, by the bench that is kept (three rounds, after its long prompts), has the
  medians the same way round and does not confirm the size: greedy 61.9 (58.8–62.3) against
  60.3 (59.7–62.1), sampled 58.7 (55.9–60.1) against 58.2 (58.1–58.6), the ranges overlapping.
  Measured at the commit adding this entry (`git log -S 'and does not decode ahead' --
  docs/decisions.md`) on the M5 Mac, idle: the 5-round table (including `ToolGrammar` and
  the dropped decode-ahead variant) and the 16,384-position memory check are historical
  measurements from a temporary benchmark over `352a88c` that was not kept. A related
  two-way comparison (CPU against GPU-only, 3 rounds, greedy, sampled top-64/0.95, and
  sampled with 4 banned tokens) is kept in `cargo run --release -p barz-gen --example
  qwen4_mlx_bench -- HF_DIR q8`; `provable run tests-gpu.barz-gen.qwen4_mlx` checks token
  parity and failure atomicity.
- **2026-12-24 — Experiment: one pre-passage cache snapshot on Qwen4 MLX cuts `NextTurn`
  expiry from seconds to ~128–415 ms, with `f32::to_bits`-identical logits at T3 and T6
  (`Session` untouched pending adoption).** `Expiry::NextTurn` (The agent, history and
  thinking, 2026-12-23) rebuilds Qwen4's entire conversation from position 0 on the turn
  after a retrieval. To test whether saving one zero-copy `Qwen4Mlx::save` checkpoint right
  before ephemeral passages at common prefix `K` eliminates that rebuild without drift or
  unbounded memory, `examples/qwen4_snapshot_bench.rs` runs five consecutive retrieval turns
  (Turn 2 includes a multi-round tool exchange plus normal and simulated early-exit `aside`
  saves), a Turn 6 restore-and-drop without new passages, and a Turn 7 prefix-mismatch
  fallback (dropping turn 0 and flipping thinking). Replay, rebuild and `WhenFull` TTFT all
  time a normal prefill through `n - 1` plus the final decode; 5-position logit probes run
  in a separate untimed pass:
  - **Next-turn TTFT (restore + replay vs full rebuild):** at **8-bit, ~4k prefix** (4,028
    base tokens), restore+replay TTFT across Turns 2–6 is **127.5–312.2 ms** (`restore`
    0.55–0.88 ms; 50–166 tokens replayed, Turn 3 multi-round tool turn slowest at 312.2 ms)
    against **7,055.4–8,046.8 ms** full rebuild (**22.6×–63.1× faster**; `WhenFull`
    comparator 168.5–227.2 ms). At **8-bit, ~16k prefix** (16,405 base tokens),
    restore+replay TTFT across Turns 2–6 is **155.3–414.6 ms** (`restore` 1.23–2.46 ms;
    Turn 3 slowest at 414.6 ms) against **34,487.2–36,128.5 ms** full rebuild
    (**83.2×–225.2× faster**; `WhenFull` 252.1–262.7 ms). Turn 7's changed prefix drops the
    stale checkpoint and takes the full rebuild (`kept = 0`).
  - **Retrieval-turn `T` overhead (median of 3 runs):** splitting prefill at `K` plus the
    extra passage-free render and `save()` adds **+59.5 ms** at 4k (`268.8` unsplit vs
    `328.3 ms` split+save; extra render 1.60 ms, `save` 0.00 ms) and **+30.8 ms** at 16k
    (`213.6` vs `244.4 ms`; extra render 4.72 ms, `save` 0.00 ms).
  - **Memory (one persistent snapshot):** MLX active memory stays flat across all five
    chained retrieval turns at `36,138.7–36,189.9 MiB` at 4k (**+145–196 MiB** over the
    single-cache `35,993.8 MiB` reading after Turn 6's drop, which is at a slightly longer
    sequence length; `aside` entry with two saved handles `36,195.7 MiB`, after side run
    `36,257.9 MiB`, process peak unchanged at `40,928.3 MiB`) and `36,637.9–36,688.3 MiB`
    at 16k (**+395–445 MiB** over the `36,242.9 MiB` post-T6 reading; `aside` entry
    `36,694.6 MiB`, after side run `36,756.9 MiB`, peak unchanged at `41,288.1 MiB`).
  - **Logit fidelity (untimed probes on the last 5 prompt positions):**
    - At **T3** (after Turn 2's multi-round replay and both `aside` paths) and **T6** (after
      all five chained checkpoints), `replay` matches an unsaved pass over the **exact same
      prefill chunks** to **`f32::to_bits` equality** (`mean KL 0.000000`, `max |diff|
      0.0000`, `5/5` top-1) at both `q8 4096` and `q8 16384`: `save`, `restore` and `aside`
      introduce zero numerical difference.
    - Against an unsplit full rebuild at 8-bit, the first turn already differs. **T1** appends
      to the base without restoring a prior turn, splits at `K1` and is probed from `K1`: a
      first-turn split baseline of mean KL `0.248` at 4k (`max 1.126`, `5/5`) and `0.242` at
      16k (`max 1.007`, `5/5`), beside single-split yardsticks at `K` of `0.164` (`3/5`) and
      `0.120` (`5/5`; split at `2048` matches `RUN_AT_ONCE` to `0.000000`). Across Turns 2–6
      (five positions a turn in this one conversation), restore+replay mean KL is `0.067,
      0.229, 0.093, 0.422, 0.172` at 4k (T5 above T1) and `0.217, 0.490, 0.121, 0.280, 0.302`
      at 16k (T3, T5, T6 above T1), of the same order as that baseline with no upward trend
      over these five turns. An ordinary append without the split at `K` was not measured.
    - In **float32** (`MLX_ENABLE_TF32=0`, 4k prefix, from the earlier run over the same
      prompts; fits on the M5 Mac at 66.8 GiB loaded active / 76.9 GiB peak), T1 and T2
      match unsplit rebuild to `0.000000`; T3 differs by mean KL **1.118**, max KL **5.565**,
      max |diff| **9.534** (`4/5`), and T4–T6 (different prompts, five positions each) measure
      mean KL `0.361`, `0.111`, `0.048` (`4/5`, `4/5`, `5/5`). Running the same T3 prefill
      chunks without `save`/`restore`/`aside` reproduced the exact same `1.118034 / 5.564808 /
      9.5340` divergence, showing the difference comes from chunking rather than
      save/restore — with expert choice (or, past 2,051 tokens, the indexer's selection) as
      the likely cause (2026-12-22, above).
  Measured at the commit adding this entry (`git log -S 'pre-passage cache snapshot' --
  docs/decisions.md`) on the M5 Mac, idle: `cargo run --release -p barz-gen --features mlx
  --example qwen4_snapshot_bench -- BARZ_QWEN4_HF q8 4096` and `q8 16384` (and `f32 4096`
  for the float32 check).
- **2026-12-24 — Adopted model-owned pre-passage checkpoints on Qwen4 MLX (`CausalLm::checkpoint`,
  `Session::feed_saving`, `Session::generate_with_checkpoint`).** Following the experiment
  above, `Qwen4Mlx` now owns at most one reference-counted `Option<Cache>` checkpoint beside
  its live cache (`can_checkpoint() == true`; restored and consumed by `truncate(k)`, cleared
  by `truncate(0)`, and round-tripped alongside the live cache by `save`/`restore` so
  `Session::aside` needs no extra plumbing and `Session<M>` keeps `Send + Sync` whenever `M`
  does). On round 0 of a turn with `Expiry::NextTurn` passages, `Agent` computes `K` from the
  settled window (reusing cached vision rows) and passes it to `generate_with_checkpoint`;
  Gemma 4 (rewindable) and LiteRT `BundleLm` (`can_checkpoint() == false`) do no extra render
  or split. Re-measured end to end through `Agent` on Qwen4-35B-A3B MLX 8-bit (M5 GPU, idle)
  over the ~2.5k-token `BARZ_RETRIEVAL=1` benchmark (`history_bench` asserts `kept > 0` on
  every `NextTurn` scored turn when checkpoints are enabled):
  - **4-conversation comparison (`0..4`, before vs after):**
    - **Plain (`8192`, ~2,520 tokens):** `NextTurn` post-retrieval TTFT dropped from
      **3,970.4 ms** to **169.3 ms** (`140.5–169.9 ms`, round-0 prefill `167.7 ms`,
      `kept = 2426`, `run = 94`, **23.5× faster**; `WhenFull` **83.4 ms**, `83.4–83.8 ms`,
      `kept = 2554`, `run = 29`). Withdrawn facts stayed **8/8 abstained, 0/8 leaked**
      (`WhenFull` `0/8` abstained, `8/8` leaked); updates stayed **16/16 right, 0/16 stale**;
      Entry 01 recall stayed **4/4**. Largest end-of-turn readings rose by +106 MiB MLX alive
      / +112 MiB process `now` (`36,076` / `39,403 MiB` vs `35,970` / `39,291 MiB` before;
      `WhenFull` unchanged at `35,959` / `39,291 MiB`).
    - **Thinking (`BARZ_THINKING=256`, `max_tokens = 512`, `8448`, ~2,554 tokens):**
      `NextTurn` post-retrieval TTFT dropped from **6,037.6 ms** to **218.7 ms**
      (`212.6–220.9 ms`, round-0 prefill `216.5 ms`, `kept = 2427`, `run = 127`, **27.6×
      faster**; `WhenFull` **84.7 ms**, `83.2–86.5 ms`, `kept = 2590`, `run = 28`). Withdrawn
      facts stayed **8/8 abstained, 0/8 leaked** (`WhenFull` `0/8` abstained, `8/8` leaked);
      updates moved from `16/16` to **15/16 right, 0/16 stale, 1/16 `Other`** (seed 3
      `updated-explicit-2` gave `909 °C` plus a caution noting Turn 0's `494 °C`; `WhenFull`
      stayed `12/16` right, `4/16 Other`); Entry 01 recall moved from `4/4` to **3/4** (seed 3
      gave `Site Depot` plus an `"I don't know"` note about Turn 1's expired passage). Largest
      end-of-turn readings rose by +174 MiB MLX alive / +131 MiB process `now` (`36,149` /
      `39,411 MiB` vs `35,975` / `39,280 MiB` before).
  - **Paired 12-conversation thinking check (`4..16`, `next-turn` only, `BARZ_THINKING=256`,
    `8448` positions, same binary with vs without `BARZ_NO_CHECKPOINT=1`, idle M5 GPU;
    24 withdrawn, 48 updates, 12 Entry 01 recalls each):**

    | run | withdrawn abstained (leaked) | withdrawn `Other` | updates `Right` (stale / `Other`) | ttft `Right` | value right by eye | retract / deny source | strict fmt | post-ret TTFT ms | kept / run |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | checkpoints ON | 22/24 (0) | 2 | 43/48 (0 / 5) | 11/12 | 84/84 | 9/84 | 75/84 | 217.8 (210.7–305.4) | 2426 / 127 |
    | checkpoints OFF | 23/24 (0) | 1 | 47/48 (0 / 1) | 12/12 | 83/84 | 3/84 | 79/84 | 5352.8 (5114.8–5832.0) | 0 / 2553 |

    All 8 `Other` answers on ON stated the right answer (or abstained cleanly) and appended a
    parenthetical retracting Turn 0's answer because Turn 0's passage had expired (`84/84`
    factually right, `0/24` leaked). On OFF, `conv 15 updated-explicit-2` refused the new
    `641 °C` and cited stale `417 °C`, and `conv 8, 9 updated-explicit-2` added implausibility
    caveats that still scored `Right` (`44/48` strict update format vs `43/48` ON). On the
    49/84 scored turns where the previous retrieval turn's written tokens matched between ON
    and OFF, Turn 1's prompt tokens were 100% identical (4 ON vs 1 OFF retractions); on the
    35/84 where the previous retrieval turn's written tokens differed (29 short cases at
    `local_turn 0`, 6 `ttft` cases at `local_turn 1`, thinking or visible answer), prefix and
    suffix outside those written tokens were identical (5 ON vs 2 OFF retractions).
    - **True in-turn MLX peak memory** (via `barz_mlx::reset_peak_memory()` before each
      `agent.send`): overall run MLX peak was **identical** (**37,704 MiB** ON vs **37,704
      MiB** OFF, dominated by `ttft` Turn 0's ~2.4k-token prefill); `ttft` Turn 1 (saving
      checkpoint) peaked at **36,284** vs **36,225 MiB** (**+59 MiB**); `ttft` Turn 2
      (restoring checkpoint vs full rebuild) peaked at **36,402** vs **37,704 MiB**
      (**−1,302 MiB** below full rebuild). Largest end-of-turn readings were `36,114` vs
      `35,960 MiB` MLX alive (+154 MiB) and `39,410` vs `39,284 MiB` process `now` (+126 MiB);
      process lifetime peak was `41,079` vs `40,819 MiB` (+260 MiB).
  - **Controlled split-prefill investigation (`examples/split_control.rs`, Turn 0 fixed from
    the `BARZ_NO_CHECKPOINT=1` run, 72 short cases `4..16`: 24 withdrawn `n = 143..243`,
    48 updated `n = 161..432`; `neither` reproduced `cp_off` with `0/72` diffs):**
    `Qwen4Mlx::run` chunks only at `RUN_AT_ONCE = 2048` from each call's start plus final
    decode `[1]`, so these short prompts have no interior `2048` boundary. Real
    `Session::feed_saving` (`restore(K0)` and `restore(K0) + save(K1)`) matched clean unsaved
    splits to `f32::to_bits` equality and identical generated tokens in both `q8` and `f32`.

    | arm (`q8`, fixed Turn 0) | call lengths (`n = prompt`) | updates val right | updates retract/deny | updates strict fmt | withdrawn abs (leaked) | withdrawn retract/deny | total retract/deny |
    |---|---|---:|---:|---:|---:|---:|---:|
    | `neither` | `[n−1, 1]` | 47/48 | 2/48 | 44/48 | 24/24 (0) | 1/24 | 3/72 |
    | `K0` (`70/71`) | `[K0, n−1−K0, 1]` | 47/48 | 2/48 | 44/48 | 24/24 (0) | 3/24 | 5/72 |
    | `K1` (updates) | `[K1, n−1−K1, 1]` | 47/48 | 4/48 | 43/48 | — | — | — |
    | `K0+K1` (updates) | `[K0, K1−K0, n−1−K1, 1]` | 45/48 | 4/48 | 42/48 | — | — | 7/72 (with `K0` wd) |
    | `cut=24` | `[24, n−25, 1]` | 45/48 | 3/48 | 44/48 | 24/24 (0) | 2/24 | 5/72 |
    | `cut=48` | `[48, n−49, 1]` | 44/48 | 9/48 | 38/48 | 24/24 (0) | 0/24 | 9/72 |
    | `cut=90` | `[90, n−91, 1]` | 45/48 | 4/48 | 44/48 | 24/24 (0) | 1/24 | 5/72 |

    What the table shows against splits: **every split arm retracts more in total than
    `neither`** (`3/72` unsplit vs `5`, `7`, `5`, `9`, `5` across `K0`, `K0+K1`, `24`, `48`,
    `90`), and value misses are `1, 1, 3, 3, 4, 4`, all on the implausible 600–949 °C
    cooling-loop prompt (`updated-explicit-2`; the other 36 update prompts scored `36/36` in
    every arm and withdrawn stayed `24/24` abstained, `0/24` leaked across all 5 arms,
    confirmed with thousands-comma normalization on a withdrawn-only `split_control` rerun
    recording raw answers via `BARZ_OUT` and matching `history_score`'s `0/24` on the paired
    `cp_on`/`cp_off` runs). Because the 12 seeds
    share templates, these counts are not an independent rate; case by case, movements go both
    ways (`neither → K0` fixed `12, 15:updated-explicit-2` and `10:withdrawn-2` while flipping
    `6, 9:updated-explicit-2` and `7, 8, 14:withdrawn-2`; adding `K1` on top of `K0` moved
    `9:updated-explicit-2` to refusal and `4:updated-explicit-1`, `6:updated-neutral-1`,
    `13:updated-explicit-2` from clean to retract/refusal).
    - **Teacher-forced margins (`q8`, 21 discordant pairs):** `pos0 KL` is `0.00001–0.00098`
      nats everywhere, and every first argmax difference occurs inside `<think>` at a small
      margin (20 of 21 in `0.02–0.61` logits, e.g. `8:withdrawn-2` `K0` `0.0199`,
      `10:withdrawn-2` `K0` `0.2408` in the opposite direction, `6:updated-neutral-1` `K0+K1`
      `0.1790`).
    - **Float32 matching splits (`MLX_ENABLE_TF32=0`, 4 discordant cases:
      `6:updated-neutral-1`, `8:withdrawn-2`, `10:withdrawn-2`, `15:updated-explicit-2`):**
      all four cases produced identical final answers across `neither`, `K0`, `K1`, and
      `K0+K1` (`15:updated-explicit-2` retracted Turn 0's `417 °C` even in unsplit float32).
      Seven of eight split comparisons had rounded `pos0 KL` `0.00000`, `max|d| <= 0.0001`,
      and zero argmax diffs across all 152–370 generated tokens; `8:withdrawn-2` (`K0`) had
      rounded `pos0 KL` `0.00000`, `max|d| = 0.2690`, one late `<think>` flip at `t = 102`
      (`margin = 0.0637`), and an identical final answer. This weakens a shared carried-state fault explanation on these
      cases (without excluding every state or `q8`-specific fault); what is proven bit for
      bit is that `restore(K0) [+ save(K1)]` equals the same unsaved splits on the tested
      cases.
    - **`q8` cut-position probe (`8:withdrawn-2`, `n = 143`, 22 cuts `15..129`):** `pos0 KL`
      against `neither` stayed `0.00009–0.00115` across all 22 cuts; cuts `65, 69, 70, 71, 72`
      (with both parts above 64 rows, covering all four `cut % 4` residues) produced the same
      rounded summary figures against `neither` (`pos0 KL = 0.00037`, `max|d| = 2.9501`,
      `t = 22` `margin_split = 0.2545`; full logit vectors were not compared pairwise across
      those cuts), whereas `64` (`[64, 78, 1]`, `0.00014`) and `95` (`[95, 47, 1]`,
      `0.00099`) differed. The `64 → 65` transition on this prompt suggests shape-sensitive
      arithmetic rather than identifying a specific MLX kernel (moving the cut also changes
      the cache offset).
  - At longer prompts (measured separately in the standalone experiment above), 4k restore
    TTFT is **128–312 ms** (vs `7.1–8.0 s` rebuild) and 16k is **155–415 ms** (vs
    `34.5–36.1 s` rebuild).
  - `Expiry::WhenFull` is the default on every cache (see the next entry); `Expiry::NextTurn`
    is an explicit choice, accelerated by pre-passage checkpoints on Qwen4 MLX.
  Measured at the commit adding this entry (`git log -S 'Adopted model-owned pre-passage' --
  docs/decisions.md`) on the M5 Mac, idle: `BARZ_RETRIEVAL=1 cargo run --release -p barz-agent
  --example history_bench -- BARZ_QWEN4_HF OUT 4 8192` (and `BARZ_THINKING=256` at `8448`;
  paired check `4..16 8448 next-turn` with and without `BARZ_NO_CHECKPOINT=1`), scored by
  `history_score`; split controls via `cargo run --release -p barz-agent --example
  split_control -- BARZ_QWEN4_HF CP_OFF_JSONL q8` (and `f32` on the four discordant cases,
  `probe 8:withdrawn-2` for the 22-cut sweep); end-to-end GPU tests
  `provable run tests-gpu.barz-agent.qwen4_mlx_agent` and
  `provable run tests-gpu.barz-gen.qwen4_mlx`.
- **2026-12-24 — `Expiry::WhenFull` is the default retrieval policy, with `Expiry::NextTurn`
  as an explicit choice (supersedes 2026-12-23).** Dropping every retrieved passage on the
  next turn also removes valid information the model may need in follow-up turns, and
  re-retrieval only recovers it if the next query happens to retrieve the same passage again.
  The 2026-12-23 `BARZ_RETRIEVAL=1` benchmark has a key limit in its `"withdrawn"` scenario:
  Turn 2 simply retrieves nothing and the model is never told that anything was withdrawn, so
  `when-full`'s `8/8` `"leaked"` is equally `8/8` correct recall if the passage is still
  valid, and `next-turn`'s `8/8` `"abstained"` is `8/8` forgotten. The benchmark's evidence
  for `NextTurn` comes from the contradictory-updates row alone (`16/16` right against
  `12/16` with thinking on; a `16/16` tie without thinking). So `Expiry::WhenFull` is the
  default (`Default` for `Expiry` and `Retriever::expiry`, keeping passages while the
  conversation fits and dropping them first on overflow), while applications that want
  single-turn expiry ask for `Expiry::NextTurn` explicitly.
- **2026-12-24 — Gemma 4 12B (`gemma4_unified`) text decoder on MLX, gated at 8 bits.**
  `Gemma4Mlx` extends cleanly to `google/gemma-4-12B-it` (pinned revision `43c9d014b231474fa7212dbb48a762566c2b255d`,
  Apache 2.0, 22.3 GiB BF16) by making per-layer inputs (`hidden_size_per_layer_input = 0`)
  and KV sharing (`num_kv_shared_layers = 0`) optional, supporting per-layer KV head counts
  (`num_key_value_heads = 8` on sliding, `num_global_key_value_heads = 1` on full), and
  reusing raw `k_proj(x)` (before `k_norm` and RoPE) as `v_raw` on `attention_k_eq_v`
  full-attention layers. All eight existing E2B `gemma4_mlx` GPU tests pass unchanged with
  identical bounds. Against `transformers 5.27.1` eager float32 over the 7 reference texts
  (3,090 decoded positions; `nix/testdata/gemma4-12b-reference.nix`) and a separate 1,314-token
  sliding-window reference (`nix/testdata/gemma4-12b-sliding-reference.nix`):
  - **Float32 (`Weights::Float32`, `MLX_ENABLE_TF32=0`, 48.4 GiB peak, 411 s):** `top-1
    1.000` (all 7 texts), `KL mean 0.0000`, `KL max 0.000`, `ppl ratio 1.0000` (`82.72 vs
    82.72`); prefill against decode at all 28 cuts: `top-1 1.000`, `KL mean 0.000000`, `KL max
    0.000000`. Cut-back across all 7 cuts (`1..899` of 900) plus past-1,024 sliding-window
    eviction (`82.8 s`, `48.7 GiB` peak): bit-exact across diverging tails (`assert_eq!`),
    `KL <= 3.6e-9` against a fresh cache at every cut, and past `sliding_window = 1,024`
    both single-token eviction (`1024..1088`, 64 positions) and batched prefill (`1250..1313`,
    63 positions) score `top-1 1.000`, `KL mean 0.0000`, `KL max 0.0000` against transformers
    float32. (Without `MLX_ENABLE_TF32=0`, M5 batched TF32 matmuls put float32
    prefill-vs-decode at `top-1 1.000`, `KL mean 0.0011`, matching `qwen4_mlx.rs`.)
  - **Unquantized BF16 (`Weights::Stored` on `BARZ_GEMMA4_12B_HF`, 181 s):** across all 3,090
    decoded positions, `top-1 0.956`, `KL mean 0.0207`, `ppl ratio 0.9904` (`81.93 vs 82.72`);
    prefill against decode at the 28 cuts: `top-1 0.929`, `KL mean 0.0270`, `KL max 0.2821`.
  - **8-bit (`models/conversions/gemma-4-12b-it-mlx.nix`, `group_size = 64`, 12.0 GiB weights,
    ~15.1 GiB peak, 117–139 s):** across all 3,090 decoded positions, `top-1 0.924`, `KL mean
    0.0540`, `ppl ratio 0.9941` (`82.23 vs 82.72`); prefill against decode at the 28 cuts:
    `top-1 0.929` (26/28), `KL mean 0.0312`, `KL max 0.3306`. Across the two 7-text runs,
    BF16 vs float32 is `0.0207`, 8-bit vs float32 is `0.0540` (an observed increase of
    `0.0333`, descriptive only since KL is not additive), and prefill-vs-decode mean KL is
    `0.0270` in BF16 vs `0.0312` at 8 bits. Past `1,024`, 8-bit scores `top-1 0.750, KL mean
    0.2491` on single-token eviction (`1024..1088`, 64 positions) and `top-1 0.825, KL mean
    0.0939` on batched prefill (`1250..1313`, 63 positions) — those two rows score different
    positions and do not compare batching. A single-token control across the same sliding text
    shows no step at `1,024`: 8-bit mean KL against float32 sits near `~0.10` from position
    `384` onward (`384..512` `0.101`, `640..768` `0.100`, `896..960` `0.109`, `960..1016`
    `0.127`, `1024..1056` `0.187`, `1056..1088` `0.036`, `1088..1152` `0.098`, `1152..1216`
    `0.073`, `1250..1313` `0.100`; BF16 `0.010`–`0.104` over the same ranges), with a few
    isolated high-KL positions driving the `1024..1088` mean.
  - **Cut-back short-prompt diagnosis (`diagnose_cut_back_against_float32_on_the_gpu`):** in
    8-bit cut-back, diverging tails are bit-exact (`assert_eq!`) at all 7 cuts (`1..899`) and
    past `1,024` (`700` and `1,030` of `1,150`), and KL against a fresh cache is `0.0` at
    `513, 700, 899` and `1,030` (`0.116` at `700` of `1,150` between causal and windowed
    masks), `8.2e-3` at `265`, `4.3e-2` at `511`, `0.46` at `40`, and `4.84` at `cut = 1`
    (`<bos> " " Meanwhile...`). Comparing `fresh` and `cut_back` against float32 truth:

    | model | cut | mean `KL(f32\|\|fresh)` (max, top-1) | mean `KL(f32\|\|cut)` (max, top-1) | max `KL(fresh\|\|cut)` |
    |---|---:|---|---|---:|
    | BF16 stored | 1 | `0.0042` (`0.0205`, `1.000`) | `0.0049` (`0.0156`, `1.000`) | `0.0331` |
    | BF16 stored | 40 | `0.0505` (`0.3296`, `0.800`) | `0.0574` (`0.3830`, `0.900`) | `0.0227` |
    | BF16 stored | 265 | `0.0079` (`0.0280`, `1.000`) | `0.0079` (`0.0280`, `1.000`) | `0.0000` |
    | BF16 stored | 511 | `0.0555` (`0.5143`, `0.900`) | `0.0555` (`0.5143`, `0.900`) | `0.0000` |
    | BF16 stored | 513 | `0.0065` (`0.0285`, `0.900`) | `0.0065` (`0.0285`, `0.900`) | `0.0000` |
    | 8-bit stored | 1 | `0.0147` (`0.0394`, `1.000`) | `2.4514` (`4.8291`, `0.400`) | `4.8433` |
    | 8-bit stored | 40 | `0.0055` (`0.0116`, `0.900`) | `0.0657` (`0.4326`, `0.700`) | `0.4552` |
    | 8-bit stored | 265 | `0.0143` (`0.0396`, `1.000`) | `0.0135` (`0.0258`, `1.000`) | `0.0082` |
    | 8-bit stored | 511 | `0.0676` (`0.4751`, `0.900`) | `0.0403` (`0.2422`, `1.000`) | `0.0433` |
    | 8-bit stored | 513 | `0.0264` (`0.0996`, `0.900`) | `0.0264` (`0.0996`, `0.900`) | `0.0000` |

    On a second continuation (`"The capital of France is Paris..."`), cutting back from
    `len = 899` to `cut = 1` gives `KL = 0.0182` against a fresh `<bos>` cache. In exploratory
    follow-up probes (not reproduced by a committed test), sweeping prefill length showed
    8-bit `cut = 1` on `<bos> " " Meanwhile...` staying at `KL <= 0.0217` through `len = 128`
    and jumping to `4.84` at `len = 129`, and splicing layers between `len = 128` and `len = 129`
    pointed to a small BF16 shift in layer 10's `<bos>` KV (`max_dk = 0.0039`, `max_dv = 0.0312`,
    with `~1.2%` relative error against float32 at `len = 1`, `128`, and `129`). Even with
    bit-exact diverging tails, `cut = 1` exhibits material history dependence on 8-bit 12B on
    the exact path `Session` takes when a long conversation is followed by an unrelated prompt
    sharing only `<bos>` (tracked in [status.md](status.md) and open questions below). The gate
    test keeps tight per-cut bounds (`1e-6` at `513/700/899/1,030`, `0.05` at `265`, `0.10` at
    `511`, `0.75` at `40`, `6.0` on the `cut = 1` continuation) plus a `<= 0.05` `cut = 1` check
    on the second continuation, and `cut_back` rejects non-finite logits or KL before taking
    the max.
  - **Gate choice:** `barz-gen.gemma4_12b_mlx` gates on the 8-bit conversion alone (three
    tests: `7.0 s` / `12.4 GiB` peak for GPU-vs-CPU choice, `37.7 s` / `15.3 GiB` peak for
    cut-back + past-1,024 sliding window + aside + embedding refusal, and `~117–139 s` /
    `15.1 GiB` peak for the 7-text reference; `~160–185 s` combined via `cargo nextest run`)
    to avoid adding another ~48 GiB float32 run to every gate; the whole-model float32 and
    BF16 verification tests are `#[ignore]` for manual runs (`--ignored`). Vision (encoder-free
    `48×48` patch embedder and block-bidirectional vision attention) is intentionally deferred
    to a separate commit, and the decoder refuses `Input::Embedding` while
    `use_bidirectional_attention == "vision"` is not yet implemented.
  Measured at the commit adding this entry (`git log -S 'Gemma 4 12B (`gemma4_unified`) text
  decoder on MLX' -- docs/decisions.md`) on the M5 Max Mac: `BARZ_GPU_REQUIRED=1
  BARZ_GEMMA4_12B_MLX_8BIT=... BARZ_GEMMA4_12B_REFERENCE_TESTDATA=...
  BARZ_GEMMA4_12B_SLIDING_REFERENCE_TESTDATA=... cargo nextest run -p barz-gen --features mlx
  --test gemma4_12b_mlx -- --nocapture`, and with `BARZ_GEMMA4_12B_HF=... -- --ignored
  --nocapture` for float32, BF16, and the cut-back diagnosis.
- **2026-12-25 — `Session` replays from `0` when rewinding a rewindable cache down to a
  single token (`keep == 1`).** Following up on 12B 8-bit's `cut = 1` `<bos>` sensitivity,
  a real `Session` measurement (`bos_reuse_after_long_conversation_on_the_gpu`) fed a
  1,516-token Gemma 4 chat conversation (and a 1,421-token raw `<bos>` sequence) followed by
  15 unrelated prompts (10 real chat-template prompts plus 5 raw `<bos>` prompts) against a
  fresh session on both Gemma 4 12B 8-bit and E2B QAT 4-bit:
  - **Before the fix (keeping `keep == 1`, reproduced by restoring `crates/barz-gen/src/session.rs`
    from `bf10b7b` and printing `plan.keep` / `max_kl` instead of asserting `keep == 0`):**
    on 12B 8-bit, chat-to-chat switches share `<bos><|turn>` (`keep = 2, 4, 5`) and stayed
    tight (`tok0_kl = 0.0000` on all 10, `max16_kl <= 0.0074`, 8/10 identical greedy output
    up to 32 tokens); chat prompts sharing strictly 1 token (`<bos>`, after raw text) reached
    `max16_kl = 0.0353` (8/10 identical); raw `<bos>` prompts sharing 1 token diverged sharply
    (`bos1_question` `max16_kl = 1.6348`, `bos1_rust` `tok0_kl = 0.2056`, `bos1_paris`
    `max16_kl = 0.1630`, 3/5 greedy diffs). E2B QAT 4-bit stayed `<= 0.0048` across all 25 runs.
  - **Fix (`session.rs`):** when `p.rewind > 0 && p.keep == 1 && self.lm.rewindable()`,
    `Session::feed_saving` replays from `0` instead of keeping the single stale token (pure
    appends from length 1, `keep >= 2`, and non-rewindable checkpoints are untouched).
    Replaying adds one position (`<bos>`) to the new prompt's prefill (not timed separately),
    and re-running the measurement confirms `0.0000` KL and `15/15` identical greedy output up
    to 32 tokens on every 1-token-overlap case on both 12B 8-bit and E2B QAT 4-bit, while
    chat-to-chat (`keep >= 2`) keeps its shared prefix unchanged (`max16_kl <= 0.0074` on
    12B, `<= 0.0048` on E2B).
  Measured at the commit adding this entry (`git log -S 'replays from \`0\` when rewinding' --
  docs/decisions.md`) on the M5 Max Mac (manual invocation requiring both explicit paths;
  `BARZ_GEMMA4_MLX_QAT` stays outside `flake.nix`'s 12B `testVariables`): `BARZ_GPU_REQUIRED=1
  BARZ_GEMMA4_12B_MLX_8BIT=... BARZ_GEMMA4_MLX_QAT=... cargo nextest run -p barz-gen
  --features mlx --test gemma4_12b_mlx bos_reuse_after_long_conversation_on_the_gpu --
  --ignored --nocapture`.
- **2026-12-26 — Gemma 4 12B (`gemma4_unified`) unified vision and bidirectional attention on MLX.**
  Added encoder-free `48×48` super-patch packing (`Patches::merged_48`, `[0, 1]` without
  `2*(v-0.5)`), `Gemma4MlxVision`'s `Unified` variant (`model.vision_embedder.*` +
  `model.embed_vision.embedding_projection.weight`, unquantized BF16 in the 8-bit conversion),
  exact transformers block-bidirectional vision masks (`(k <= q) || same_block` on full layers,
  `((k <= q) && (k + 1024 > q)) || same_block` on sliding layers; text-only calls and E2B/E4B
  keep the untouched causal/sliding fast path), atomic embedding-span enforcement in `Gemma4Mlx`
  (delimiters `<|image>` / `<image|>` stay outside the block; mid-span `truncate`, split-image
  second calls, and `decode_input(Embedding)` are refused before cache mutation, leaving the
  cache intact and usable; model-layer limit: a first half cannot be known to be incomplete
  until the second half is refused), and the default-identity `CausalLm::safe_prefix` hook
  called in `Session::feed_saving` before the `keep == 1` replay rule so generic `Session`
  carries no Gemma token IDs. Audio and video remain refused on Gemma 4.
  - **Float32 Transformers reference (`nix/testdata/gemma4-12b-vision-reference.nix`):** built
    with `transformers 5.27.1` eager float32 on CPU from official `google/gemma-4-12B-it`
    (`43c9d014b231474fa7212dbb48a762566c2b255d`) in **43.9 s** wall time, **69,158 MiB**
    (~67.5 GiB) peak RSS on the M5 Max Mac. Covers all 6 images × `[70, 140, 280]` soft tokens
    (18 embedder cases) plus 6 teacher-forced sequences (`coffee_140`, `coffee_280`,
    `text_280`, `tall_280`, adjacent `two_images_70` with spans `[5, 65]` & `[67, 132]`, and
    1,212-token `straddle_1024` with Image 1 `[5, 131]` and Image 2 `[943, 1076]` straddling
    position `1,024` while trailing positions sweep across Image 1's sliding-window boundary).
    Reference `mm_token_type_ids` matches exact `IMAGE` spans on every case; `Patches::merged_48`
    is bit-exact across all 18 cases.
  - **Chat template parity (`RenderOptions::from_dir`, `gemma4_chat`):** Gemma 4 12B's
    `chat_template.jinja` differs from E2B's in one semantic branch: when
    `add_generation_prompt` is true, `prev_message_type` is neither `tool_response` nor
    `tool_call`, and `enable_thinking` is false, 12B emits `<|channel>thought\n<channel|>`
    right after `<|turn>model\n` (history rendering is identical to E2B). `RenderOptions::from_dir`
    reads this directly from the loaded model's `chat_template.jinja` (with `tokenizer_config.json`
    fallback; never guessed from model size), keeping E2B byte-identical (`close_empty_thought =
    false`) and wiring it in `Assistant::on_mlx` and `barz_agent::gemma4::Gemma4::render_options`.
    Checked against `transformers`' `apply_chat_template` (`BARZ_GEMMA4_12B_CHAT_TESTDATA`,
    reads only the 3 small tokenizer/template files): all 23 cases (thinking off and on,
    after a tool response with thinking off and on, with images, and over multiple turns) match
    both string-for-string and token-for-token.
    - **Multi-turn reuse:** when thinking is off, `close_empty_thought` moves the 4-token empty
      thought header from decode into the prompt (saving 4 decode steps per turn), while past
      assistant turns rendered in history still omit empty thinking. Turn-to-turn reuse therefore
      keeps the same boundary as before: everything through `<|turn>model\n` (system, tools,
      images, user turn — zero image rerun) is kept, and only the prior assistant turn's tokens
      are re-prefilled.
  - **Decoder & embedder fidelity vs float32 reference (post-image vs plain-text split):**

    | run | embedder (18 cases) | post-image (198 pos, 6 cases) | mid-prose plain-text (64 pos, `straddle_1024`) | `two_images_70` & `straddle_1024` incremental / post-rewind (`max KL vs whole` on both) |
    |---|---|---|---|---|
    | **Float32** (`MLX_ENABLE_TF32=0`, 82.9 s) | mean/row cos `1.0000000`, max abs `0.000195` | top-1 **`1.0000`**, mean KL **`0.00000`**, max `0.00000`, ppl `1.0000` | top-1 **`1.0000`**, mean KL **`0.00000`**, ppl `1.0000` | both **`1.0000`** / **`0.00000`**, post-rewind `max KL vs whole` **`0.000000`** (incremental `max KL vs whole` now asserted too) |
    | **BF16 stored** (`BARZ_GEMMA4_12B_HF`, 37.6 s) | — | top-1 `0.9697`, mean KL `0.00189`, ppl `1.0023` | top-1 `0.9219`, mean KL `0.02748`, ppl `1.0352` | `two_images` `0.8947 / 0.00324` (post-rewind `max vs whole 0.00474`); `straddle` `1.0000 / 0.00126` (post-rewind `max vs whole 0.00824`) |
    | **8-bit stored** (`BARZ_GEMMA4_12B_MLX_8BIT`, 30.4 s, gate) | mean cos `>= 0.9999843`, row cos `>= 0.9998811`, max abs `0.421` | top-1 `0.9798`, mean KL `0.00208`, max `0.03108`, ppl `0.9888` | top-1 `0.9062`, mean KL `0.03835`, ppl `1.0594` (explicitly asserted in gate) | `two_images` `1.0000 / 0.00144` (incr & post-rewind `max vs whole 0.00069`); `straddle` `0.9833 / 0.00185` (incr & post-rewind `max vs whole 0.00413`) |

  - **Mask oracle, refusals, boundaries, `ToolGrammar`+images, and E2B parity:**
    - CPU scalar-oracle unit tests verify `build_vision_masks` at nonzero start, `q - 1024` vs
      `q - 1023`, two adjacent images, text rows (`-1` never grants future visibility), and a
      synthetic `1,120`-token block `> 1,024`.
    - All 11 `Session` boundary and refusal checks on 8-bit 12B (`end_eoi`, text-only edit
      reusing complete image, rewind to `EOI`, first-patch change, last-patch change, shared
      top strip, shorter→longer & longer→shorter unequal images, adjacent images, and
      `Session::aside` image swap + outer reuse) scored **`KL(fresh || reused) = 0.000000`**,
      and refused mid-image `truncate` / split prefill / `decode_input(Embedding)` left the
      cache intact and bit-identical.
    - `barz-agent::gemma4_12b_mlx_agent` passed on 8-bit 12B (`4.6 s`) with
      `RenderOptions::from_dir` (`close_empty_thought = true`): `ToolGrammar` constrained a
      `record_item` call on `coffee.png` (`"espresso"`), generated tokens dropped by 4 on each
      turn (`39 → 35` on Turn 1, `7 → 3` on Turn 2), both the tool-result round (`keep = 274 >
      last_img = 245`, `rewind = 19`) and follow-up turn (`keep = 315`, `rewind = 20`) reused
      the cached image prefix, and `Media::Video` was explicitly refused.
    - Existing E2B `gemma4_mlx` and `gemma4_vision_reference::mlx` GPU suites pass unchanged
      with identical bounds.
  - **24-click seen-set parity & DINOv3-size stand-in (`examples/gemma4_12b_click_qa.rs`,
    `click_qa_cases.json` Arm `(a)`, `close_empty_thought = true`, idle M5 Max, no `BarzMirror`
    running; seen set only, fresh clicks deferred to Commit D):**
    - **Full source resolution (`854×480` / `911×480`, `280` soft tokens):** strict **`21/24`
      (87.5%)**, **`6/6` moved-marker pairs** (vs `mlx-vlm` 8-bit `20/24`, `6/6` pairs). Single
      verdict diff vs `mlx-vlm`: `[GAIN] bike_packing_wheel` (barz `"bicycle wheel hub"` OK vs
      `mlx-vlm` `"bicycle chainring"` NO; zero losses). Load `515.3 ms`; latency all 24: mean
      `427.8 ms`, median `436.6 ms`, p95 `512.4 ms` (warm 2..24 median `431.6 ms`, p95
      `512.4 ms`; vision ~10–11 ms; down ~54 ms median from `490.8 ms` before the template fix).
      MLX memory: active after load `12,163.7 MiB` (`11.88 GiB`), peak `12,725.2 MiB` (`12.43 GiB`).
    - **DINOv3-size `image::resize` stand-in (`688×384` / `704×368`, `280` soft tokens):**
      strict **`20/24` (83.3%)**, **`5/6` moved-marker pairs**. Two verdict diffs vs `mlx-vlm`:
      `[LOSS] pair_kite_helmet` (barz `"The person's head."` NO vs `mlx-vlm` `"The person's
      helmet."` OK, breaking the `kite_walk` pair) and `[GAIN] bike_packing_wheel` (barz
      `"bicycle rear wheel"` OK vs `"bicycle chainring"` NO). Load `515.4 ms`; latency all 24:
      mean `468.9 ms`, median `489.9 ms`, p95 `513.8 ms`; MLX active `12,163.7 MiB`, peak
      `12,725.2 MiB`. Because this stand-in shrinks with `barz`'s `image::resize` while Mirror
      shrinks frames with `vImage`, Commit D will test the mirror's real pinned pixels through
      the app's own path (including `pair_kite_helmet`) before comparing against Qwen4 or
      changing the ring size.
  Measured at the commit adding this entry (`git log -S 'unified vision and bidirectional attention on MLX' -- docs/decisions.md`)
  on the M5 Max Mac: `BARZ_GPU_REQUIRED=1 BARZ_GEMMA4_12B_MLX_8BIT=...
  BARZ_GEMMA4_12B_VISION_REFERENCE_TESTDATA=... cargo nextest run -p barz-gen --features mlx
  --test gemma4_12b_vision --no-capture` (and `--run-ignored only` with `BARZ_GEMMA4_12B_HF=...`
  for float32 & BF16), `cargo nextest run -p barz-agent --features mlx --test
  gemma4_12b_mlx_agent --no-capture`, and `cargo run --release -p barz-gen --features mlx
  --example gemma4_12b_click_qa -- --model BARZ_GEMMA4_12B_MLX_8BIT --cases click_qa_cases.json
  --frames click_qa_frames --baseline click_qa_gemma4_12b_mlx8.jsonl --budget 280` (with and
  without `--dino-input-size`).
- **2027-01-01 — MLX runs on `x86_64-linux` over AMD ROCm (`gfx1151`, TheRock 10.2.0), beside
  LiteRT WebGPU, without altering macOS's MLX build.**
  - **Toolchain & overlay (`nix/rocm/default.nix`, `nix/mlx/rocm.nix`):** Pins AMD's official
    self-contained TheRock ROCm 10.2.0 tarball for `gfx1151` (Strix Halo, Radeon 8060S),
    removing unused `rocgdb-py*` / `rocgcore-py*` binaries so `libxcrypt-legacy` and `libpython`
    stay out of the closure, and skipping `autoPatchelf` on `.hip_fatbin` shared libraries
    (`libhipblaslt`, `librocblas`, `librocfft`, `librocrand`, `librocsolver`, `libhiptensor`,
    `librccl`, `librocalution_hip`) because `patchelf` corrupts their `PHDR` tables and causes
    `ld-linux` to SIGSEGV on load. Builds upstream `ml-explore/mlx` (`de54280a`) with the
    MIT-licensed ROCm backend overlay from `lablup/mlxcel` (`80332016`,
    `src/lib/mlxcelverse/overlays/rocm/`), linked by `ml-explore/mlx-c` `v0.8.0` via
    `nix/mlx/mlxc-v0.33-compat.patch`, keeping the exact `v0.8.0` C ABI and leaving macOS's
    `nix/mlx/default.nix` untouched. `nix/mlx/rocm-cpu-allocator.patch` adds a host
    `posix_memalign`/`std::free` allocator fallback (`device = -2`) and host `AtomicEvent`
    counter when `!rocm::is_available()` so CPU-only MLX checks run cleanly in GPU-less
    `provable` sandboxes and on non-AMD Linux hosts.
  - **Custom HIP kernels (`barz_mlx::Kernel`):** `nix/mlx/mlxc-v0.33-compat.patch` routes
    `mlx_fast_cuda_kernel_new` to `mlx::core::fast::hip_kernel`, allowing `barz_mlx::Kernel`
    to JIT-compile custom HIP kernels via `hipRTC` with the same total-threads grid/group
    convention as Metal. Qwen4's gated delta rule (`DELTA_RULE` in `models/qwen4/mlx.rs`) uses
    a 50-line HIP wave32 kernel (`__shfl_xor(..., 32)`) matching Metal's `simd_sum`; a pure
    MLX-op per-token recurrence was tried first and verified accurate (`KL 0.0116`, top-1
    `0.969` at 8-bit over 25,543 tokens) but took `456–524 s` vs. LiteRT WebGPU's `145 s`,
    motivating the fused HIP kernel.
  - **Whole-model Qwen4 >62.5 GiB GPU pool:** `max-framework` exposes a 62.5 GiB KFD GPU pool
    (125 GiB host RAM), so whole-model Qwen4-35B-A3B in BF16 (~70 GB) and float32 (~140 GB)
    stay macOS-only while all 4-bit (~19 GiB) and 8-bit (~36 GiB) Qwen4 text, vision, long,
    agent, and FFI suites plus float32 vision-tower embeddings run on `x86_64-linux`.
  - **Cross-runtime PyTorch float32 parity on `max-framework` (AMD Radeon 8060S `gfx1151`):**
    - LiftFeat (`barz-track::liftfeat_mlx`, `liftfeat_mlx_bench`): 3/3 GPU parity tests pass
      using the portable MLX graph (`cfg!(target_os = "macos")` gates Metal custom kernels).
      - **MLX ROCm FP32:** `ref desc max_abs = 6.52e-7 (mean 9.34e-8, cos = 1.00000000)`,
        `ref heat max_abs = 9.30e-6 (cos = 1.00000000)`, `live desc = 2.47e-6`,
        `live heat = 8.05e-6`, `279/279` mutual matches, `box_errs_px = [0.000, 0.000, 0.000]`.
        Warm `640 × 480` (`n = 30`): `forward_rgb+readback min 112.74 / p50 174.10 ms`,
        `pooled_heatmap min 51.52 / p50 63.12 ms`, peak `1548.2 MiB` (portable MLX `conv2d`
        without fused HIP kernels; LiteRT WebGPU FP32 is `net_run p50 8.20 ms`,
        `features_with_grid p50 16.98 ms`, `pooled_heatmap p50 15.34 ms`, `279/279` matches,
        and remains the latency recommendation on Linux).
      - **MLX ROCm FP16:** `ref desc max_abs = 8.55e-4 (cos = 0.99999925)`,
        `ref heat max_abs = 3.16e-2 (mean 4.92e-5, cos = 0.99998456)`, `live desc = 2.02e-3`,
        `live heat = 1.88e-2`, `278/279` mutual matches, `box_errs_px = [0.879, 1.211, 0.614]`;
        warm `forward_rgb+readback min 101.42 / p50 111.93 ms`, `pooled_heatmap p50 54.99 ms`,
        peak `1027.0 MiB`. Linux FP16 heatmap bound is set to `4e-2` (macOS stays `2e-2`).
    - DA2 Small (`barz-track::da2`): 4/4 passed; F32 Pearson `>= 0.999999` (`2.85 s`).
    - Gemma 4 E2B text (`gemma4_mlx`, 3,090 tok): F32 top-1 `1.000`, KL `0.0000` (`173.5 s`);
      4-bit QAT top-1 `0.852`, KL `0.2256` (`52.6 s`); 4-bit top-1 `0.750`, KL `0.5982` (`46.4 s`).
    - Gemma 4 E2B 26k long (`gemma4_long`, 1,413 pos, 13 calls): MLX ROCm F32 top-1 `1.000`,
      KL `0.0000`, 13/13 calls (`145.2 s`); MLX ROCm 4-bit QAT top-1 `0.892`, KL `0.1484`,
      9/13 calls (`46.3 s`); MLX ROCm 4-bit top-1 `0.838`, KL `0.3410`, 6/13 calls (`42.3 s`);
      LiteRT WebGPU top-1 `0.825`, KL `0.4117`, 5/13 calls (`60.1 s`).
    - Gemma 4 E2B vision (`gemma4_vision_reference`): MLX F32 row cos `1.000000` (`27.9 s`);
      MLX 4-bit QAT top-1 `0.830`, KL `0.1868` (`8.1 s`) vs. LiteRT WebGPU top-1 `0.816`,
      KL `0.3709` (`7.4 s`).
    - Gemma 4 E2B audio (`gemma4_e2b_audio` / `gemma4_litert_audio`): MLX F32 top-1 `1.0000`,
      KL `0.0000036`; MLX 4-bit QAT + BF16 Conformer top-1 `0.9191`, KL `0.11755` (`275.6 ms`
      for 30 s clip); LiteRT WebGPU top-1 `0.9007`, KL `0.26681` (`203.8 ms` for 30 s clip).
    - Gemma 4 12B (`gemma4_12b_mlx`, `gemma4_12b_vision`, `gemma4_12b_mlx_agent`): 8-bit text
      top-1 `0.923`, KL `0.0521`, ppl `0.9679` (`380.3 s`); BF16 vision embedder worst row
      cos `0.999887`, post-image top-1 `0.9697`, KL `0.00230` (`109.7 s`).
    - Qwen4-35B-A3B (`qwen4_reference`, `qwen4_mlx`, `qwen4_mlx_vision`, `qwen4_litert_long`,
      `qwen4_long`, `qwen4_mlx_agent`): short text (3,074 tok) LiteRT WebGPU top-1 `0.843`,
      KL `0.1710` (`316.1 s`) vs. MLX ROCm 4-bit top-1 `0.866`, KL `0.1189` (`447.8 s`) vs.
      MLX ROCm 8-bit top-1 `0.937`, KL `0.0277` (`329.5 s`); vision embeddings worst cos
      `0.9999998–1.0000000`; 25.5k long LiteRT WebGPU top-1 `0.915`, KL `0.0913`, 11/14 calls
      (`145 s`) vs. MLX ROCm 4-bit top-1 `0.919`, KL `0.0657`, 10/14 calls vs. MLX ROCm 8-bit
      top-1 `0.969`, KL `0.0116`.
  - **Linux float32/BF16 test bounds & `barz-avspeech` synthetic scale:** `gemma4_e2b_audio`
    Conformer F32 `rel_rms` bounds widen slightly on Linux for ROCm FMA / OpenBLAS rounding
    (`5e-5` isolated, `1.5e-4` non-sine, `2.5e-3` pure-sine L11; `cos >= 0.9999999`);
    `gemma4_12b_mlx` cut-back allows `0.15` KL at cuts `513`/`700` for `hipBLASLt` BF16
    second-chunk GEMM tiling (`one == other` bit-exact and `cut 899 = 0.0e0`); and
    `barz-avspeech`'s `synthetic_tensors` raises the 4-stage ResNet conv scale from `0.05` to
    `0.25` because `0.05^3` shrunk visual features `16,000x` below LayerNorm'd audio, making
    exact float32 `DelayFrames(10)` vs. `AdvanceFrames(10)` round to `0` (`< 1 ULP` of `f32`).
  Measured at the commit adding this entry (`git log -S 'AMD ROCm (gfx1151, TheRock 10.2.0)' -- docs/decisions.md`)
  on `max-framework`: `provable prove --brief --staged`.

## Quantization and conversion

- **2026-12-16 — ML models go to the binary cache uncompressed.** xz spent most of an hour
  on Gemma 4's weights before uploading a byte; weights barely compress.
  Measured at `cfd4f1b` on the M5 Mac: `provable prove --builds`.
- **2026-12-20 — Google's quantization-aware trained weights for MLX**
  (`gemma-4-E2B-it-qat-q4_0-unquantized`, public, not gated), converted by `mlx-lm` in the
  groups of 32 they were trained for: against the published reference top-1 0.824 and mean
  KL 0.280, where the published weights rounded are 0.746 and 0.599 and barz's LiteRT
  bundle 0.755 and 0.595. Groups of 32 are half a bit a weight more than groups of 64 (5.0
  bits a weight, 2.9 GB): decoding about 9% slower, 330 MB more, measured alternately on a
  busy machine.
  Measured at `acf498a` on the M5 Mac: `provable run tests-gpu.barz-gen.gemma4_mlx`; the speeds, runs alternated on a busy machine: `cargo run --release -p barz-gen --example gemma4_mlx_bench -- MODEL_DIR stored` for each model.
- **2026-12-20 — The trained weights written exactly, not rounded again.** The
  quantization-aware trained weights are already on a 4-bit grid in each group of 32: at
  most 16 values, on steps of the group's largest magnitude over 8 or over 7, all 145
  million groups (llama.cpp's Q4_0 rule alone, the largest at −8, fits about 60%; the
  largest at +7, the rest). Rounding them as `mlx-lm` does, by each group's range, moved
  three groups in five off it, by a quarter of a step on average, and cost a mean KL of
  0.056 against the published reference (0.280 against 0.224). Read off the grid and
  written as MLX's scale and bias (`qat_exact.py`), the model at 4 bits is the trained
  model: against its own reference top-1 0.986, mean KL 0.0007, perplexity ratio 1.001;
  against the published one 0.853, 0.225 and 0.335, the trained weights' own 0.854, 0.224
  and 0.335. Some weights (2.46 of 4.63 billion) do not come back bit for bit, a scale of a
  largest magnitude over 7, or a bias of some levels of a step, being rounded to the 16 bits
  MLX keeps it in: by a tenth of a step at most (0.098), which moves no measure.
  Measured at `6ae1d4b` on the M5 Mac: `provable run tests-gpu.barz-gen.gemma4_mlx`, and the build's `exact.json` (`nix build --no-link .#gemma-4-e2b-it-qat-mlx-4bit`).

## iOS

- **2026-12-17 — On iOS the test app has its own App ID with the increased-memory-limit and
  extended-virtual-addressing entitlements.** Without them the 2.8 GB bundle ran out of
  address space; the wildcard profile cannot carry them.
- **2026-12-17 — Device tests run one launch per test.** The kills that remained on the
  iPhone were iOS's launch watchdog (`0x8BADF00D`, 20 s), not memory: a test binary never
  finishes launching. Load and drop cycles hold nothing (files close, LiteRT frees its
  memory, Metal frees the GPU's within a second; on the Mac malloc keeps about 0.4 GB of
  freed large blocks, which `MallocLargeCache=0` at launch prevents). (Superseded
  2026-12-18: the test binary is the app.)
  Measured at `651f1aa` on the iPhone 16 Pro and the M5 Mac; command unknown.
- **2026-12-18 — iOS is checked: its builds by the gate, its tests on a phone when named.**
  Until now nothing built barz for iOS but a person running a script, and a test that did
  not compile for iOS (the transformers one) sat unnoticed. `ios-build` is a host check the
  gate requires; `ios-tests` runs on the attached phone when asked and is not required,
  since a required check with no phone attached would hold every commit.
- **2026-12-18 — A test binary is an app by its entry point, not by a second program.** iOS
  lets an app start no other process and load no executable, so a host app cannot run a
  test binary; the harness has to be in the app's own executable. Linking a small
  Objective-C entry into each test binary (`-e`, through the target's `rustflags`) does
  that with no change to any test and no harness of barz's own. It replaces one launch per
  test. iOS now also refuses an app that has not taken up scenes, so the host declares one.
- **2026-12-18 — barz ships to an app as XCFrameworks with module maps**, not loose
  libraries and a bridging header: one folder per library holds both a device's and the
  simulator's, Xcode embeds and signs the dynamic ones, and Swift imports the C interface
  by name.
- **2026-12-29 — Keep the simulator for BarzCamera's event tests.** We dropped the
  proposed Rust simulator runner. It would exercise the simulator's LiteRT libraries,
  but most cases repeat the Mac tests on the same GPU. Only the phone exercises the
  device libraries, GPU and memory limits together. Keep building both XCFramework
  slices and running the Rust suite on the phone.
- **2026-12-26 — `ios-sim-tests` runs `BarzCamera --selftest-events` in the Mac gate inside
  an isolated CoreSimulator `--set`.** `scripts/ios/sim-tests.sh` always refreshes the
  XCFrameworks from the commit's source (`build.sh xcframeworks`, incremental via Cargo, so a
  reused `ios-build` cache slot from another commit can never link stale libraries against
  this commit's Swift), builds the `arm64` simulator slice (`scripts/ios/build.sh app-sim`),
  creates a unique temporary CoreSimulator device set (`simctl --set`), runs `BarzCamera
  --selftest-events` via `launch --console-pty` with a hard per-step timeout (`90 s`) and
  direct child-PID signaling, requires both exit status `0` and an exact `selftest-events: ok`
  line, and bounds cleanup (`shutdown all` / `delete all`), retaining and reporting the owned
  set path if `create` was interrupted/timed out or if device listing is uncertain (never
  touching the default simulator inventory, failing plainly if no iOS Simulator runtime is
  installed). Check timeout in `flake.nix` is `1800 s` to cover a cold build. `--console-pty`
  is required because non-TTY `simctl launch --console` dropped stdout on 5/5 quick-exit runs
  where `--console-pty` printed `5/5`.
  - **Initial 11-run timing & reliability trial (`iOS-27-2`, `iPhone-11`, M5 Max Mac, at
    `426957c`):** cold run (fresh `sim-app`, reusing `xcframeworks`) **`33.9 s`**; **10
    consecutive warm runs: `10/10` passed**, min `23.8 s`, median `27.4 s`, max `49.9 s`,
    `0` leftover simulator sets.
  - **5 consecutive warm runs with unconditional `xcframeworks` refresh:** **`5/5` passed**,
    `26.8 s · 26.9 s · 28.9 s · 26.3 s · 30.3 s` (build `5.0–5.9 s`, total median `26.9 s`,
    max `30.3 s`). A stale-library test (planting a marker and corrupting `libbarz_camera.a`
    in the slot) rebuilt cleanly from current source and passed.
  - **Separate cancellation & timeout trials:** (a) deterministic fake `create` with `SIGTERM`
    to the shell PID only (`exit 143`) and `--timeout 1` (`exit 142`) both killed the child
    immediately and retained the owned set with a reconciliation warning; (b) real mid-boot
    `SIGTERM` (`exit 143`) left `0` `simctl` processes (`pgrep`) and `0` leftover
    `barz-sim-set.*` directories, with default simulator count unchanged (`14 -> 14`).
  Measured at `426957c` and the follow-up commit
  (`git log -S 'warm runs with unconditional' -- docs/decisions.md`) on the M5 Max
  Mac: `BARZ_IOS_OUT=... ./scripts/ios/sim-tests.sh` and `provable run ios-sim-tests`.

## Android

- **2026-12-19 — Android is built in Nix, with the SDK's licence accepted in the flake.**
  The owner accepted it (2026-12-19); the flake says so for the one package set the NDK
  comes from, so no machine needs its own setting or an impure build. LiteRT for Android is
  a derivation (the NDK is Nix's, where iOS's compiler is the machine's), and
  `android-build` an ordinary check, not a host check.

## Build, tests and provable

- **2026-12-30 — Keep unrelated workspace members out of Cargo test inputs.**
  Adding the independent VAD crate invalidated even Qwen tests. Removing the root
  manifest from test data alone would still leave workspace membership in every
  binary's Cargo metadata. Take Provable `33df7482` and narrow the runtime data
  together. Keep the real manifest as a compile input, resolve family filters over
  the whole workspace and independently check the split with nextest. No required
  test moves out of the gate.

- **2026-12-17 — Tests are run by hand with nextest**, as the checks run them: plain `cargo
  test` runs tests on threads of one process, where two GPU tests' captures of standard
  error hung each other.
- **2026-12-18 — provable's commands as it now names them**: `provable prove`, `provable
  admit --only-judge` (at first `provable job gate`, the same day), `provable prove
  --builds` (at first `provable job build`).
- **2026-12-20 — A test runs again only for what it reads.** Of 29 runs of the Qwen4 GPU
  tests, 24 were for a changed binary and 4 for files they never read. The tests read
  nothing of the tree when they run but what nextest needs, so provable's `lib.cargo` is
  given that alone as their `data` (it was the whole source tree). And the checks build
  without incremental compilation: with it, the same sources rebuilt gave the Qwen4 test
  binary other bytes, and so did a doc comment reworded; without it, both give the same
  binary, and only an edit that moves lines of code the binary links (its panics name
  lines) changes it. A test-data change still runs every test, the data being in the one
  shell every test is keyed by (a request to provable: data declared for each binary). The
  binaries also hold the path of the folder they are built in, which is named by the
  shell; mapping it away (`--remap-path-prefix`; Cargo's `trim-paths` is nightly only in
  1.99 and 1.100) waits until a shell change no longer runs every test anyway.
  Measured at the commit adding this entry (`git log -S 'runs again only for what it
  reads' -- docs/decisions.md`) on the M5 Mac: `provable show keys`, and the Qwen4 test
  binary's sha256 after single edits (`cargo test --no-run -p barz-agent --test
  qwen4_agent`, with and without `CARGO_INCREMENTAL=0`).
- **2026-12-20 — The Qwen4 GPU tests are slow in a check for want of Metal's shader cache.**
  One test takes 12.5-13.8 s by hand and 280.6 s under `provable run`: the test 5 s, the
  rest Metal compiling the decoder's three graphs' shaders, since a confined check cannot
  write Metal's per-user cache. LiteRT's own cache of its programs (`keep_gpu_programs`, in
  a kept folder) filled and saved nothing: Metal still compiles their source. Asked of
  provable: a GPU check allowed a private Metal cache. The kept programs' name now holds a
  digest of the GPU options too, so programs compiled under other options are not loaded.
  Measured at the commit adding this entry on the M5 Mac: `provable run
  tests-gpu.barz-agent.qwen4_agent` with SELECT_TESTS naming
  `calls_a_tool_and_answers_from_its_result_over_two_turns_on_the_gpu`, against `cargo
  nextest run -p barz-agent --test qwen4_agent` the same.
- **2026-12-20 — The Qwen4 GPU tests are fast again, with a Metal cache of the check's own**,
  which provable now gives a GPU check on macOS (its c7f17b8). The seven tests: 2,975 s
  before, 241 s with the cache new and empty (in a whole gate, other checks perhaps beside
  it), 140.5 s with it filled and nothing else changed. This closes what the entry above
  asked for; a test split to suit the cache was considered and is not needed.
  Measured at `7fe7718` on the M5 Mac: `provable prove --recheck
  tests-gpu.barz-agent.qwen4_agent` (filled); the 241 s and the 2,975 s are the gates of
  `7fe7718` and `7c3ee4e`.
- **2026-12-20 — A test whose data is missing fails in a check, and skips elsewhere.** Nineteen
  test files each had their own helper that returned early when a data variable was unset, so
  a check that lost one would have passed having tested nothing. There is one helper
  (`barz_testing::absent`), strict where `BARZ_DATA_REQUIRED` is set, which the checks' shell
  does for every test alike, whatever a test's own data is declared to be. With
  `BARZ_QWEN4_TOKENIZER_TESTDATA` taken out of that shell, the 7 tests of
  `tests.barz-gen.qwen4` fail and name it; in the development shell, without it, the same 7
  "pass" in 15 ms.
  Measured at the commit adding this entry (`git log -S 'fails in a check, and skips
  elsewhere' -- docs/decisions.md`) on the M5 Mac: that variable's lines taken out of
  `flake.nix`, then `provable prove tests.barz-gen.qwen4`.
- **2026-12-20 — Each test binary is given its own test data, and runs again only for that.**
  All of it was in the one shell every test is keyed by, so any new dataset ran every test
  (the entry of the same day on what a test reads says so; this supersedes that part). The
  flake now lists what each binary reads (`testVariables`), and provable's `lib.cargo` gives
  it (`members`, its 3eac0b3). `BARZ_DATA_REQUIRED` stays in the shell, not among them, so a
  provable too old to know `members` fails the tests and does not skip them. On whole gates
  of 87 checks, one dataset at another store path with the same files each time: nothing
  changed, none ran (3 s); an unrelated dataset given to one small binary, that binary's 2;
  Qwen4's bundle, the 10 that read it, none of them Gemma 4 on MLX; Gemma 4's MLX weights,
  the 4 that read them, no Qwen4 agent; the test images both families share, the 14 that
  read them. With the images not listed for `barz-agent.qwen4_agent` its two image tests
  fail and name the variable, and the check has no pass.
  Measured at the commit adding this entry (`git log -S 'is given its own test data' --
  docs/decisions.md`) on the M5 Mac: a dataset in `testEnv` wrapped in `pkgs.symlinkJoin`,
  then `provable prove`.
- **2026-12-20 — One GPU check at a time on a machine.** nextest runs the GPU tests of one
  binary in turn, but provable ran the binaries' checks side by side, four at most, and in
  one gate macOS stopped a command buffer of Gemma 4's float32 load on MLX as too slow
  (`kIOGPUCommandBufferCallbackErrorTimeout`) while `gemma4_long` had the GPU too. That they
  got in each other's way is inferred from the overlap; it was seen once. They now take a
  machine-wide lock (`exclusive = [ "gpu" ]`), which is no part of a key.
  Seen in run `20261221T021754806Z-29495` on the M5 Mac.
- **2026-12-22 — A push of `main` is judged first, by a Git hook.** `7cb84ff` was pushed
  though its gate had failed clippy: provable had said so on its first lines and in its exit
  status, and what was read was the end of the output and the status of the `tail` that cut
  it. `.githooks/pre-push` asks `provable admit --only-judge` about the commit and refuses
  it if not admitted; it runs nothing and takes a few seconds. A checkout turns it on
  itself (AGENTS.md): Git takes no hooks from a repository, and provable refuses a shell
  with a `shellHook`.
- **2026-12-22 — A commit lands only once x86_64-linux has passed too, and the gate pushes
  it.** Linux was checked by hand, so `main` could move for days without it, and a person or
  an agent pushed what the gate had admitted. The gate now asks max-framework, takes passes
  only if that machine's key signed them, and pushes. It waits up to two hours: five
  whole runs there took 6 (most of it reused), 37, 38, 48 and 66. The pre-push hook judges with
  `--no-channel`: `--only-judge` alone also publishes and lands, so inside the gate's own push
  it would have pushed again, without end (read in provable's code at `55b909d`).
  Measured on max-framework, the last at `ae8ac3d` (an id from before the repository was
  made public): `provable prove`, from each run's start to its last file in `.provable/runs`.
  Its first refusal, of `202a027`, was sound: 87 passes of Linux's 88 came back signed in 64
  minutes, and the long conversation on the CPU, measured until then on the Mac alone, made 4
  of 14 calls token for token where its test asked for 5. It is as near the reference there
  as on the Mac (top-1 0.821 over all, 11 calls opened), so that count, which one other token
  changes, is bounded at 3; the bounds that tell a collapse stay.
- **2026-12-22 — The live transformers runs on 12 threads.** Its test took 32 to 35 minutes in
  six of seven Linux runs (13 in the other) and 2.3 on the Mac. torch takes 32 threads there,
  two to a core. One token of Gemma 4 E2B in float32, with the machine at a load of 26: 1,495
  ms with 32 threads, 181 to 216 with 16, 204 with 12, 277 with 8, 402 with 4. 12 leaves cores to
  what else runs, on either machine.
  Measured at `202a027` on max-framework: 12 tokens after a prefill of 300 at each
  `torch.set_num_threads`, transformers' eager attention.
- **2026-12-26 — Developer scripts consolidated into standalone `tools/barz-dev`; gate and
  Nix-internal shell scripts stay shell.** Nine of the 13 tracked `.sh` scripts (609 lines:
  `flatc.sh`, `barz-litert-sys/scripts/bindgen.sh`, `barz-mlx-sys/scripts/bindgen.sh`,
  `scripts/ios/provision.sh`, `scripts/ios/xcode-version.sh`, `scripts/macos/mirror.sh`,
  `scripts/ios/app.sh`, `scripts/ios/device-tests.sh`, `scripts/ios/run-on-device.sh`;
  unused `app.sh launch`, `app.sh records`, and `run-on-device.sh --each-test` dropped)
  were replaced by a standalone std-only crate (`tools/barz-dev`, 1,403 lines including unit
  tests, kept outside the Cargo workspace via its own `[workspace]` so tool edits do not
  invalidate `cargoSrc` or `iosSrc`, and checked for rustfmt, clippy, and unit tests in
  `packages.barz-dev` / `provable.checks.barz-dev`). The remaining five shell files stay
  shell (527 lines total: `scripts/ios/build.sh` 208, `scripts/ios/sim-tests.sh` 217,
  `nix/litert/build-ios.sh` 44, `nix/mlx/xcrun.sh` 48, `scripts/ios/xcode-clang` 10):
  porting took roughly 1.8–2.3 lines of Rust per line of shell, `build.sh` and
  `sim-tests.sh` already work and guard every landing (routing them through the shared
  `barz-dev` binary would re-key `ios-build` and `ios-sim-tests` on unrelated `mirror` or
  `regen` edits via the command store path), and `nix/mlx/xcrun.sh` stays until the next
  MLX bump to avoid changing `provable.builds.mlx`.
- **2026-12-27 — One Rust for everything, the version provable gives every project**
  (`provable.lib.rust`), with iOS's and Android's standard libraries added to it. It replaces
  three: nixpkgs' for the checks and `barz-dev`, and two of fenix's for iOS and Android, a
  version apart, so what clippy and the tests passed was not what the phone's build used. A
  new Rust arrives with a take of provable and runs every Rust check again. If one breaks
  barz, the flake says so in `provable.differs.rust`, with the reason, and stays at its own.
- **2026-12-29 — Whole-model Qwen4 float32 GPU tests run weekly (`tests-float32`), not on
  every landing.** Three tests in `barz-gen` load the entire 35B Qwen4 model in float32
  (`76.0 GiB` MLX peak on the 128 GiB M5 Max Mac) and dominate gate wall time while varying
  sharply with macOS GPU/memory state (`a_long_conversation_in_float32` ranged from `267 s`
  to `3,264 s` across recorded runs and stalled inside `IOGPUMetalCommandQueue
  submitCommandBuffers:count:` even on the same binary, while the 4-bit and 8-bit long
  tests stayed steady at `60–90 s`). In a clean gate run (`20261229T084912385Z-32744` on the
  M5 Max Mac):
  - `barz-gen::qwen4_long` `a_long_conversation_in_float32_on_the_gpu_follows_the_reference`:
    `2,981 s`
  - `barz-gen::qwen4_mlx_vision`
    `distributions_with_images_in_float32_on_the_gpu_are_the_references`: `731 s` (`3,438 s`
    and `3,547 s` in other runs)
  - `barz-gen::qwen4_mlx`
    `qwen4_next_token_distributions_in_float32_on_the_gpu_are_the_references` (renamed from
    `next_token_distributions_in_float32_on_the_gpu_are_the_references` so `test(=...)`
    stays unique alongside Gemma 4's test of that name, since `provable.lib.cargo` evaluates
    family filters against single-binary metadata where `binary_id(...)` rejects every other
    binary): `696 s`
  - The other 12 GPU tests in those three binaries took about `630 s` together.

  On macOS, `flake.nix` splits exactly those three tests into `tests-float32`
  (`provable.lib.cargo`'s `apart.float32`, keeping `gpu = true`, `BARZ_GPU_REQUIRED = "1"`,
  and `exclusive = [ "gpu" ]`) with `on.every = 604800` (one week), which removes them from
  `provable.targets.main` while `provable status` tracks when the family is overdue and
  `provable prove --due` or `provable prove tests-float32` runs it. A fast CPU check
  `float32-split` (required in `main` and a `needs` of `tests-float32`) verifies on
  `compile`'s output that every declared `(binary_id, test)` matches once, no extra test
  enters `tests-float32`, pairwise overlaps across `tests`, `tests-gpu`, and `tests-float32`
  are empty, and their union equals all non-ignored workspace tests, so a misspelt, renamed,
  or colliding test name fails in the gate rather than disappearing silently. Everything
  else stays in the gate: `residual_streams_in_float32_on_the_gpu_are_the_references`
  (~`11 s`) and `embeddings_in_float32_on_the_gpu_are_the_references` (~`2 s`), which check
  float32 math against the reference; `next_token_distributions_in_the_published_floats`
  (BF16); all 4-bit and 8-bit tests including long conversations; Gemma 4's float32 tests;
  and all LiteRT tests.

  What the gate no longer catches on every landing: a whole-model Qwen4 float32 drift too
  small to show up in BF16 or quantized scores, or drift that appears only in long float32
  contexts beyond what `residual_streams_in_float32` and `embeddings_in_float32` cover.
  Policy: the lander runs `tests-float32` at least weekly whenever `barz-gen`, `barz-mlx`
  or the MLX pin have changed since its last pass, and always **before** landing an MLX
  version bump, a change to the float32 path, or a change to those tests or their reference
  data. A failure in `tests-float32` blocks further `barz-gen` and `barz-mlx` landings until
  it is explained.
  Measured at `3352a74` on the M5 Max Mac: gate run `20261229T084912385Z-32744` (and
  `1abbd57` / `8c6a54c` variance runs of `qwen4_long`); split verified by `provable prove
  float32-split`.

## Generation and sampling

- **2026-12-20 — The sampler picks its top k before sorting.** It sorted the whole
  vocabulary for every sampled token, 262,144 logits: 5 ms, more than Gemma 4 E2B takes to
  make them. With the `top_k` selected first a sampled generation went from 93 tokens a
  second to 183 on MLX, on any runtime's logits. A sampler without a `top_k` still sorts
  them all.
  Measured at `7d33d0f` on the M5 Mac: `cargo run --release -p barz-gen --example gemma4_mlx_bench -- $(nix build --no-link --print-out-paths .#gemma-4-e2b-it-mlx-4bit) stored` (its sampled rows).

## Relative depth

- **2026-12-27 — Depth Anything V2 Small on MLX.** The pinned Small checkpoint is
  Apache-2.0. Other sizes have separate terms. We excluded research-only Depth Pro.
  MLX shares the Mac runtime and encoder operations already used for DINOv3. The
  upstream PyTorch implementation provides an independent numerical reference.
  Keep depth relative and independent of prior frames so a caller controls calibration, smoothing and camera changes.
  With float16 throughout, the disk missed the mean absolute error limit of 0.003 times
  the reference maximum minus minimum (0.00409 absolute error on a range of 1.2259,
  or 0.334% against a limit of 0.3%). Keeping the decoder in float32
  brought it to 0.00347 (0.283% of the range, 94% of the limit). A GPU, MLX or
  macOS change could exhaust that margin. Investigate a failure before
  changing the implementation and keep the threshold fixed. The all-half run was
  exploratory. Measured at `c9982a4` on M5 Max: `provable run tests-gpu.barz-track.da2`.

- **2026-12-27 — Check the final map and quantify the live resize.** The live
  630×350 grid and the official processor on the tiled 1920×1080 coffee image gave
  correlation 0.979749 and raw mean absolute difference 4.63% of the official range
  after resizing both to the input frame. Both runs used the PyTorch reference.
  This measures disagreement between profiles. There is no ground truth or flicker
  measurement here. Keep the live grid bounded and compare the complete MLX prediction,
  including both resizes, to PyTorch at that same grid.

  Mixed GPU errors against float32 PyTorch, before output resize, in raw model units.
  The location is the zero-based column and row of the largest absolute error.

  | Fixture | p99.9 | Maximum | Location |
  | --- | ---: | ---: | --- |
  | Wide | 0.00897 | 0.01399 | 226, 247 |
  | Disk | 0.01236 | 0.01521 | 159, 122 |
  | Coffee | 0.00941 | 0.04109 | 245, 316 |
  | Rocket | 0.01128 | 0.02779 | 59, 386 |
  | Tiled coffee | 0.01048 | 0.03330 | 52, 29 |

  Measured at `ca3c920` on M5 Max: `provable run tests-gpu.barz-track.da2`
  for grid errors and the benchmark below for the profile comparison.

- **2026-12-27 — Allow for variation in depth latency.** Three alternating pairs of
  mixed and float32 runs, each with four warmups and 40 timed predictions, gave the
  following ranges in milliseconds. The GPU lock was held for each invocation. A visualization app
  remained open throughout. Its GPU use was not measured. The lock does not exclude other apps
  and these measurements do not identify the cause of the slowest frames.

  | Input | Encoder | Median range | p95 range |
  | --- | --- | --- | --- |
  | 640×360 | float16 | 10.29–15.48 | 21.45–24.75 |
  | 640×360 | float32 | 12.44–18.35 | 23.04–27.82 |
  | 1920×1080 | float16 | 18.13–25.98 | 27.23–32.37 |
  | 1920×1080 | float32 | 21.86–25.86 | 29.43–33.94 |

  Prefer the float16 encoder and float32 decoder for live frames. This reduced
  peak MLX allocation from 682 to 523–525 MiB at 640×360 and from 704 to 548 MiB at
  1920×1080. Repeating identical pixels gave identical depth. Times include RGB
  preprocessing and synchronous readback. Measured at `1215fa0` on M5 Max:

  ```sh
  model=$(nix build --no-link --print-out-paths .#da2-small)
  refs=$(nix build --no-link --print-out-paths .#da2-reference)
  for run in 1 2 3; do
    for dt in mixed float32; do
      /usr/bin/lockf -k ~/.local/state/barz/mac-gpu.lock cargo run --release -p barz-track --features mlx --example da2_bench -- "$model" "$refs" "$dt"
    done
  done
  ```

## Speech transcription

- **2026-12-29 — Whisper large-v3-turbo in a dedicated `barz-whisper` crate on MLX; recommend
  `Dtype::Float16` over `BFloat16`.** Implemented as a standalone crate (`crates/barz-whisper`,
  no default runtime dependencies, opt-in `mlx` feature on macOS, zero `barz-mlx` edits) so
  Whisper changes do not re-trigger `barz-gen` / `barz-agent` GPU tests. Inputs longer than
  `480,000` samples (30 s at 16 kHz), empty audio, and non-finite samples are refused
  explicitly rather than silently truncated.
  - **Provenance (checked separately):**
    - Reference code: Hugging Face `transformers 5.22.1` (Apache-2.0: `modeling_whisper.py`,
      `feature_extraction_whisper.py`, `tokenization_whisper.py`), pinned in Nix and used by
      `nix/testdata/hf_whisper_reference.py` to generate local CPU float32 comparison tensors.
    - Checkpoint (local only, never in Git or `provable.builds`):
      `openai/whisper-large-v3-turbo`, commit `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`,
      MIT license, `model.safetensors` (`1,617,824,864` bytes, stored in `float16`, SHA-256
      `542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1`).
    - Evaluation inputs: two real speech WAVs (`andrew_keen.wav` 6.07 s, `jim_stolze.wav`
      10.73 s), three short spoken stage commands synthesized locally via macOS `say`
      (`cmd_piano`, `cmd_symmetry`, `cmd_bananas`), and three 3 s non-speech clips (`silence`,
      440 Hz `tone`, low-level `noise`), each run plain and with
      `initial_prompt = "Viz, Cosmic Piano, symmetry, bananas, nanotexture."` (`16` runs total).
  - **Front end and tokenizer parity:** pure-Rust `log_mel_spectrogram` matches PyTorch
    `WhisperFeatureExtractor` within `0.00e0–1.23e-5` max abs across all 8 clips (`41.4–42.2 ms`
    on M5 Max CPU). `WhisperTokenizer::encode_prompt` matches `WhisperTokenizer.get_prompt_ids`
    token-for-token (`17` tokens).
  - **Precision comparison on M5 Max Metal GPU (warm single readings via
    `examples/whisper_check.rs`, against PyTorch CPU float32 reference):**

    | dtype | load | active / peak | enc (30 s) | dec (7–37 tok) | enc cos | first-logit cos | exact toks (16 runs) | rep punct |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | `f32` (`--no-tf32`) | 104 ms | 3,162 / 4,401 MiB | 209–214 ms | 4.8–94.9 ms | `1.0000000` | `1.0000000` | **16 / 16** | 0 / 16 |
    | `f16` (native) | 60 ms | 1,619 / 2,305 MiB | 52–61 ms | 2.8–54.0 ms | `0.992–0.996` | `0.999985–0.999997` | **15 / 16** | 0 / 16 |
    | `bf16` | 114 ms | 1,619 / 2,305 MiB | 53–59 ms | 2.7–54.0 ms | `0.943–0.970` | `0.99966–0.99997` | 13 / 16 | 0 / 16 |

  - **Findings & dtype choice (`Dtype::Float16` recommended):**
    1. **`initial_prompt` biasing works:** on `cmd_piano`, plain decoding emits `"Vis, Cosmic
       Piano."` while prompted decoding emits `"Viz, Cosmic Piano."`; on `cmd_symmetry`,
       prompting fixes `"in nanotexture"` to `"and nanotexture"`; ordinary speech
       (`andrew_keen`, `jim_stolze`) is unchanged.
    2. **Float16 beats BFloat16 decisively:** `f16` matches the checkpoint's stored precision,
       cuts memory in half (`2,305 MiB` peak) and encoder time 3.8× (`~58 ms`, `~110 ms` total
       for a short command), hits `15/16` exact token matches (the sole difference is title
       casing on `cmd_symmetry [prompted]`), and shows `0/16` repeated-punctuation runs (unlike
       PyTorch MPS FP16). By contrast, `bf16` drops `"Viz,"` on `cmd_symmetry [plain]` and
       hallucinates `"Sous-titrage Société Radio-Canada"` on prompted silence and `"Ssad."` on
       prompted noise.
    3. **Silence / non-speech caveat:** because `generation_config.json` includes `eos`
       (`50257`) in `begin_suppress_tokens`, greedy decoding cannot stop at step 0, so
       silence/tone/noise emit a short token (`"you"`, `"Thank you."`, `"."`) in both PyTorch
       and MLX `f32`/`f16`. Live callers should apply energy/VAD silence gating before calling
       Whisper.
  The speech WAVs come from `nix/testdata/gemma4-12b-audio-clips.nix` (CC0). For the
  three commands use the Mac's default voice with `say -o NAME.aiff "TEXT"` then
  `afconvert -f WAVE -d LEI16@16000 -c 1 NAME.aiff NAME.wav`. The texts in order are
  “Viz, Cosmic Piano.”, “Viz, enable symmetry and nanotexture.” and “Viz, shower of
  bananas.” Keep the synthesized audio and derived references local. The voice can
  vary across machines.

  Measured at `8782fbb` on the M5 Max Mac:
  `python3 nix/testdata/hf_whisper_reference.py --model <whisper-large-v3-turbo> --out-dir
  <ref> --prompt "Viz, Cosmic Piano, symmetry, bananas, nanotexture."
  --clip andrew_keen=andrew_keen.wav --clip jim_stolze=jim_stolze.wav
  --clip cmd_piano=cmd_piano.wav --clip cmd_symmetry=cmd_symmetry.wav
  --clip cmd_bananas=cmd_bananas.wav --clip silence=silence --clip tone=tone --clip noise=noise`, then
  `cargo run --release -p barz-whisper --features mlx --example whisper_check -- --model
  <whisper-large-v3-turbo> --ref-dir <ref> --dtype f32|f16|bf16 --device gpu --warmup` (with
  `--no-tf32 --check-f32-limits` for `f32`).
- **2026-12-30 — Expose `token_logprobs`, `avg_logprob`, and `no_speech_prob` on
  `barz_whisper::Transcript`; do not rely on `no_speech_prob` alone for
  `whisper-large-v3-turbo`.** Downstream integration with `initial_prompt` biasing fixed
  domain misrecognitions but needed confidence scores to filter hallucinations on quiet or
  non-speech clips.
  - Average the log-probabilities after suppression across all decoded steps, including
    EOS if generated. Keep individual scores aligned with emitted tokens so that callers
    can inspect a short transcript without a high-confidence EOS obscuring the first score.
    Read the unsuppressed no-speech probability at the last start-of-transcript token.
    Accumulate softmax sums in `f64` to limit rounding error across the vocabulary.
  - On `openai/whisper-large-v3-turbo` (`41f01f3fe87f28c78e2fbf8b568835947dd65ed9`),
    CPU float32 matched PyTorch token IDs in all 16 runs and scores within `1e-4`.
    - `no_speech_prob` rounded to `0.000000` for speech, silence, tone and noise alike.
      Use a separate voice activity detector for live input.
    - On this sample, all 5 prompted speech/command runs scored `avg_logprob ∈ [-0.1790, -0.0342]`
      (`first_p ∈ [0.6612, 0.9730]`; unprompted speech/commands `[-0.4116, -0.1092]`),
      whereas all 6 non-speech runs (silence, 440 Hz tone, low-level noise, plain and
      prompted) scored `avg_logprob ∈ [-1.7459, -0.5194]` (`first_p ∈ [0.0365, 0.4165]`).
  Measured at `11ea603` on the M5 Max Mac (CPU) with the eight-clip reference generation
  command above, then
  `cargo run --release -p barz-whisper --features mlx --example whisper_check -- --model
  <whisper-large-v3-turbo> --ref-dir <ref> --dtype f32 --device cpu --check-f32-limits`.

  On Metal, the first token on prompted silence and tone differed from PyTorch by
  `0.000118` and `0.000104` in log-probability. Allow `2e-4` for Metal token scores,
  retaining `1e-4` for CPU token scores and both averages. Compare no-speech probabilities
  with relative tolerance `1e-3` since an absolute tolerance of `1e-4` would accept zero
  on every clip. Measured at `11ea603` with the integration changes on the M5 Max Mac
  using the same reference and `whisper_check` command with `--device gpu --no-tf32`
  in place of `--device cpu`. All 16 float32 token sequences matched on both devices.

## Voice activity detection

- **2026-12-30 — Run Silero v6.3 in pure Rust before transcription.** Whisper
  Turbo's no-speech score was near zero even for silence in the comparison above.
  A separate CPU detector lets callers skip transcription while keeping the GPU
  free. Use the upstream 16 kHz weights and embedded TorchScript for parity.
  Only the reference test needs PyTorch. Keep segmentation configurable because
  short commands and dictation have different pauses. The defaults are provisional
  pending microphone trials. Speech detection cannot identify the intended speaker.

## Human body rig

- **2026-12-29 — Check the CRC of each rig array on load.** A flipped bit in a
  coefficient can leave a valid float and silently change the pose. Use `crc32fast`,
  already in the workspace lock, to check the stored payloads once outside the frame loop.

- **2026-12-29 — Pure-Rust Apache-2.0 MHR evaluator in a standalone `barz-body` crate
  (Stage 1), verified on LOD 3 against `facebookresearch/MHR` `v1.2.2`.** Implemented in
  `crates/barz-body` with a Rust reader for official uncompressed `rig.npz` and
  `lod<N>.npz` archives so body-rig changes stay
  independent of `barz-mlx` and `barz-gen` GPU tests. SAM 3D Body weights (SAM License) and
  TorchScript (`assets/mhr_model.pt`) are kept completely out of Stage 1; any Stage 2
  image-to-MHR estimator waits for a separate provenance review of documented interfaces and
  checkpoint conversion.
  - **Provenance (checked separately):**
    - Reference code: `facebookresearch/MHR` release `v1.2.2`
      (`https://github.com/facebookresearch/MHR/archive/refs/tags/v1.2.2.tar.gz`,
      Apache-2.0, SHA-256 `d56ffb7d302fb0924fe3f357a1c0d5ac9a218c83024d7256ee88b3be2836f53a`),
      pure-PyTorch `mhr._model.MHR.from_files` (no PyMomentum or TorchScript), invoked by
      `nix/testdata/mhr_reference.py` to produce local comparison arrays.
    - Official per-LOD rig assets (local only, never in Git, Nix, or `provable.builds`):
      Apache-2.0 (`LICENSE.txt` inside every asset zip, SHA-256
      `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`, and Meta
      confirmation at `https://github.com/facebookresearch/MHR/issues/62`):
      - `mhr-assets-v1.json`: SHA-256
        `b937a5e5b5b0ba3775fd82b844b06fe317bdd9e8238a29b6cab05bd35cdfa22a`
      - `mhr-assets-v1-common.zip`: SHA-256
        `e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724` (contains `rig.npz`,
        SHA-256 `58edb549bda280c0f42a991b5d7f623cf5193c95afc524b252bf0c546de276b7`)
      - `mhr-assets-v1-lod3.zip`: SHA-256
        `69c5af01a245d4a9399a83b287f1fd66b6253c070607474d331023543865233c` (contains
        `lod3.npz`, SHA-256
        `9a30b3d9039cc23d19af6b87ba641430e7ed9c5fa437bdd7034e0305c6a82974`)
  - **LOD 3 parity against official PyTorch `MHR.from_files` (`4,899` vertices, `9,794`
    faces, `127` joints, `204` model parameters, `45` identity + `72` facial expression
    blendshapes, `3,000` pose corrective components; seeded deterministic non-neutral
    inputs, exact triangle face match `9,794 / 9,794`):**

    | case | `v_max_abs` (cm) | `v_rel_rms` | `jt_max` (cm) | `jq_max` | `js_max` |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | `neutral_corr` | `5.34e-5` | `6.16e-8` | `5.68e-14` | `2.22e-16` | `0.00e0` |
    | `neutral_nocorr` | `5.34e-5` | `6.16e-8` | `5.68e-14` | `2.22e-16` | `0.00e0` |
    | `body_pose` | `1.22e-4` | `9.63e-8` | `1.53e-5` | `5.96e-8` | `0.00e0` |
    | `hand_and_scale` | `4.58e-5` | `1.11e-7` | `1.91e-6` | `5.96e-8` | `0.00e0` |
    | `identity_and_face` | `1.07e-4` | `1.58e-7` | `5.68e-14` | `2.22e-16` | `0.00e0` |
    | `full_non_neutral_corr` | `1.37e-4` | `1.18e-7` | `3.05e-5` | `6.71e-8` | `0.00e0` |
    | `full_non_neutral_nocorr` | `1.22e-4` | `1.02e-7` | `3.05e-5` | `6.71e-8` | `0.00e0` |

    Pose correctives shifted vertices by up to `4.9891 cm` (`full_non_neutral_corr` vs
    `full_non_neutral_nocorr`) while staying within `1.37e-4 cm` of PyTorch.
  - **Single-thread CPU latency on M5 Max (LOD 3, `20` warmup / `200` timed iterations,
    load time `58.5 ms`):**
    - `MhrModel::evaluate` (`apply_correctives = true`): **`2.161 ms` median / `2.540 ms` p95**
    - `MhrModel::evaluate` (`apply_correctives = false`): **`0.198 ms` median / `0.231 ms` p95**
    - `PosedMesh::compute_vertex_normals`: **`0.027 ms` median / `0.034 ms` p95**
  - These timings cover rig evaluation alone. End-to-end latency also depends on the
    image encoder, body decoder, camera and pose heads, and any hand refinement crops.

  Measured at `914c627` on the M5 Max Mac:
  `python3 nix/testdata/mhr_reference.py --mhr-src <MHR-1.2.2> --assets <mhr-assets> --lod 3
  --out <ref_lod3.npz>`, then
  `cargo run --release -p barz-body --example mhr_check -- --assets <mhr-assets> --ref
  <ref_lod3.npz> --lod 3 --warmup 20 --iters 200`.

- **2026-12-30 — Opt-in SAM 3D Body (`facebook/sam-3d-body-dinov3`) in standalone
  `crates/barz-sam3d-body` under Meta's SAM License (Stage 2), paired with Apache-2.0 MHR
  LOD 1/3 and zero TorchScript.** This exception to the permissive-source preference keeps the
  estimator available to applications without putting the independent rig evaluator
  under SAM terms.
  - **License & artifact boundary:** All SAM-derived code lives exclusively in
    `crates/barz-sam3d-body` (`license-file = "LICENSE"` carrying Meta's SAM License plus
    `NOTICE`) with opt-in `mlx = ["dep:barz-mlx"]` and zero `barz-litert` dependency.
    `crates/barz-body` stays `MIT OR BSD-3-Clause` with no SAM-specific code (it gained only
    the general `MhrModel::evaluate_subset` helper). Checkpoints (`model.ckpt`), converted
    `model.safetensors`, reference tensors, and test photos stay strictly local and are never
    committed to Git, packaged in Nix, or pushed to `provable.builds`.
  - **Provenance (checked separately):**
    - Checkpoint (local user-supplied only, Meta SAM License):
      `facebook/sam-3d-body-dinov3` revision `11aaa346c7204874a1cbafe3d39a979080b2c55a`
      (`model.ckpt`: `2,109,129,346` bytes, SHA-256
      `b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf`; `model_config.yaml`:
      SHA-256 `1012fc3f39cb5e90e3f8fbadf7bded31604bfafdce0321d17a7c1a2d3f08b88d`; `LICENSE`:
      SHA-256 `b3a5a0e2d973ab80e6610ccf1cffc40756050d0ace3cd4fec879b3ec290b2e9b`).
    - Reference code (local parity generation only, Meta SAM License):
      `facebookresearch/sam-3d-body` commit `b5c765a0d89d789985e186d396315e7590887b94`.
    - Official Apache-2.0 MHR `v1.2.2` LOD 1 asset (local only, replacing TorchScript
      `assets/mhr_model.pt`): `mhr-assets-v1-lod1.zip` SHA-256
      `2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e` (contains `lod1.npz`,
      SHA-256 `c49cbd7cb05938c9c650b8f52a267769b23eb3a901c4eba272a66336eedebef4`). Verified
      against `assets/mhr_model.pt` on identical random pose/shape inputs: `18,439 × 3`
      vertices max abs diff `6.10e-5 cm`, `127 × 8` skeleton state max abs diff `0.0` exact.
  - **Recommended backbone dtype: `Float16` (decoder, camera encoder, and heads in `Float32`).**
    Evaluated against CPU `float32` `facebookresearch/sam-3d-body` (`b5c765a0`) paired with
    Apache-2.0 MHR LOD 1 on a local full-body dancer photo (active 3-crop hand refinement +
    keypoint-prompted body decoder + wrist IK fusion):

    | Device & backbone dtype | Mode (crops) | `backbone_out` cos | `mhr_model_params` cos | LOD 1 verts mean / max err | Warm median / p95 (`n=5`) | Peak MLX mem |
    | --- | --- | ---: | ---: | ---: | ---: | ---: |
    | CPU `f32` | `BodyOnly` (1) | `1.00000000` | `1.00000000` | `0.0003 / 0.0018 mm` | `1,789.6 ms` (1 run) | `3,699 MiB` |
    | CPU `f32` | `Full` (3) | `1.00000000` | `1.00000000` | `0.0011 / 0.0073 mm` | `5,416.7 ms` (1 run) | `3,699 MiB` |
    | GPU `f32` | `BodyOnly` (1) | `0.99999873` | `0.99999982` | `0.2441 / 0.7111 mm` | `133.9 / 141.3 ms` | `5,240 MiB` |
    | GPU `f32` | `Full` (3) | `0.99999873` | `0.99966994` | `0.4561 / 2.3159 mm` | `653.8 / 680.9 ms` | `5,255 MiB` |
    | **GPU `f16` (default)** | `BodyOnly` (1) | `0.99999772` | `0.99999987` | `0.1949 / 0.4871 mm` | `89.6 / 91.3 ms` (`165.5 ms` back-to-back) | `2,885 MiB` |
    | **GPU `f16` (default)** | `Full` (3) | `0.99999772` | `0.99967946` | `0.4517 / 2.6243 mm` | `476.4 / 485.0 ms` | `2,900 MiB` |
    | GPU `bf16` | `BodyOnly` (1) | `0.99988985` | `0.99999700` | `0.9099 / 2.8900 mm` | `176.3 / 181.6 ms` | `2,885 MiB` |
    | GPU `bf16` | `Full` (3) | `0.99988985` | `0.99964716` | `0.5886 / 2.5748 mm` | `486.5 / 500.8 ms` | `2,900 MiB` |

    `Float16` cuts peak GPU memory nearly in half (`2.89 GiB` vs `5.24 GiB`) while achieving
    4.6× lower `BodyOnly` vertex error than `BFloat16` (`0.19 mm` vs `0.91 mm`) and equal or
    better `Full` error (`0.45 mm` vs `0.59 mm`). On a second deterministic synthetic mannequin
    fixture (`hand_valid = false`), CPU `f32` matched to `0.0021 mm` mean / `0.0056 mm` max
    (`cos = 1.00000000`).
  - **Measured per-stage latency breakdown (1 body crop, GPU `f16`, M5 Max Mac):**
    - DINOv3 ViT-H/16+ backbone + mask + ray conditioning (1 crop): **`50.1 ms`** warm
    - 6-layer promptable body decoder + 6× subset MHR (468 vertices on LOD 1): **`28.9 ms`**
    - Final full-mesh MHR evaluation: **`8.6 ms`** (LOD 1, 18,439 vertices) or **`2.4–3.3 ms`**
      (LOD 3, 4,899 vertices; `BodyOnly` LOD 3 median **`85.7 ms`**, min `84.2 ms`).
    - `Full` mode runs 3 backbone crops (body + left hand + right hand) plus 2 hand decoders,
      optional keypoint-prompted body refinement, and wrist IK, scaling ~3–5× over 1-crop
      `BodyOnly` (`476.4 ms` median on GPU `f16`, LOD 1 or LOD 3).
  - **What was tried and dropped:** Initial `prepare_crop` expanded bounding boxes straight to
    `1:1` (`512×512`) instead of `TopdownAffine`'s two-step `0.75` portrait prior followed by
    `1:1`, causing a `70.5 mm` vertex error (`backbone_out cos = 0.8836`); adding the `0.75`
    step and keeping the affine solve in `f64` with `round_ties_even` dropped `x_norm` error
    to `3.58e-7` (`cos = 1.00000000`) and CPU `f32` vertex error to `0.0003–0.0021 mm`.

  Measured at `356d2e2` on the M5 Max Mac (scripts originally in `nix/testdata`, now in the crate):
  `python3 crates/barz-sam3d-body/tools/convert_sam3d_body.py --src-dir <sam-3d-body-dinov3> --out-dir <converted>`,
  `python3 crates/barz-sam3d-body/tools/sam3d_body_reference.py --sam-src <sam-3d-body-src> --ckpt-dir <sam-3d-body-dinov3> --mhr-src <MHR-1.2.2> --mhr-assets <mhr-assets> --image <local-photo> --mode both --out-dir <ref>`,
  `cargo run --release -p barz-sam3d-body --features mlx --example sam3d_body_check -- --model-dir <converted> --mhr-assets <mhr-assets> --verify <ref>/reference.safetensors --dtype f16 --mode both --lod 1 --bench 5`.

- **2026-12-30 — Independently implemented incremental audiovisual speech primitives in
  `crates/barz-avspeech` (`MIT OR BSD-3-Clause`), lowering the 5-frame temporal stem onto
  existing `barz-mlx` `conv2d` without adopting restricted checkpoints.**
  - **Checkpoints checked and why none was adopted yet:**
    - `facebookresearch/av_hubert` — Meta AV-HuBERT License: non-commercial research only
      (code and checkpoints).
    - `facebookresearch/muavic` and `nguyenvulebinh/AV-HuBERT-S2S` / `AV-HuBERT-MuAViC-en` —
      `CC-BY-NC-4.0`: non-commercial only.
    - `mpc001/auto_avsr` — Apache-2.0 code, while published LRS2/LRS3 pretrained checkpoints
      carry non-commercial research dataset restrictions.
    - `Junhua-Liao/Light-ASD` — MIT code trained on AVA-ActiveSpeaker (CC-BY-4.0 annotations
      over third-party movie clips); produces active-speaker logits rather than audiovisual
      transcript scoring.
    None of these checkpoints meets barz's permissive checkpoint policy without a separate
    authorization, so all research-only code, checkpoints, and private captures stay out of
    `barz`. `crates/barz-avspeech` ships independently implemented, synthetic-tested streaming
    and MLX scoring primitives with a local `config.json` + `model.safetensors` loader and a
    separate model-specific `TokenVocab` helper (never assuming Whisper token IDs), returning
    diagnostic control scores only and performing no command authorization.
  - **Scope boundary — synthetic primitives vs real checkpoint support:** The MLX visual
    frontend and AV Transformer in `crates/barz-avspeech/src/mlx.rs` currently verify
    streaming cache semantics, control-pair scoring, and GPU latency on a synthetic
    architecture (ReLU ResNet, per-modality projection before LayerNorm, sinusoidal encoder
    positions). They are **not** compatible with real AV-HuBERT-family checkpoints (which
    normalize concatenated features before projecting, use learned positional convolutions,
    and use PReLU activations). Real model support requires selecting an authorized
    checkpoint, matching its exact architecture and weight semantics, and passing a reference
    comparison before claiming checkpoint compatibility.
  - **5-frame folded `conv2d` vs `mlx_conv3d`:** Folding the `5×7×7` spatiotemporal stem
    (`stride=(1,2,2)`, `padding=(2,3,3)`) into 5 input channels of `barz-mlx`'s existing
    `conv2d` keeps `barz-mlx` and `barz-mlx-sys` unchanged and matches pure-Rust 3D
    convolution to `< 2e-5` FP32 on CPU and GPU across `T = 1, 2, 5, 25` (verified in
    `crates/barz-avspeech/tests/avspeech.rs`). This matches the synthetic Metal probe from
    Desert vs Space (`AVConvolution.cpp` on pinned MLX), where 5-frame stacked `conv2d` ran
    faster than `mlx_conv3d` (`~1.2 ms` vs `2.27 ms` on 25 frames, `max_abs < 3.4e-6` FP32).
  - **Synchronized warm Mac GPU benchmark (full-scale synthetic ResNet-18 `64/128/256/512` +
    12-layer 768-d AV Transformer encoder + 6-layer 768-d decoder, 3-control batched scoring,
    `5` warmup / `20` timed iterations, M5 Max Mac):**

    | Window & dtype | Batch fresh window med / p95 (`0/T` reused) | Incremental 1-frame advance `WindowZeroPadded` (`T-4/T` reused) | Incremental 1-frame advance `ContinuousTrack` (`T-2/T` reused) | Max abs vs CPU `f32` / vs GPU offline (`WindowZeroPadded`) | MLX active / peak mem |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | `T=25` (1.0 s) `f32` | `17.63 / 28.38 ms` | `13.76 / 17.95 ms` (`push 2.99`, `score 10.86`, `1.28×`) | `14.27 / 18.06 ms` (`push 2.91`, `score 11.30`, `1.24×`) | `1.78e-3` / `0.00e0` | `595.7 / 715.8 MiB` |
    | `T=25` (1.0 s) `f16` | `15.24 / 25.74 ms` | `13.34 / 20.42 ms` (`push 2.66`, `score 10.37`, `1.14×`) | `12.19 / 18.93 ms` (`push 2.62`, `score 9.02`, `1.25×`) | `7.85e-4` / `0.00e0` | `297.9 / 893.5 MiB` |
    | `T=150` (6.0 s) `f32` | `82.86 / 96.40 ms` | `26.84 / 36.60 ms` (`push 3.40`, `score 23.35`, `3.09×`) | `29.73 / 32.54 ms` (`push 3.18`, `score 25.44`, `2.79×`) | `8.59e-4` / `4.06e-4` | `595.7 / 1,356.1 MiB` |
    | `T=150` (6.0 s) `f16` | `69.06 / 81.80 ms` | `17.65 / 25.51 ms` (`push 2.55`, `score 15.48`, `3.91×`) | `15.91 / 19.26 ms` (`push 2.38`, `score 13.77`, `4.34×`) | `1.15e-3` / `1.48e-3` | `297.9 / 893.5 MiB` |

    On 25-frame windows, incremental reuse yields a modest `1.14–1.28×` speedup because
    Transformer encoder/decoder time (`~9–11 ms`) dominates 25-frame ResNet-18 time; on
    6-second (`150`-frame) windows matching replay durations, visual-feature caching cuts
    single-frame advance latency by **`3.09–4.34×`** (`69.1 ms -> 15.9–17.7 ms` in `f16`)
    while matching fresh-window GPU scores to `0.00e0` (`T=25`) and `4.1e-4..1.5e-3` (`T=150`)
    and CPU `f32` to `<= 1.8e-3`.

  Measured on `implement/barz-avspeech` (branched from `8b0b7e0`) on the M5 Max Mac:
  `cargo run --release -p barz-avspeech --features mlx --example avspeech_bench -- --dtype f32 --window-frames 25 --warmup 5 --iters 20` (repeated for `--dtype f16` and `--window-frames 150`).

- **2026-12-30 — Opt-in DINOv3 `dino.txt` vision-language alignment in `crates/barz-dinotxt`
  (Meta DINOv3 License) on macOS MLX, closing the `dino.txt` open question.**
  - **User exception & separable boundary:** At the user's explicit request, `barz-dinotxt`
    is structured as a standalone opt-in workspace crate (`crates/barz-dinotxt`, excluded
    from the root dual license in `LICENSE`) carrying Meta's full DINOv3 License in
    `crates/barz-dinotxt/LICENSE`, `NOTICE` ("Built with DINO" plus the separate OpenAI CLIP
    BPE MIT notice), and all DINO-specific conversion/reference tools under
    `crates/barz-dinotxt/tools/`. Zero checkpoints, vocabularies, or derived fixtures enter
    Git, Nix, or `provable.builds`; zero `barz-mlx`, `barz-mlx-sys`, or `barz-litert`
    changes are required.
  - **Separate provenance & verified hashes (no signed URLs stored):**
    - Reference source: `facebookresearch/dinov3` commit
      `6876159a11b4df116f30f667f8c9888617df0751`, `LICENSE.md` SHA-256
      `25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e` (Meta DINOv3
      License, Last Updated: August 19, 2025).
    - Vision backbone checkpoint (`facebook/dinov3-vitl16-pretrain-lvd1689m`, revision
      `ea8dc2863c51be0a264bab82070e3e8836b02d51`): `LICENSE.md` SHA-256
      `25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e` (byte-identical to
      pinned source), `model.safetensors` SHA-256
      `dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179`, `config.json`
      SHA-256 `135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5`,
      `preprocessor_config.json` SHA-256
      `960c41d1f3a7778b936365769a2d90550b318a6c0a53a0296957adacfe5e0dd7`.
    - Alignment head & text encoder checkpoint
      (`dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth`, Hub entry
      `dinov3_vitl16_dinotxt_tet1280d20h24l`, Meta DINOv3 License via Meta's direct
      downloads form): SHA-256
      `a442d8f52a3a7ad715bf6b7d8117fb3a84d54249389b0a13f6956cd0d2eca4f0` (converted merged
      bundle: `716` tensors, `866,586,113` parameters).
    - CLIP BPE vocabulary (`bpe_simple_vocab_16e6.txt.gz`): SHA-256
      `924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a`; MIT License
      (`vocab_LICENSE` SHA-256
      `893951b3bf94db8df1b13e05da5cdeb499400960e4d44a3962a8b33ed0b4f28e`, Copyright (c) 2021
      OpenAI).
  - **Precision decision (`BFloat16` recommended; `Float16` dropped due to `NaN` overflow):**
    Real `ViT-L/16` vision backbone activations exceed `float16`'s `65,504` range and
    overflow to `NaN` on MLX GPU (the text tower alone remained finite at `min_cos =
    0.999997`), so `Float16` was removed from `Dtype`. `BFloat16` (matching upstream
    `torch.bfloat16`) is 100% finite, halves active GPU memory (`1,653–1,954 MiB` active /
    `2,864 MiB` peak vs `3,306 MiB` active / `5,279 MiB` peak in `Float32`), and runs faster
    while maintaining close parity.
  - **Real-checkpoint parity vs upstream FP32 CPU reference (`facebookresearch/dinov3`
    `6876159a`, 5 prompts covering ASCII, Unicode `café naïve résumé — 東京 🌵`, contractions,
    HTML `&amp;`, whitespace, and `>77` truncation; square `224×224` and non-square
    `224×336` grids):**
    - CLIP BPE tokenizer: **`5/5` prompts bit-exact** (note: `ftfy` was absent in the local
      Python env, so the reference used NFC fallback). The Rust tokenizer does not normalize
      decomposed Unicode or perform full HTML entity decoding.
    - `logit_scale` and `logit_scale.exp()` (`100.000008`): **`0.000e0`** error.
    - **`Float32` (`MLX_ENABLE_TF32=0`, GPU):** text `global_norm` `7.15e-7` (`min_cos =
      1.000000`), text `patch_half_norm` `8.64e-7` (`min_cos = 1.000000`); `sq224` global
      logits `3.05e-5`, derived patch cosine `4.48e-6`; `rect224x336` global logits
      `3.62e-5`, derived patch cosine `5.25e-6`.
    - **`Float32` (default M5 TF32, GPU):** text `min_cos = 0.999997`; `sq224` global cos
      `0.999986`, patch min cos `0.999756`, global logits `2.65e-2`, patch cosine `2.16e-3`;
      `rect224x336` global cos `0.999984`, patch min cos `0.999146`, global logits `2.58e-2`,
      patch cosine `4.10e-3`.
    - **`BFloat16` (GPU, recommended):** text `min_cos = 0.999897` (global) / `0.999879`
      (patch half); `sq224` global cos `0.999804`, patch mean cos `0.998879` (min
      `0.978843`), global logits `1.20e-1`, patch cosine `2.51e-2`; `rect224x336` global cos
      `0.999810`, patch mean cos `0.998230` (min `0.948050`), global logits `1.86e-1`, patch
      cosine `2.19e-2`.
  - **Synchronized M5 Max GPU timings & offline storage answers (`BFloat16` vs `Float32`,
    `20` iters `bf16` / `10` iters `f32`):**
    - **First prompt encoding (vs `5 ms` target):** `BFloat16` `10.47 ms` cold / `6.72 ms`
      warm med (`11.20 ms` p95) for 1 prompt (`35.52 ms` for 16 prompts = `2.22 ms/prompt`);
      `Float32` `31.07 ms` cold / `10.70 ms` warm med (`87.96 ms` for 16 prompts = `5.50
      ms/prompt`). A single prompt through the 24-layer `1280`-d (~540M-param) text tower
      misses the `5 ms` target (`6.7 ms` warm), while batching amortizes below `2.5 ms/prompt`.
    - **Cached prompt scoring (reusing `CachedFrameMlx`, no vision pass):** **`0.21–0.24 ms`**
      median per frame across all four resolutions (`224×224` to `512×512`) and for both 1
      and 16 prompts. Estimated compute time to retarget a 1-minute 24 fps shot (`1,440` cached frames)
      to a new prompt, excluding I/O, is **`~310–348 ms`** total (one text encode + `1,440` cached dot products).
    - **Frame encoding & offline storage (`BFloat16` GPU, `f16` aligned patch embeddings vs
      `f16` similarity maps for `K = 16` known prompts):**

      | Frame size (patch grid) | Live 1-frame cold / warm med (`bf16`) | Offline batch=8 per-frame (`bf16`) | Cached score 1p / 16p (`bf16`) | `f16` emb vs 16-map @ 2 fps | `f16` emb vs 16-map @ 24 fps | `f16` emb vs 16-map @ 30 fps |
      | --- | ---: | ---: | ---: | ---: | ---: | ---: |
      | `224×224` (`14×14`, 196) | `9.06 / 8.15 ms` | `5.53 ms` | `0.224 / 0.225 ms` | `45.9 vs 0.72 MiB/min` | `551.2 vs 8.61 MiB/min` | `689.1 vs 10.77 MiB/min` |
      | `224×336` (`14×21`, 294) | `11.83 / 10.93 ms` | `8.22 ms` | `0.237 / 0.239 ms` | `68.9 vs 1.08 MiB/min` | `826.9 vs 12.92 MiB/min` | `1,033.6 vs 16.15 MiB/min` |
      | `384×512` (`24×32`, 768) | `74.47 / 23.69 ms` | `22.87 ms` | `0.210 / 0.226 ms` | `180.0 vs 2.81 MiB/min` | `2,160.0 vs 33.75 MiB/min` | `2,700.0 vs 42.19 MiB/min` |
      | `512×512` (`32×32`, 1024) | `29.40 / 29.37 ms` | `34.11 ms` | `0.231 / 0.239 ms` | `240.0 vs 3.75 MiB/min` | `2,880.0 vs 45.00 MiB/min` | `3,600.0 vs 56.25 MiB/min` |

      In `Float32`, warm live 1-frame encode is `23.14 / 16.74 / 75.21 / 46.36 ms` across the
      same four sizes. Storing `16`-prompt maps is `64×` smaller than storing `1024`-d `f16`
      aligned patch embeddings; keep aligned embeddings only at keyframe rates (`2 fps`:
      `46–240 MiB/min`) or short editable shots where `< 0.35 s` new-prompt retargeting is
      needed, and note that `dino.txt` is released only for `ViT-L/16` (cannot share a live
      `ViT-S/16` pass) and yields coarse patch heatmaps rather than SAM 3 instance masks.

  Measured at `fc60305` on the M5 Max Mac:
  `python3 crates/barz-dinotxt/tools/convert_dinotxt.py --backbone-dir <vitl16> --dinotxt-pth <dinotxt.pth> --vocab <bpe_simple_vocab_16e6.txt.gz> --out-dir <converted>`,
  `python3 crates/barz-dinotxt/tools/dinotxt_reference.py --dinov3-src <dinov3-src> --backbone-dir <vitl16> --dinotxt-pth <dinotxt.pth> --vocab <bpe_simple_vocab_16e6.txt.gz> --out-dir <ref>`,
  `MLX_ENABLE_TF32=0 cargo run --release -p barz-dinotxt --features mlx --example dinotxt_check -- --model-dir <converted> --verify <ref> --dtype f32`,
  `cargo run --release -p barz-dinotxt --features mlx --example dinotxt_check -- --model-dir <converted> --verify <ref> --dtype bf16`, and
  `cargo run --release -p barz-dinotxt --features mlx --example dinotxt_check -- --model-dir <converted> --dtype bf16 --bench 20` (and `--dtype f32 --bench 10`).

- **2026-12-30 — Opt-in Memor Stage 1 (`SceneMemory` + `GeometryDecoder`) in
  `crates/barz-memor` (FAIR Noncommercial Research License v1 + FAIR AUP) on macOS MLX.**
  - **User exception, noncommercial research scope & strict isolation:** At the user's
    explicit confirmation for noncommercial research, `crates/barz-memor` is structured as
    a standalone opt-in workspace crate excluded from the root dual license in `LICENSE`,
    carrying the full FAIR Noncommercial Research License v1 and FAIR Acceptable Use Policy
    in `crates/barz-memor/LICENSE`, `NOTICE`, and `README.md` (explicitly documenting
    restrictions on **outputs and results** as well as local inventory and removal steps).
    `barz-memor` is kept strictly out of all application (`apps/`) and permissive
    (`MIT OR BSD-3-Clause`) crate dependency graphs (`cargo tree -i barz-memor` shows zero
    reverse dependents), adds zero `barz-litert` dependencies, requires zero edits to
    `barz-mlx` or `barz-mlx-sys`, and isolates its reference script under
    `crates/barz-memor/tools/memor_reference.py`. All weights, reference outputs, and
    fixtures remain strictly local outside Git, Nix, and `provable.builds`.
  - **Separate provenance & verified hashes (no credentials or signed URLs stored):**
    - Reference source: `facebookresearch/memor`, immutable commit
      `035ac7397d6cd176cde1a9ffd467f276973e620d`, `LICENSE` SHA-256
      `a079f6ea2a67840ce141d9abba0a4b83484da830d3a646162d56c4477fe53256` (FAIR Noncommercial
      Research License v1 + FAIR Acceptable Use Policy).
    - Model weights: `facebook/memor` Hugging Face repository, pinned revision
      `e931210ded4f88c8f167cb1b530d824f4c61ad8b`:
      - `LICENSE` SHA-256 `a079f6ea2a67840ce141d9abba0a4b83484da830d3a646162d56c4477fe53256`
        (byte-identical to pinned source).
      - `SHA256SUMS` SHA-256
        `fcbd5f75f9c59b2ab96c1822dd96efe0bfa4e66f74d025d18c926abfa8629b1e`.
      - `config.json` SHA-256
        `d4789d5d4493d0a2e3ec36860b35851eee1aca7f31382a6801307200819a8b96` (matches
        `SHA256SUMS`).
      - `model.safetensors` (`33,017,714,952` bytes, `821` FP32 tensors covering Stage 1
        backbone + `GeometryDecoder` with both bundled `mogev2_conv`/DPT and `linear`
        pointmap heads): SHA-256
        `0c3fbe218172980f4334abe66d70f62418779fbee0a420760e8ba7ed38b727e4` (matches
        `SHA256SUMS`). Loaded directly with no weight conversion step.
  - **Stage 1 scope & semantics:**
    - Supports strictly `< 32` cumulative views (`MAX_DENSE_VIEWS = 31`, matching upstream
      `sparse_dense_below_views = 32` exact dense attention routing). Any `build_memory` or
      `extend` call that would reach `>= 32` cumulative views (or pass empty or
      mismatched-resolution inputs) is rejected **before any encoding or state mutation**
      (verified synthetically at the 31/32 boundary alongside explicit `reset()` in
      `crates/barz-memor/tests/memor.rs`).
    - **Offline vs online semantics:** `build_memory` runs single-pass bidirectional
      consolidation across all input views without eagerly running `PackedKVExporter`;
      `extend` lazily promotes the 8-site `PackedKVExporter` KV cache from retained initial
      FP32 embeddings and consolidates incoming views causally over `[historical; current]`,
      leaving committed prefix embeddings invariant while intentionally differing from
      full-sequence bidirectional offline consolidation.
    - `TrackingDecoder` and `GroundingDecoder` remain deferred to later stages;
      `NavigationDecoder` is skipped.
  - **Real-checkpoint parity vs upstream `facebookresearch/memor` `exact_eager` (PyTorch
    2.15.0 CPU, 2 and 4 views, offline bidirectional and online `build(2) + extend(2)`,
    both DPT/`mogev2_conv` and `linear` pointmap heads; 100% finite outputs and
    `100%` valid positive-depth pixels on every run):**
    - **`BFloat16` (`128×128`, 2 and 4 views, recommended default):**
      - Loaded in `2.03 s` (`active = 19,444.6 MiB`, `peak = 20,297.1 MiB` with both DPT
        and linear decoders resident simultaneously for dual-head verification).
      - Encoder (2 views): `patches cos = 0.99998937` (`mean_abs = 1.12e-2`),
        `cls cos = 0.99999828` (`mean_abs = 5.26e-3`).
      - 2-view offline: `embeddings cos = 0.99798350`, `scale max_abs = 7.00e-4` (ref
        `0.1597`), `c2w max_abs = 2.93e-4` (`cos = 0.99999999`), `dpt local/world cos =
        0.99996913 / 0.99996934` (`mean_abs = 1.12e-2`), `linear local/world cos =
        0.99996773 / 0.99996795`.
      - 4-view online (`build(2) + extend(2)`): `embeddings cos = 0.99858210`, `scale
        max_abs = 2.24e-3` (ref `0.1943`), `c2w max_abs = 2.21e-3` (`cos = 0.99999931`),
        `dpt local/world cos = 0.99999594 / 0.99999551` (`mean_abs = 3.30e-3`), `linear
        local/world cos = 0.99999531 / 0.99999485`.
      - 4-view offline: `embeddings cos = 0.99856848`, `scale max_abs = 1.05e-3` (ref
        `0.1521`), `c2w max_abs = 2.57e-3` (`cos = 0.99999897`), `dpt local/world cos =
        0.99992265 / 0.99992042` (`mean_abs = 9.37e-3`), `linear local/world cos =
        0.99991986 / 0.99991767`.
      - Warm 2-view M5 Max GPU median (`n = 3`, `128×128`, `bf16`): `build_memory = 117.9
        ms`, `decode_dpt = 32.5 ms`, `decode_lin = 18.3 ms` (cold `v2_build = 135.3 ms`,
        `v2_dpt = 1,032.2 ms`, `v4_extend(+2) = 225.2 ms`, `v4_off_build = 197.0 ms`,
        `v4_off_dpt = 38.6 ms`).
    - **`Float32` (`MLX_ENABLE_TF32=0`, `64×64`, 2 and 4 views, arithmetic parity check):**
      Every tensor across encoder, 2-view offline, 4-view online, and 4-view offline matched
      to **`cos = 1.00000000`**: `v2_enc_patches max_abs = 2.75e-4`, `v2_off_embeddings
      1.19e-3` (`mean_abs = 2.33e-5`), `v2_off_scale 4.62e-7`, `v2_off_c2w 3.58e-7`,
      `v2_off_dpt 7.75e-6`, `v2_off_lin 1.17e-5`; `v4_on_embeddings 1.43e-3`, `v4_on_scale
      1.79e-7`, `v4_on_c2w 7.75e-7`, `v4_on_dpt 5.84e-6`, `v4_on_lin 9.78e-6`;
      `v4_off_embeddings 2.29e-3`, `v4_off_scale 4.47e-7`, `v4_off_c2w 5.02e-7`,
      `v4_off_dpt 6.56e-6`, `v4_off_lin 1.08e-5` (`active = 38,819.7 MiB`, `peak = 39,033.3
      MiB`). The smaller FP32 errors are consistent with rounding across the 36
      ViT-7B/AAT layers in BF16.

  Measured at `76cffc7` on the M5 Max Mac:
  `PY=$(nix build --no-link --print-out-paths .#litert-torch)/bin/python3`,
  `"$PY" crates/barz-memor/tools/memor_reference.py --memor-src <memor-src> --model-dir <hf-dir> --out-dir <ref-dir> --dtype bf16 --device cpu --height 128 --width 128`,
  `cargo run --release -p barz-memor --features mlx --example memor_check -- --model-dir <hf-dir> --verify <ref-dir>/reference_bf16_128x128.safetensors --dtype bf16 --bench 3`
  (and `--dtype f32 --height 64 --width 64` with `MLX_ENABLE_TF32=0`).

- **2026-12-30 — Memor Stage 2 (`TrackingDecoder`: sparse and dense 4D point tracking) in
  `crates/barz-memor` sharing `GeometryDecoder`'s projected VCT KV bank.**
  - **Isolation, licensing, and verified Stage 2 provenance (noncommercial research only,
    including outputs and results):** Extends the separately licensed `crates/barz-memor`
    crate (FAIR Noncommercial Research License v1, updated December 22, 2025, + FAIR AUP)
    with zero reverse dependents in the workspace (`cargo tree -i barz-memor`), zero
    `barz-litert` dependencies, and zero edits to `barz-mlx` or `barz-mlx-sys`. All Stage 2
    weights and generated reference files remain strictly local outside Git, Nix, and
    shared caches (recorded in local `LOCAL_INVENTORY.txt`):
    - Reference source: `facebookresearch/memor` commit
      `035ac7397d6cd176cde1a9ffd467f276973e620d` (`memor/decoders/tracking.py`,
      `memor/models/decoders.py::TrackDecoder`, `LICENSE` SHA-256
      `a079f6ea2a67840ce141d9abba0a4b83484da830d3a646162d56c4477fe53256`).
    - Stage 2 weights (`facebook/memor`, pinned revision
      `e931210ded4f88c8f167cb1b530d824f4c61ad8b`, verified against `SHA256SUMS`):
      - `tracking/config.json`: `279` bytes, SHA-256
        `5b5cbc5c0714f4a7a940d42b0c12628a128e0a56d781565c9af75a3157fa11cb` (`head_channels =
        10`, `frame_token = "memory_mean"`, `conditioning_frames = "src_tgt"`,
        `conditioning_combine = "concat_mlp"`, `uv_target = "offset"`, `displacement_eps =
        1e-4`).
      - `tracking/model.safetensors`: `2,391,657,584` bytes (`66` FP32 `track_decoder.*`
        tensors, loaded directly with no conversion), SHA-256
        `17b1247137eccc71cbf07f087ff03a06cd8f5c84a7d84e3d4843318ccb5ec85f`.
  - **Shared VCT KV bank & sparse/dense equivalence:** `TrackingDecoderMlx` borrows
    `GeometryDecoderMlx`'s synced VCT KV bank directly (zero duplicate VCT KV projection or
    VRAM), adding `~1.16 GiB` active memory in `BFloat16`. Sparse mode deduplicates unique
    `(source_view, patch_y, patch_x)` slots using `round_ties_even` (matching PyTorch
    `torch.round`) and matches dense mode at queried pixels (verified synthetically across
    multi-query same-patch deduplication, multi-source queries, `concat_mlp`/`linear_sum`,
    `4`- and `10`-channel heads, `Source`/`Target`/`View` camera frames, online `extend()`,
    and `reset()`).
  - **Real-checkpoint parity vs upstream `facebookresearch/memor` `exact_eager` (PyTorch
    2.15.0 CPU, 4 multi-source sparse queries with same-patch deduplication + full dense
    field, 2 and 4 views, offline bidirectional and online `build(2) + extend(2)`; 100%
    finite outputs):**
    - **`BFloat16` (`128×128`, recommended default):**
      - Loaded Stage 1 + 2 in `1.70 s` (`active = 20,604.9 MiB`, `peak = 21,461.6 MiB`).
      - 2-view offline sparse / dense: `points cos = 0.99999314 / 0.99999642` (`mean_abs =
        1.14e-2`), `vis cos = 0.99999998 / 0.99999995`, `conf cos = 1.00000000`, `uv cos =
        0.99999768 / 0.99999654` (`mean_abs = 0.09–0.15 px`), `disp max_abs = 1.10e-7 /
        2.07e-7` (`cos = 0.989 / 0.987`).
      - 4-view online (`build(2) + extend(2)`) sparse / dense: `points cos = 0.99999426 /
        0.99999581` (`mean_abs = 1.97e-3 / 2.07e-3`), `vis cos = 0.99999981 / 0.99999984`,
        `conf cos = 1.00000000`, `uv cos = 0.99999388 / 0.99999483` (`mean_abs = 0.16 px`),
        `disp max_abs = 5.57e-7 / 1.54e-6` (`cos = 0.995 / 0.992`).
      - 4-view offline sparse / dense: `points cos = 0.99998980 / 0.99998880` (`mean_abs =
        7.23e-3 / 7.36e-3`), `vis cos = 0.99999891 / 0.99999548`, `conf cos = 1.00000000`,
        `uv cos = 0.99985953 / 0.99977027` (`mean_abs = 0.72 / 1.09 px`), `disp max_abs =
        8.31e-7 / 2.13e-6` (near-zero displacement on static synthetic inputs gives `cos =
        0.908` at `1e-6` magnitude).
      - Warm 2-view M5 Max GPU median (`n = 3`, `128×128`, `bf16`): `build_memory = 76.4
        ms`, `decode_dpt = 18.4 ms`, `decode_lin = 15.0 ms`, `track_sparse(4q) = 3.0 ms`,
        `track_dense = 5.7 ms`.
    - **`Float32` (`MLX_ENABLE_TF32=0`, `64×64`, 2 and 4 views, offline + online):**
      Every sparse and dense tracking tensor matched to **`cos = 1.00000000`**:
      `points max_abs <= 1.43e-5`, `vis <= 8.34e-7`, `conf <= 1.19e-7` (`0.0` sparse),
      `uv <= 5.05e-5 px`, `disp <= 1.05e-10` (`active = 41,102.0 MiB`, `peak = 41,315.1
      MiB`). The smaller FP32 errors are consistent with BF16 rounding across the upstream
      backbone and 4-layer VCT track head.

  Measured at `475c331` on the M5 Max Mac:
  `PY=$(nix build --no-link --print-out-paths .#litert-torch)/bin/python3`,
  `"$PY" crates/barz-memor/tools/memor_reference.py --memor-src <memor-src> --model-dir <hf-dir> --out-dir <ref-dir> --with-tracking --dtype bf16 --device cpu --height 128 --width 128`,
  `cargo run --release -p barz-memor --features mlx --example memor_check -- --model-dir <hf-dir> --verify <ref-dir>/reference_bf16_128x128.safetensors --with-tracking --dtype bf16 --bench 3`
  (and `--dtype f32 --height 64 --width 64 --with-tracking` with `MLX_ENABLE_TF32=0`).

- **2026-12-30 — Memor Stage 3 (`GroundingDecoder`: 3D referring language grounding) in
  `crates/barz-memor`, with standalone ALiBi Jina-BERT and zero `jinaai/*` code or asset
  downloads (`NavigationDecoder` skipped).**
  - **Isolation, licensing, and verified Stage 3 provenance (noncommercial research only,
    including outputs and results):** Extends the separately licensed `crates/barz-memor`
    crate (FAIR Noncommercial Research License v1, updated December 22, 2025, + FAIR AUP)
    with zero reverse dependents (`cargo tree -i barz-memor`), zero `barz-litert`
    dependencies, zero external crate additions (`Cargo.lock` unchanged), and zero edits to
    `barz-mlx` or `barz-mlx-sys`. All Stage 3 weights and generated reference outputs remain
    strictly local outside Git, Nix, and shared caches (recorded in local
    `LOCAL_INVENTORY.txt`). `NavigationDecoder` is intentionally skipped.
    - Reference source: `facebookresearch/memor` commit
      `035ac7397d6cd176cde1a9ffd467f276973e620d` (`memor/decoders/grounding.py`,
      `memor/models/grounding.py`, `memor/models/grounding_text.py`, `LICENSE` SHA-256
      `a079f6ea2a67840ce141d9abba0a4b83484da830d3a646162d56c4477fe53256`).
    - Stage 3 weights (`facebook/memor`, pinned revision
      `e931210ded4f88c8f167cb1b530d824f4c61ad8b`, verified against `SHA256SUMS`):
      - `grounding/config.json`: `473` bytes, SHA-256
        `ba07b29a7ca96d3d9be71c02e7a5ac08074cfdb7362dd905921324ff74446a78` (`dim = 4096`,
        `depth = 4`, `num_heads = 32`, `qk_norm = true`, `camera_encoding =
        "rotation_translation"`, 12-layer ALiBi `text_dim = 768`, `text_num_heads = 12`,
        `text_intermediate_size = 3072`, `text_vocab_size = 30528`).
      - `grounding/model.safetensors`: `5,595,194,492` bytes (`286` FP32
        `grounding_head.*` tensors, loaded directly with no conversion; embeds
        `memor.grounding_vocab` WordPiece vocabulary, `231,589` bytes, in header
        metadata), SHA-256
        `0ffd4132e29986601ab52a0bc6cc43e1680a931cba8774a7cb425680d8d20ce8`.
    - **Separate `jinaai/jina-clip-v1` provenance audit (flagged; not downloaded or
      used):** Checking weights and code separately revealed that while
      `jinaai/jina-clip-v1` (pinned HF SHA
      `ceb3e44ca4d6eceaa4f3fb58b1c1a5748b3f29b6`) declares `apache-2.0` on its HF model
      card, its `config.json` `auto_map` references two separate code repositories with
      unexpected restrictions: `jinaai/jina-clip-implementation`
      (`39e6a55ae971b59bea6e44675d237c99762e7ee2`, `cc-by-nc-4.0`) and
      `jinaai/jina-bert-flash-implementation`
      (`b78d1595de294f13ffe7b19d6cd63892a6e4e7a4`, no declared license). `barz-memor`
      never downloads, depends on, or runs any `jinaai/*` repository: both the fine-tuned
      text encoder weights and `memor.grounding_vocab` are bundled inside
      `facebook/memor/grounding/model.safetensors`, and the ALiBi BERT encoder and uncased
      WordPiece tokenizer are implemented directly in Rust matching
      `facebookresearch/memor`.
  - **Ephemeral KV, prompt-only caching, and coordinate contract:** `GroundingDecoderMlx`
    caches only prompt text projections across calls (`clear_prompt_cache()` clears them)
    and projects its 4 per-layer scene-memory KV banks ephemerally inside each decode call,
    dropping them before returning (never persisted on `SceneMemoryMlx`).
    `decode_geometry` refuses view-0-anchored (`relative_to_first_view = true`) or
    up-to-scale (`metric = false`) geometry until converted via
    `GeometryPrediction::to_memor_coordinate(...)`.
  - **Real-checkpoint parity vs upstream `facebookresearch/memor` `exact_eager` (PyTorch
    2.15.0 CPU, 3 varying-length prompts `["the red chair", "a wooden table near the
    window.", "floor"]`, 64 strided valid points across 2 and 4 views in offline
    bidirectional and online `build(2) + extend(2)` modes, testing no-camera,
    rotation+translation, and rotation-only conditioning plus full-scene `decode_geometry`;
    100% finite valid outputs):**
    - **`BFloat16` (`128×128`, recommended default):**
      - Loaded Stage 1 + 2 + 3 in `1.99 s` (`active = 23,323.5 MiB`, `+2.72 GiB` over
        Stage 1 + 2; `peak = 25,442.7 MiB`).
      - WordPiece tokenizer IDs & lengths: **exact match** (`27` padded positions, `lens = [5, 9, 3]`).
      - `text_encoder` + `text_projection`: `max_abs = 3.13e-2`, `mean_abs = 1.80e-3`,
        `cos = 0.99998942`.
      - 2-view offline (`nocam` / `cam_rt` / `cam_r`): `logits cos = 0.99897 / 0.99899 /
        0.99903`, `scores cos = 0.99693 / 0.99629 / 0.99622`; full `32,768`-point
        `decode_geometry` 100% finite.
      - 4-view online (`build(2) + extend(2)`): `logits cos = 0.99971 / 0.99975 /
        0.99976`, `scores cos = 0.99870 / 0.99888 / 0.99895`.
      - 4-view offline: `logits cos = 0.99632 / 0.99705 / 0.99714`, `scores cos =
        0.99235 / 0.99273 / 0.99369`.
      - Warm 2-view M5 Max GPU median (`n = 3`, `128×128`, `bf16`, prompt-cached):
        `ground_64pts(3p) = 24.4 ms`, `ground_4096pts(3p) = 851.2 ms`.
    - **`Float32` (`MLX_ENABLE_TF32=0`, `64×64`, 2 and 4 views, offline + online):**
      Exact tokenizer IDs, and every grounding tensor (`grd_text_features` and all 18
      `nocam`/`cam_rt`/`cam_r` logit and score tensors across `v2_off`, `v4_on`, `v4_off`)
      matched to **`cos = 1.00000000`**: `grd_text_features max_abs = 3.16e-6`, `logits
      max_abs <= 5.63e-5`, `scores max_abs <= 1.25e-5` (`active = 46,438.5 MiB`, `peak =
      49,371.7 MiB`). The smaller FP32 errors are consistent with BF16 rounding across the
      backbone, 12-layer text encoder, and 4-layer dual-stream VCT grounding head.

  Measured at `a274447` on the M5 Max Mac:
  `PY=$(nix build --no-link --print-out-paths .#litert-torch)/bin/python3`,
  `"$PY" crates/barz-memor/tools/memor_reference.py --memor-src <memor-src> --model-dir <hf-dir> --out-dir <ref-dir> --with-tracking --with-grounding --dtype bf16 --device cpu --height 128 --width 128`,
  `cargo run --release -p barz-memor --features mlx --example memor_check -- --model-dir <hf-dir> --verify <ref-dir>/reference_bf16_128x128.safetensors --with-tracking --with-grounding --dtype bf16 --bench 3`
  (and `--dtype f32 --height 64 --width 64 --with-tracking --with-grounding` with `MLX_ENABLE_TF32=0`).

## Model and fixture provenance

- **2026-12-27 — Check each new reference before adopting it.** Two sizes in a
  family can have different terms, as with Depth Anything V2. Choose permissively
  licensed code and checkpoints before development. Use the upstream reference
  to generate comparison data for independently written inference.
  Record the source, immutable revision or content hash, licence, credits and
  redistribution conditions beside the existing pin or fixture generator.
  For derived data identify the inputs and transformation, including which model
  produced predictions. For synthetic fixtures keep the generator and seed when
  applicable. Keep material with unresolved provenance or permissions out of
  the repository, builds, caches and measurements used to justify decisions.
  A user may request a local trial on their own files. Keep those files and
  results out of Git and label the trial as local and exploratory.

  Existing integrations retain their own terms and notices. DINOv3 ViT-S/16
  uses Meta’s gated licence and is available only through packages, never
  through `provable.builds`. barz also runs the ViT-S+/16 architecture, under the
  same licence, but packages none of its weights. LiftFeat’s pinned README states Apache-2.0 but
  that revision has no LICENSE file. Neither sets a precedent. Another size
  such as DINOv3 ViT-B/16 counts as a new checkpoint.

## Open questions

Undecided; each becomes a design change (and a status entry while unbuilt) once decided, or
is dropped. None is a gap in status.md until then.

- **When should tracking ask SAM 3 again?** Measure time to the first usable mask
  and tracking quality after occlusion. Discard late results from a different shot
  or prompt. Include absent objects and multiple matches in the comparison.
- **Permissible audiovisual speech checkpoint for `barz-avspeech`.** The checked AVSR
  checkpoints (`facebookresearch/av_hubert`, `facebookresearch/muavic`,
  `nguyenvulebinh/AV-HuBERT-S2S`, and LRS2/LRS3 `mpc001/auto_avsr` weights) carry
  non-commercial or dataset-restricted terms. Identify or train a permissively licensed
  checkpoint (or record an explicit user exception), match its exact architecture semantics
  (normalization order, positional encoding, activations, vocabulary), and verify it against
  its reference implementation before claiming real-model compatibility or wiring real AVSR
  weights into a live application.
- **Which history strategies barz should offer.** Shortening old tool results is the one worth
  having, if the model can be kept from answering without the result (2026-12-21 and
  2026-12-22, above). Qwen4 does while it thinks (`ShortenResults`, its default then); Gemma 4
  E2B never does.
  To try: old images replaced by a placeholder, and dropped turns summarised by the model. A
  strategy in the configuration or through C waits for an application.
- **Should system and developer prose be plain by default?** Plain-span tokenization
  (2026-12-24) leaves system and developer messages outside `plain_spans` (trusted) to
  preserve the existing contract for callers that intentionally embed control syntax there.
  Decide whether system/developer prose should default to plain text as well, keeping only
  template syntax and typed media trusted.
- **Stopping a turn midway.** `Session::generate_with` can stop at any token; `barz_send` gives
  a C caller no way to ask it to. Wanted if so: something another thread may use without
  touching the assistant's handle, checked at each token and between rounds, and a rule for
  what the transcript keeps of a turn that was stopped.
- **How a thing that itself moves is followed.** The design wants it. Step 1 on DAVIS 2017 /
  TAP-Vid (2026-12-24, above) showed production `LiftFeat-Ref` (`0.8 / 6 px / 6`) is not
  shown to beat `NoMotion` (`+0.035`), while tuning LiftFeat's RANSAC settings to
  `0.6 / 32 px / 3` raises it by `+0.094` (`0.516`), and fixed-reference `DINOv3-Ref` at the
  same settings still beats `LiftFeat-Tuned` by `+0.061` meanIoU (`0.577`, `25/30` clips)
  and leads on coarse displaced-foreground point matching (`<=32` input px `+17.1 pp`, 3×
  lower jitter), while LiftFeat's 8 px stride leads on fine sub-patch point accuracy
  (`d_avg` `+8.5 pp`). Still open for Step 2: evaluating tuned RANSAC settings in the camera
  app, sub-patch refinement on DINOv3, occlusion gating, template renewal (on longer clips
  than DAVIS to catch slow drift), or a coarse-DINOv3 + fine-LiftFeat hybrid.
- **Cause of `qwen4_long` float32 runtime variance.** In paired runs on the 128 GiB M5 Max
  Mac (`3352a74:docs/decisions.md` has the table), `8c6a54c` ran slower than `1abbd57`, but
  `1abbd57` also stalled inside `IOGPUMetalCommandQueue submitCommandBuffers:count:`, so the
  cause is not known. The one check left is running each commit once, straight after a Mac
  restart.
- **Region naming in the Mac visual mirror.** DINOv3 is self-supervised and has no words of
  its own, so showing a short text description of what semantic meaning a clicked or
  highlighted pixel region represents requires either asking Gemma 4 / Qwen4 in barz to name
  the clicked region on request, or pairing DINOv3 with a text-aligned head (e.g. DINO.txt)
  over a fixed vocabulary. Undecided; revisit after the recorded-clips comparison and Mirror
  v2.
- **Gemma 4 E2B LiteRT short-clip audio signature (`audio_204`).** On the iPhone 16 Pro at
  `3352a74` (single reading), the 30 s `audio_750` encoder took `388–405 ms` regardless of
  clip length out of a `664 ms` warm 3 s turn. Adding an `audio_204` signature (the original
  threshold was saving `> 150 ms` on a 3 s clip) would likely save more than `150 ms`, at the
  cost of compiling, holding, and testing a second signature; unmeasured, not built yet.
- **References deeper still.** The long conversation reaches 25,852 tokens of the 131,072
  Gemma 4 E2B takes. Whether to measure at 64k and 128k, and what that costs (the reference
  on the CPU, the cache on a phone), is open.

- **MLX: which tensors are worth more bits than 4.** Measure, against each source's
  reference.
- **Speculative decoding.** Google's bundles carry a drafter (`tf_lite_mtp_drafter`) and a
  `verify` signature, and its README reports up to about twice the GPU decode rate.
  Measure.
- **Qwen4's bounded thought: does it run on as the answer?** Gemma 4's did, and is given
  last words; Qwen4's is closed with `</think>` alone. Measure.
- **Qwen4's short remainders faster.** What does not fill a batched prefill runs one
  position at a time (10 a second against 35), and padding it is not the same computation.
  A bundle with a shorter prefill signature would do it; barz converts none. Reconsider.
- **A cache that cannot be cut back, when a conversation's start changes.** Turning
  thinking on or off, or dropping the oldest turns, changes what Qwen4's cache holds from
  near its first line, and the whole conversation runs again. Saving the cache does not
  help (what is saved comes after the change). The saved cache's keys and values are also
  copied whole, which grows with the context. Reconsider.
- **Prefix snapshots.** The prefix rule already reuses a cache, and `Qwen4Mlx` now keeps one
  cheap model-owned checkpoint for `NextTurn` retrieval expiry (2026-12-24, above). Multi-conversation
  prefix snapshots remain open, as does **pre-passage checkpointing on LiteRT (`BundleLm`)**:
  `BundleLm::save` copies every cache buffer and state whole, so `can_checkpoint()` stays
  `false` there until measured whether copying beats a full re-read on Qwen4 LiteRT.
- **Placeholder note where a removed `NextTurn` passage was.** Under `NextTurn` expiry, Qwen4
  occasionally disowns a correct earlier answer because its retrieved source is no longer in
  context — both with and without checkpoints (and in float32 unsplit). Decide whether
  replacing expired passages with a short line (such as `"notes shown for this turn have been
  removed"`) prevents unsupported retractions without hurting withdrawn-fact abstention.
- **Explicit per-passage update and withdrawal.** Let an application identify a retrieved
  passage and declare that it changed or was withdrawn so only that passage is removed from
  the window while other passages stay. A benchmark for it needs follow-up questions on
  passages that remain valid alongside updated and withdrawn ones.
- **Canonical prefill scheduling (fixed absolute blocks with aligned saves, or padding
  remainders to fixed row counts).** Restoring at an arbitrary `K` changes prefill row counts
  and cache offsets relative to an unsplit rebuild (2026-12-24, above). To settle the cause
  before changing scheduling, compare identical leading rows before the split at `64` and `65`,
  locate the first operation that differs, and record what MLX actually dispatched. If
  canonical scheduling is tried, decide whether chunking prefills on a fixed absolute grid
  with aligned checkpoints (or padding remainders to fixed row counts) is worth its extra
  replay/throughput cost for exact rebuild equivalence; any experiment must verify a real
  non-zero restore (`K0 = 70` floors to `0` on a `256` grid) and compare rows after the split
  boundary as well as before.
- **A tensor-ops trait, MLX and ONNX.** Wait for a model that needs them.
- **`barz diff`, and stages inside the decoder** (a conversion with intermediate outputs).
  Lockstep and the stages barz already sees cover most of it. Reconsider.
- **Async tools.** Synchronous closures may be enough on a device. Reconsider.
- **Dropped: the renderer reporting each message's token span.** Planning by comparing
  inputs works without it.
