# How barz works

How barz does what it does, as built: what a model goes through from published weights to a
runnable one, what a conversation goes through to become a token, what a token goes through
to become an action, and how each step is checked. [design.md](design.md) is what barz is
meant to be; [status.md](status.md) is where the code falls short of it;
[decisions.md](decisions.md) says why each part is as it is, with the measurements behind it.
This page changes in the same commit as the mechanisms it describes.

## The pieces

```
barz-litert-sys / barz-litert   LiteRT's C API, then safe wrappers
barz-litertlm   LiteRT-LM bundles: header, sections, models with mapped weights
barz-mlx-sys / barz-mlx         MLX's C API (mlx-c), then safe arrays and operations
barz-infer      pure inference: Runtime (loads) and LoadedModel (inspects, runs on owned
                tensors)
barz-gen        tokenizer, chat rendering, image preprocessing, sampler, constrained
                decoding, CausalLm and Session, one module per model family, the
                transformers backend and lockstep comparison
barz-agent      transcript, history policy, tools, the agent loop; the assistant an
                application opens, and its events
barz-track      boxes followed between images by a local feature model's matches, and
                the model itself run on images
barz-vad        Streaming Silero voice activity detection and speech segmentation on CPU.
barz-whisper    Whisper speech transcription: pure-Rust log-mel front end and byte-level
                BPE tokenizer, with optional macOS MLX inference
barz-avspeech   incremental audiovisual speech primitives: timestamped per-track mouth-crop
                streaming, 16 kHz log-mel audio alignment, model-specific vocabulary helper,
                and optional macOS MLX visual-feature caching and control-pair scoring
barz-body       pure-Rust Momentum Human Rig (MHR) parametric 3D human body evaluator
barz-sam3d-body opt-in SAM 3D Body (3DB) estimator on macOS MLX (separately licensed
                under Meta's SAM License), driving barz-body with local user weights
barz-dinotxt    opt-in DINOv3 dino.txt vision-language alignment on macOS MLX (separately
                licensed under Meta's DINOv3 License), with decoupled frame/prompt caching
barz-memor      opt-in Memor SceneMemory, GeometryDecoder, TrackingDecoder, and
                GroundingDecoder on macOS MLX (separately licensed for noncommercial
                research only under FAIR Noncommercial Research License v1 + FAIR AUP;
                excluded from apps and permissive crates)
barz-ffi        the C interface: an assistant, an application's tools, the tracker
apps/           applications: each one's own logic as a crate (apps/camera/core, apps/mirror/core) and its
                platform code (apps/ios)
barz-cli        command-line runner (`--model`, `--audio`, `--photo`, `QUESTION...`)
barz-testing    test helpers (dev only): GPU proof, memory, test data paths
```

Each layer depends only on those above it. Models that are not language models use
`barz-infer` alone: it copies tensors in and out of the runtime's buffers on each run,
reusing the buffers. Generation does not go through it: the `CausalLm` seam keeps state such
as the KV cache in the runtime's own buffers.

There are two kinds of backend:

| The model is a file | The model is code over tensor ops |
|---|---|
| LiteRT, ONNX, CoreML | PyTorch, MLX |

For the second kind, a family's architecture is written in Rust over the runtime's
operations.

What differs between models, and where it lives:

| What | Where | For example |
|---|---|---|
| How to run the model on a runtime | a `CausalLm` per runtime and family | Gemma 4 on LiteRT: embedders, per-layer embeddings, mask, chunked prefill |
| What the model means, on any runtime | a family module (`barz_gen::models::gemma4`) | chat format, stop tokens, where images go, tool-call syntax and grammar, boxes |
| Values shipped with the model | read from its files | stop tokens, sampler defaults, context length, vocabulary |
| The loop | `Session`, once | prefill, decode, sample, stop, cache in step |

## From published weights to a runnable model

### Conversion, in Nix

Converting a model is a pure function of the checkpoint, the converter and the recipe, so
it is a Nix derivation, and converted models come from the binary cache like any other
build.

```
models/
  sources/      checkpoints and published bundles, pinned by hash
  converters/   the converters, packaged (litert-torch, …)
  conversions/  model × recipe
```

- Every input a converter would otherwise decide for itself is stated: for Gemma 4,
  litert-torch fetches LiteRT-LM metadata from a moving branch, so the recipe pins it and
  passes it, and states the task (`multimodal_lm`: text, images, and audio, with a single
  30 s `audio_750` `dynamic_wi8_afp32` encoder and float32 `audio_adapter_750`) rather than
  letting the exporter infer it.
- Conversions are deterministic; the one random value (the bundle's uuid) is replaced with
  one derived from the bundle's bytes, so `nix build --rebuild` reproduces it byte for byte.
- Each converted model is checked for accuracy against the reference of its source.
- A gated checkpoint's token is a named provable credential, never a value in the flake.

`packages.litert-torch` packages Google's PyTorch to LiteRT converter as a Python
environment: nixpkgs' torch, jax and transformers, and Google's packages nixpkgs lacks as
PyPI wheels pinned by sha256.

barz renders Gemma 4's release chat template, not the bundle's prompt template, which comes
from the pinned LiteRT-LM metadata and differs (images as `\n\n<|image|>\n\n`, tool results,
thinking).

### Weights for MLX

`mlx-lm` converts a source in a build with no network
(`models/conversions/gemma-4-e2b-it-mlx.nix`), the matrices rounded to 4 bits in groups of a
given size (MLX's affine quantization: each group a scale and a bias), the rest as published.
It leaves out the vision and audio models and their settings, which `with_vision.py` puts back
as the source has them, in 16-bit floats (read by `Gemma4MlxVision` and `Gemma4MlxAudio`).

Weights trained to be rounded are not rounded again. Google's quantization-aware trained
Gemma 4 (`models/sources/gemma-4-e2b-it-qat.nix`, its 16-bit floats) holds at most 16 values
in each group of 32, on a grid of steps of the group's largest magnitude over 8 or over 7,
which MLX's 4 bits hold exactly. `models/conversions/qat_exact.py`
(`gemma-4-e2b-it-qat-mlx.nix`, `packages.gemma-4-e2b-it-qat-mlx-4bit`) writes each matrix of
`mlx-lm`'s conversion again from them, the step as the scale and the lowest level as the
bias, checks it by dequantizing (`exact.json`), and fails if a group is off the grid.

Gemma 4 12B (`models/sources/gemma-4-12b-it.nix`, `gemma4_unified`, 22.3 GiB BF16) is
quantized in a pure offline build by `models/conversions/quantize_gemma4_unified.py`
(`models/conversions/gemma-4-12b-it-mlx.nix`, `packages.gemma-4-12b-it-mlx-8bit`) over
nixpkgs' CPU MLX: all 329 2D text decoder matrices are affine-quantized to 8 bits in groups
of 64 under `language_model.model.*`, norms and `layer_scalar` stay bfloat16, and the 10
vision embedder/projection tensors (`model.vision_embedder.*`, `model.embed_vision.*`) plus
the 1 audio projection tensor (`model.embed_audio.embedding_projection.weight`, `[3840, 640]`,
4.69 MiB) stay bfloat16 under their published names.

### LiteRT, built from source

LiteRT is built from source with CMake (`nix/litert/`), every dependency its build would
download pinned in `nix/litert/sources.nix`, at a commit where Google rebuilt its prebuilt
accelerators. barz's bindings (`barz-litert-sys`) are generated by bindgen from that build
and committed, with C enums as plain constants so a value a later LiteRT adds cannot be
undefined behavior. Two C entry points are compiled into libLiteRt from the runtime's own
source: one hands a model mapped weights (`nix/litert/barz_external_weights.cc`), one
registers the custom operations LiteRT keeps out of its library
(`nix/litert/barz_custom_ops.cc`; Qwen4's `gated_delta_update`, `gdn_tril_inv`).

GPU accelerators are separate libraries LiteRT loads at run time, from a directory it is
given. On macOS and iOS the accelerator is Google's prebuilt Metal one; on Android Google's
prebuilt OpenCL and OpenGL one; on Linux LiteRT's WebGPU accelerator over Dawn and Vulkan,
built from source (`nix/litert/webgpu`: `bazel_sources.py` reads the target's sources from
LiteRT's and ML Drift's Bazel files, and CMake compiles them against the runtime's own
libraries). An accelerator calls into the runtime's weight loader as a C++ object, so it
must come from the same source as the runtime.

### MLX, built from source

- **MLX and its C interface**:
  - On macOS (`packages.mlx`, `nix/mlx/default.nix`): mlx-c and the MLX it names, built from
    source in Nix with Metal. The Metal kernels (`mlx.metallib`), which only Xcode's `metal`
    compiles, are a derivation of their own, built outside Nix's sandbox by the machine's
    Xcode and only by the one the recipe names (by its build and its `metal`'s version);
    another is refused, saying which is wanted. So kernels can be changed or added. The
    library is built inside the sandbox: what else its build asks `metal` (its language
    version; the order of a kernel's headers) `nix/mlx/xcrun.sh` answers without Xcode, and
    the kernel sources it makes are byte for byte those Xcode makes. Apple's compiled kernels
    of the same release are kept to measure against (`mlx.withAppleKernels`).
  - On `x86_64-linux` (`packages.mlx-rocm`, `nix/mlx/rocm.nix`, `nix/rocm/default.nix`):
    upstream `ml-explore/mlx` with the MIT-licensed ROCm backend overlay from `lablup/mlxcel`
    (`src/lib/mlxcelverse/overlays/rocm/`), compiled for `gfx1151` against AMD's pinned
    TheRock ROCm 10.2.0 toolchain (`packages.rocm-therock`, preserving `.hip_fatbin` shared
    libraries around `autoPatchelf`), linked by `ml-explore/mlx-c` `v0.8.0` via a minimal
    compatibility patch (`nix/mlx/mlxc-v0.33-compat.patch`) that preserves the exact `v0.8.0`
    C ABI and routes `mlx_fast_cuda_kernel_new` to `mlx::core::fast::hip_kernel`.
- **`barz-mlx-sys`**: bindgen's declarations of the functions barz calls
  (`scripts/functions.txt`), committed, as `barz-litert-sys` has LiteRT's. Enabled on macOS
  and `x86_64-linux`; empty elsewhere (iOS, Android, `aarch64-linux`).
- **`barz-mlx`**: arrays and the operations a model needs, safe. MLX is lazy (an operation
  names a computation; evaluating an array runs it), and its own handler ends the process
  on a failure: barz's keeps the message for the call that failed. Runs of small
  operations can be compiled into one kernel (`barz_mlx::Function`), and custom GPU kernels
  (`barz_mlx::Kernel`, such as Qwen4's gated delta rule) compile via Metal on macOS and
  `hipRTC` (`mlx::core::fast::hip_kernel`) on `x86_64-linux`.
  Both 2D convolution and transposed convolution take channels last. The latter scatters
  each input into an output neighborhood with weights in output-channel, row, column, input-channel order.

With the `mlx` feature on macOS and `x86_64-linux`, `barz_track::da2::Da2` fits upright RGB8
into 640 by
480, rounding each side down to a whole number of 14-pixel patches (at least one).
Loading rejects metric heads and checks the names and dimensions of all required tensors.
It uses the same antialiased resampling and normalization as DINOv3. DINOv2 interpolates
learned positions on the patch grid. Blocks 3, 6, 9 and 12 feed a four-scale decoder
that fuses coarse features into finer ones. The encoder can run in half precision. The
decoder and final aligned-corner resize use float32. The result is one inverse depth per
input pixel, without temporal state or calibration. `forward_grid` accepts normalized
planar RGB and can expose the intermediate arrays to the reference test.

### Built once, kept, shared

`provable.builds` lists LiteRT, MLX, the model sources, the conversions and the platforms'
inputs: built once per change, pushed to the private binary cache (models uncompressed), and
rooted by provable's lock. Every garbage-collection root is provable's. Test data made with
the converters is in no shell (`testEnv` in the flake): each test binary's check is given what
it reads (`testVariables`), and the development shell stays light.

## Opening a model

### A LiteRT-LM bundle, mapped

A LiteRT-LM bundle (`.litertlm`) holds a header, metadata, a tokenizer and several TFLite
models, each model's large weights in sections of their own, named as external buffer
groups, so a weight two models share (Gemma 4's token embedding table, read by the embedder
and by the decoder's output projection) is stored once. `barz-litertlm` reads the header
(with readers `flatc` generates from LiteRT-LM's pinned schema), then reads small sections
when asked and maps model sections when they are compiled:

- each model's graph is a private, copy-on-write map of its section, because LiteRT
  rewrites sizes in a graph in place when a magic number is replaced (the KV cache's
  length, below), and only the pages written are copied;
- its weights are handed to LiteRT's weight loader as groups of the same file, mapped, not
  copied. LiteRT offers that only in C++ and as internal, so barz compiles one C function
  into libLiteRt from the runtime's own source (`nix/litert/barz_external_weights.cc`), used
  by `CompiledModel::with_options`;
- no part of the file stays mapped by the bundle itself, so a process's address space holds
  only what runs (iOS caps it).

Bundles differ, and barz reads what a bundle holds rather than assuming one converter's
layout: the KV cache's element type, the cache length's placeholder, the tokenizer's format,
states, a window of tokens, and tensors bound by name, not by position. barz runs its own
conversions and Google's published bundles alike, each with its own tokenizer, so a bundle
stays one self-contained file.

### The runtime and who owns what

Ownership in `barz-litert`: the environment is the one shared object, a reference-counted
handle each model and buffer holds; a compiled model owns its model. No lifetimes tie them,
so one value can own the whole chain, as the `'static` objects of the Swift and Kotlin
bindings must. The counts change when objects are made, never per run.

`Environment::new()` gives LiteRT the directory of the libLiteRt the process loaded
(`dladdr`), as the directory to load accelerators from, so an app's `Frameworks` works as the
flake's layout does; `Environment::with_runtime_library_dir` names another.

### Compiling the decoder

`barz_gen::bundle::BundleLm` is the text models of a LiteRT-LM bundle as a `CausalLm`: one
driver for every family, since LiteRT-LM lays every bundle out alike (it has one executor
for all).

- **The context length.** The exported cache length is a prime placeholder, read from the
  decoder's decode mask before compiling (`exported_cache_length`; 32771 in barz's
  conversion, 32003 in Google's bundle), replaced by the length asked for through LiteRT's
  magic numbers, and checked on the compiled mask. Qwen4's hangs on the length of an index
  of the cache by blocks, a prime the cache is four times: the context asked for is a
  multiple of 4.
- **On the GPU** the decoder compiles with LiteRT-LM's options for Gemma 4: the cache and
  `param_tensor` are external tensors, bound as outputs only, which the kernels write at the
  slots `param_tensor` names; weights are converted on the GPU, the only way the delegate
  takes mapped weights; precision is fp32. The embedders stay on the CPU. The delegate's
  compiled programs may be kept in a folder the application names (`gpu_cache`).
- **On the CPU** the defaults are one thread, XNNPACK's consistent arithmetic, and prefill
  signatures of at most 128 rows; an XNNPACK weight cache file (`CpuOptions`) is
  recommended. `CpuOptions::num_threads` asks for more threads. decisions.md has why for
  each.

### Gemma 4 on MLX

`barz_gen::models::gemma4::mlx` (barz-gen's `mlx` feature, macOS and `x86_64-linux`) is Gemma 4's text
decoder, the architecture in Rust, after `mlx-lm`'s `gemma4_text.py` and transformers'
`Gemma4TextModel`, as a `CausalLm` like any other, its weights read from safetensors. MLX has no file of a compiled graph as LiteRT has; a model is its weights and
code. It reads both per-layer-input / KV-sharing models (E2B, E4B) and unified models without
per-layer inputs or KV sharing and with `attention_k_eq_v` full-attention layers
(`num_global_key_value_heads = 1`, `num_key_value_heads = 8`, 48 layers: Gemma 4 12B), as
Google publishes them or as converted to quantized MLX weights, held as stored, widened to
float32 (the float reference's arithmetic), or quantized at load. For E2B/E4B, an image's
rows go in where tokens would, unscaled, with `<pad>` standing for each in the per-layer
embedding, and its vision models are written out the same way
(`mlx::vision::Gemma4MlxVision`, after transformers' `Gemma4VisionModel`). For unified models
with `use_bidirectional_attention == "vision"` (12B), `Gemma4MlxVision` loads the encoder-free
unified vision embedder (`48×48` super-patches), and `Gemma4Mlx` builds exact block-bidirectional
attention masks (`(k <= q) || same_block` on full layers, `((k <= q) && (k + window > q)) ||
same_block` on sliding layers) whenever a call contains image embeddings, while keeping
text-only calls and all E2B/E4B calls on the untouched causal/sliding fast path. `Gemma4Mlx`
tracks committed `image_spans` (saved and restored with `SavedCache`), refuses mid-span
`truncate`, refuses a call starting with an embedding when the cache already ends on an
embedding, and refuses `decode_input` ending on an embedding—all before mutating cache. Because
the model layer cannot know that a first partial embedding call was intended to be longer, it is
the second half that is refused. Generic `Session` stays free of family token IDs and calls
`CausalLm::safe_prefix` before the `keep == 1` replay rule and before any cache mutation so
prefix reuse never cuts inside a bidirectional image span (while preserving `keep == s` and
complete-image reuse `keep >= e` on text-only edits). Audio embeddings use the separate
`Input::CausalEmbedding` variant, which `Gemma4Mlx` keeps out of `image_spans` and vision
split guards so audio stays strictly causal (even alongside an image in the same prompt) and
prefix reuse works across turns and up to the first changed audio frame. `BundleLm` accepts
`Input::CausalEmbedding` on Gemma 4 E2B (`per_layer_embedder.window == 1` and rewindable
cache, copying `<pad>` into `per_layer_embeddings`) and refuses it on Qwen4; video stays
refused on Gemma 4 and Qwen4 explicitly refuses `Input::CausalEmbedding`.

### The assistant, opened

**The assistant** (`barz_agent::assistant::Assistant`) is a model as a
`barz_agent::Agent`, opened from a JSON configuration, telling everything it does as events.
The configuration's `model` is a path, and what is there says the runtime: a file is a
LiteRT-LM bundle, for LiteRT; a folder is a model as Hugging Face holds it (`config.json`,
`tokenizer.json`, Qwen4's under `tokenizer-compat`, and its safetensors, published or
converted by `mlx-lm`), for MLX, on a Mac's GPU. Above that the two are one: the agent holds its model as a `Box<dyn CausalLm>`.
Its family is the one whose marks the model's tokenizer has (`Family::of`): Gemma 4 or
Qwen4, with its vision models loaded eagerly if they are there (so `image_tokens` is checked
at open) and optional audio encoders validated at open (`mlx::audio::spec` refusing unknown
`audio_config.model_type`, or `litert::audio::present` checking the three bundle sections)
and loaded lazily on the first valid audio clip. The
`session` event says the family and the runtime, and nothing in the configuration does.
What a family or a runtime lacks is refused in words, a setting that only LiteRT has
(`threads`, `gpu_cache`, `xnnpack_weight_cache`, a `device` of `cpu`) given with a folder
among them. MLX's own is `bits`: a folder's matrices rounded to 8 or 4 as they load, in groups
of 64, else as the folder holds them. It has no
tools of its own. The configuration names, among the rest, `device`, `thinking`, `effort`
and `image_tokens`.

## From a conversation to model inputs

The history is kept once, in `barz-agent`.

1. **The transcript is the source of truth**: messages of parts (text, image or video, tool
   call, tool result), serializable, independent of any backend.
2. **A renderer per family** turns a window of the transcript into inputs, deterministically.
3. **The window is what the model is shown of it** (`barz_agent::history`). The transcript
   keeps every message; the window starts the same and holds the images' pixels, which go
   when it drops them. Before each round, in the middle of a turn too, the agent's `History`
   may change the window in place; it is told the positions there are, what any window would
   need, and whether the cache can be cut back. `DropOldest` does nothing while
   the round fits, then drops the oldest turns, down to 65% of the context. `ShortenResults`
   first puts a note for the long tool results of turns that are over, for a model that calls
   the tool again. An application's own is always taken; without one the agent asks the family
   each round (`Format::history`), and Qwen4 answers `ShortenResults` while it thinks and
   `DropOldest` when not, Gemma 4 `DropOldest`. What a `History` leaves is checked (`history::check`) and must fit, or the turn fails and the window is
   put back. The system prompt and the tools are in neither, and always shown.
4. **The KV rule**: the cache holds exactly the inputs it was given. Each turn renders and
   plans: keep the longest common prefix, rewind the rest, prefill what follows. An ordinary
   turn keeps everything; a tool result is an append.

### Rendering a chat

Chat templates ship as Jinja; barz runs no Jinja engine. Each family renders its format in
Rust (`gemma4::render`, `qwen4::render`), checked string-exact against the model's own
template (`nix/testdata/gemma4-chat.nix`, `nix/testdata/qwen4-chat.nix`). What it reproduces
of Python it does deliberately (`models::py`: `str.strip`'s whitespace, `dictsort`'s order,
`str()` of floats).

Qwen4's chat format (`models::qwen4`) is the bundle's own template, LiteRT-LM's for this
model: ChatML turns; a system turn of the model's own first, saying the reasoning effort
(`chat::Effort`: `low`, `high`, `xhigh`) and, with tools, how to call them; thinking in
`<think>…</think>`, opened by the prompt and dropped from every past turn; a call as
`<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`, a value
text whatever it stands for, so it is read back by its declared type. The agent keeps each
turn as the tokens the model wrote (`Message::written`) and `qwen4::prompt` puts them back as
they are (the template writes a past turn without its thinking and trimmed, which is not what
the model wrote), so a conversation's prompt only grows and a tool agent's turns each run
only what is new. `render` is checked string-exact against the template run by Jinja, and
against what LiteRT-LM itself rendered for four conversations (`nix/testdata/qwen4-chat.nix`).

Gemma 4's thinking: the prompt after a tool's result opens the thought channel itself when
thinking is on, and the format reads what follows as thought. Per-model template differences
are read from the loaded model's `chat_template.jinja` (`gemma4::RenderOptions::from_dir`,
wired in `Assistant::on_mlx` for MLX folders and never guessed from model size): Gemma 4
E2B/E4B keep `close_empty_thought = false` (byte-identical to the canonical template), while
Gemma 4 12B sets `close_empty_thought = true` so `add_generation_prompt` with thinking off
emits `<|channel>thought\n<channel|>` right after `<|turn>model\n` (matching 12B's own
template string for string and token for token). Because rendered past assistant turns omit
empty thinking, `Session` still reuses everything through `<|turn>model\n` (including system,
tools, images, and the user turn) across turns and re-prefills only the prior assistant turn's
tokens.

### Tokenizing

`barz_gen::tokenizer`, in Rust, reads the formats models ship. Each file records its own
rules (algorithm, normalization, whitespace, byte fallback, special tokens); the tokenizer
takes them from the file and refuses at load any it does not implement, so nothing in the
code or the environment decides how text is encoded.

- **SentencePiece BPE** (`.model`): merges whatever adjacent pair forms the highest-scoring
  piece, falls back to bytes after merging. Checked token for token against Google's
  SentencePiece (`nix/testdata/spm.nix`).
- **Hugging Face `tokenizer.json` BPE**: merges listed pairs by rank, falls back to bytes
  before merging. Checked token for token against Hugging Face's tokenizers on Gemma 4's
  own tokenizer (`nix/testdata/gemma4-tokenizer.nix`).
- **Byte-level BPE**, GPT-2's kind (Qwen4's): a `Split` on a regular expression
  (`fancy-regex`, for its look-ahead), `ByteLevel`, and whole pieces taken unmerged
  (`ignore_merges`). Checked against Hugging Face's tokenizers on every test input
  (`nix/testdata/qwen4-tokenizer.nix`).

`Tokenizer::from_bundle` takes a bundle's tokenizer: its `tokenizer.json` if it has one,
else its SentencePiece model, which then reads control pieces written in the text (`<bos>`)
as those pieces, as Hugging Face reads its special tokens, so a rendered chat encodes alike
either way.

### Gemma 4's images

Gemma 4's image input is specified by what transformers does, and barz reproduces it:

- **Resize** (`image_processing_gemma4.py`): with `max_patches = budget * 9` and
  `factor = sqrt(max_patches * 256 / (h * w))`, each side is `floor(side * factor / 48) *
  48`; a side of 0 becomes 48 and the other `min(floor(long / short) * 48, budget * 48)`.
  The resampler is torchvision's antialiased bicubic on uint8: PIL's algorithm (a = -0.5,
  support twice the scale when shrinking, weights normalised per output pixel) in fixed
  point, width first, then height, each pass rounding to uint8.
- **Rescale**: `f32(byte) * f32(1/255)`, which is not `byte / 255` in the last bit.
- **Patches**: row-major, each 16 x 16 pixels row-major with RGB interleaved, padded with zero
  rows to `budget * 9`; **positions** `(x, y)` per patch, `(-1, -1)` for padding. For unified
  models (12B), `Patches::merged_48` packs each 3 x 3 block of 16 x 16 patches into a single
  row-major 48 x 48 x 3 `[0, 1]` super-patch with merged grid positions `(x, y)` and no
  `2 * (v - 0.5)` rescaling.
- **Pooling / embedding**: E2B/E4B run the vision tower on 16 x 16 patches, then average each
  3 x 3 block times `sqrt(768)` and project; valid soft tokens are a prefix of the budget,
  padding dropped before the projection. Unified 12B (`Gemma4MlxVision`, `Unified` variant)
  has no separate vision tower: it applies `LayerNorm(1e-5) -> Dense+bias -> LayerNorm(1e-5)
  -> +pos_embed[x, 0] + pos_embed[y, 1] -> LayerNorm(1e-5) -> RMSNorm(1e-6) -> projection`
  directly to the `48 x 48` super-patches.
- **Prompt**: `<|image|>` is replaced with `<|image>`, a row per valid soft token, `<image|>`.
  Image rows take the projected features unscaled; `<|image>` and `<image|>` are ordinary
  tokens outside the bidirectional image block. Per-layer embeddings at image rows (E2B/E4B)
  are `<pad>`'s.
- **Mask and positions**: causal over image tokens too on E2B/E4B; block-bidirectional over
  each image's contiguous embedding run on 12B (`use_bidirectional_attention == "vision"`),
  taking precedence over the 1,024 sliding window inside the same image block, with RoPE
  positions running on through the image.

`models::gemma4::image` does the size policy, resize, patches and positions in Rust, from
decoded RGB8 (decoding JPEG or PNG is the caller's). What runs them is an `image::Vision`,
one a runtime: `litert::vision::Gemma4Vision` runs the
bundle's encoder at any exported budget (70, 140, 280 soft tokens), on the CPU or the GPU in
fp32, then the adapter and the end-of-image embedding; `mlx::vision::Gemma4MlxVision` runs
only the image's own patches, which is the same computation with no padding to mask, at any
of the family's budgets. `gemma4::expand_images` and `gemma4::expand_media` write the
image and audio rows into the prompt. `barz_agent::gemma4::Gemma4` encodes each image and
audio clip once.

### Gemma 4's audio (MLX and LiteRT)

Gemma 4 audio (`models::gemma4::audio`, `models::gemma4::mlx::audio`, and
`models::gemma4::litert::audio`) shares one input contract and one Rust front end:

- **Input and WAV reading**: the library takes 16 kHz mono finite `f32` samples
  (`1..=480,000` on 12B, `161..=480,000` on E2B, up to 30.0 s). `audio::read_wav` /
  `audio::read_wav_file` accept 16-bit signed PCM (divided by `32768.0`) and 32-bit IEEE
  float WAVs, refusing other sample rates, channel counts, formats, and non-finite samples
  with an error naming what was found (no resampling).
- **12B (`gemma4_unified_audio`, MLX, encoder-free)**: `audio::frame` splits the waveform into
  640-sample (40 ms) chunks, right-zero-padded to a multiple of 640 (`ceil(N / 640)` tokens,
  `1..=750`). `Gemma4MlxAudio` loads `model.embed_audio.embedding_projection.weight`
  (`[3840, 640]`, BF16) widened to IEEE float32 on the CPU (avoiding MLX's default GPU
  10-bit TF32 matmul rounding) and applies `RMSNorm(eps=1e-6, with_scale=False) -> Linear`
  before `Gemma4Mlx` casts each `Input::CausalEmbedding` row to the decoder's working type.
  Because 12B hallucinates text on non-speech clips under a plain `"Transcribe this audio."`
  prompt (`decisions.md`), callers of 12B should use a prompt that explicitly permits saying
  there is no speech.
- **E2B (`gemma4_audio`, USM Conformer, MLX and LiteRT)**: `audio::mel_spectrogram` computes
  the 128-bin HTK log-mel spectrogram (20 ms Hann window, 10 ms hop, 512-point radix-2 FFT,
  `floor = 1e-3`, matching `Gemma4AudioFeatureExtractor`) and `audio::mel_token_count`
  computes the exact post-subsampling token count (`0` for `< 161` samples,
  `ceil(((N - 161) / 160 + 1) / 4)` for `161..=480,000`, up to 750 tokens).
  - On MLX, `Gemma4MlxAudio` runs two stride-2 2-D subsampling convolutions (`128, 32`
    channels, no-bias `LayerNorm`, `ReLU`, linear projection), 12 chunked-causal USM
    Conformer layers (`chunk = 12`, strict left window `(q - k) < 12`, `right = 0`,
    sinusoidal relative positions, clipped linears, causal depthwise 1-D conv `k = 5`),
    `output_proj`, tail stripping, and `embed_audio`. Conformer convs and linears default to
    stored `BF16`; attention scores/softmax/per-dim scale, norms, and `embed_audio` run in
    float32.
  - On LiteRT, `models/conversions/gemma-4-e2b-it.nix` exports `tf_lite_audio_encoder_hw`
    (`audio_750`, `[1, 3000, 128] -> [1, 750, 1536]`, quantized with `dynamic_wi8_afp32`),
    unquantized float32 `tf_lite_audio_adapter` (`audio_adapter_750`), and
    `tf_lite_end_of_audio` (`eoa`) alongside the 14 unchanged text and vision sections.
    `Gemma4Audio` routes strictly by `mel.valid_frames` (ignoring multiple-of-128 right
    padding), zero-pads the tail to 3,000 frames, verifies the output mask is leading
    `mel.num_tokens` true, and runs `audio_adapter_750` and `eoa` on CPU. On GPU it compiles
    the encoder with `Accelerators::GPU | Accelerators::CPU`: the 2 SSCP `CONV_2D` ops and
    12 Conformer `DEPTHWISE_CONV_2D` ops carry per-channel quantization scales that the
    Metal GPU delegate does not accelerate and run on XNNPACK CPU, while the Conformer's
    attention and feed-forward layers run on Metal (one `283 MiB` residency set, float
    activations); on CPU it compiles with `Accelerators::CPU`.
- **Prompt, mask, and lazy loading**: `<|audio|>` expands to `<|audio>` (`256000`), one
  `Input::CausalEmbedding` per audio token, and `<audio|>` (`258883`, `eoa_token_index`).
  Audio positions attend strictly causally (excluded from 12B's bidirectional vision blocks;
  `<pad>` for E2B's per-layer embeddings on both MLX and LiteRT). Both `Assistant::on_mlx`
  and `Assistant::on_litert` wrap the audio encoder in `LazyAudio`, rejecting empty,
  too-short (`1..=160` samples on E2B), over-30 s, and non-finite clips before loading
  weights, emitting `loading`/`loaded` once between `turn_start` and `prompt` on the first
  valid clip, and rolling back and retrying on a later clip if loading fails. Older
  image-only LiteRT bundles without the three audio sections still open and run text and
  photos cleanly. `Assistant::send_audio` / `Agent::send_with` / `barz_send_audio` /
  `barz-cli --audio` accept `Media::Audio(Audio)` across 12B MLX, E2B MLX, and E2B LiteRT.

### Qwen4's images

What an image becomes is what LiteRT-LM makes of it for its bundle, on both runtimes
(`models::qwen4::image`); what runs the encoder is an `image::Vision`, one a runtime:

- the size is Gemma 4's rule with other numbers: scaled to the most pixels the image's
  tokens allow, each side rounded down to a multiple of 32, growing as well as shrinking. A
  token is a 32 x 32 square (2 x 2 of the model's patches), at most 576 of them in the
  bundle (a square image of 768 pixels a side) and 4096 on MLX; the assistant's `image_tokens` is the most an image takes,
  any number up to that;
- the resize is barz's own, the antialiased bicubic the model's Hugging Face processor
  uses; LiteRT-LM uses stb's Catmull-Rom in linear light. Pixels are scaled to -1..1;
- the bundle's encoder (`vision::Qwen4Vision`) has one signature, which takes the squares (the image's first, then zeros at
  position (-1, -1)) twice over, as the two frames its patches span in time, and returns a
  row a square; the adapter maps the image's rows to the decoder's width;
- MLX's (`mlx::vision::Qwen4MlxVision`, after transformers' `Qwen4MoeVisionModel`) runs the
  image's own squares alone, at any size, and comes to the decoder's width itself;
- in the prompt the rows stand where `<|image_pad|>` was, between `<|vision_start|>` and
  `<|vision_end|>`, which stay tokens; the per-layer embedder, reading a window of tokens,
  is asked for each row as the position of no token (-1), and sees -1 there from the
  tokens after;
- each row says its place (`causal_lm::Place`): its row and column in the image, and the pad
  token it stands for. The bundle's driver does not ask, its positions running on through
  the image. The decoder on MLX does what transformers does: it rotates a row by three
  numbers, the image's place in the sequence and that plus its row and its column, and what
  follows goes on from the image's longer side; and it hashes the pad token into the
  per-layer embedding. While all it holds is text the three are one, and MLX's own rotation
  is used.

### Video

Qwen4's videos (`models::qwen4::video`, `Agent::send_with` with a `Media::Video`,
`Assistant::send_video`, `barz_send_video`) are
LiteRT-LM's too, which follows the family's Hugging Face processor: a video is frames and
the time of each (two a second if nothing says; times must be finite, non-negative and
non-decreasing, equal allowed); frames go to the encoder two at a time, as
the two frames its patches span, an odd last one with itself; a video's 768 tokens are
shared among its pairs, so more frames are smaller frames, all one size; and each pair is
written `<1.5 seconds><|vision_start|>`, its rows, `<|vision_end|>`, the time the mean of its
frames'. Encoded frame-pair rows are cached by their frames' pixels and dimensions, with
pair times validated and attached on every call. Gemma 4 refuses a video, and a turn the
format refuses on round 0 is dropped from the transcript and window so later turns go on.

### Planning the cache

`barz_gen::session::Session` keeps a `CausalLm`'s cache in step with the inputs it should
hold: given the whole sequence wanted, it keeps the shared prefix (`context::plan`),
truncates the rest (replaying from `0` when rewinding a rewindable cache would keep only a
single token such as `<bos>`, or, for a cache that cannot be cut back, restoring a model-owned
checkpoint if one lies inside the common prefix and leaves at least one input to decode, or
otherwise running the sequence again from its start), prefills all new inputs but the last and
decodes the last for its logits. On a non-rewindable model whose `CausalLm::can_checkpoint`
is true (currently `Qwen4Mlx`, which keeps one reference-counted `Option<Cache>` beside its
live cache, restored and consumed by `truncate(k)`, cleared by `truncate(0)`, and
round-tripped alongside the live cache by `save`/`restore`), `Session::feed_saving` and
`Session::generate_with_checkpoint` accept a single `checkpoint_at` position so the model
saves right before ephemeral passages in one feed pass. `Session` holds no saved cache of
its own, so `Session<M>` stays `Send + Sync` whenever `M` is. `Session::aside` runs a
sequence apart, the cache (and any checkpoint) saved before and put back after. A turn
after history is trimmed, a changed system prompt, tools or thinking, or a turn after a
runtime error still rebuilds in full on a non-rewindable cache. If an
error happens past the first cache mutation (a failed prefill, decode, logits read, or
`aside` restore), `Session` clears its metadata and empties the cache with `truncate(0)` on
every runtime — costing one full re-read on the next turn (including on rewindable caches
such as the phone) rather than risking a half-written cache; if `truncate(0)` itself fails,
the session refuses reuse until a subsequent `truncate(0)` succeeds. Errors raised before
any mutation (such as `ContextFull`) leave the cache and any checkpoint as they were.

## Generating a token

### Prefill and decode

Generation drives `barz_gen::causal_lm::CausalLm`: a causal language model on a runtime,
with one sequence's KV cache. Causal means each position depends only on those before it,
which is what lets a cache be appended to, cut back, and asked for the next token's logits.

```rust
pub trait CausalLm {
    fn max_positions(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn position(&self) -> usize;                       // positions the cache holds
    fn truncate(&mut self, position: usize) -> Result<()>;
    fn rewindable(&self) -> bool;                      // whether it can be cut back at all
    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()>; // appends; no logits
    fn decode(&mut self, token: TokenId) -> Result<&[f32]>;  // appends; next token's logits
    fn decode_choosing(&mut self, token: TokenId, choice: &Choice) -> Result<TokenId>;
}
```

Its shape comes from both kinds of backend. A LiteRT-LM bundle's prefill returns no logits,
and its cache is indexed by absolute position and hidden past the current one by a mask, so
truncating is setting the position back. transformers' cache is cropped. RoPE positions are
absolute, so a cache can be cut back but never shifted. Inputs are tokens or embedding rows
(`causal_lm::Input`; `prefill_inputs`, `decode_input`), for images. A cache that cannot be
cut back says so (`rewindable`), and is saved and put back whole (`CausalLm::save`,
`restore`).

Generation (`Session::generate_with`, a seeded `Sampler`, a `Constraint`) is the same loop
for every runtime and model, each token after the first through `decode_choosing`.

### On LiteRT

`BundleLm` runs the embedder and the per-layer embedder for each input (a table lookup
each, on the CPU), then the decoder's `prefill_N` (the shortest that takes the rest, padded
rows fully masked) or `decode` (which returns logits). Told of Gemma 4:

- **The cache.** One set of buffers (`kv_cache_k_L`, `kv_cache_v_L`, for the 15 of E2B's 35
  layers that keep one) is every signature's input and output at once
  (`CompiledModel::run_aliased`, `unsafe`: no lock may be alive). The buffers are zeroed by
  their element type (f32, or int8 where the bundle quantizes the cache), so a masked slot
  holds no NaN.
- **Images.** Embedding rows get `<pad>`'s per-layer embedding; the mask is causal as for
  text.

Qwen4-35B-A3B runs from the bundle published for LiteRT-LM, on a laptop (it is too large for
a phone, where Gemma 4 is the model). The same driver takes it, by what its bundle shows:

- **States.** Of its 40 layers, 30 keep no keys and values but a state of fixed size
  (`kv_cache_c`, `kv_cache_r`), which each run writes whole; the 10 that attend keep int8
  keys and values, and two indexes of them that are states too (`idx_ring`, `idx_block`). A
  state has two buffers, exchanged after each run; on the GPU one buffer each, bound as an
  output alone and updated in place (`states_in_place`), as LiteRT-LM binds them. On either,
  the cache cannot be cut back, and is saved and put back the same: `CausalLm::rewindable`
  says so, and `Session` runs the sequence again where it would have cut. A batched prefill
  takes only whole runs of rows (a state takes every row a run has, padding too), and the
  rest go one at a time; barz never pads a prefill of Qwen4.
- **The layers' operations** (`gated_delta_update`, `gdn_tril_inv`) are custom ones LiteRT
  keeps out of its library: barz's LiteRT builds them in and registers them through a second
  C entry point (`nix/litert/barz_custom_ops.cc`).
- **A window of tokens.** Its per-layer embedder reads a token with the two before it.

### On MLX

MLX keeps the memory of freed arrays to use again. barz lets it keep 2 GiB (`barz_mlx::KEPT`,
set before MLX is first used, for the whole process; `set_kept_limit` changes it), where MLX's
own limit is about all the memory there is.

Gemma 4's decoder on MLX builds each token's computation lazily and evaluates it on the GPU.

- **The cache**: each caching layer's keys and values in one buffer, grown 256 positions at
  a time, a token's written into it in place; what is past the position is room, so
  truncating moves the position. Saving it (`CausalLm::save`) keeps the buffers themselves:
  MLX writes in place only into a buffer nothing else holds, so what is decoded after goes
  into a copy, made then, and the saved one stays as it was.
- The logits after a quantized embedding are computed in 32-bit floats.
- **Decoding ahead**: `decode_choosing` chooses on the GPU and, before reading the token
  back, starts the decoder on it, since it is nearly always the token decoded next. The
  choice is started on the GPU by itself, before the decoder ahead is. Only one integer
  comes back a token.

Qwen4's decoder on MLX (`models::qwen4::mlx`) is transformers' `Qwen4MoeTextModel` written
out the same way, loaded from the weights as published (33 files, by their index), on the GPU
only:

- **Four residual streams**: each position carries its embedding four times side by side;
  each layer mixes them into its input by weights computed from them (after an RMS norm of
  each), and adds its output back into each by a weight of its own, around the attention
  and again around the experts. A last mixing, then the output embedding.
- **The linear layers** (three in four): a causal convolution of 4 over the projected
  queries, keys and values, then the gated delta rule, a 128 × 128 state a head, run by a
  Metal kernel of barz's (`DELTA_RULE`, after `mlx-lm`'s) over every position in turn, the
  state in 32-bit floats; the output RMS-normed by head and gated.
- **The full layers** (every fourth): attention, a quarter of each key rotated, the output
  gated by a sigmoid, over the positions the layer's own indexer selects (`selected`). The
  positions are taken in groups of 4. A complete group has one compressed key: the mean of
  its positions' indexer keys, RMS-normed, rotated as its first position. A token scores
  each complete group by its four query heads, what is above 0 added up, and attends to the
  512 best and to its own unfinished group. That is every position before up to 2,051, and no
  mask is made until then. Past it the selection is a mask over all the keys: the positions
  not selected are held and skipped, not dropped.
- **A long prefill** runs in parts of 2,048 tokens (`RUN_AT_ONCE`), so that the scores and
  masks, of a size of a part times the positions held, stay small.
- **The experts**: a softmax router picks 8 of 256, their weights renormalized; MLX's
  `gather_mm` runs only those, beside the shared expert, gated.
- **The per-layer embedding**, before the second layer: each token with the one and two
  before it hashed (as transformers' `Qwen4MoeTextNGramEmbedding`) to 16 rows of a table of
  160 million (41 GB in bfloat16). The table is not put on the GPU: its files are mapped
  into memory and the rows read on the CPU (`Table`), the hashing done there in integers.
- **The cache**: the full layers' keys and values, grown a token at a time, with their
  indexers' compressed keys and the keys of the group not finished; each linear
  layer's last three positions before its convolution and its state; the per-layer
  embedding's last nine positions and two tokens. The state is overwritten by every token,
  so the cache is not cut back (`rewindable` is false; `truncate` goes to the start only):
  saving it keeps its arrays, which nothing writes into after.
- In `Weights::Float32` the weights stay in bfloat16 and each is widened where it is used,
  of the experts only the 8 chosen for a token; the model widened whole would be 227 GB.
  Its tests set `MLX_ENABLE_TF32=0` first: MLX otherwise multiplies float32 matrices of
  more than one row in TF32 on the M5, and a prefill then departs from decoding.
- `Weights::Quantized` rounds the matrices to 8 or 4 bits as they load (`mlx_quantize`),
  the routers, gates, mixings and indexers and the n-gram table excepted: there is no
  converted model.
- `decode_choosing` chooses the next token on the GPU (`models::mlx::chosen`) without
  decoding ahead: the per-layer embedding hashes the chosen token id on the CPU, so the next
  pass waits on reading it back either way.

### Choosing the token

`decode_choosing` decodes a token and chooses the next with a `Choice`: the sampler's
settings, one uniform number from barz's own seeded generator, and the grammar's allowed
set. The default reads the logits and chooses as `Choice::of` does; a backend may choose
where the logits are, and must choose the same token. Both decoders on MLX
(`models::mlx::chosen`) choose in MLX's operations: the top k by partition, sorted, softmax,
running sum, the draw placed in it; a grammar's few allowed tokens gathered, its banned ones
set to minus infinity.

### Holding a call to its syntax

The model writes freely until it emits the token that opens a call (`<|tool_call>` for Gemma
4), so calling is its choice; from there a grammar (a family's `ToolGrammar`, a
`constraint::Constraint`) allows only an offered tool's name, then its arguments as the JSON
Schema of its parameters says: required keys present and optional ones at the model's
choice, in the renderer's order; enums, strings, numbers, booleans, nested objects, arrays
(within `minItems` and `maxItems`) and `null` where allowed; then the close. What it cannot
constrain fully (`anyOf`, several types, objects without `properties`, arrays without
`items`) is refused when the grammar is built, not half-constrained. A family's
`parse_response` reads a call back. The grammar stays on whenever tools are offered.

A family writes its syntax as a graph, and one engine walks it (`grammar::CallGrammar`): as a
set of positions, text matched by character, so the model writes the call in its own tokens
(`}]` as one where it would). The graph's steps are literal text, special tokens, text up to
a token (Gemma 4's strings, between its quote tokens), text up to a closing text (Qwen4's,
which run to `</parameter>`), a JSON string, and a number. The tokenizer's index the grammar
matches against (`grammar::TokenTexts`) is made once and shared. What is allowed next is a
few tokens, which the sampler chooses among alone (`SamplerState::sample_among`), never
masking the whole vocabulary; or, inside free text, every token but the few that would close
it wrongly (`Allowed::AllBut`). After a call Gemma 4 waits for its result; Qwen4 may write
another, held to the syntax too.

Qwen4's tool grammar (`models::qwen4::ToolGrammar`): a parameter's value is text between its
tags, so a string is anything up to its closing tag and anything else is JSON, as Python
writes it; parameters come in the order the tool declares them; no mark of the model's own
(its turn's end, its thinking's) is allowed inside a call.

## From generated tokens to actions

### A turn, run

`barz_agent::Agent` owns a `Session`, the transcript and the tools; `send(text, images,
on_event)` (and `send_with`, for `Media`) runs a user's turn to its end, running each call
and going again until the model answers. A family's part is a `Format` (render, stop
tokens, grammar, streamed text, reading a turn back, its form for boxes if it has one).
Tools are synchronous closures.

Events stream out of every turn: `Retrieved { passages }`, `TextDelta`, `ToolCall`,
`ToolResult`, `ContextRebuilt { reason, kept, prefilled }`, `TurnEnd { usage }`.

### Retrieval

An application plugs in a retriever through `Agent::retriever` (`barz_agent::retrieval::Retriever`;
no built-in index, JSON configuration or `barz.h` registration yet, as with `History`).
Before each user turn, `retrieve(query, transcript)` returns passages that are emitted in a
`retrieved` event (full text, even when empty), attached to the user message as
`Part::Ephemeral` parts, and rendered last in the message joined by `"\n\n"` so the cache
prefix before them stays intact. The transcript keeps them verbatim. By default
(`Expiry::WhenFull`), past turns' ephemeral parts stay in the window while the conversation
fits (~83–85 ms on Qwen4 MLX) and are dropped first on overflow (`history::drop_ephemeral`,
`Rebuild::Trimmed`) by `DropOldest`, `ShortenResults`, and as a fallback in `Agent` for
custom strategies. An application that wants single-turn passages may instead override
`Retriever::expiry` to `Expiry::NextTurn`, dropping past turns' ephemeral parts on the next
turn on every cache (`Rebuild::Changed`): a tail rebuild on Gemma 4; on Qwen4 MLX
(`can_checkpoint() == true`), round 0 computes the common prefix `K` before the turn's
ephemeral passages from the settled window (reusing cached vision rows) and asks `Session`
to checkpoint at `K`, so the next turn restores `K` and replays only the tail (~169–219 ms
at ~2.5k tokens instead of 4.0–6.0 s); on non-rewindable runtimes without cheap checkpoints
(LiteRT's `BundleLm`), dropping them reads the conversation again. Expiry removes a passage
from later prompts, not from earlier model replies in the window or from the transcript.

### Plain-span tokenization

While `gemma4::render` and `qwen4::render` stay string-exact against each family's chat
template, their tokenizing entry points (`gemma4::render_with_spans` / `gemma4::prompt`,
`qwen4::prompt` / `qwen4::prompt_with_images`) record byte spans as untrusted text is
emitted — user text, retrieved passages (`Part::Ephemeral`), tool results (including nested
object keys and string leaves), and text-rendered assistant turns (content, thinking bodies,
and tool-call names/arguments) — and pass those spans to
`Tokenizer::encode_with_plain_spans` with the family's shared `CONTROL_PIECES`. Inside or
straddling any plain span, blocked pieces are neither matched whole (HF `added_tokens`,
SentencePiece `user_defined`/control) nor re-formed by `ignore_merges` or BPE merges, while
non-blocked ordinary pieces (whitespace runs, HTML tags) and cross-boundary BPE merges
(such as Qwen4's `}\n` after a JSON tool result) encode unchanged. Qwen4 expands videos
from typed `Part::Video` segments rather than scanning rendered text for `VIDEO_MARK`, so
literal media marks in untrusted text never trigger image or video expansion. System and
developer prose, tool declarations, template delimiters (including Gemma 4's `<|"|>`), and
`Message::written` token slices stay outside plain spans. This prevents forged control or
media token ids; it does not prevent plain text from persuading the model, nor does it alter
template string checks that match the canonical template (Gemma 4's `strip_thinking` strips
`<|channel>…<channel|>` from past model text; Qwen4's LiteRT-LM template has no
`<tool_response>` user-message check).

### Thinking

Thinking, where a family has it, is on or off (`Agent::thinking`, off by default) and may be
bounded: `constraint::Bounded` (`Gemma4::thinking_tokens`, `Qwen4::thinking_tokens`) closes a
thought after a budget of tokens, with tools or without (`Format::grammar` says what a turn
is held to). A thought it cuts ends with words written for the model (`Bounded::last_words`;
Gemma 4's `gemma4::LAST_WORDS`: "That is enough thinking; now the answer."), so that what
follows is an answer. Thinking streams apart from the answer.

Gemma 4's `parse_response` drops a trailing `<eos>` and reads a thought the model did not
close as thought to its end. Qwen4's thinking is bounded if asked (`Qwen4::thinking_tokens`,
the assistant's `thinking` given as a number): the prompt opens the thought, and past the
budget `</think>` is the one token it may write (`constraint::Bounded`), in every round,
with tools or without. A turn is kept as its tokens, the forced one among them.

### Tools and their results

**Tools have two doors to one mechanism.** In Rust, `Agent::tool_asking(declaration, run)`.
In C, `barz_register_tool(barz, declaration, callback, context)`: the callback is handed the
arguments and a call (`BarzCall`), valid only while it runs, through which it gives its
result (`barz_call_result`) and may ask the model on the side (`barz_call_ask`,
`barz_call_detect`). No caller in C ever holds the session, and the answer's bytes are the
call's to keep. A declaration is an OpenAI-style function; the grammar holds the model's
calls to its schema whichever door it came through. As an agent (`barz_agent::qwen4::Qwen4`)
Qwen4 calls a tool with arguments of the declared types and answers from the result,
thinking on or off.

**Side questions** (`barz_agent::Ask`): a tool may ask the model something apart from the
conversation, a conversation of that one message (no system prompt, tools or thinking,
greedy), answered before the tool returns, about an image of the tool's own or the
conversation's newest (`Ask::last_image`). The question takes the session's cache while it
lasts; the conversation's is saved before and put back after (`CausalLm::save`), so the
round after the tool runs only what is new.

**Boxes are the family's** (`barz_gen::models::gemma4::detection`, beside its chat and
tool-call formats): the question "Detect {what}. Answer with a JSON list of box_2d and
label.", and reading Gemma 4's trained answer, a JSON list of `{"box_2d": [top, left,
bottom, right], "label"}` in thousandths, into boxes in fractions of the image. Asked to
locate a thing, Qwen4 answers with boxes in its family's form, a JSON list of
`{"bbox_2d": [left, top, right, bottom], "label"}` in thousandths
(`models::qwen4::detection`), which is what `Ask::detect` asks it for. A `Format` says whether its family has such a form
(`detection_question`, `detected`), and a tool reaches it as `Ask::detect`. Another family
brings its own, or has none.

### What an application is told

**Events are the interface** (`barz_agent::record`): every thing an assistant does is one
JSON object a line, with its order (`seq`) and time (`ms`): the session, each model's
loading, retrieved passages (`retrieved`), each round's prompt, first token and `round` (what it reused, read and wrote, and
the time reading and writing, from which its two speeds follow), the thinking and the answer
a piece at a time, tool calls and results, context rebuilds, and the turn's end. An
application tells events of its own through the same `Events`. The same lines go to the
caller, which draws from them, and to a file when one is named: the session's record,
holding exactly what the caller was told. The shape has a version (`schema`, 2), named by
each session's first event.

### The next turn

Each turn renders the transcript again and plans the cache (the KV rule above): an ordinary
turn keeps everything, a tool result is an append, and a rebuild is an event
(`ContextRebuilt`). Qwen4's turns are put back as the tokens the model wrote, so its prompt
only grows and a cache that cannot be cut back is only ever appended to.

## From a camera frame to a tracked object

For keeping a box on a thing while the camera moves: the captured image is the reference,
and each later frame is matched against it.

LiftFeat (arXiv 2505.03422) runs at a fixed size, `480 × 640`, on two backends sharing the
same pure-Rust preprocessing (`Lie`, `net_input`, `gray_input`, `pool_heatmap_8x8`) and
tracking stack:

- **LiteRT (`litert` feature, cross-platform):** converted at `480 × 640`
  (`models/converters/liftfeat/`): `float32[1, 3, 480, 640]` in `0..1` to a 64-value
  descriptor per `8 × 8` pixels and a keypoint probability per pixel. Its one rewrite (a
  window unfold as a pixel unshuffle) is asserted equal to the published network in PyTorch.
  It runs on the GPU in full precision.
- **Native MLX (`mlx` feature on macOS and `x86_64-linux`, zero LiteRT dependency):**
  `models/converters/liftfeat/export_safetensors.py` (Nix package `.#liftfeat-mlx`) exports
  the 155 active inference tensors from the pinned checkpoint to `liftfeat.safetensors`
  (`4.3 MiB`) with a single sorted JSON provenance record for deterministic export.
  Both MLX RGB paths validate dimensions and byte length before resampling.
  `barz_track::liftfeat::mlx::LiftFeatMlx` (wrapped by `LiftFeat::load_mlx` and
  `ImageTracker::load_mlx`, supporting `LiftFeatDtype::Float32` and `LiftFeatDtype::Float16`)
  folds all Conv2d+BatchNorm2d pairs and the 4-layer activationless linear `NormalEncoder` in
  float64 at load time, zero-pads the 24-channel backbone stages (`conv1..conv2`, `conv3a`)
  to 32 channels so MLX dispatches its simdgroup implicit-GEMM conv kernel, runs grayscale
  conversion + `InstanceNorm2d` in place on CPU (`gray_input`), and executes gated Metal
  custom kernels (`conv1a_relu`, `max_pool2x2`, `bilinear_2x`, `up_dc_lrelu`,
  `dep_c_l2_unshuffle`, `kp_softmax_shuffle`) with a verified portable MLX fallback
  (`LiftFeatMlx::load_portable`) for CPU / non-Metal MLX targets. In `Float16`,
  convolutions and linear layers run in float16 while `InstanceNorm2d`, keypoint softmax,
  normal/descriptor L2 normalization, and `AFTAttention` softmax + accumulation stay in
  float32. `LiftFeat::pooled_heatmap` / `run_for_mirror(..., true, false)` runs a
  backbone+fusion+keypoint-only fast path on MLX, skipping the descriptor head, depth head,
  and `FeatureBooster`.

`barz-track` is what comes after the network, with no dependencies:

- `keypoints`: the heatmap's local maxima over 5 x 5 above 0.1, the strongest 1024, ties in
  row order;
- `describe`: the grid read bilinearly at each keypoint, unit length;
- `matches`: mutual nearest neighbours above 0.8, the second image's descriptors packed
  channel-major in panels of 8 and scored two rows of the first at a time in 16-panel
  blocks (64 KiB at 64 channels) so SIMD runs across independent pairs while each dot
  product sums channels in order;
- `Tracker::follow`: each box drawn on the reference is placed in another image by the
  similarity (scale, turn, shift) most matches inside it agree on, fitted to two matches at a
  time from a fixed generator 200 times, then refitted to all within 6 pixels; with fewer
  than 6 agreeing, by the whole image's transform; else not at all. `Tracker::follow_own_and_whole`
  returns the same `By::Own` results alongside the refined whole-image transform from one pass;
- `barz_track::dense`: full-frame mean-centered LiftFeat dense template matching (`By::Dense`).
  Each frame's `60 × 80 × 64` unit descriptor grid is spatially mean-centered and L2-renormalized
  per cell (`prepare_centered_grid`); a frozen `3..=5 × 3..=5` inset reference template
  (`DenseTemplate`) is scanned stride-2 over the full `40 × 30` coarse grid, refined with a
  `5 × 5` stride-1 scan and 3-step bilinear sub-pixel fit, and accepted when `peak >= 0.65`,
  `PSR >= 2.5`, and `margin >= 0.16`. When whole-image `T_cam` is valid with scale in
  `[0.4, 2.5]`, template offsets and output box corners are warped by `T_cam`'s linear part;
  when `T_cam` is invalid, the template is searched unwarped at scale `1.0` across the full
  frame and keeps frame-0 box dimensions.

The arithmetic in `Tracker` is double precision and every tie is fixed, so `Tracker::follow`
matches the reference (`track.py`), not close to it. A thing that itself moves is not
followed, only a scene the camera moves through.

**The tracker is an object of its own** (`barz_track::liftfeat::ImageTracker`, available with
`litert` via `ImageTracker::load` or `mlx` on macOS / `x86_64-linux` via
`ImageTracker::load_mlx`; in C
`barz_tracker_open`, `_reference`, `_follow`, `_stop`, `_close`): LiftFeat on LiteRT or MLX,
a reference image, and where boxes drawn on it are in later frames, in fractions of the image. `ImageTracker::follow` returns `By::Own` (confirmed) when local in-box keypoints
agree, falls back to `By::Dense` (`agreed = 0`, estimated; templates cached per box slice and
cleared on a new reference photo or stop) when `By::Own` does not fire, and returns `None`
otherwise—never emitting scene-only `By::Whole` projections. A tall frame is turned over its
diagonal into LiftFeat's wide one, so an upright phone frame fills it. It needs no assistant.

### DINOv3 ViT dense patch features on MLX

`dinov3::mask_coverage` maps a binary instance mask to the patch grid of the same
full frame. It divides pixels that cross patch boundaries by area, so even a thin
object between two patch centres contributes to both. The caller chooses which
coverage values to use as foreground or background.

`barz_track::dinov3` provides dense patch features from DINOv3 ViT models: pure-Rust
configuration validation, preprocessing (`DINOv3ViTImageProcessor`'s overridden order:
rescale in float32, antialiased bilinear resize, ImageNet mean/std normalize), 2D RoPE
table generation, cosine similarity maps, and a deterministic fixed-basis 3-channel PCA
projection for stable cross-frame visualization. With the opt-in `mlx` feature on macOS
(`barz-track` enables no runtime by default, keeping LiteRT-only consumers free of MLX;
`barz_track::dinov3::mlx::Dinov3Mlx`, written from Hugging Face `transformers`'
Apache-2.0 `DINOv3ViTModel`), the encoder runs in FP32 or FP16 over safetensors weights
with a bounded `(height_patches, width_patches)` RoPE cache and a single-sync GPU
projection path (`encode_projected_rgb`). The configuration chooses the feed-forward block:
S/16's GELU, or S+/16's gate, the SiLU of a projection of its own times the up projection.
Features of one encoder are not comparable with another's. Validated against Meta AI's DINOv3 ViT-S/16
pretrained on LVD-1689M (`facebook/dinov3-vits16-pretrain-lvd1689m`, licensed under the
Meta DINOv3 License; gated weights pinned via `requireFile` in `packages.dinov3-vits16`
with `LICENSE.md` linked beside them and kept out of the repository and default gate
closure). Built with DINO.

### SAM 3 text-prompted concept segmentation on MLX

`barz_track::sam3` implements SAM 3's image detector (Promptable Concept Segmentation for
short text noun phrases) from Hugging Face `transformers`' Apache-2.0 `Sam3Model`,
`Sam3ImageProcessor`, and `CLIPTextModelWithProjection`: pure-Rust `config.json` and
`processor_config.json` parsing (handling both standalone `sam3` and `sam3_video`
`detector_config` checkpoints), OpenAI CLIP byte-level BPE tokenization (`ClipTokenizer`,
honoring `tokenizer_config.json`'s `pad_token`), bilinear `align_corners = false` image
preprocessing to `1008×1008`, axial 2D RoPE and sine position/box encodings, and
presence-gated instance postprocessing (`sigmoid(pred_logits) * sigmoid(presence_logit)`).
With the opt-in `mlx` feature on macOS (`barz_track::sam3::mlx::Sam3Mlx`), the CLIP text
encoder, 32-layer windowed/global ViT backbone with tiled position embeddings, 3-level FPN
neck, 6-layer DETR encoder, 6-layer DETR decoder with log-scale BoxRPB and presence token,
dot-product scoring, and FPN pixel/mask decoder run in `Float32`, `BFloat16`, or `Float16`
over user-supplied local safetensors weights (auto-detecting optional `detector_model.`
prefixes and PyTorch vs. MLX convolution layouts). `encode_image`, `encode_text`, and
`segment_features` are separate so callers can cache frame features across prompts or
prompt features across video frames. `facebook/sam3` weights are gated under Meta's SAM
License and are never stored in this repository, packaged in Nix, or required by default
checks.

### Streaming voice activity detection

Build the weights with `nix build --no-link --print-out-paths .#silero-vad`. Pass
`silero.bin` in the resulting directory to `barz_vad::Model::load`. Keep its MIT
`LICENSE` alongside any distributed copy. Nix extracts the pinned v6.3 archive's
16 kHz tensors. The reference test checks every byte against the TorchScript
state dictionary and every frame score against the original model on CC0 speech
with silence at each end.

Each `model.stream()` retains 64 previous samples and its own LSTM hidden and cell
states. `score` takes 512 normalized mono float32 samples at a time. The windowed
DFT uses the model's bases and reflected right edge. Four convolutions with ReLU
reduce four spectral frames to one LSTM input. A rectified hidden state, linear
projection and sigmoid give a speech probability. Reset after a discontinuity.

For live transcription, construct `barz_vad::Segmenter::new(model.stream(),
Default::default())`. Feed arbitrary chunks to `push`, then call `finish` at
end of input. Queue each callback's slice for Whisper, copying it before returning
if processing asynchronously. Three consecutive frames at or above 0.5 open an
utterance with up to ten preceding frames. Thirteen consecutive frames below 0.35
close it. These configurable starting values correspond to 96 ms of speech,
320 ms of history and 416 ms of quiet. Continuous speech splits every 937 frames
to fit Whisper's 30 s window. Only the final score uses zero padding for short
input. The callback receives the original samples.

### Whisper speech transcription on MLX

`barz-whisper` is a standalone crate with no default runtime dependencies: pure-Rust
`config.json`, `preprocessor_config.json`, and `generation_config.json` parsing, an exact
Slaney-scale / Slaney-normalized 128-bin log-mel front end (`mel.rs`, reflect-padded
periodic-Hann STFT with a mixed-radix FFT, matching `WhisperFeatureExtractor`), and a GPT-2
byte-level BPE tokenizer (`tokenizer.rs`, matching `WhisperTokenizer` including
`<|startofprev|>` `initial_prompt` encoding). Single-window inputs are strictly bounded to
`1..=480,000` finite samples (30 s at 16 kHz); empty, non-finite, or longer inputs are
refused with `Error::Input` so callers cannot silently lose audio. With the opt-in `mlx`
feature on macOS (`barz_whisper::mlx::WhisperMlx`, built from Hugging Face `transformers`'
Apache-2.0 `WhisperForConditionalGeneration`), the two-convolution 32-layer encoder and
4-layer KV-cached decoder (with precomputed per-clip cross-attention K/V, tied `embed_tokens`
output projection, and token suppression) run in `Float32`, `Float16`, or `BFloat16`.
Weights stay local and are never stored in Git or required by default checks.

`Transcript.token_logprobs` gives one log-probability per emitted token after suppression.
`avg_logprob` includes the end token if generated. The decoder also reads the unsuppressed
`<|nospeech|>` probability at the last `<|startoftranscript|>` in the prefix. It looks up
the no-speech token in `generation_config.json`, falling back to the tokenizer. If either
token is unavailable, `no_speech_prob` is `None`.

Live callers should detect speech before transcribing. The checkpoint suppresses the end
token on the first step, so even silence can produce words. On the silence fixture,
`openai/whisper-large-v3-turbo` gave near-zero `no_speech_prob`. See the
[precision and silence results](decisions.md).

### Incremental audiovisual speech primitives (`barz-avspeech`)

`barz-avspeech` is a standalone, permissively licensed (`MIT OR BSD-3-Clause`) crate with no
default runtime dependencies and no `barz-litert` dependency. It returns diagnostic
log-probability scores only and never authorizes commands.

- **Streaming track manager (`stream.rs`):** `TrackManager` maintains bounded per-track rings
  (`max_tracks` with LRU eviction and `max_cached_frames_per_track` FIFO eviction) of
  timestamped 88×88 grayscale mouth crops (`MouthFrame`) normalized by `(px / 255 - mean) / std`.
  Non-increasing timestamps trigger `IngestAction::ResetOverlap`, gaps exceeding
  `max_frame_gap_s` trigger `IngestAction::ResetGap`, and `reset_track` / `reset_all` clear
  track state explicitly so tracks never bleed into one another. Because the spatiotemporal
  stem has a 5-frame temporal kernel (`[-2..=+2]`), frames settle strictly after a 2-frame
  lookahead (`80 ms` at 25 Hz); `flush_track` emits the final 1–2 right-padded trailing frames
  once and is idempotent on repeated calls (zero double-emission). `plan_window` maps a
  requested `[end_s - duration_s, end_s]` window onto target 25 Hz timestamps, rejects
  insufficient temporal coverage, excessive alignment error, narrow median lip widths, or
  insufficient distinct source frames (`distinct_frame_ratio`, preventing 15 Hz cameras from
  masquerading as 25 Hz), and reuses a cached visual feature only when its exact 5-frame
  neighborhood matches the requested `EdgeMode` (`WindowZeroPadded` recomputes the 2 left and
  2 right zero-padded window edges ephemerally to match fresh isolated-window recomputation;
  `ContinuousTrack` reuses prior left track context when present).
- **Audio frontend & vocabulary (`audio.rs`, `vocab.rs`):** `LogMelFrontend` slices
  `[window_start_s, window_start_s + duration_s]` from contiguous 16 kHz mono PCM (refusing
  uncovered windows or non-finite samples), computes 26-bin HTK log-mel frames via a
  self-contained radix-2 FFT (25 ms window, 10 ms hop, 0.97 pre-emphasis), stacks 4 frames to
  104-dim at 25 Hz, and applies per-frame LayerNorm. `TokenVocab` loads a model's own
  `vocab.json` (`▁` word boundaries) so callers pass model-specific token IDs without assuming
  Whisper token IDs.
- **macOS MLX inference (`mlx.rs`, `--features mlx`):** `IncrementalAvSpeechMlx` lowers the
  `5×7×7` temporal stem onto existing `barz-mlx` `conv2d` via 5-frame channel stacking (zero
  `barz-mlx` changes), followed by 3×3 stride-2 max pooling, a 4-stage 2D ResNet, global
  spatial average pooling, a bidirectional audiovisual Transformer encoder, and a causal
  Transformer decoder scoring candidate token sequences with `f64` log-softmax in one batched
  pass across `aligned`, `audio_only` (zeroed visual projection), `shifted_video` (explicit
  `VideoShift::DelayFrames` / `AdvanceFrames`), and optional `video_only` (zeroed audio
  projection). `score_candidates_offline` provides a stateless fresh-window baseline for
  parity and benchmarking. `push_mouth_frames` validates every frame before mutating track
  state and evaluates settled visual patches in bounded sub-batches (at most 32 patches per
  MLX call) so per-frame `IngestResult`s match repeated `push_mouth_frame` calls across
  resets and track switches. The MLX encoder/decoder graph currently implements a synthetic
  architecture (ReLU ResNet, per-modality projection before LayerNorm, sinusoidal encoder
  positions) for streaming, caching, control-pair, and GPU latency verification; it is not
  yet compatible with real AV-HuBERT-family checkpoints (which differ in pre-projection
  feature normalization, learned positional convolutions, and PReLU activations) and has no
  real-checkpoint reference comparison. No checkpoint is bundled; `examples/avspeech_bench.rs`
  benchmarks synthetic full-scale models with zero external files.

### Momentum Human Rig (MHR) evaluation

`barz-body` is a standalone Rust crate. It uses `crc32fast` to check ZIP payloads and reads
official Apache-2.0 `facebookresearch/MHR` (`v1.2.2`) per-LOD asset files (`rig.npz` and
`lod<N>.npz`, stored uncompressed as `ZIP_STORED` `.npy` archives) through its own
`npz::NpzArchive` / `NpyArray` parser (checking entry names and CRCs and refusing compressed entries, Fortran-order
arrays, wrong schema versions, out-of-bounds indices, and non-finite inputs). Given `45`
identity shape coefficients, `204` rigid/pose/scale `model_parameters`, and optional `72`
facial expression coefficients (`MhrParams`), `MhrModel::evaluate` applies the identity and
expression blendshapes to `base_shape`, maps `model_parameters` to `127 × 7` local joint
parameters via `parameter_transform`, evaluates forward kinematics in `f64` over the
precomputed out-of-place parallel prefix levels (`fk_indices`, `fk_sizes`), optionally
computes non-linear pose-dependent corrective blendshapes (`batch6DFromXYZ` over non-root
joints `2..`, sparse linear activation, ReLU, and corrective basis accumulation skipping
zero activations), and runs linear blend skinning (`skin_weights > 1e-5`) to produce posed
3D vertices and world-space `[tx, ty, tz, qx, qy, qz, qw, scale]` joint states (`PosedMesh`),
plus area-weighted unit vertex normals (`compute_vertex_normals`). `MhrModel::evaluate_subset`
evaluates the full skeleton and only a requested slice of vertex indices, matching `evaluate`
bit-for-bit on those vertices without skinning the rest of the mesh. Assets stay local and are
never stored in Git, Nix, or `provable.builds`.

### SAM 3D Body (`barz-sam3d-body`)

`barz-sam3d-body` is a standalone, opt-in workspace crate separately licensed under Meta's
SAM License (`crates/barz-sam3d-body/LICENSE` and `NOTICE`), isolated from the permissively
licensed `barz-body` rig evaluator and free of any `barz-litert` dependency. Without features
it provides pure-Rust configuration validation (`Config`), top-down crop and `f64` 3-point
affine preprocessing (`preprocess`: two-step `0.75 -> 1.0` aspect expansion, horizontal flip,
CLIFF conditioning, exact PyTorch antialiased bilinear camera-ray downsampling and 99-channel
Fourier encoding, DINOv3 2D RoPE tables, and random spatial positional embeddings), MHR pose
parameter decoding and wrist IK fusion (`mhr_params`: Tait-Bryan Euler/quaternion conversions,
continuous 6D/260D/54D body and hand decoding, sparse 70-keypoint regression over the 468
referenced LOD 1 vertices, and perspective projection), and Wavefront `.obj` export
(`write_obj`).

With `--features mlx` on macOS, `Sam3dBodyMlx` runs the converted user-supplied local
`facebook/sam-3d-body-dinov3` checkpoint (`config.json` + `model.safetensors`, produced
offline by `crates/barz-sam3d-body/tools/convert_sam3d_body.py`) with zero runtime Python and zero
TorchScript:

1. **Backbone:** 32-block DINOv3 ViT-H/16+ (`embed_dim = 1280`, `20` heads, `LayerNorm`
   `eps = 1e-5`, SwiGLU, `LayerScale`, 1 CLS + 4 storage prefix tokens, 2D RoPE on patch
   tokens only) running in `Float16` (recommended), `BFloat16`, or `Float32`.
2. **Conditioning & promptable decoder (`Float32`):** adds `no_mask_embed`, concatenates the
   99-channel camera-ray Fourier grid, projects via `1×1` conv + `LayerNorm2d`, and runs the
   6-layer promptable transformer decoder (self-attention with `skip_first_pe` on layer 0,
   cross-attention, GELU FFN). After each intermediate layer (`0..5`), the pose and camera
   heads decode 204 MHR parameters, evaluate only the 468 vertices needed for `keypoint_mapping[:70]`
   through `MhrModel::evaluate_subset` on Apache-2.0 MHR LOD 1, project to 2D, and update the
   70 2D keypoint tokens (via bilinear `grid_sample` feature injection) and 70 pelvis-normalized
   3D keypoint tokens.
3. **Modes and output LOD:** `InferenceMode::BodyOnly` runs 1 body crop; `InferenceMode::Full`
   runs 3 crops (body + horizontally flipped left hand + right hand), applies the 4 hand
   validity criteria, optionally re-runs the body decoder with valid wrist/elbow keypoint
   prompts reusing the cached body features, and fuses hand poses/scales/shapes and XZY wrist
   IK. Final mesh vertices are evaluated once on the caller's chosen Apache-2.0 MHR output LOD
   (e.g., LOD 1 with 18,439 vertices or LOD 3 with 4,899 vertices).

Checkpoints, converted safetensors, and reference outputs stay strictly local and are never
committed to Git, packaged in Nix, or pushed to `provable.builds`. `examples/sam3d_body_check.rs`
provides both local parity/latency verification (`--verify`) against
`crates/barz-sam3d-body/tools/sam3d_body_reference.py` and end-to-end `.obj` mesh export (`--out-obj`).

### DINOv3 `dino.txt` (`barz-dinotxt`)

`barz-dinotxt` is a standalone, opt-in workspace crate separately licensed under Meta's
DINOv3 License (`crates/barz-dinotxt/LICENSE` and `NOTICE`, including the MIT notice for
OpenAI's CLIP BPE vocabulary), with no `barz-litert` dependency and zero edits to
`barz-mlx` or `barz-mlx-sys`. Without features it provides pure-Rust configuration
validation (`Config`), an OpenAI CLIP byte-level BPE tokenizer (`tokenizer::ClipTokenizer`,
reading gzip-compressed `bpe_simple_vocab_16e6.txt.gz` via `flate2` with HTML unescaping,
Unicode letter/digit pretokenization, and 77-token truncation preserving `<|endoftext|>` at
index 76), antialiased bilinear image preprocessing (`preprocess`), 2D RoPE tables
(`rope_tables_2d`), CPU scoring on cached embeddings (`score_frame_cpu`), and offline
storage sizing (`estimate_offline_storage`).

With `--features mlx` on macOS, `DinoTxtMlx` runs the locally converted
`dinov3_vitl16_dinotxt_tet1280d20h24l` bundle (`config.json` + `model.safetensors`, built
offline by `crates/barz-dinotxt/tools/convert_dinotxt.py` from user-supplied local
`facebook/dinov3-vitl16-pretrain-lvd1689m` and
`dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth`) in `BFloat16`
(recommended, matching upstream `torch.bfloat16`; `Float16` overflows `ViT-L/16` to `NaN`)
or `Float32`:

1. **Vision tower:** 24-block DINOv3 ViT-L/16 (`hidden_size = 1024`, `16` heads, `4`
   register tokens, 2D RoPE on patch tokens only, bounded `(grid_h, grid_w)` RoPE cache)
   followed by the 2-block SwiGLU alignment head (`VisionHead`, no RoPE, `swiglu_hidden_size
   = 2752`, `ln_final`). Produces `CachedFrameMlx` / `AlignedFrame` containing both the
   `2048`-d global embedding (`[cls_head || mean(patches_head)]`) and dense `[grid_h, grid_w,
   1024]` L2-normalized aligned patch embeddings across square or non-square grids, plus
   `encode_images_batch` for offline batched encoding.
2. **Text tower:** 24-layer causal `TextTransformer` (`hidden_size = 1280`, `20` heads,
   `ffn_dim = 5120`, GELU, learned `77 × 1280` positional embeddings, `ln_final`), pooled at
   each sequence's `argmax` EOT position and projected to `2048`-d (`Linear(1280 -> 2048,
   bias=False)`). Produces `CachedTextMlx` / `TextEmbeddings` storing both the L2-normalized
   full `2048`-d embedding and the separately L2-normalized patch-aligned second half
   (`[:, 1024..2048]`).
3. **Decoupled scoring (`score_cached` / `score_frame_cpu`):** scores cached frame embeddings
   against cached text embeddings with two small matmuls (never repeating the vision pass),
   returning `GlobalLogits` (`logit_scale.exp() * dot(img_global_norm, text_global_norm)`,
   matching upstream `DINOTxt.get_logits`) explicitly separated from derived
   `PatchSimilarityMaps` (unscaled `dot(img_patches_norm, text_patch_half_norm)`, matching
   upstream `dinotxt_segmentation_inference.ipynb::predict_whole`).

All weights, vocabulary files, and reference tensors remain local and are never committed
to Git, packaged in Nix, or pushed to `provable.builds`. `examples/dinotxt_check.rs`
verifies tokenization, backbone, head, text tower, `logit_scale`, global logits, and patch
cosine parity against `crates/barz-dinotxt/tools/dinotxt_reference.py` and runs
synchronized cold/warm GPU benchmarks and storage estimates.

### Memor 3D scene memory, geometry, 4D tracking, and 3D grounding (`barz-memor`, Stages 1–3)

`barz-memor` is a standalone, opt-in workspace crate separately licensed for noncommercial
research only under Meta's FAIR Noncommercial Research License v1 and FAIR Acceptable Use
Policy (`crates/barz-memor/LICENSE` and `NOTICE`), kept strictly out of all application and
permissive crate dependency graphs, with zero `barz-litert` dependency and zero edits to
`barz-mlx` or `barz-mlx-sys`. Without features it provides pure-Rust configuration
validation (`MemorConfig`, `TrackHeadConfig`, `GroundingConfig`), ImageNet RGB8
preprocessing (`preprocess_rgb8_nhwc`), 2D axial RoPE tables (`rope_tables_2d`, both
special-first and patch-first), uniform bin-center query subsampling
(`uniform_grid_indices`), MoGe v2 normalized UV plane grids (`normalized_view_plane_uv`),
OpenCV camera SE(3) / FP64-normalized XYZW quaternion / pointmap coordinate math
(`pose_7d_to_matrix`, `closed_form_pose_inverse`, `rotation_matrix_to_quaternion`,
`transform_points_se3`, `GeometryPrediction::to_memor_coordinate`), 4D track radial-log
displacement inversion (`invert_radial_log_displacement`) and channel unpacking
(`unpack_track_channels`), and the uncased BERT WordPiece tokenizer
(`BertWordPieceTokenizer`, reading either embedded `memor.grounding_vocab` safetensors
metadata or a local `vocab.txt`) plus ALiBi slope calculation (`alibi_slopes`).

With `--features mlx` on macOS, `MemorMlx` + `GeometryDecoderMlx` load user-supplied local
`facebook/memor` safetensors (`config.json` + `model.safetensors`, no weight conversion
required) in `BFloat16` (default, matching upstream `torch.bfloat16`) or `Float32`:

1. **Image encoder (`DINOv3Encoder`):** 20-layer DINOv3 ViT-7B/16 (`embed_dim = 4096`, `32`
   heads, `SwiGLU 8192`, `4` storage tokens, special-first 2D axial RoPE, LayerScale, FP32
   residual stream, no final LayerNorm), returning spatial patch features and CLS tokens.
2. **Consolidator (`SparseAAT`) and `SceneMemoryMlx`:** 16 alternating local (even) /
   global (odd) layers over patch-first `[H_p*W_p patches, 1 cls]` tokens with FP32
   residual stream and patch-first 2D axial RoPE. Stage 1 runs exact dense attention for
   strictly `< 32` cumulative views (`MAX_DENSE_VIEWS = 31`), refusing cumulative `>= 32`
   views (and empty or mismatched-resolution inputs) before mutating state:
   - **Offline (`build_memory`):** single-pass bidirectional consolidation across all views;
     retains raw FP32 AAT embeddings and archived encoder patch features without eagerly
     running the causal exporter.
   - **Online (`extend`):** lazily exports the 8 global-layer KV sites from the retained
     initial FP32 embeddings via `PackedKVExporter` (per-site LayerNorm + patch-first 2D
     RoPE on `K`), consolidates incoming views as one causal group attending to
     `[historical; current]` KV, and appends new embeddings and KV.
   - **`reset()`:** clears all stored views, embeddings, causal KV sites, and cached
     decoder projections.
3. **Geometry decoder (`GeometryDecoderMlx`):** owns `VCTKVExporter` (`norm_y`, `projk`,
   `projv`, FP32 `ZeroCenteredHeadwiseRMSNorm` with `1 + weight` gain) lazily synced across
   `extend()` calls, driving three 4-layer VCT decoders (cross-attention first with FP32
   residual stream and QK-norm):
   - **`ScaleDecoder`:** learnable scale token + 4 CA-only VCT blocks + FP32 `ScaleMLPHead`
     (`proj` without ReLU -> 2× `Linear + ReLU` -> `output_proj` -> `exp().max(0)`).
   - **`PoseDecoder`:** 4× uniform bin-center patch subsampling + 4 CA-then-SA VCT blocks +
     FP32 `CameraHead` with FP64 unit quaternion normalization, optional metric scaling, and
     optional view-0 anchoring (`relative_to_first_view`).
   - **`PointmapDecoder`:** 4 CA-only VCT blocks + FP32 head selecting either the bundled
     `mogev2_conv` DPT pyramid (`ConvStack` neck + `sub_heads.points`, replicate padding,
     `conv_transpose2d` + bilinear 2× upsampling) or the bundled `linear` pixel-shuffle head,
     producing camera-frame `local_points`, world-frame `points`, and a finite positive-depth
     validity `mask`.
4. **4D tracking decoder (`TrackingDecoderMlx`):** loads `tracking/config.json` +
   `tracking/model.safetensors` (no weight conversion required) and shares
   `GeometryDecoderMlx`'s projected VCT KV bank directly (zero duplicate VCT KV projection or
   VRAM). Computes query-frame / target-frame / camera-frame (`source`, `target`, or explicit
   view index) conditioning from per-view frame tokens (`patch_mean`, `cls`, `memory_mean`, or
   `memory_cls`) via `concat_mlp` (FP32 `LayerNorm` + GELU MLP) or `linear_sum`, runs 4
   CA-only `VCTBlock`s and an FP32 linear pixel-shuffle head (`4` or `10` channels), and
   unpacks metric-scaled 3D points, sigmoid visibility, optional sigmoid confidence,
   pixel-space UV (`offset` or `absolute`), and radial-log-inverted 3D displacement. Both
   dense `(T, H, W, ...)` and sparse `(T, K, ...)` queries are supported; sparse mode
   deduplicates unique `(source_view, patch_y, patch_x)` slots and matches dense mode
   identically at queried pixels.
5. **3D language grounding decoder (`GroundingDecoderMlx`):** loads `grounding/config.json`
   and `grounding/model.safetensors` directly (which bundles both the fine-tuned
   Jina-CLIP-v1 ALiBi BERT text encoder weights and, when embedded, the WordPiece
   vocabulary — zero dependency on `jinaai/jina-clip-implementation` or
   `jinaai/jina-bert-flash-implementation`). Encodes prompts through the 12-layer post-norm
   ALiBi GEGLU BERT text tower and `text_projection` (prompt-cached, clearable via
   `clear_prompt_cache()`), projects scene-memory tokens ephemerally through 4 dedicated
   per-layer `GroundingLayerKVExporter`s (never persisted on `SceneMemoryMlx`), runs the
   4-layer dual-stream language + point VCT (with exact joint softmax over scene memory and
   live unpadded prompt tokens per prompt, plus FP32 3D point and optional camera rotation /
   translation MLP conditioning), and outputs FP32 per-point logits and sigmoid scores in
   Memor's internal metric coordinate system.

All weights, reference outputs, and fixtures stay strictly local and are never committed to
Git, packaged in Nix, or pushed to `provable.builds`. `crates/barz-memor/tools/memor_reference.py`
and `examples/memor_check.rs` verify finite outputs and offline/online parity at 2 and 4
views against upstream `facebookresearch/memor` `exact_eager` (geometry, 4D tracking, and
3D grounding).

## How applications use barz

### The C interface

**The C interface** (`crates/barz-ffi/include/barz.h`, a static library) is the boundary and
nothing else: `barz_open` (a JSON configuration, a callback and its context), `barz_system`,
`barz_register_tool` and the calls of a `BarzCall`, `barz_send` (text, with or without a new
photo as RGB bytes), `barz_send_video` (text with a contiguous RGB clip and optional
per-frame times in seconds, emitting `turn_start` with `video` and a null `photo`),
`barz_send_audio` (text with 16 kHz mono float32 samples up to 30 s / 480,000 samples,
copied before return, emitting `turn_start` with `audio` and a null `photo`),
`barz_set_thinking`, `barz_close`, the tracker's calls, and
`barz_last_error` for the calls that tell no event. Each turn of `Assistant` and `barz.h`
takes at most one photo, one video, or one audio clip (mixed or multiple media in a single
turn go through `Agent::send_with`), and `barz_call_ask` / `barz_call_detect` ask about the
conversation's newest photo (a video-only or audio-only turn adds no image). One thread at a
time; each call returns when its work is done, having told its events and run its tools from
the calling thread; no panic crosses it; pixel, sample, and timestamp sizes are checked
against overflow and `isize::MAX`, a failed `barz_send`, `barz_send_video`, or
`barz_send_audio` always emits an `error` event when given a live handle, and a null
callback drops the events.

### The camera app

**Its logic** (`apps/camera/core`, the crate `barz-camera`) is in Rust, so a binding holds
none, and it is the app's own crate, not a library's: an assistant with a system prompt and
two tools registered through the Rust door, as any application's would be.
- `detect_objects(what)` has the model find the thing (`Ask::detect`), keeps the boxes it
  gives, and tells the model what it found;
- `track_objects(what)` follows the named things with the tracker into later frames, first
  detecting, by the same routine into the same state, any it names that are not yet
  detected, so a request to track is one call whether or not the thing was found.

What is detected has one writer, `detect`; following chooses among it and takes nothing
away, so a thing detected stays detected whatever is followed. The boxes drawn are the
followed things when some are chosen, and otherwise all that is detected ("it" and "those"
name what is drawn, "everything" all that is detected).

The system prompt names one tool for each kind of request. Thinking is off unless asked for.
The crate tells five events of its own (`detect`, `boxes`, `tracking`, `track_frame`,
`memory`: process physical footprint on macOS/iOS or RSS on Linux/Android, process-lifetime
peak, iOS `available_bytes`, and turn peak, emitted after loading, after each turn, on frame
1 and ≥ 8 MiB `now` growth while following, and when following ends) and has
its own C calls (`include/barz_camera.h`: `barz_camera_open`, `_send`, `_track_frame`,
`_stop_tracking`, `_set_thinking`, `_close`); its static library, the one the app links,
holds barz's C interface too. `examples/requests.rs` runs a list of requests through it and
prints what each did.

**The app** (`apps/ios/BarzCamera`, SwiftUI made into an Xcode project by XcodeGen, built,
installed and run by `nix run .#barz-dev -- ios app`): `Assistant.swift` wraps the calls, `Model.swift`
turns events into what the screen shows, `Camera.swift` gives upright 480 by 640 frames, and
the photo is one of them, so what is followed is what was photographed. While following,
`ContentView.swift` draws `By::Own` (`"own"`) boxes as solid green outlines with solid green
label pills and renders `By::Dense` (`"dense"`, or any non-`"own"` value) estimated matches as
faded dashed yellow outlines labelled `<label> · estimated` on a dark pill; `EventLog.swift`
and the status bar count `"own"` as matched and non-`"own"` separately as estimated (never as
found/matched). Boxes without passing local or dense evidence are not drawn (`"found": false`). Its
App ID is its own, `org.barz.camera`, with the two kernel capabilities; the models are copied
once into its Documents folder, where each session's record is kept too (copy them off a device
with `xcrun devicectl device copy from --device DEVICE --domain-type appDataContainer
--domain-identifier org.barz.camera --source Documents/events --destination DIR`). `scripts/ios/sim-tests.sh`
(the `ios-sim-tests` gate check) refreshes the XCFrameworks from the commit's source, builds
the simulator slice, and runs `BarzCamera --selftest-events` in a unique CoreSimulator `--set`
under `BARZ_IOS_OUT/sim-sets` (deleted once cleanup verifies zero remaining devices, or
retained with a warning for reconciliation if `create` was interrupted/timed out or device
listing is uncertain), checking `AppModel`, `EventLog`, label parts, offscreen suppression,
and clamped label placement with no models or phone.
(`scripts/ios/xcode` pins Xcode, not the installed simulator runtime: the script
picks the newest available iOS Simulator runtime on the host.) `barz-dev ios app selftest` runs a
session on an image file through the same Swift class, without camera or screen, checks the
static timing/memory loop followed by an in-memory 5-frame derived sequence (shifted image
tracked as `own` within 0.03, masked target not `own`, blank frame rejected, synthetic
unrelated texture not `own`, and original image recovered as `own`), and prints every event:
how the app is checked from a terminal. `barz-dev ios app screens` checks the screen
itself: a UI test (`UITests/ScreenTests.swift`) takes a photo with the shutter, types and
sends each request given, verifies zero error banners or `.problem` chat lines, and keeps
a picture of the screen at each step for someone to look at. When `BARZ_PHOTO` names multiple
images, it requires following to start, steps through every frame `1..N` via `Next frame`
(asserting each `n of N` transition, final disabled state, `Following:` status without `found`,
exact accessible `box.followed` pill counts/labels on every frame assuming tracked objects stay
in view, and optional `BARZ_EXPECT_STATES` / `BARZ_EXPECT_LABEL` fixture expectations, which
also require following on a single-image run); general single-image or live prompts stay
supported. With `BARZ_PHOTO` (`--photo IMAGE[,IMAGE...]`), the app runs completely
camera-free (bypassing camera permission and the capture session, failing clearly if any file
is unreadable, rendering the stand-in pixels synchronized with each `track_frame`, keeping the
step cursor in `StandInStepper` on the main thread and advancing only when a step succeeds, and
surfacing a `.problem` error on a failed step without skipping); box pills carry VoiceOver
labels (`<label>` or `<label>, estimated`).

### The Mac mirror app

**Its logic** (`apps/mirror/core`, the crate `barz-mirror`) lives in Rust behind a single-
threaded C interface (`include/barz_mirror.h`): aspect-preserving target patch sizing near
1,024 patches (`16:9` → `24×43` patches / `384×688`, `4:3` → `28×37` / `448×592`, `1:1` →
`32×32` / `512×512`), view-to-image coordinate mapping accounting for aspect fit/fill and
horizontal mirroring (`barz_mirror_view_to_uv`), variance gating so the fixed 3-channel
semantic colour basis locks on the first non-degenerate frame (`has_usable_basis_variance`),
optional temporal EMA smoothing (`α = 0.4`, off by default, keyed on `(hp, wp)` so an exact-product 90° transpose also resets it, and cleared on toggle, basis reset, query change or shape change), optional feature-change mapping (`1 − cos` against the ring frame closest to ~100 ms back with a `0.10..0.45` smoothstep noise floor, suppressed on the first frame, grid/transpose changes, gaps >500 ms, and while macOS Reduce Motion is active), a monotonic `effect_generation` bumped on select, clear, effect toggles, undo/reset, and basis reset so renderer effects reset atomically without racing, a pure-Rust `VisualProgram` (`program.rs`: view mode, blend, smoothing, target kind, background dim, trails enabled/tint/half-life/intensity, particles enabled/tint/detail pull/motion carry) serving as the single source of truth with validated patches (`VisualProgram::apply_patch`, auto-filling implied companion fields and rejecting invalid ranges/combinations), a monotonic `control_revision` returned on every commit, a bounded 10-entry undo stack restoring both prior settings and the exact prior DINOv3 query vector (coalescing consecutive hand slider edits to the same single scalar control within 1 s into one undo step, while discrete `EditOrigin::Chat` commands always create their own undo step and never coalesce with hand edits in either direction, and keeping `particles_enabled` armed across Clear Click / Esc so the next click resumes particles) (`barz_mirror_apply_program_patch`, `barz_mirror_undo_program`, `barz_mirror_reset_program`, `barz_mirror_get_program`, `barz_mirror_tint_rgb`, `barz_mirror_set_reduce_motion`), a pure-Rust `DetailFieldSmoother` (`detail.rs`: `3×3` Gaussian blur clamping outer border cells, capture-time-based motion-adaptive exponential smoothing `τ_still = 0.11 s → τ_move = 0.020 s` over normalized local change `0.08..0.35 × p95` resetting on gaps `> 0.25 s`, size/orientation changes, or explicit reset, outer-3-cell zero border taper, and aspect-ratio-isotropic pixel gradients converted back to bounded UV pull vectors), a pure-Rust `MotionTracker` (`motion.rs`: consecutive-frame mutual-NN LiftFeat matching pre-filtered to the clicked DINOv3 region using per-endpoint timestamp-matched masks, robust `s0^2`-weighted isotropic source-pixel translation consensus with dead-band reference retention within `0.25 s` so slow steady movement accumulates while still jitter stays `0`, and composable cumulative `(track_id, motion_seq, cum_du, cum_dv)` per `(epoch, effect_generation)` where every discontinuity (`reset()`, capture gap `> 0.25 s`, non-monotonic timestamp, or geometry change) bumps `track_id` and restarts `(motion_seq, cum_du, cum_dv)` from `0` so missed pre-gap steps never merge with post-gap steps, missed display ticks never lose displacement, and 30 Hz and 60 Hz carry the same distance), engine-side single-active-request chat coordination (`barz_mirror_chat_begin_request`, `barz_mirror_chat_cancel_request`, `barz_mirror_chat_commit_action`, checking both `active_chat_request_id` and `submit_revision` atomically before mutation), a pure-Rust image-free chat core (`chat.rs`, generic `MirrorChatCore<M: CausalLm>` with flat `ToolGrammar`-constrained `set_program`, `undo`, `reset`, and zero-argument exclusive `describe_click` tools, transactional `pending_turn` so cancelled/superseded/stale turns never enter retained history, and lock-free monotonic `BarzMirrorChatCancel`), a pure-Rust click-description module (`describe.rs`: concrete `DescribeModelKind` enum without a general backend trait, `PinnedClickStill`, clamped unmirrored source-UV crosshair marker drawing, and question/context bounds fitting `2,048` positions), and process memory sampling (`barz_mirror_memory_bytes`, `barz_mirror_mlx_memory_bytes`).
On macOS only (`cfg(target_os = "macos")`), `MirrorEngine` runs `barz_track::dinov3::mlx`
in FP16 on the GPU, `LiftFeatDetailEngine` (`barz_mirror_detail_open` / `step_frame` / `compute_motion` / `reset` / `reset_detail` / `reset_motion` / `close`) runs LiftFeat **once** per frame on LiteRT Metal GPU (FP32, via `barz_track::liftfeat::LiftFeat::run_for_mirror`), keeping the `pooled_heatmap` fast path (zero `Features::of` or raw tensor copies) when only Detail is active, publishing Detail immediately before running `Features::of` + `MotionTracker` matching when both Detail and Motion are active, and running on its own dedicated OS thread,
`MirrorChat` (`barz_mirror_chat_open` / `run_turn` / `accept_turn` / `discard_turn` /
`clear_history` / `close`) runs Gemma 4 E2B MLX 4-bit via `barz-gen`'s MLX feature on a
third dedicated OS thread, and `MirrorDescriber` (`barz_mirror_describe_open` / `describe_click` /
`set_prefill_chunk` / `close`) runs Qwen4 35B-A3B 4-bit + `Qwen4MlxVision` (`256` image tokens,
stateless `lm.truncate(0)` before and after every call, dropping every MLX array before calling
`barz_mlx::clear_cache()` on close) on a fourth dedicated OS thread. `MirrorEngine` strips
`config.prefix_tokens()` before indexing spatial patches, keeps
a bounded 4-frame ring (~6 MiB GPU total) of L2-normalized `[N, hidden]` patch arrays paired
with each entry's bounded unmirrored RGB8 input still (~792 KB each at DINOv3 input size,
~3.1 MiB total, evicted with the ring) so a
click on the displayed overlay selects from that exact frame's features even when the worker
is 1–3 frames ahead, pins that exact clicked frame's RGB still (`expected_frame_id`, never
the newest overlay's `frame_id`, untouched on stale refusals, and cleared on Clear Click,
Reset, or click-changing Undo so `"What's this?"` never silently marks a newer frame) with a
monotonic `click_id` readable via `barz_mirror_get_pinned_still`, and applies the new query immediately to the newest overlay, evaluates
`[N, 3]` colours, optional `[N, 1]` click cosine similarity, and (only when trails are on
with no active query and Reduce Motion off) `[N, 1]` feature change in one compact readback,
computes any candidate overlay rebuild before mutating program, query, revision, or undo
state so failures stay atomic, and
refuses clicks (`BARZ_MIRROR_SELECT_STALE_FRAME`) only when their `frame_id` has aged out
of the 4-frame ring. Non-macOS targets build `barz-mirror` without MLX so iOS, Android and
Linux workspace checks stay MLX-free.

**The app** (`apps/macos/BarzMirror`, SwiftUI + AVFoundation + Metal, generated via pinned
XcodeGen and built/run by `nix run .#barz-dev -- mirror`): prefers the Mac's built-in front
camera (falling back to an external camera, and only last to Continuity Camera / default),
captures `32BGRA` frames (`hd1280x720`, `alwaysDiscardsLateVideoFrames = true`), converts
each `CMSampleBuffer`'s presentation timestamp onto `CMClockGetHostTimeClock()` for true
capture-to-draw overlay age, holds at most three `CVPixelBuffer`s at once (displayed slot,
capacity-1 `FrameMailbox` overwriting unconsumed frames, and active conversion), coalesces
worker scheduling so only an `empty → occupied` mailbox transition enqueues a drain (at most
one pending drain under overload, keeping clicks and stop prompt), runs `barz_mirror_open`,
every step/click/reset call and `barz_mirror_close` on one dedicated OS thread
(`DedicatedWorkerThread`, not a GCD serial queue whose backing pthread can change, because
MLX binds its GPU stream per OS thread), shrinks frames via Accelerate `vImage` before
releasing the pixel buffer and calling `barz_mirror_step`, and composites the live camera
with a 16-tap Catmull-Rom bicubic Metal shader driven strictly by the applied Rust
`VisualProgram` snapshot (clamped edges, `[0, 1]` output, configurable `dim_background`
defaulting to `0.70` on click selection, and a click ring that fades out over ~1 s). Every
SwiftUI toolbar control (view mode, blend, smoothing, trails toggle/tint/decay, particles
toggle/tint, Undo `⌘Z`, Reset, Reset Colours, Clear Click) mutates state exclusively through
Rust on the inference worker and renders the applied `BarzMirrorProgram` snapshot (carrying
its monotonic `control_revision`); the HUD status line is formatted directly from applied
state and reports `"paused (Reduce Motion)"` whenever macOS Reduce Motion suspends effects. An
optional **Trails** effect (off by default, disabled automatically when macOS Reduce Motion
is active, zero GPU allocations or passes while off) maintains a ping-pong `320×240`
`RGBA16Float` trail buffer updated on the display clock (`exp2(-dt / trails_half_life_s)` every tick, default `0.35 s`, `dt`
clamped to `50 ms`, using either the patch's semantic colour or the program's RGB tint from
`barz_mirror_tint_rgb`, clearing history on `effect_generation` change, grid change, toggle, or
>0.5 s pause while retaining `(frame_id, effect_generation)` across pauses so a frozen
overlay never re-injects). Premultiplied trail RGB is composited once (`trails_intensity`,
default `0.88`) and attenuated over the currently matched object so the wake glows behind moving
objects without washing out the object itself. An optional **Particles** effect (off by
default, active only after a click, disabled automatically under Reduce Motion, zero GPU
allocations or passes while off or unselected) maintains a preallocated `64 KiB` GPU buffer
of `2,048` deterministic particles advanced on the display clock with bounded steps
(`dt <= 50 ms`, `step <= 0.025` UV/tick). Inward gradient pull acts only outside and at the
edge of the matching region (`s0 < 0.58`), dropping to zero well inside where gentle swirl
and periodic uniform rejection-sampled respawns (`s >= 0.45`) keep broad regions evenly
populated without collapsing to a central peak. An optional **Detail** slider (`particle_detail_pull`,
`0%..100%`, default `0%`) and **Motion** slider (`particle_motion_carry`, `0%..100%`,
default `0%`) share one lazily loaded LiftFeat worker (`--liftfeat`, `BARZ_LIFTFEAT_MODEL`,
`BARZ_LIFTFEAT_TESTDATA`, saved path, or `~/Library/Application Support/BarzMirror/liftfeat_480x640.tflite`)
on its own `DedicatedWorkerThread` (`org.barz.mirror.detail`) with a capacity-1 latest-frame
mailbox **only** while particles are active (particles on, a click target active, `detail > 0`
or `motion > 0`, not Camera mode, Reduce Motion off). At `0%` for both it performs zero
LiftFeat work and particle motion is identical to region-only mode; when active, one
LiftFeat pass per frame feeds both effects, publishing Detail's smoothed `RG32Float` UV
gradient field before running Motion matching. Detail and Motion track independent activation
epochs, and `detailWorker` resets Detail or Motion state directly before stepping whenever a
taken job's epoch differs from the last epoch that worker ran (so an already-queued drain
consuming a new-epoch replacement frame never runs on stale tracker state or lets a late
queued reset rewind `motion_seq`). For Motion, `MirrorController` keeps a bounded 4-entry
`OverlayMaskRing` so each consecutive frame endpoint uses its closest timestamped DINOv3
similarity mask (`<= 250 ms` skew), and publishes composable cumulative
`MotionCarrySnapshot` values carrying `trackId`; `MirrorRenderer` starts a fresh baseline on
any newer `trackId` (preventing missed pre-gap steps from merging with post-gap motion),
applies `delta = cum - appliedCum` **once** per newer `motion_seq` (so missed display ticks
compose without dropping displacement, 60 Hz repeated draws apply `0`, pre-reset deltas are
never replayed after a particle reset, and stale snapshots `> 250 ms` old advance the
baseline without applying). In
`particleUpdateKernel`, motion carry applies directly to `p.pos` outside `p.vel * dt` and
`maxStep` (identical distance at 30 and 60 Hz), tests region support at both old and carried
positions (`max(s0, sCarried)`) so a narrow fast-moving patch never strands its cloud when
DINOv3 lags one frame behind, retains carried region support on that tick, and resamples
Detail at the carried position. Toggling off, clearing the click, or returning a slider to
`0%` bumps its activation epoch,
discards any in-flight output, resets its state, and stops LiftFeat inference once both
sliders are `0%` (retaining the loaded LiteRT handle, ~226 MiB measured footprint, until
`stop()` so re-enabling avoids Metal reinitialization). On an open or step failure, the
controller invalidates Detail and Motion, halts repeated failing work, surfaces the error or
`"unavailable"` beside the sliders and in the applied status summary, and allows recovery
via an explicit **Retry** button or `stop()`/`start()`. Visibility is soft-gated on the post-EMA
peak similarity (`smoothstep(0.58, 0.70, peak_sim)`, dispersing back to the home grid and
fading out when absent) and local similarity, drawn as one instanced alpha-over pass in the
region's semantic colour or the program's `particles_tint` (holding brightness down where particles overlap) and reset cleanly
on toggle, `effect_generation` change, grid change, or >0.5 s pause. Each new
overlay revision allocates fresh immutable small Metal textures (`wp × hp`), and each camera
`CVMetalTexture` is retained until command-buffer completion so earlier GPU draws never race
with uploads or buffer recycling. It discovers local DINOv3 ViT-S/16 weights (`--weights`,
`BARZ_DINOV3_VITS16`, saved folder or `~/Library/Application Support/BarzMirror/dinov3-vits16`),
and optional local Gemma 4 E2B MLX 4-bit chat weights (`--chat-weights`,
`BARZ_GEMMA4_MLX_QAT`, `BARZ_GEMMA4_MLX`, saved folder or
`~/Library/Application Support/BarzMirror/gemma-4-e2b-it-mlx-4bit`), plus optional local
click-describer weights for Qwen4 35B-A3B HF (`--qwen4-weights`, `BARZ_QWEN4_HF`, saved
folder or `~/Library/Application Support/BarzMirror/qwen4-35b-a3b`) and Gemma 4 12B 8-bit MLX
(`--gemma4-12b-weights`, `BARZ_GEMMA4_12B_MLX_8BIT`, saved folder or
`~/Library/Application Support/BarzMirror/gemma-4-12b-it-mlx-8bit`). A collapsible right-hand
**Chat** side panel (collapsed by default, zero extra work or memory while closed) loads E2B
lazily on its own `DedicatedWorkerThread` (`org.barz.mirror.chat`) on the first Send, sends
image-free text plus the applied `VisualProgram` snapshot, enforces strictly one in-flight
request at a time (ignoring Return while busy, keeping the engine's `active_chat_request_id`
defense and process-wide monotonic request IDs across engine reopens, and re-checking the
atomic cancel watermark on `inferenceWorker` immediately before committing), displays
`"Cancelling… (discarding result)"` honestly until the worker exits or discards a queued
commit, tags committed replies with the returned `applied_revision` (so a patch's own revision
bump never hides its reply), and offers **New Chat** (unconditionally cancelling any queued or
in-flight request and invalidating older callbacks) and **Unload** alongside the applied
status line, Undo, and Reset. Inside the same panel (and via a direct **"What's this?"**
button on the toolbar whenever a click still is pinned), an opt-in click describer starts
**Off** by default and chooses between two concrete models behind one `MirrorDescriber` enum
(`describe.rs`, no general backend trait): **`Gemma 4 12B (~13 GB)`** (`gemma4_unified`,
stored 8-bit MLX, `280` soft vision tokens, plain-span `gemma4::prompt_with_options` +
`expand_images` so literal control/media tokens in user questions cannot forge extra images
or roles, and single-pass atomic vision prefill) and **`Qwen4 (~22 GB)`** (`qwen4_moe`, 4-bit
MLX, `256` vision tokens). Each folder is validated against `config.json` (`model_type` and
stored quantization, `barz_mirror_describe_validate_dir`) before any MLX weights allocate.
At most one describer model is loaded at a time on `DedicatedWorkerThread`
(`org.barz.mirror.describe`), keyed by `(model, weights_dir)`: switching models or changing
the active model's folder closes the old handle and clears MLX's cache before opening the new
one (showing `"Waiting for <old> to finish and close…"` if a prior load is still running).
It loads lazily only on the first description request, draws the green crosshair onto the
unmirrored pinned source still (so text on objects remains readable; directional words like
`"left"`/`"right"` in the model's answer follow the unmirrored source frame, opposite the
mirrored preview), prints the chosen model's exact verbatim answer labelled **`Gemma 4 12B
8-bit`** or **`Qwen4 4-bit`**, lets ordinary control turns run without cancelling an
in-flight load/description, keeps loaded weights resident if only a request is cancelled, and
drops the weights and clears MLX's cache on explicit **Unload**, switching models or to
**Off**, folder change, or window close (`stop()`/`deinit`). E2B's zero-argument
`describe_click` tool routes typed visual questions about the active click directly to
`describeWorker` with the user's verbatim text and submit-time `click_id` (refusing mixed
turns and recording a fixed short tool result in E2B's history with zero orphan calls and no
describer text). `MirrorRenderer` also tracks offscreen GPU completion gaps (`presentedGapMsStats` via `MTLCommandBuffer.gpuEndTime` offscreen, and `CAMetalDrawable` presented handlers on-screen) separately from CPU draw-start intervals. It shows an onboarding screen with Meta's DINOv3 License acknowledgement ("Built with DINO")
when missing, requests camera permission only after weights load, records nothing, and
displays display Hz, model ms/img, overlay age, memory and "Built with DINO" in the HUD.
Because this is a local demo linking Nix's `libmlxc.dylib`/`libmlx.dylib` (where `libmlx`
locates `mlx.metallib` beside it; standalone downstream macOS `.app` bundles that must
survive Nix garbage collection should copy `libmlxc.dylib`, `libmlx.dylib`, and
`mlx.metallib` together into the bundle and rewrite their install names to `@loader_path`)
and `libLiteRt.dylib` (where `barz-litert` locates
`libLiteRtMetalAccelerator.dylib` beside it), `nix run .#barz-dev -- mirror build` writes
`Vendor/mlx.xcconfig` with both local Nix store paths. `nix run .#barz-dev -- mirror selftest` runs
a camera-free, person-free end-to-end check driving the production `MirrorController` and
`MirrorRenderer` over image files, verifying the 4-frame feature ring, coalesced overload
scheduling with alternating grids, prompt click and stop under overload, trail noise/exposure
suppression, rendered-pixel `0.35 s` visual half-life over a dark frame, frozen-pause silence,
race-free `effect_generation` resets, a 12-frame moving cut-out sequence, deterministic seeded
particle tests (two-peak convergence, absent-region dispersion, reset, 30/60 Hz stability,
and unselected silence), 60 Hz Metal command-buffer GPU timings with the model running,
command-buffer completion with zero errors, chat request superseding, stale-revision
rejection, pre-start cancellation, bidirectional hand-vs-chat undo coalescing isolation (plus
a live E2B MLX 4-bit turn, cancel, undo, and history clear when `--chat-weights` is passed),
LiftFeat detail-pull checks (zero-pull bit parity, flat-region ridge pull without collapse,
moving-ridge tracking at 30 Hz and 15 Hz, and when `--liftfeat` is passed: lazy-off before
click, portrait `60×80` un-transposed pull direction and zero border pull, in-flight map
discard across disable/re-enable, zero work when returned to `0%`, step-failure and
invalid-model error halting with Retry recovery, paced 30 Hz app-level
overlay age and DINO/LiftFeat timestamp skew, and DINOv3 + LiftFeat + live E2B running
concurrently with bound detail draws), click-describer checks (overlay `N` vs camera `N+1` vs
latest `N+2` exact RGB pinning, stale refusal preserving prior still, Off default, cancel during
first load keeping loaded weights while ordinary control edits do not cancel it, verbatim
attributed answers, click-changing Undo clearing the pinned still, `deinit` from
`describeWorker`, E2B `describe_click` verbatim routing and stale-click rejection, held `A → B → A` mid-load switching, warm `A → B → A` with a held worker and no further Send,
same-kind folder changes while loading, failed load clearing loaded state, idle folder changes
invalidating pending E2B handoffs, pre-allocation weights-folder validation, and when `--qwen4-weights` and/or `--gemma4-12b-weights` are
passed: live load, first/warm answer, offscreen GPU completion gaps under 60 Hz offscreen
draws + 30 Hz DINOv3, Unload memory reclamation + post-`clear_cache()` DINOv3 recovery, live
Qwen4 → Gemma 4 12B switching proving `max_simultaneous_handles == 1` and non-overlapping MLX
active memory, live E2B `describe_click` handoff to 12B, plus `--click-eval-manifest` to
benchmark frozen click sets through the real `vImage` pinned-still path), LiftFeat motion-carry checks (zero-carry bit parity, composable missed-tick
`10 → 11 → 12` carry + repeated-draw suppression + reset-while-published non-replay + stale
rejection + discontinuity skip across a `300 ms` gap, 30 Hz vs 60 Hz identical carry distance, narrow translating patch with 1-frame-lagged
overlay + Detail resampling at the carried position, independent Motion `0 → on` reset while
Detail stays alive, Reduce Motion pausing both, and when `--liftfeat` is passed: single-pass
Detail+Motion on a counter-moving foreground/background sequence, held-worker queued-drain
off/on mailbox-replacement reset, anti-collapse spread, and
paced 30 Hz DINOv3 + Detail + Motion concurrency), sustained memory, and optional rendered PNG
snapshots (`--snapshot`, `--trails-snapshot`, `--particles-snapshot`, `--detail-snapshot`, `--cutout-dir`).

### iOS

What Nix can pin, it pins; Xcode's compiler and the iOS SDK, which only the machine has,
build for iOS. `scripts/ios/build.sh` puts the two together, and its work is a check.

- **LiteRT**: the same pinned source, patches and dependencies, prepared by Nix
  (`litert.passthru.iosSource`), built with Xcode's compiler for `iphoneos` or
  `iphonesimulator` by `nix/litert/build-ios.sh`. One iOS-only patch: no
  `-framework OpenGL`. It is built once for each source the flake pins and kept under
  `~/.cache/barz/ios`.
- **The Metal accelerators**: Google's iOS prebuilts of the same commit, pinned by hash.
- **Rust**: provable's toolchain with iOS's standard libraries (`packages.rust-ios`),
  linked by `scripts/ios/xcode-clang`.
- **XCFrameworks** (`build.sh xcframeworks`), each for a device and the simulator: `Barz`
  (`barz-ffi`'s static library with `barz.h`), `BarzCameraCore` (the camera's, which holds
  that interface too), and `LiteRt` and `LiteRtMetalAccelerator` (the dynamic libraries).
  The two of barz's carry a module map, so Swift says `import BarzCameraCore` and needs no
  bridging header; Xcode links them and embeds and signs LiteRT's.
- **The test host**: a test binary is made an app by its entry. `scripts/ios/test-host.m`,
  linked into each test binary as its entry point (`-e`, through the target's
  `rustflags`), starts an application that has taken up scenes and, once it has launched,
  runs the binary's own `main` (the test harness) on a thread and exits with its status.
  So iOS's launch watchdog, which kills an app that has not finished launching in 20
  seconds, is satisfied, and a binary's tests run in one launch however long they take.
- **Test data**: test-data variables accept `~/`, the app's container on a device
  (`barz_testing::data_path`). `barz-dev ios device-tests` copies each folder to the phone
  once, under its store path's name, so a changed one is a new copy and never a stale one.
- **Running**: `barz-dev ios run-on-device` wraps a test binary as the test app, signs it
  with the team in `~/.barz/team` and the App ID `org.barz.tests`'s own profile and kernel
  entitlements (increased memory limit, extended virtual addressing;
  `nix run .#barz-dev -- ios provision` registers them), installs it and launches it;
  `device-tests` does that for every test binary of the workspace on the phone named in
  `~/.barz/device`, one test at a time.

### Android

All of it is Nix's, unlike iOS.

- **The NDK**: nixpkgs' `androidenv`. It is under the Android SDK's licence, which nixpkgs
  builds nothing of until accepted; the flake accepts it (`androidNdk`), in a package set
  nothing but the NDK is taken from.
- **LiteRT** (`packages.litert-android`, `litert.passthru.android`): the same pinned
  source, patches and dependencies as the host's, compiled for arm64 and Android 9
  (API 28) by the NDK's compiler through its CMake toolchain file.
- **The accelerator**: Google's prebuilt OpenCL and OpenGL one of the same commit
  (`libLiteRtClGlAccelerator.so`), pinned by hash, beside libLiteRt.
- **Rust**: provable's toolchain with Android's standard library
  (`packages.rust-android`), linked by the NDK's compiler (`devShells.android`).

## How correctness is established

A model's outputs are measured against the model's own, as transformers computes it on the
weights it was made from in float32. Everything above `CausalLm` is the same barz code for
every backend, so a difference in that comparison can only come from the forward pass.

### The stored references

`nix/testdata/gemma4-reference.nix` and `hf_reference.py`: transformers, teacher-forced over
fixed texts (`crates/barz-gen/testdata/gemma4-reference-texts.json`: chat, prose, Rust,
French, Japanese, arithmetic, and a text past the 512-token sliding window), writes per
position the next token's log-probability, the top 64 and the log-sum-exp, and records the
weights, texts and versions it was computed from. There is one for each float source the
tests measure from: the published weights (`BARZ_GEMMA4_REFERENCE_TESTDATA`) and the
quantization-aware trained ones (`BARZ_GEMMA4_QAT_REFERENCE_TESTDATA`). Computed once and
cached, so every `provable prove` affords it.

The test (`tests/reference/mod.rs`) decodes every token of every text through barz,
prefills the long text but for its last 64 and decodes those, and prefills each text to four
cuts through it (past the sliding window too) and decodes the token at each, and measures:

- **top-1**: whether barz's likeliest token is the reference's;
- **KL**(reference ‖ barz) over the reference's top 64 plus a bucket for the rest;
- **the perplexity ratio**, `exp(mean NLL barz − mean NLL reference)` over the text's own
  next tokens: 1 for a faithful copy, above it for a worse one; well below it means
  another model, not a closer copy;
- **the absolute perplexities**, barz's and the reference's, for comparing models;
- **prefilled against decoded**: at each cut, top-1 agreement and KL over the whole
  vocabulary between the model's distribution after a prefill and its own after decoding
  the same tokens one at a time (`reference::Paths`), so a prefilled cache that is not the
  decoded one shows by itself, apart from how far either is from the reference.

**At depth**, a long agent conversation (`crates/barz-gen/testdata/gemma4-long-conversation.json`,
assembled by `nix/testdata/gemma4_long_conversation.py` from barz's own documents and
sources at one commit: fifteen turns, 14 tool calls, 25,852 tokens). Its reference
(`nix/testdata/gemma4-long-reference.nix`, `hf_long_reference.py`) renders it with the
model's own template and runs transformers in chunks of 1,024 through its own cache, after
checking on the first 2,048 tokens that chunked and whole agree, and records where the model
writes: each span from a model turn's start, or from the end of the tool results it called
for, to the token that ends it (`<|tool_response>` or `<turn|>`). `tests/gemma4_long.rs`
checks barz renders the conversation as the template does, then runs it as an agent runs it
(`reference::measure_conversation`): what the user and the tools supply prefilled, the
model's spans decoded token by token, the cache growing through it all; each position the
model writes is measured against the reference by depth (`reference::BANDS`: 0-1k, 1-4k,
4-16k, 16k on), and at each tool call, whether barz's likeliest token opens it where the
reference's does and is the reference's at every token of the call. Every band is bounded,
not only the whole, so a model that falls apart deep is caught. Qwen4 on MLX is measured the
same way on the same conversation, rendered with its own template (25,543 tokens;
`nix/testdata/qwen4-long-reference.nix`, `tests/qwen4_long.rs`), as is Google's LiteRT
bundle on macOS GPU (`tests/qwen4_litert_long.rs`, kept separate so `provable` does not
couple `BARZ_QWEN4_BUNDLE` with `BARZ_QWEN4_HF`).

The image reference (`nix/testdata/gemma4-vision-reference.nix`) does the same for
preprocessing (byte-exact), the vision models (cosine) and image prompts (top-1, KL), and
asserts each rule of the image specification above, so a transformers that does otherwise
fails the build.

### The live backend and lockstep

`barz_gen::transformers::Transformers` is a `CausalLm` that is transformers itself, in
float32 on the CPU, in a worker process driven over a pipe (protocol versioned; token ids and
logits little-endian). It does what a stored reference cannot: any prompt on demand,
lockstep with another backend through `Session` (`barz_gen::lockstep`: both top tokens,
whole-vocabulary KL, each one's NLL), and stage-by-stage comparison (`lockstep_stages`:
embeddings, and each caching layer's keys and values for the token). Its cache is a
config-less `DynamicCache`, which keeps every position and so can be cut back anywhere. It
runs only in development and checks.

`causal_lm::Stages` is a `CausalLm` that shows named values it computed on the way to the
logits, for the token last decoded, so two implementations can be compared stage by stage.
A model's stages list only what it can show.

### A model too large to compute whole

Qwen4's reference (`nix/testdata/qwen4-reference.nix`, `hf_qwen4_reference.py`) is computed
by transformers 5.27 (`nix/testdata/qwen4-transformers.nix`, the first with Qwen4), on its
own modules, but one decoder layer at a time: the 114 GB of weights in float32 would be
227 GB. Each layer is made on no device, given its weights from the files in float32, run
over every text and freed, the residual streams kept between layers; the per-layer
embedding's table is read only at the rows the texts hash to. The texts are Gemma 4's, the
chat one in Qwen4's template (`crates/barz-gen/testdata/qwen4-reference-texts.json`).
Besides the distributions it keeps the residual streams after every layer for the first 16
tokens of the chat text, so a port shows the layer where it first departs
(`tests/qwen4_mlx.rs`). Google's Qwen4 bundle on LiteRT is measured against both
LiteRT-LM's own runs and this float32 reference on macOS (`tests/qwen4_reference.rs` and
`tests/qwen4_litert_long.rs`, GPU in `tests-gpu`, CPU short texts as an `#[ignore]` test).

### The seams above the trait

The seams above `CausalLm` are shared code, so each is checked against Hugging Face's own
component:

| Seam | Compared with | Tolerance |
|---|---|---|
| tokenizer | Hugging Face tokenizers, `AutoTokenizer` | ids exact |
| chat template | `apply_chat_template` | string exact |
| image preprocessing | the processor | bytes exact |
| forward pass | the stored reference; the live backend in lockstep | KL, top-1, perplexity |

Limits: both forms are transformers' reading of the model; top-64 KL ignores the tail
(hence the NLL); teacher forcing checks one step at a time. Free-running generations are not
compared, since they part at the first differing token and hide where it came from.

### On the GPU and on devices

GPU tests prove they ran on the GPU: `barz_testing::on_gpu_hardware` captures the delegate's
log and requires a hardware adapter, and the `tests-gpu` and `tests-float32` checks are given
the machine's GPU (`gpu = true`) with `BARZ_GPU_REQUIRED` set. On iOS the tests run on the
phone through the test host above; on Android they are built for a device.

## How barz is built and checked

- **The flake**: the Rust toolchain for `aarch64-darwin`, `x86_64-linux` and
  `aarch64-linux`; provable's `fmt`, `clippy`, `compile`, `tests`, `tests-gpu`,
  `tests-float32` (macOS only, `on.every` weekly) and `float32-split` (macOS only) checks,
  and the platforms' (`ios-build`, `xcode`, `android-build`, `ios-tests`). `main`
  requires them of `aarch64-darwin`, the ones declared `on.named` or `on.every` excepted,
  and of `x86_64-linux` those that are not macOS/iOS's.
- **How a commit lands** (`provable admit main`, on the Mac): the gate proves the Mac's part,
  asks for x86_64-linux's by a signed ref on `origin` (`refs/provable/wanted/main`), and waits.
  max-framework finds the request, runs the checks in a checkout of its own and puts its
  passes in the binary cache, signed by a key in its TPM. The gate takes only passes signed by
  that key (`nix/pass-keys.nix`), then pushes the commit to `main` and moves the target's
  channel, signed by two keys in the Mac's Secure Enclave (`nix/channel-keys.nix`), if the
  channel offers anything; it offers nothing yet. `.githooks/pre-push` judges that push like
  any other, without publishing.
- **`ios-build`**, which the gate requires, a host check (it takes Xcode from the machine):
  the XCFrameworks, the camera app built from them with `xcodebuild` (unsigned, so it needs
  no team), and every test binary built for a device. A commit that no longer builds for
  iOS, in Rust or in Swift, does not land.
- **`tests-float32` and `float32-split`**, on the Mac: the three whole-model Qwen4 float32
  GPU tests (`qwen4_long`, `qwen4_mlx`, `qwen4_mlx_vision`) split out of `tests-gpu` into a
  scheduled family (`on.every` = one week, `gpu = true`, `exclusive = [ "gpu" ]`), excluded
  from `main` and run via `provable prove tests-float32` or `provable prove --due`
  (`provable status` flags when overdue; policy in `docs/decisions.md`). `float32-split` is
  a fast CPU check required in `main` (and a `needs` of `tests-float32`) that checks
  `compile`'s binaries so a misspelt or renamed test fails in the gate instead of dropping
  out silently.
- **`history-recording` and `history-score`**, run when named (`provable prove
  history-score`), on the Mac: what each history costs Qwen4's answers. The first has the model
  talk through four conversations under each, not thinking and thinking, and its output is the
  transcripts; the second reads them and runs no model. So a change to the scorer scores the
  same transcripts again, and only one to what they are made from (the crates, but not the
  scorer or `barz-agent`'s tests) takes the half hour. The scorer refuses a transcript cut
  short: its first line says which turns follow. Two of one conversation each are kept in
  `crates/barz-agent/tests/history`, with their tables, and scored in every run of the tests.
- **`xcode`**, which the gate requires, a host check that asks every time (`provable.lib.xcode`):
  this machine's Xcode version and build are those of `scripts/ios/xcode`. `ios-build` reads
  that file. So a new Xcode stops the next landing until `provable update xcode` writes its
  version there, and barz is then built with it.
- **`ios-tests`**, run when named (`provable prove ios-tests`), a host check: the tests on
  the phone. It holds the machine's `iphone` lock, and without a phone attached and unlocked
  it says "not now" and fails nothing. The gate does not require it: a commit would
  otherwise wait for a phone.
- **`android-build`**, which the gate requires: the libraries an application links
  (`barz-ffi`, the camera's core) and every test binary, built for `aarch64-linux-android`.
  A commit that no longer builds for Android does not land.
- **Tests** run by hand with nextest, as the checks run them: one process a test.
- **When a test runs again.** `compile` builds every test binary, and each binary is a
  check of its own (`tests.<crate>.<binary>`, the GPU's in `tests-gpu`, and the three slow
  whole-model Qwen4 float32 tests in `tests-float32` on macOS), run again when its
  binary, shell, test data, selected tests or dependency metadata changes. Compilation
  resolves family filters over the whole workspace. Each binary carries its own Cargo
  dependency closure and selected test names. At run time the only file from the tree
  is `.config/nextest.toml`. Both the test runner and `float32-split` give nextest an
  empty root manifest alongside the supplied metadata. An unrelated workspace member
  can therefore leave existing test results reusable. Test data
  comes from the store by `BARZ_*` variables, and the flake says which each binary reads
  (`testVariables`, given to `lib.cargo` as `members`): new data runs again the tests that
  read it and no others, and is fetched only when they run. The checks' shell, which every
  test is keyed by, holds the toolchain and no data. provable's `lib.cargo` builds
  the checks' binaries from their source and shell alone: without incremental compilation,
  without debug info, and with the build folder's paths mapped to fixed ones
  (`/provable/source`, `/provable/target`), so the same sources give the same binary in any
  checkout, and a binary changes only when its code does, or when lines of code it links
  move (a panic names its file and line).
- **Data a check lacks fails its tests.** The checks' shell sets `BARZ_DATA_REQUIRED`, and
  with it a test that finds a `BARZ_*` data variable unset fails and names it
  (`barz_testing::absent`), since one that returned early would pass having tested nothing.
  The development shell and the iPhone do not set it: there the test skips, saying why.
- **On the GPU in a check**, one check at a time has the machine's GPU (the `gpu` lock,
  `exclusive` in the flake; within a binary, nextest's `gpu` group). On macOS provable gives
  the check a private folder for Metal's compiled shaders and keeps it between runs, so they
  are compiled when they change and not on every load.
