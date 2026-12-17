# barz design

barz (ben agent runtime z) is a small Rust runtime for on-device generative models.

Each section says what is **built** and what is **designed**. Today almost everything is
designed.

## Goals

- One Rust core. Platform APIs on macOS, iOS, Android and Linux are thin bindings over it.
- Two levels of API: pure inference (any model, tensors in and out) and generation
  (conversation, tools, retrieval) on top of it.
- Backends behind one trait: LiteRT first, then MLX, maybe ONNX, plus HF transformers as
  the reference.
- Models: Gemma4 with text and vision first, then a recent Qwen.
- Everything is built with Nix and checked, built and gated by
  [provable](https://github.com/breathe/provable), including model conversion.

Non-goals: training, serving many users from one process, and reaching parity with
general frameworks. barz stays the smallest layer that runs the models it supports well.

## Layers

```
barz-litert-sys / barz-litert     LiteRT FFI, then safe wrappers
barz-infer      pure inference: Runtime (loads) and LoadedModel (inspects, runs on
                owned Tensors); litert now; transformers, torch, mlx later
barz-gen        tokenizer (pure Rust), chat templates, image preprocessing, sampler,
                grammar-constrained decoding, one module per model family
barz-agent      transcript, history policy, KV planning, tools, retrieval
barz-cli        development harness: run a model, diff two backends
barz-track      boxes followed between images by a local feature model's matches;
                beside the others, with no runtime of its own (below, Local features)
bindings/       (designed) UniFFI for Swift and Kotlin, PyO3 for Python
```

Each layer depends only on the ones above it in this list. Non-LLM models use
`barz-infer` alone.

Ownership in `barz-litert`: the environment is the one shared object, a reference-counted
handle that each model and buffer holds; a compiled model owns its model. No lifetimes tie
them, so one value can own the whole chain, as a `barz-infer` session does and as the
`'static` objects of the Swift and Kotlin bindings will. The counts change when objects are
made, never per run.

`barz-infer` copies tensors in and out of the runtime's buffers on each run, and reuses the
buffers. Generation does not go through it: the `Backend` seam below keeps state such as
the KV cache on the device.

**External weights and bundles (built).** A LiteRT-LM bundle keeps each TFLite model's large
weights in sections of its own, named as external buffer groups, so a weight two models
share (Gemma 4's token embedding table, read by the embedder and by the decoder's output
projection) is stored once. LiteRT's weight loader maps those sections instead of copying
them, but offers the option only in C++ and as internal (it writes C++ objects into its
options struct, valid only for a caller built from the runtime's own source). barz compiles
one C function into libLiteRt from that same source, `LiteRtBarzSetOptionsExternalWeights`
(`nix/litert/barz_external_weights.cc`), and `barz_litert::CompiledModel::with_external_weights`
uses it. `barz-litertlm` reads bundles: it maps the file once, verifies the header with code
`flatc` generates from LiteRT-LM's pinned schema, and hands LiteRT each model's graph as a
private, copy-on-write map of its section (`Model::from_buffer`) and its weights as groups
of the same file. The graph's map is private and writable because LiteRT rewrites sizes in
a graph in place when its environment replaces a magic number (the KV cache's length, below):
only the pages written are copied, and the file and other models loaded from it stay as they
were. Its
test compiles Gemma 4's embedder and decoder this way, the decoder reading the embedder's
weights, and embeds tokens on the CPU and on the GPU (Metal, and WebGPU on Linux) alike. The
GPU accelerators call into the runtime's weight loader as a C++ object, so they must come
from the same source as the runtime. On macOS the accelerator is Google's prebuilt Metal
one, and LiteRT is pinned at the main-branch commit where Google last rebuilt them
(`nix/litert/sources.nix`), not at the v2.4.2 tag, whose October accelerators predate a
change to the loader's methods and crashed calling them. On Linux Google's prebuilt WebGPU
accelerator of that commit still crashed reading mapped weights, so it is built from the
runtime's own tree (`nix/litert/webgpu`, below); built so, it compiles and runs Gemma 4's
embedder with its weights mapped. Its delegate takes mapped weights only when it converts
weights on the GPU, which the build turns on whenever a weight loader is given.

LiteRT loads its accelerators only from a directory it is given (else by bare file name,
through the caller's library search path). `barz_litert::Environment::new()` gives it the
directory of the libLiteRt barz linked, where the flake installs them; an application that
ships LiteRT in its own layout uses `Environment::with_runtime_library_dir`.

**Built:** the workspace; `barz-litert-sys`, LiteRT's C API for the functions barz calls,
generated by bindgen from the flake's LiteRT and committed (`scripts/bindgen.sh`), with C
enums as plain constants so a value a later LiteRT adds cannot be undefined behavior;
`barz-litert`, safe wrappers over it (environment, model and signatures, compiled model,
tensor buffers with typed, checked locks), tested on the CPU and the Metal GPU; `barz-infer`,
pure inference behind the `Runtime` and `LoadedModel` traits, with LiteRT as its first runtime;
the tokenizer in `barz-gen` (below); and `barz_gen::session::Session` over the `CausalLm` seam, with
`barz_gen::context::plan` (the KV planning rule below).

## Tokenizer

**Built.** `barz_gen::tokenizer`, in Rust, for the two formats models ship. Each file
records its own rules (algorithm, normalization, whitespace handling, byte fallback, special
tokens); the tokenizer takes them from the file and refuses at load any it does not
implement, so nothing in the code or the environment decides how text is encoded.

- SentencePiece BPE (`.model`): merges whatever adjacent pair forms the highest-scoring
  piece, falls back to bytes after merging. Checked token for token against Google's
  SentencePiece on models Google's trainer made, under Gemma-like settings and under
  SentencePiece's defaults (`nix/testdata/spm.nix`).
- Hugging Face `tokenizer.json` BPE: merges listed pairs by rank, falls back to bytes before
  merging. Checked token for token against Hugging Face's tokenizers on Gemma 4's own
  tokenizer, with transformers' `AutoTokenizer` required to agree when the reference is made
  (`nix/testdata/gemma4-tokenizer.nix`): plain text, many scripts, byte fallback, and chat
  text with Gemma 4's turn, tool and image tokens.

Gemma 4 ships only `tokenizer.json`. Its rules, as the file states them: no dummy prefix, no
whitespace collapsing, spaces replaced by `▁`, a pre-tokenizer that splits on spaces after
they are already gone (so the whole text is one BPE span), byte fallback, and 24 special
tokens matched whole in the raw text.

## Backends

There are two kinds of backend, and the trait has to serve both:

| The model is a file | The model is code over tensor ops |
|---|---|
| LiteRT, ONNX, CoreML | PyTorch, MLX |

For the second kind, each model family's architecture is written once against a small
tensor-ops trait and runs on any of them.

The seam generation drives is `barz_gen::causal_lm::CausalLm` (**built**): a causal
language model on a runtime, with one sequence's KV cache. Causal means each position
depends only on those before it, which is what lets a cache be appended to, cut back, and
asked for the next token's logits; non-causal models (embedders) get a trait of their own.

```rust
pub trait CausalLm {
    fn max_positions(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn position(&self) -> usize;                        // positions the cache holds
    fn truncate(&mut self, position: usize) -> Result<()>;
    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()>;  // appends; no logits
    fn decode(&mut self, token: TokenId) -> Result<&[f32]>;   // appends; next token's logits
}
```

Its shape comes from both kinds of runtime. A LiteRT-LM bundle's prefill signatures return
no logits and its cache is indexed by absolute position, hidden past the current one by a
mask, so truncating is setting the position back. transformers' `forward` takes a cache,
which `DynamicCache.crop()` truncates. RoPE positions are absolute, so a cache can be cut
back but never shifted.

`barz_gen::session::Session` (**built**) keeps a `CausalLm`'s cache in step with the tokens
it should hold: given the whole sequence wanted, it keeps the shared prefix
(`barz_gen::context::plan`), truncates the rest, prefills all new tokens but the last and
decodes the last for its logits. Generation (`Session::generate`, with a seeded
`Sampler`) is the same loop for every runtime and model. Its tests run it against a toy
model whose logits hash the whole cache: any sequence of appends, trims and switches gives
the logits of a fresh cache, at the cost of the new positions only.

`barz_gen::models::gemma4::litert::Gemma4LiteRt` (**built**, CPU) is Gemma 4 from a LiteRT-LM
bundle as a `CausalLm`. It runs the embedder and per-layer embedder for each token, then the
decoder's `prefill_128`/`prefill_1024` (the shortest that takes the rest, padded rows fully
masked; near the cache's end, `decode` one position at a time) or `decode` (logits). One set
of cache buffers (`kv_cache_k_{L}`, `kv_cache_v_{L}`, 15 layers for E2B, zeroed so a masked
slot holds no NaN) is every signature's input and output at once
(`CompiledModel::run_aliased`, `unsafe`: no lock may be alive). The cache length is the
exported placeholder (32771 in barz's conversion, read from the decoder), replaced by the context length asked for through LiteRT's magic
numbers (`EnvironmentOptions::magic_numbers`) and checked on the compiled mask. Its test
(`crates/barz-gen/tests/gemma4_litert.rs`) renders a question with `gemma4::render`, tokenizes
it with the bundle's tokenizer and generates greedily through `Session`: "Paris", then
`<turn|>`. Chunked prefill agrees with decoding each token, exactly: the decoder compiles with
XNNPACK's consistent arithmetic (`barz_litert::XnnpackFlags::SLOW_CONSISTENT_ARITHMETIC`),
without which x86 runs a prefill's rows with other kernels than a decode's single row and the
two caches differ by a quarter of the largest logit (Zen 5; the M5 agreed either way). It
costs nothing measurable on either.

On the GPU (`Device::Gpu`, **built**, Metal) the decoder compiles with LiteRT-LM's GPU options
for Gemma 4 (`barz_litert::GpuOptions`): the cache and `param_tensor` are external tensors,
so every signature shares them through barz's buffers, bound as outputs only (the inputs pass
none, `CompiledModel::run_aliased`) while the kernels write the slots `param_tensor` names.
Precision is fp32, set explicitly: LiteRT's default on Metal is fp16 (its outputs come back
2 bytes an element), and LiteRT-LM avoids fp16 for Gemma 4. Weights are converted on the GPU,
the only way the delegate takes mapped weights. The embedders stay on the CPU. Its tests: the
same answer; prefill and decode agree; and along a 50-position text the GPU picks the CPU's
token wherever the CPU is at least 95% sure, mean KL 0.034 between them. At the start of a
chat reply they part (the CPU 99% sure of `**`, the GPU `Blue`), and which is nearer the true
model is the reference comparison's question.

How far a model's outputs are from the model's own is measured against a reference (**built**,
Gemma 4): transformers, on the original weights in float32 on the CPU, teacher-forced over a
fixed set of texts (`crates/barz-gen/testdata/gemma4-reference-texts.json`: a chat exchange,
English prose, Rust, French, Japanese, arithmetic, and a text of 982 tokens, past the sliding
window of 512), writes per position the next token's log-probability, the top 64 and the
logsumexp (`nix/testdata/gemma4-reference.nix`, 2 MB, half a minute). The test
(`crates/barz-gen/tests/gemma4_reference.rs`) decodes every token through `Gemma4LiteRt`, and
the long text once more prefilled but for its last 64, and measures top-1 agreement, KL(ref ||
barz) over the reference's top 64 plus a bucket for the rest, and the perplexity ratio. On the
M5, over all 3083 positions: 0.755 top-1, 0.595 nats mean KL, perplexity ratio 1.015 (per
text, mean KL 0.22 for arithmetic to 0.80 for Japanese). That is the bundle's int4 weights:
transformers with its linear layers rounded to int4 in blocks of 32 is as far from the
reference. The bounds sit close to the measures over all positions, which a fault moves
(positions off by one: 0.727 mean KL; zero per-layer embeddings: past 1.9 for every text), and
looser per text.

**Gemma 4's image input, as transformers has it (reference built).**
`nix/testdata/gemma4-vision-reference.nix` (43 MB, about a minute) runs transformers 5.22.1
(torch 2.15.0, torchvision 0.29.2) over six test images (`gemma4-vision-images.nix`:
scikit-image's CC0 and public-domain samples from nixpkgs' pinned source, crops of them, and
two drawn ones) at 70, 140 and 280 soft tokens, and writes the resized pixels, the positions,
the expanded prompt, the vision tower's and the projection's outputs, and teacher-forced
distributions over six image prompts with the model's own greedy answers
(`crates/barz-gen/testdata/gemma4-vision-cases.json`). The script asserts each of the
following, so a transformers that does otherwise fails the build:

- **Resize** (`image_processing_gemma4.py`, `get_aspect_ratio_preserving_size`): with
  `max_patches = budget * 9` and `factor = sqrt(max_patches * 256 / (h * w))`, each side is
  `floor(side * factor / 48) * 48`. If one side comes to 0 it becomes 48 and the other
  `min(floor(long / short) * 48, budget * 48)`. Images are upscaled
  as well as downscaled. The resampler (`Gemma4ImageProcessor.aspect_ratio_preserving_resize`)
  is torchvision's `resize(…, BICUBIC, antialias=True)` on the uint8 image, which on the CPU
  is torch's uint8 antialiased bicubic: PIL's algorithm (cubic with a = -0.5, support 2 x the
  scale when shrinking, weights normalised per output pixel) in fixed point (weights rounded
  half away from zero with the most fractional bits up to 22 that keep the largest in an
  i16, accumulator starting at half), the width first, then the height, each pass rounding
  to uint8 (`>>` and clamp). The script's Python copy of it matches torchvision bit for bit
  on every case. transformers' PIL backend (used when torchvision is absent) differs by up to
  2 levels in under 1% of bytes. RGB conversion first (grayscale replicated); no mean or std.
- **Rescale after resize** (`TorchvisionBackend.rescale`): `f32(byte) * f32(1/255)`, which is
  not `byte / 255` in the last bit for some bytes.
- **Patches** (`convert_image_to_patches`): row-major over the image; each patch's 768 values
  are its 16 x 16 pixels row-major with RGB interleaved. Padded with zero rows to
  `budget * 9`. **Positions** (`image_position_ids`): `(x, y)` per patch (x the column), `(-1,
  -1)` for padding. The vision tower maps pixels to `2 * (p - 0.5)` itself
  (`Gemma4VisionPatchEmbedder`).
- **Pooling** (`Gemma4VisionPooler._avg_pool_by_positions`): patch (x, y) goes to soft token
  `x / 3 + (pw / 3) * (y / 3)`, the mean of 9 patches (padding zeroed), times `sqrt(768)`.
  Valid soft tokens are `patches / 9`, always a prefix of the budget; padding ones are dropped
  before the projection (`embed_vision`: RMS norm without scale, then a linear map to 1536).
- **Prompt**: the template writes `<|image|>` with nothing around it
  (`<|turn>user\n<|image|>What…`); the processor (`Gemma4Processor.replace_image_token`)
  replaces it with `<|image>` + `<|image|>` x valid soft tokens + `<image|>`.
- **Embeddings** (`Gemma4Model.forward`): `<|image|>` rows take the projected vision features
  as they are, not scaled by `sqrt(1536)`; `<|image>` and `<image|>` are ordinary tokens,
  their scaled token embeddings. **Per-layer embeddings** at image rows are those of `<pad>`
  (id 0); the per-layer projection is of the actual input rows, as for text.
- **Mask and positions**: E2B's `use_bidirectional_attention` is null, so the decoder is
  causal over image tokens too (sliding window 512 as for text); verified by perturbing the
  last image features, which leaves every earlier logit unchanged. `mm_token_type_ids`
  changes nothing. RoPE positions run on through the image, one per token.

**Gemma 4's image input in barz (built, checked against that reference).**

- `models::gemma4::image` preprocesses in pure Rust: the size policy, the fixed-point resize,
  patches and positions. It matches transformers byte for byte on all 18 cases (every resized
  byte, patch value and position). The API takes decoded RGB8; decoding JPEG or PNG is the
  caller's.
- `litert::vision::Gemma4Vision` runs the bundle's vision models: the encoder at any
  exported budget (`vision_70/140/280`, from the conversion's
  `--gemma4_vision_token_budgets`, 7.5 MB more bundle), the adapter and the end-of-image
  embedding. The encoder runs on the CPU or the GPU, the GPU in fp32 (LiteRT's fp16 default
  gave output unlike the CPU's). Against transformers' vision embeddings, from its own pixels:
  - the valid soft tokens and the end-of-image embedding match exactly;
  - the GPU's rows have mean cosine at least 0.998;
  - the CPU's have means of 0.991–0.997, with at most 2 outlier rows per image (worst 0.71),
    which float activations do not remove.
- `causal_lm::Input` is a token or an embedding row. `CausalLm::prefill_inputs` and
  `decode_input` take them (a token-only model refuses embeddings by default), and `Session`
  holds them, comparing embeddings by value for its cache planning.
- `gemma4::expand_images` expands each `<|image|>` the renderer writes into `<|image>`, the
  image's rows, `<image|>`; the prompts match the processor's ids exactly.
- `Gemma4LiteRt` gives embedding rows `<pad>`'s per-layer embedding. The mask is causal as
  for text.

End to end, the reference's six image prompts run through this whole path and are measured
at their 206 answer positions:

| | top-1 | mean KL |
|---|---|---|
| CPU | 0.825 | 0.389 |
| GPU | 0.816 | 0.371 |
| image rows zeroed (fault) | 0.636 | 1.72 |
| image rows scaled like text (fault) | 0.612 | 1.63 |

So the CPU encoder's outlier rows cost little downstream. Asked what is in the coffee photo,
barz says "a cup of **tea** … on a **saucer**", where transformers in fp32 says "a cup of
**coffee** (or possibly tea)": the quantized model takes the other side of a near-tie.

**Designed:** prefix snapshots, and optional capabilities some models have: speculative
decoding (Gemma 4 bundles carry a draft model's verify signature), and caches that cannot
truncate past a sliding window (the model reports how far back it can go; the session
re-prefills from there).

### What differs between models, and where it lives

| What | Where | Gemma 4 and Qwen, for example |
|---|---|---|
| How to run the model on a runtime | an implementation of `CausalLm` per runtime and family | Gemma 4 on LiteRT: embedder, per-layer embeddings, mask, chunked prefill; transformers: generic |
| What the model means, on any runtime | a family module (`barz_gen::models::gemma4`, …) | chat format, start and stop tokens, where images go, tool-call syntax and its grammar, thinking channel |
| Values shipped with the model | read from its files, not code | stop tokens and sampler defaults (LiteRT-LM metadata, `generation_config.json`), context length, vocabulary |
| The loop | `Session`, once | prefill, decode, sample, stop, cache in step |

Chat templates ship as Jinja; barz runs no Jinja engine (decided). Each family renders its
format in Rust, checked string-exact against `apply_chat_template` on the model's own
template.

**Built:** `barz_gen::chat` (the conversation every family renders: roles, text and media
parts, reasoning, tool calls and results, tools on offer) and
`barz_gen::models::gemma4::render`, Gemma 4's format. It matches Gemma 4's published template
(`nix/testdata/gemma4-chat.nix`, through transformers) on cases chosen for its rules:
system and developer turns, thinking on and off, reasoning kept only after the last user
message, thinking cut from content, media placeholders, continued model turns, tool
declarations (enums, arrays, nested objects, nullable, a parameters block left unclosed
when it has no type, as the template leaves it), tool calls with every JSON type, results
in both forms, and a call awaiting its result. What it reproduces of Python, it does
deliberately (`models::py`): `str.strip`'s whitespace, `dictsort`'s case-insensitive order,
and `str()` of floats (`1e-07`, `-0.0`, `1e+20`).

**Designed:** the renderer reporting which part of the text each message became, for the
conversation layer's KV planning.

## The reference backend and the oracle

HF transformers is a barz backend, in checks and development only. Everything above the
trait is the same barz code for it and for LiteRT, so a difference between the two can only
come from the forward pass.

**Built (text):** `barz_gen::transformers::Transformers`, a `CausalLm` that is a model
loaded by transformers on its original weights, in float32 on the CPU with eager attention,
as the stored reference is computed. transformers runs in a worker process
(`crates/barz-gen/src/transformers/worker.py`, embedded in the crate and passed to
`python3 -I -c`), driven over a pipe: truncate, prefill (the model without its output
projection, so no logits are computed), and decode (the next token's logits, 1 MB a step
for Gemma 4). A process and a pipe, not PyO3 as first designed: barz links no Python, the
weights in float32 (20 GB for Gemma 4 E2B) stay out of barz's memory, and nothing is needed
to compile it; what it needs is given at run time, a Python that has torch and transformers
and the model's directory (`BARZ_TRANSFORMERS_PYTHON` and `BARZ_GEMMA4_HF` in the checks'
shell, the converter's Python and the pinned weights). It compiles everywhere but iOS and
Android. The worker's cache is a `DynamicCache` made without the model's config, which keeps
every position in every layer, so it can be cut back to any position (`crop` by a negative
count; transformers 5.22 refuses a positive one, and a cache made with the config drops what
is past a layer's sliding window and then cannot be cut back at all). The model's masks
apply the window.

`barz_gen::lockstep` (**built**) feeds two `CausalLm`s the same tokens and gives each step:
both top tokens, KL(a ‖ b) over the whole vocabulary, and each one's NLL of the text's next
token.

Its test (`crates/barz-gen/tests/gemma4_transformers.rs`, one worker), on the M5: decoding
the chat text token by token (61 ms a token) gives the stored reference's log-sum-exp and
next-token log-probability within 1.6e-4 at every position, and the long text, 917 tokens
prefilled at once past the 512 window and 64 decoded, within 5.2e-4; a cache cut back from
200 positions to 150 and continued, through `Session`, is within 1.7e-5 a logit of a fresh
one; and in lockstep with the converted bundle on LiteRT's CPU over the chat text, top-1
agreement is 0.746, mean KL 0.573 over the whole vocabulary (0.567 by the stored
reference's top-64 lower bound) and the perplexity ratio 1.054, the stored reference's own.

**Stages (built).** `barz_gen::causal_lm::Stages` is a `CausalLm` that shows what it computed
on the way to the logits, as named values for the token last decoded, and
`lockstep::lockstep_stages` measures each stage two of them both name, at every step, as the
distance between the two over the reference's size. Gemma 4's two implementations share 32:
`embedding`, `per_layer_embedding`, and `key.L` and `value.L` for each of the 15 layers that
keep a cache. On LiteRT these are what the bundle leaves in barz's own buffers (the embedders'
outputs and the cache's slot for the token; what the decoder computes between them stays
inside the compiled model); on transformers, its embedding modules and its cache's layers. A
layer's keys and values are its reading of everything below it, so they place a fault to
within the caching layers, and the 20 layers after the last of them only through the logits.

Measured in the same test, the bundle on LiteRT's CPU against transformers over the chat
text, as mean relative distance: the embeddings 0.12 (the int4 tables themselves), the first
layer's keys 0.08 and values 0.10, growing with depth to 0.28 and 0.34 at the last caching
layer. Two unrelated vectors are 1.4 apart, so each stage is the same quantity on both, laid
out alike. Under a fault, the bundle's positions off by one, the embeddings stayed where they
were and the first layer's keys went to 0.74: the fault shows at the first stage it reaches.

**Designed:** embeddings as inputs (images); stages inside the decoder, which need a bundle
converted with them as outputs; `barz diff`.

- **Lockstep comparison.** `barz diff` feeds the same token stream to two backends
  (teacher forcing) and compares the logits at every step: KL divergence and top-k
  agreement, within a tolerance. Free-running generations are not compared, because they
  part at the first differing token and hide where it came from.
- **Tolerances, not exact tokens.** Converted models are quantized, so their logits differ
  from the reference by design; a model's checks say how much is accepted.
- **Seams above the trait** are shared code, so the reference backend cannot check them.
  Each gets its own check against HF's own component:

| Seam | Compared with | Tolerance |
|---|---|---|
| tokenizer | `AutoTokenizer` | ids exact |
| chat template | `apply_chat_template` | string exact |
| image preprocessing | `AutoProcessor` | tensors close |
| forward pass | the transformers backend, in lockstep | KL / top-k |

The forward pass is also compared with transformers' distributions stored ahead, over fixed
texts (**built** for Gemma 4; see Backends).

The transformers backend also brings up a new model family (Qwen) before any conversion
exists: template, grammar and conversation work first, and conversion follows.

**Two forms, for two jobs.** The forward pass is checked against transformers in two ways.

- **A stored reference (being built first).** A Nix derivation
  (`nix/testdata/gemma4-reference.nix`) runs transformers once on the original weights, in
  fp32, over fixed texts (chat, prose, code, another language, arithmetic, one long text),
  teacher-forced. At every position it keeps the next token's log-probability, the top 64
  tokens with theirs, and the log-sum-exp. A barz test feeds each backend the same tokens and
  measures top-1 agreement, KL(reference ‖ barz) over the top 64, and the perplexity ratio,
  with thresholds set from the first measurement. It is computed once and cached, so every
  `provable check` can afford it: it is the regression check. The same test runs each device
  (CPU with int8 activations, CPU in fp32, GPU) against one reference, and so decides
  questions such as where the CPU and the GPU part at the start of a chat reply.
- **The live backend (above; built for text).** It does what a stored reference cannot:
  - any prompt or conversation on demand (built), and any image (designed);
  - lockstep through `Session`, naming the first diverging step (built);
  - comparing activations layer by layer, to find where a model goes wrong and not only
    that it does (designed);
  - running a new family before its conversion exists (the worker is generic; no second
    family is tried yet).

  It runs only in development and checks, never on devices.

Both are transformers' reading of the model: if transformers is wrong for a model, so is the
yardstick. Top-64 KL ignores the tail, which is why the next token's NLL is measured too, and
teacher forcing checks one step at a time; long generations need the lockstep comparison.

## Speed and memory (measured)

`crates/barz-gen/examples/gemma4_bench.rs` measures Gemma 4 E2B on one device, in one fresh
process, with a 4096-position cache:
- loading;
- time to first token for a 21-token chat prompt and a 948-token prompt;
- 128 decoded tokens;
- an image (600×400 to 260 soft tokens): preprocessing, encoding, and its prompt's first token;
- memory after each stage. On macOS this is the physical footprint, which counts Metal's
  buffers; on Linux it is the resident set, which does not count a GPU driver's.

Measured with barz's defaults, on the CPU with a warm XNNPACK weight cache:

| | M5 CPU | M5 GPU (Metal) |
|---|---|---|
| first token, 21-token prompt | 611 ms | 27 ms |
| first token, 948-token prompt | 4.8 s (198 tok/s) | 120 ms (7,900 tok/s) |
| decode | 42 ms/token (24 tok/s) | 5.7 ms/token (174 tok/s) |
| image: encode, then first token | 1.5 s + 1.8 s | 138 ms + 103 ms |
| memory: after loading, peak | 1.0 GB, 2.1 GB | 2.6 GB, 3.5 GB |

On x86 (max-framework, same defaults):
- Zen 5 CPU: 65 ms a token, 177 tok/s prefill. Memory 1.1 GB after loading, 3.1 GB at peak,
  against 4.1 GB and 5.4 GB before the defaults below.
- Radeon 8060S over Vulkan: 11.5 ms a token, 4,250 tok/s prefill, a 948-token prompt's
  first token in 223 ms.

The GPU is the edge path: seven times the CPU's decode rate on the M5, and a long prompt's
first token in a tenth of a second instead of five.

Two findings set the CPU's defaults:
- **The prefill's rows.** A prefill's working memory grows with its rows times the context
  length. With 4096 positions, `prefill_1024` took the M5 CPU from 1.0 GB to 6.0 GB (peak
  8.3 GB with the image), while `prefill_128` alone peaks at 2.1 GB, at the same rate. The
  image prompt is even faster, padded to 128 rows rather than 1024. So on the CPU,
  `Gemma4LiteRt` uses prefill signatures of at most 128 rows (`Options::max_prefill_rows`);
  the GPU keeps `prefill_1024`, which is faster there for 0.3 GB more.
- **XNNPACK's weight cache** (`CpuOptions::xnnpack_weight_cache`, a file the app owns). The
  CPU repacks the weights into XNNPACK's layout. With the cache it writes them once, 1.3 GB,
  and maps them: 1.0 GB after loading instead of 2.8 GB, and loads of 0.5 s instead of 0.8 s.
- **One thread** (`gemma4::litert::CPU_THREADS`, LiteRT's own default too, now set
  explicitly; the vision encoder likewise). It is the only count with which the CPU's
  outputs are exact everywhere. On more, Gemma 4's outputs move: likely its int4 weights
  and large quantized matmuls, since LiftFeat's float32 network (below) is bit for bit the
  same at any count. Prefill and decoding each token part, by a KL of 0.03 at 4 threads:
  on the M5 from 3 threads, on the A18 Pro from 2.
  On the M5 from 3 threads they also change from run to run (at 8, by a KL of up to 0.2 from
  1 thread's). It is not barz's in-place cache: decoding from a copy of it moves the same.
  Against the transformers reference, 4 threads measure as 1 (0.754 top-1, mean KL 0.596).
  On the M5, 4 threads (Google's benchmarks' count) run prefill 2.7 times (544 tok/s) and
  decode 1.8 times (46 tok/s) as fast; 8 speed only prefill further. The GPU is faster still
  on every device measured, so the CPU keeps exactness (`CpuOptions::num_threads` asks for
  more).

The embedders run once per token (a table lookup each), as LiteRT-LM runs them: 948 tokens'
inputs take 5–13 ms of a 4.8 s prefill.

## Conversation

Upstream kept history in its Swift and Kotlin facades, once in each language, trimmed by
a turn count, with two strategies to choose from (`INCREMENTAL_KV`, `FULL_REPLAY`), and a C
API with an entry point for each special case. barz keeps all of it once, in
`barz-agent`, and has no strategies to choose.

1. **The transcript is the source of truth.** It holds messages of parts: text, image,
   tool call, tool result. It is serializable and independent of any backend. Each part is
   `Persist` or `Ephemeral` (retrieved context is ephemeral).
2. **A renderer per model family** turns a window of the transcript into tokens,
   deterministically, and records the span of tokens each message became.
3. **The history policy** picks the window under a token budget
   (`context_length - generation_reserve`):
   - always kept: the system prompt, tool declarations and pinned messages;
   - first to go: images of old turns, replaced by a placeholder, since they cost most;
   - then the oldest turns, optionally replaced by a summary the model writes;
   - with hysteresis: once over the budget it trims to about 65% of it, so the turns after
     are incremental again instead of rebuilding each time.
4. **The KV rule.** The cache holds exactly the tokens it was given. Each turn renders the
   window and plans (`barz_gen::context::plan`, built): keep the longest common prefix,
   rewind the rest, prefill what follows. An ordinary turn keeps everything; a trimmed
   history keeps the part before the cut; a tool result is an append; switching an engine
   between conversations keeps their shared system prompt.
5. **Ephemeral parts are rendered last**, next to the message they serve, so dropping them
   next turn rebuilds only the tail.
6. **Tools.** Grammar-constrained decoding emits structured tool calls. The loop runs them
   through a registered async tool set, or hands them to the caller.

   **Built:** the constraint and the Gemma 4 grammar; the tool-running loop is still to come.
   - `barz_gen::constraint::Constraint` says which tokens are allowed next. Its
     `Session::generate_with` masks the logits to them, and takes a lone allowed token
     without sampling.
   - `models::gemma4::ToolGrammar` is Gemma 4's call syntax for the offered tools. Built
     after the old runtime's (`tinyllm_grammar.hpp`), it closes that one's gaps: typed values
     beyond strings. It works in stages:
     - the model writes freely until it emits `<|tool_call>`, so calling is its choice;
     - then it can only name an offered tool (a trie over their `call:{name}{`);
     - then each required argument, in the renderer's key order, typed by its schema: an
       enum's values, a quoted string, numeric tokens, `true` or `false`;
     - then the close and `<|tool_response>`.
     
     Optional parameters and object or array values are refused when the grammar is built,
     not half-constrained.
   - `gemma4::parse_response` reads a call back; it is checked as the renderer's inverse.

   Observed on Gemma 4 E2B, on the CPU and the GPU (`tests/gemma4_agent.rs`):
   - **A whole tool turn:** the model calls `get_weather{city: "Paris"}`, the result goes
     back, and it answers "17 degrees Celsius with light rain".
   - **The grammar holding a call to its schema:** asked for kelvin with
     `unit: ["celsius", "fahrenheit"]`, the model alone writes `unit:"kelvin"`; under the
     grammar it writes `unit:"celsius"`.
   - **Typed values:** an integer and a boolean come out as `days:3, hourly:true`.

   Not yet: forced runs of tokens fed through prefill rather than one decode each.
7. **Events** stream out of every turn: `TextDelta`, `ToolCall`, `ToolResult`,
   `ContextRebuilt { reason, kept, prefilled }`, `TurnEnd { usage }`. Rebuilds are visible,
   with their cause.

**Built: `barz_agent::Agent`.** It owns a `Session`, the transcript (a `chat::Conversation`
and each message's images) and the registered tools.

- **`send(text, images, on_event)`** runs a user's turn to its end:
  - it renders, prefilling only what the cache lacks;
  - it generates under the family's tool grammar, streaming `TextDelta`s (never the call
    syntax);
  - it runs each call (`ToolCall`, then `ToolResult`), appends the result answering the
    call's id, and goes again, until the model answers (`TurnEnd` with the turn's usage:
    inputs kept, prefilled, tokens generated, rounds).
- **The history policy, for now:** when the next round cannot fit, the oldest turns go (never
  the system prompt, the tools or the turn in progress) down to about 65% of the context,
  and the rebuild is reported (`ContextRebuilt { Trimmed, .. }`).
- **A model family's part is a `Format`:** render to inputs, stop tokens, grammar, streamed
  text, reading a turn back. `barz_agent::gemma4::Gemma4` encodes each image once, keyed by
  its shared pixels, so a turn that refers back to an image does not run the vision encoder
  again.
- **Tools are synchronous closures** for now.

Observed on Gemma 4 E2B, the CPU and the GPU alike (`crates/barz-agent/tests/gemma4_agent.rs`):
- **Two turns of a weather agent:** asked for kelvin, the grammar held the call to
  `unit: "celsius"`; the answers were "17 degrees Celsius with light rain", then "12 degrees
  Celsius with fog". The second turn kept 434 inputs and ran 47.
- **An image, then "What is the cup sitting on?":** "Saucer", the second turn keeping 304
  inputs.
- **Eight questions in a 192-position context:** trimmed twice, each time keeping the system
  prompt (15 inputs), then incremental again, and still answering ("The capital of Italy is
  Rome.").

Still designed: replacing old images with placeholders and summarising dropped turns;
ephemeral parts; async tools; per-message token spans from the renderer.

## Model conversion

Converting a model is a pure function of the checkpoint, the converter and the recipe, so
it is a Nix derivation, and converted models come from the binary cache like any other
build.

```
models/
  sources/      HF checkpoints as fixed-output derivations, pinned by hash
  converters/   the converters, packaged: litert-torch, mlx-lm, …
  recipes.nix   model × quantization × accelerator variant × format
  checks/       each converted model's accuracy, against the reference backend
```

- A recipe change or a converter update rebuilds the entries it touches; everything else
  is reused.
- Each converted model has a provable check of its accuracy (the oracle above, with text
  and image prompts). A channel offers a converted model only once that check passed.
- Conversions run on CPU with deterministic settings, and `nix build --rebuild` confirms
  their bytes are stable. Content-addressed derivations would then let a converter update
  that changes no bytes leave the accuracy checks' keys alone.
- A gated checkpoint needs an HF token to fetch; it is a named provable credential, never a
  value in the flake. Gemma 4 is not gated (Apache-2.0), so it needs none.
- Conversion derivations declare a `bigmem` system feature, so they run only on machines
  with the memory for them.
- The binary cache is always the org's own, private one.
- Every input a converter would otherwise decide for itself is stated in the recipe. For
  Gemma 4, litert-torch fetches LiteRT-LM metadata (start and stop tokens, default sampler)
  from LiteRT-LM's moving `main` branch at conversion time; the recipe pins that file at
  one commit and passes it, and states the task (text and images, not audio) instead of
  letting the exporter infer it from the checkpoint.

**Built:** `packages.gemma-4-e2b-it-litertlm` (`models/conversions/gemma-4-e2b-it.nix`), in a
build with no network: a 2.8 GB `.litertlm` of 14 sections, reproducible byte for byte
(`nix build --rebuild`). The conversion itself is deterministic; the builder's random
bundle uuid is the one thing replaced, with one derived from the bundle's bytes
(`fix_uuid.py`). What it holds, read back with
Google's `litert-lm-peek`:

- LiteRT-LM metadata: start token 2, stop tokens 1, 50, 106, sampler top-p 0.95 at
  temperature 1.0, `max_num_tokens` 4096 (the exporter's default for this target, though
  the cache holds 32,771 positions), Gemma 4's image, audio and tool-call markers, and a
  Jinja prompt template;
- the tokenizer, zlib-compressed: byte-identical to the published `tokenizer.json`;
- TFLite models with their weights in separate sections: `prefill_decode` (signatures
  `prefill_128`, `prefill_1024` without logits, `decode` with `logits[1, 1, 262144]`; inputs
  `embeddings[…, 1536]`, `per_layer_embeddings[…, 35, 256]`, `input_pos`, a mask over a
  32,771-position cache, `param_tensor`, and the KV cache as 30 tensors), `embedder`,
  `per_layer_embedder`, `vision_encoder`, `vision_adapter`, `end_of_vision`.

The exporter's Gemma 4 defaults also name another repository's chat template
(`litert-community/gemma-4-E2B-it-litert-lm`); offline it falls back to the tokenizer's.
Either way the bundle's prompt template is the one in the pinned LiteRT-LM metadata, which
is not the template of Gemma 4's own release: it writes an image as `\n\n<|image|>\n\n`
where the release writes `<|image|>`, handles tool results differently, and strips no
thinking. barz renders the release's template (above) and does not read the bundle's.

**Built:** `packages.litert-torch` (`aarch64-darwin`, `x86_64-linux`;
`models/converters/litert-torch/`), litert-torch 0.11.1, Google's PyTorch → LiteRT converter
(formerly ai-edge-torch), as a Python environment. nixpkgs gives torch, jax, transformers and
the rest from cache.nixos.org; the Google packages nixpkgs lacks or has at another version
(litert-torch, litert-converter, ai-edge-litert 2.4.1, litert-quantizer, litert-lm-builder,
xdsl) are PyPI's wheels pinned by sha256 in `wheels.nix`, the two native ones Google's
binaries for CPython 3.14 (no aarch64-linux wheel exists). Gemma 4 goes through its
Hugging Face path (`python -m litert_torch.generative.export_hf`, extensions `gemma4` and
`gemma4_unified`), not yet run. Its output is a flatbuffer of schema 3 with
`min_runtime_version` 2.9.0, which barz's LiteRT 2.4.2 runs.
`packages.litert-torch-tiny` converts a residual MLP with closed-form weights
(`tiny/convert.py`) and writes torch's outputs beside it; barz-infer's `converted` test runs
it (`BARZ_CONVERTED_TESTDATA`) on the CPU (within 1e-5 of torch) and the GPU (2e-3).
`nix build --rebuild` reproduces its bytes, and the `.tflite` is the same on both systems
(torch's reference outputs differ in the last bits between them).

**Google's published bundle (measured, macOS).** `packages.gemma-4-e2b-it-litertlm-google`
(`models/sources/gemma-4-e2b-it-litertlm-google.nix`) pins `gemma-4-E2B-it.litertlm` from
`litert-community`, 2.48 GB: Google's quantization-aware training, a mix of 2-, 4- and 8-bit
weights. barz runs it beside its own conversion, reading what differs from the bundle:
- **The KV cache is int8**, a quarter of barz's f32 (about 9 KiB a position against 36), so
  the decoder zeroes each cache buffer by its element type.
- **The cache length's placeholder is 32003**, not 32771: it is read from the decoder's
  decode mask before compiling (`exported_cache_length`).
- **The tokenizer is a SentencePiece model**, not a Hugging Face `tokenizer.json`, with the
  same vocabulary. `Tokenizer::from_bundle` takes either; for SentencePiece it reads control
  pieces written in the text (`<bos>`, which Gemma's chat template writes) as those pieces,
  as Hugging Face does. Then every reference text tokenizes as transformers does, and 86 of
  the tokenizer's 88 test inputs (the other two write `<unk>` and `<unused0>` as text).
- **The vision encoder's inputs and outputs come in another order**, so they are bound by
  name.
- It also carries an audio encoder, a speculative-decoding drafter (`tf_lite_mtp_drafter`,
  with the decoder's `verify` signature and `activations` output), and an fp16 activation
  hint; barz uses none of them yet.

Against the transformers reference, over all 3,090 positions: top-1 0.755 on the CPU (0.748
on the GPU), as barz's own conversion; mean KL 0.578 (0.596 for barz's); and a perplexity
ratio of 0.43: it gives the texts more than twice the original's probability, so the
training changed the model, not only its rounding. Its vision encoder's outputs are at a
mean row cosine of about 0.85 from the original's, and its end-of-image embedding is another
vector (cosine 0.07), so the vision tests' model bounds fail on it; image prompts still
answer within the bounds (top-1 0.77, mean KL 0.27 on the GPU). On the GPU in fp32 it agrees
with its CPU (mean KL 0.019), but its prefill and decode part by 0.13–0.18 of the largest
logit (fp16 does not help); on the CPU they agree. Speed on the M5 (one CPU thread, 4,096
positions), against barz's bundle: prefill 300 tok/s against 202 on the CPU, 11,265 against
8,007 on the GPU; decode 20.6 tok/s against 24.9 on the CPU, 159 against 174 on the GPU; 0.8
GB less on the GPU (2.25 GB after a long prompt).

## Local features and box tracking

For keeping a box on a thing while the camera moves: the captured image is the reference,
and each later frame is matched against it. Nothing of this is a language model; it is
`barz-infer`'s first real one.

**Built (macOS, x86_64-linux and iOS, CPU and GPU):** `packages.liftfeat-litert`
(`models/converters/liftfeat/`) converts LiftFeat (arXiv 2505.03422;
`models/sources/liftfeat.nix`, the files barz reads at one commit, Apache-2.0 as its README
states) to LiteRT at 480 x 640. The published network
is dense: a 64-value descriptor for each 8 x 8 pixels, after its attention over all cells,
and a keypoint probability for each pixel. So the converted model is one fixed-shape
function, `float32[1, 3, 480, 640]` in 0..1 to `descriptors[1, 64, 60, 80]` and
`heatmap[1, 1, 480, 640]`, 4.5 MB; the one rewrite it needed (its window unfold, as a pixel
unshuffle) is the published network exactly in PyTorch, which the conversion asserts.
Another size is another conversion, any height and width divisible by 32. The build writes
beside the model, for the source's two sample photographs (one building, two days, two
places), the images as the network takes them, PyTorch's outputs, and what the reference
post-processing (`track.py`) makes of those.

`barz-track` is what comes after the network, with no dependencies: `keypoints` (the
heatmap's local maxima over 5 x 5 above 0.1, the strongest 1024, ties in row order),
`describe` (the grid read bilinearly at each keypoint, unit length), `matches` (mutual
nearest neighbours above 0.8) and `Tracker::follow`, which places each box drawn on the
reference in another image by the similarity (scale, turn, shift) most matches inside the
box agree on: fitted to two matches at a time from a fixed generator, 200 times, then
refitted to all within 6 pixels. A box with fewer than 6 agreeing is placed by the whole
image's transform, and by nothing when that has too few. The arithmetic is double
precision and every tie is fixed, so its results are the reference's, not close to them.

Checked (`BARZ_LIFTFEAT_TESTDATA`): on PyTorch's outputs the Rust gives the reference's 1024
keypoints an image, its 279 matches and its three boxes (two by their own matches, 26 and 35
agreeing; one over a crowd by the whole image's, 67). Run by `barz-infer` on an M5, the
converted network is within 1.5e-4 (descriptors) and 3.6e-4 (heatmap) of PyTorch on the
CPU, and 5.6e-6 and 2.0e-5 on the GPU in full precision, and the boxes are the same to a
millionth of a pixel on both. The GPU must be asked for full precision
(`LiteRt::load_with`): in LiteRT's default on Metal, half, the heatmap is 0.13 from
PyTorch's at its worst and one box lands 7 pixels off. On x86_64-linux (Zen 5, and a
Radeon 8060S through Vulkan) it is the same: within 1.1e-5 and 2.5e-5 on the CPU, 2.5e-6
and 1.5e-5 on the GPU, and the same boxes. The converted model, the reference's matches and
its boxes are byte for byte the same files on the two systems.

More CPU threads change nothing here, unlike Gemma 4's decoder: at 1, 2, 4 and 8 threads on
the M5, and those and 16 on Zen 5, both outputs for both photographs are bit for bit one
thread's, on each of eight runs, and so are the boxes (`examples/liftfeat_threads.rs`). So
for this network threads are speed alone: the network takes 42 ms on one thread and 20 on
four on the M5, 97 ms and 14 on sixteen on Zen 5 (`examples/liftfeat_bench.rs`).

On the iPhone 16 Pro (A18 Pro; `scripts/ios/run-on-device.sh --each-test`, the data copied
into the app's container) every barz-track test passes, the network on the CPU and on the
GPU in full precision with the reference's boxes. A frame there: the network 52 ms on one
thread, 39 on four, 26 on the GPU in full precision and 14 in half; matching and three
boxes 16–17 ms whatever the device, plain double-precision Rust on one thread, so on the GPU
it is the larger part of a 43 ms frame (23 a second; 31 ms in half).

**Not built:** matching on more than one thread or in single precision. A thing that itself
moves is not followed, only a scene the camera moves through; and a box placed by the whole image's
transform is right for a flat or distant scene and may be wrong for a near thing.

## iOS (spike)

barz builds and runs on iOS: in the simulator, and on an iPhone 16 Pro (A18 Pro, iOS 27).

### How it is built

The split is `nix-code`'s:
- What Nix can pin, it pins.
- Xcode's compiler and the iOS SDK, which only the machine has, build for iOS.

The pieces:
- **LiteRT:** `nix/litert/default.nix` prepares the same pinned source, barz's patches and
  dependencies, and the CMake arguments that wire them (`litert.passthru.iosSource`; the
  macOS and Linux derivations are unchanged). `nix/litert/build-ios.sh` builds libLiteRt from
  that tree with Xcode's compiler for `iphoneos` or `iphonesimulator`, in about 40 s.
  - One iOS-only patch: no `-framework OpenGL`.
  - One CMake setting: no app bundles for LiteRT's tools.
- **The Metal accelerators:** Google's iOS prebuilts of the same commit, pinned by their LFS
  hashes (`sources.nix`, `iosAccelerators`).
- **Rust:** fenix's stable toolchain with iOS's standard libraries (`packages.rust-ios`).
  `scripts/ios/xcode-clang` links with Xcode's clang for the target's SDK.
- **Finding the accelerators:** LiteRT now finds them beside the libLiteRt the process loaded
  (`dladdr`), not where it was built, so an app's `Frameworks` works.
- **Test data:** test-data variables accept `~/`, the app's container on a device
  (`barz_testing::data_path`).

### How it is run

- **In the simulator:** `xcrun simctl spawn`. Test data is read from the host's store.
- **On a device:** `scripts/ios/run-on-device.sh`:
  - it wraps a test binary as a minimal app, with libLiteRt and the accelerator in
    `Frameworks`;
  - it signs it with the team in `~/.barz/team` and the App ID `org.barz.tests`'s own
    development profile, with the kernel entitlements that profile grants
    (`increased-memory-limit`, `extended-virtual-addressing`). `scripts/ios/provision.sh`
    registers the App ID with those capabilities and has Xcode make the profile, once per
    team, through a throwaway XcodeGen project (`scripts/ios/provisioning`);
  - it installs it, copies the test data into the app's container once, and launches it with
    its output on the console; with `--each-test`, once per test. iOS kills an app that has
    not finished launching 20 s after it started (the launch watchdog, `0x8BADF00D`), and a
    test binary never says it has.

### Observed

- **Simulator** (iPhone 17, iOS 27.2): every Gemma 4 test and every agent test passes on the
  CPU and on Metal, with the Mac's answers. The GPU matches the CPU with mean KL 0.0340, as
  on the Mac.
- **iPhone 16 Pro**, each test in its own launch: every Gemma 4 test and every agent test
  passes on the CPU and on the GPU, the vision encoder on the GPU included, with the
  Mac's answers (GPU against CPU: mean KL 0.034; prefill against decode on the GPU:
  2.8×10⁻⁶).
  - **Memory.** An app's memory and address space are capped well below the phone's 8 GB:
    without the entitlements, mapping the 2.8 GB bundle whole and then each model's sections
    ran out of address space, XNNPACK could not create its runtime, and the vision encoder
    failed to compile on the GPU (a `STABLEHLO_COMPOSITE` node, which was memory, not the
    delegate). Two things fixed it: the entitlements (6.1 GB of headroom,
    `os_proc_available_memory`), and the bundle no longer mapped whole
    (`barz_litertlm::Bundle` reads its header and maps each model's sections alone).
  - **Nothing is held after a model is dropped.** Measured by loading and dropping Gemma 4
    in one process (`vmmap`, `lsof`, the footprint): the file handles close, LiteRT frees
    what it allocated, and Metal frees the GPU's memory within a second of the drop. On the
    phone the footprint falls to 25–50 MiB. On the Mac, malloc keeps about 0.4 GB of freed
    large blocks after a CPU model is dropped, counted in the footprint; `MallocLargeCache=0`
    in the environment at launch keeps none, and `malloc_zone_pressure_relief` gives none
    back.
  - **The kills that remained were the launch watchdog**, not memory: a whole test binary
    in one launch outruns 20 s (hence `--each-test`). An app finishes launching and is not
    subject to it.
  - **Packaging.** App Store packaging needs each dylib as a framework in an XCFramework,
    as the old runtime did. Not done; a development install takes loose dylibs.
- **Not yet:** the iOS builds as provable host checks (their Nix inputs are rooted through
  `provable.builds`), a test host that is an app, and the bindings (UniFFI to Swift).

## Build

- **The flake** (built): Rust toolchain for `aarch64-darwin`, `x86_64-linux` and
  `aarch64-linux`; provable's `fmt`, `clippy`, `compile` and `tests` checks. `main` is gated
  on `aarch64-darwin`'s; `x86_64-linux`'s pass on max-framework but are not yet shared with
  the gate (designed: `passKeys` through the binary cache, as nix-code would).
- **LiteRT** (built and tested on `aarch64-darwin` and `x86_64-linux`; `aarch64-linux` not yet): `packages.litert`,
  from source (at the commit of Google's 2026-12-02 accelerator rebuild, just before v2.4.2) with CMake (`nix/litert/`). Every dependency its CMake would download
  is pinned in `nix/litert/sources.nix` and handed over as a directory, with FetchContent
  disconnected. TFLite is in LiteRT's tree since 2.4; of TensorFlow it needs only 11
  headers, each fetched by the sha256 LiteRT names. The library references nothing in the
  store and exports the C API barz calls. On macOS, Google's prebuilt Metal accelerator of
  the same release is installed beside it (pinned by its Git LFS sha256), and a GPU run
  passes inside a provable check. On Linux it is LiteRT's WebGPU accelerator (Dawn over
  Vulkan), built from source in LiteRT's own CMake tree (`nix/litert/webgpu`): LiteRT builds
  accelerators only with Bazel, so `bazel_sources.py` reads the accelerator target's
  transitive sources, defines and schemas from LiteRT's and ML Drift's BUILD files at
  configure time, and the CMake file compiles them against the runtime's Abseil,
  FlatBuffers and TFLite archive. Dawn is built from source too, as a shared library, at the
  release LiteRT's Bazel build pins, with its dependencies at Dawn's DEPS revisions; it opens
  nixpkgs' Vulkan loader, which reads the host's drivers from /run/opengl-driver. On max-framework (Radeon 8060S, Mesa RADV) a GPU run outside
  confinement selects the Radeon; inside a provable check `/dev/dri` is hidden, so Dawn
  falls back to Mesa's llvmpipe (software Vulkan), and the test passes there without the
  GPU. A `provable.builds`
  entry, so it is built once per change and taken from the cache after.
- **A channel** (designed): `main` offers LiteRT, barz and the converted models, for other
  repositories to take.
- **iOS and Android** (designed): Android through nixpkgs' `androidenv`; iOS needs Xcode,
  which stays outside the pure build.
