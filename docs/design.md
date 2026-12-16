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
barz-infer      pure inference: load, inspect signatures and tensors, run;
                the Backend trait (litert now; transformers, torch, mlx later)
barz-gen        tokenizer (pure Rust), chat templates, image preprocessing, sampler,
                grammar-constrained decoding, one module per model family
barz-agent      transcript, history policy, KV planning, tools, retrieval
barz-cli        development harness: run a model, diff two backends
bindings/       (designed) UniFFI for Swift and Kotlin, PyO3 for Python
```

Each layer depends only on the ones above it in this list. Non-LLM models use
`barz-infer` alone.

**Built:** the workspace, and `barz_agent::context::plan` (the KV planning rule below).

## Backends

There are two kinds of backend, and the trait has to serve both:

| The model is a file | The model is code over tensor ops |
|---|---|
| LiteRT, ONNX, CoreML | PyTorch, MLX |

For the second kind, each model family's architecture is written once against a small
tensor-ops trait and runs on any of them.

The seam generation drives, roughly:

```rust
trait Backend {
    type Kv;                                                       // opaque KV state
    fn encode_image(&mut self, pixels: &Tensor) -> Tensor;         // vision tower
    fn prefill(&mut self, kv: &mut Self::Kv, at: Pos, inputs: &[Input]) -> Logits;
    fn decode(&mut self, kv: &mut Self::Kv, token: TokenId) -> Logits;
    fn truncate(&mut self, kv: &mut Self::Kv, to: Pos);            // rewind
    fn snapshot(&self, kv: &Self::Kv) -> Option<Self::Kv>;         // optional prefix reuse
}
```

`Input` is a run of token ids or of image embeddings. RoPE positions are absolute, so a KV
cache can be rewound but never shifted.

- **LiteRT:** the prefill, decode and vision signatures of a `.litertlm` bundle.
- **Transformers:** `get_image_features`, and `forward(inputs_embeds=…,
  past_key_values=DynamicCache)` with `DynamicCache.crop()` as `truncate`.

The trait gets its final shape when the second backend lands, not before.

## The reference backend and the oracle

HF transformers is a barz backend: embedded through PyO3, behind a cargo feature, in
checks and development only. Everything above the trait is the same barz code for it and
for LiteRT, so a difference between the two can only come from the forward pass.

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

The transformers backend also brings up a new model family (Qwen) before any conversion
exists: template, grammar and conversation work first, and conversion follows.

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
   window and plans (`barz_agent::context::plan`, built): keep the longest common prefix,
   rewind the rest, prefill what follows. An ordinary turn keeps everything; a trimmed
   history keeps the part before the cut; a tool result is an append; switching an engine
   between conversations keeps their shared system prompt.
5. **Ephemeral parts are rendered last**, next to the message they serve, so dropping them
   next turn rebuilds only the tail.
6. **Tools.** Grammar-constrained decoding emits structured tool calls. The loop runs them
   through a registered async tool set, or hands them to the caller.
7. **Events** stream out of every turn: `TextDelta`, `ToolCall`, `ToolResult`,
   `ContextRebuilt { reason, kept, prefilled }`, `TurnEnd { usage }`. Rebuilds are visible,
   with their cause.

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
- Gated checkpoints (Gemma) need an HF token to fetch; it is a named provable credential,
  never a value in the flake.
- Conversion derivations declare a `bigmem` system feature, so they run only on machines
  with the memory for them.
- The binary cache is always the org's own, private one. A public user of barz builds the
  conversions with their own HF token.

## Build

- **The flake** (built): Rust toolchain for `aarch64-darwin`, `x86_64-linux` and
  `aarch64-linux`; provable's `fmt`, `clippy`, `compile` and `tests` checks gate `main`.
- **LiteRT** (built on `aarch64-darwin`; Linux written, not yet built): `packages.litert`,
  v2.4.2 from source with CMake (`nix/litert/`). Every dependency its CMake would download
  is pinned in `nix/litert/sources.nix` and handed over as a directory, with FetchContent
  disconnected. TFLite is in LiteRT's tree since 2.4; of TensorFlow it needs only 11
  headers, each fetched by the sha256 LiteRT names. The library references nothing in the
  store and exports the C API barz calls. CPU only so far; the Metal (macOS) and WebGPU
  (Linux) accelerator plugins come next. A `provable.builds` entry, so it is built once per
  change and taken from the cache after.
- **A channel** (designed): `main` offers LiteRT, barz and the converted models, for other
  repositories to take.
- **iOS and Android** (designed): Android through nixpkgs' `androidenv`; iOS needs Xcode,
  which stays outside the pure build.
