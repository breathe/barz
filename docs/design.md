# barz design

barz (ben agent runtime z) is a small Rust runtime for on-device generative models.

This document is the **target design**: the shape barz is meant to have, written so that
work can move toward it without being told each step. It changes deliberately, when what
barz should be changes. How the code does it today is [how_it_works.md](how_it_works.md);
where it falls short of this page is [status.md](status.md); the settled choices, the
measurements behind them and what was tried and dropped are [decisions.md](decisions.md).

## Purpose

- One Rust core. Platform APIs on macOS, iOS, Android and Linux are thin bindings over it.
- Two levels of API: pure inference (any model, tensors in and out), and generation
  (conversation, tools, retrieval) on top of it.
- Backends behind one trait: LiteRT and MLX, maybe ONNX, plus Hugging Face transformers as
  the reference.
- Models: Gemma 4 with text, images and audio, and Qwen4, with images and video.
- Everything built with Nix, and checked, built and gated by
  [provable](https://github.com/breathe/provable), model conversion included.

Non-goals: training, serving many users from one process, and parity with general
frameworks. barz stays the smallest layer that runs the models it supports well.

## Principles

- **Read what a model ships; decide nothing it already decided.** A tokenizer's rules, a
  bundle's cache type and length, stop tokens, sampler defaults and the context come from
  the model's files. What barz does not implement it refuses at load, in words, rather than
  guess.
- **Know where the evidence came from.** New checkpoints, including new sizes of
  existing families, use
  permissively licensed weights and reference implementations. Implement inference
  independently and check it against the reference. Pin each source and record the
  terms for the exact weights, code and evaluation inputs separately.
- **Reproduce the reference, do not approximate it.** Where a family's behaviour is
  specified by another implementation (transformers' image processing, a chat template, a
  tokenizer), barz reproduces it exactly and checks it against that implementation.
- **One loop, one history.** Generation, cache reuse and history are written once, above
  the backends; a backend or a family supplies only what differs.
- **A cache holds exactly the inputs it was given**, and is the same whichever way it was
  filled: a prefill and the same tokens decoded one at a time leave the same cache, exactly
  where the arithmetic is the same computation and within measured bounds where it is not.
- **Measured, not believed.** Speed and accuracy claims rest on measurements that name how
  to reproduce them (decisions.md); bounds in tests come from measurement.
- **Nothing of any one application in barz's libraries.**

## Layers

From the bottom: the runtimes' C interfaces and their safe wrappers (`barz-litert`,
`barz-mlx`), LiteRT-LM bundles (`barz-litertlm`), pure inference (`barz-infer`), generation
(`barz-gen`), the agent and the assistant (`barz-agent`), tracking (`barz-track`), speech
transcription (`barz-whisper`), incremental audiovisual speech primitives (`barz-avspeech`),
human body rig evaluation (`barz-body`), SAM 3D Body
estimation (`barz-sam3d-body`, opt-in, separately licensed under Meta's SAM License),
DINOv3 `dino.txt` vision-language alignment (`barz-dinotxt`, opt-in, separately licensed
under Meta's DINOv3 License), Memor 3D scene memory and geometry (`barz-memor`, opt-in,
separately licensed for noncommercial research only under Meta's FAIR Noncommercial Research
License v1 and FAIR Acceptable Use Policy, kept strictly out of application and permissive
crate dependency graphs), the C interface (`barz-ffi`), and applications (`apps/`),
each its own logic as a crate and its platform code. Each layer depends only on those below it. Models that are not language
models use `barz-infer` alone. how_it_works.md has the full map.

Ownership needs no lifetimes: one value can own a whole chain of runtime objects, as the
`'static` objects of the Swift and Kotlin bindings must.

## Inference and generation

**Pure inference** loads a model and runs it on owned tensors, for any model.

**Generation** drives a `CausalLm`: a causal language model on a runtime, with one
sequence's KV cache, which can be appended to, cut back where the model allows it (or saved
and put back whole where it does not), and asked for the next token's logits or to choose
the next token itself. Inputs are tokens or embedding rows (images, video, audio); audio
embeddings attend causally while bidirectional-vision models keep image spans atomic.

**A `Session`** keeps a `CausalLm`'s cache in step with the inputs it should hold: given the
whole sequence wanted, it keeps the shared prefix, rewinds or reruns the rest, and runs what
follows. Generation, with a seeded sampler and a constraint, is the same loop for every
runtime and model. Choosing a token where the logits are (on the GPU) is allowed, and must
choose the token the logits choose.

What differs between models lives in three places: how to run a model on a runtime (a
`CausalLm` per runtime and family), what the model means on any runtime (a family module:
chat format, stop tokens, where images go, tool-call syntax and grammar, boxes), and values
shipped with the model (read from its files). The loop lives once, in `Session`.

## Models and backends

- **LiteRT runs LiteRT-LM bundles**, barz's own conversions and Google's published ones
  alike, each self-contained with its own tokenizer, on the CPU and every platform's GPU.
  A bundle's weights are mapped, never copied, and only what runs is mapped.
- **MLX runs a family's architecture written in Rust** over MLX's operations, from the
  weights published or converted, on a Mac's GPU (Metal) and on `x86_64-linux` AMD GPUs
  (ROCm). MLX stays beside LiteRT, and runs every family LiteRT does: Gemma 4 with its
  images and audio, and Qwen4.
- **Each runtime is built from pinned source**, its bindings generated and committed, with
  what only the machine has (Xcode's Metal compiler, the iOS SDK) used only by the version
  the recipe names.
- **Weights trained to be rounded are kept as trained**: a quantization-aware trained
  model's grid is written exactly in the runtime's format, not rounded again.

## Conversation, tools and media

- **The transcript is the source of truth**: messages of parts (text, image, video or audio,
  tool call, tool result), serializable, independent of any backend. A renderer per family turns
  a window of it into inputs, deterministically; chat templates are rendered in Rust,
  string-exact against the model's own. Untrusted message content (user text, retrieved
  passages, tool results, and text-rendered assistant history) is tokenized as plain text
  so it cannot forge control or media tokens.
- **The history is the application's to shape.** Every message is kept in a transcript that
  is only added to; what the model is shown of it is a window, and once not all fits, one
  strategy says what the window holds, before each round. An application may give its own.
  Without one it is the model family's: the oldest turns are dropped, with hysteresis so the
  turns after are incremental again, or, for a model that calls the tool again when it needs
  to, old tool results are shortened first. The
  system prompt, the tools and the turn in progress are always shown, and a window that breaks
  this, parts a tool's call from its result, or does not fit is refused, whoever made it.
- **Retrieval (RAG), with ephemeral parts**: retrieved context is a transcript part marked
  ephemeral and rendered last, next to the message it serves. Passages stay in the window
  while the conversation fits and are dropped first when it does not; an application may
  instead have them dropped on the next turn (rebuilding only the tail on a rewindable cache,
  restoring a snapshot saved before the passages when a non-rewindable runtime can save one
  cheaply, and reading the conversation again otherwise).
- **Tools**: the model calls a tool when it chooses; from the call's opening token a grammar
  holds it to an offered tool and that tool's JSON Schema, and what a grammar cannot
  constrain fully is refused when it is built, not half-constrained. Tools reach an
  application through one mechanism, in Rust and in C. A tool may ask the model a side
  question, and the conversation's cache is kept for it.
- **Thinking**, where a family has it, is on or off and may be bounded; a bounded thought is
  followed by an answer. It streams apart from the answer.
- **Media**: images for every family that has vision models, video for Qwen4, and audio
  files (16 kHz mono, up to 30 s; no microphone or streaming) for Gemma 4; what the agent
  takes, the assistant's configuration and the C interface take too.
- **Everything an assistant does is an event**, one JSON line each, with a versioned shape;
  the caller draws from them and the session's record holds exactly what it was told.

## Applications and the C interface

An application of barz is an assistant with tools of the application's own. Nothing of any
one application is in barz's libraries.

- **The assistant** is a model opened from a JSON configuration, on either runtime: its
  family is read from the model, and what a family lacks is refused in words. It has no
  tools of its own.
- **The C interface** (`barz.h`) is the boundary and nothing else: one thread at a time, no
  panic crosses it, and every call returns when its work is done. Bindings over it hold no
  logic: Swift and Kotlin wrap it.
- **The tracker** is an object of its own, needing no assistant: a reference image, and
  where boxes drawn on it are in later frames.
- **On macOS and `x86_64-linux`**, SAM 3 on MLX finds objects in an RGB frame from a short
  noun phrase. It returns a presence score and zero or more instances, each with a
  confidence, a box and a pixel mask. A caller can map a chosen mask to the fraction
  of each DINOv3 patch it covers on the same frame.
- **Voice activity detection** (`barz-vad`) runs Silero in pure Rust on the CPU. It
  scores a live 16 kHz mono stream and segments it into utterances with pre-roll
  and trailing silence for transcription. Independent streams share weights.
- **On macOS and `x86_64-linux`**, Whisper on MLX (`barz-whisper`) transcribes up to 30 s of
  16 kHz mono float32 audio (refusing longer input so callers cannot silently lose audio)
  with optional initial-prompt biasing, token suppression, and per-transcript confidence
  signals (per-token log-probabilities, average log-probability, and optional `<|nospeech|>`
  probability at `<|startoftranscript|>`).
- **Incremental audiovisual speech primitives** (`barz-avspeech`, pure-Rust streaming and
  audio-visual alignment on all platforms with optional MLX inference on macOS and
  `x86_64-linux`) ingest
  timestamped per-track 88×88 grayscale mouth frames at 25 Hz and aligned 16 kHz mono audio
  with bounded per-track memory, explicit resets on timestamp gaps, overlaps, and track
  switches, a defined two-frame lookahead flush with no double-emission, distinct-frame
  coverage reporting (so lower camera rates cannot masquerade as 25 Hz), and teacher-forced
  candidate transcript scoring comparing aligned, audio-only, explicitly directed
  shifted-video, and optional video-only controls using model-specific token IDs. It returns
  diagnostic scores only and performs no command authorization; no restricted or
  research-only checkpoint is bundled or adopted.
- **Human body rig evaluation** (`barz-body`) evaluates the Apache-2.0 Momentum Human Rig
  (MHR) in pure Rust from user-supplied local per-LOD asset files (`rig.npz` and
  `lod<N>.npz`): given identity shape, model pose/scale parameters, and optional facial
  expression coefficients, it returns posed mesh vertices, 3D joint states, triangle faces,
  and per-vertex normals, with optional pose-dependent corrective blendshapes.
- **On macOS and `x86_64-linux`**, SAM 3D Body on MLX (`barz-sam3d-body`, a cleanly separated
  opt-in crate under Meta's SAM License) estimates full-body MHR pose, shape, hand, and
  perspective camera parameters from an RGB frame and person bounding box (`BodyOnly` 1-crop
  or `Full` body + hand-refinement modes) using user-supplied local converted weights,
  evaluating the 3D mesh directly through `barz-body` on official Apache-2.0 MHR per-LOD
  `.npz` assets with zero Python or TorchScript at runtime.
- **On macOS and `x86_64-linux`**, DINOv3 `dino.txt` on MLX (`barz-dinotxt`, a cleanly
  separated opt-in crate under Meta's DINOv3 License) encodes RGB frames on square or
  non-square patch grids (`ViT-L/16` + 2-block SwiGLU alignment head) and CLIP-tokenized text
  prompts (24-layer causal text transformer) using user-supplied local converted weights and
  vocabulary. Frame and prompt encoding are decoupled so callers can cache aligned patch
  embeddings and score new prompts without repeating the vision pass, keeping scaled global
  image–text logits explicitly separate from derived unscaled dense patch cosine similarity
  maps.
- **On macOS and `x86_64-linux`**, Memor (`barz-memor`, a cleanly separated opt-in crate under
  Meta's FAIR Noncommercial Research License v1 and FAIR Acceptable Use Policy, for
  noncommercial research only — including outputs and results — and kept out of application
  and permissive crate dependency graphs) builds multi-view `SceneMemory` (20-layer DINOv3
  ViT-7B/16 encoder + 16-layer alternating local/global consolidator), decodes metric 3D
  camera poses, per-scene metric scale, and camera/world pointmaps (`GeometryDecoder`,
  supporting both DPT/`mogev2_conv` and linear pointmap heads), decodes sparse or dense 4D
  point tracks (`TrackingDecoder`, sharing `GeometryDecoder`'s projected VCT KV bank with
  query-frame/target-frame/camera-frame conditioning, 3D points, visibility, confidence,
  image-plane UV, and radial-log-inverted 3D displacement), and scores 3D referring
  language prompts against 3D points in Memor's internal metric coordinates
  (`GroundingDecoder`, with an embedded uncased BERT WordPiece tokenizer, fine-tuned
  Jina-CLIP-v1 ALiBi BERT text encoder, dual-stream 4-layer VCT over ephemeral per-layer
  scene-memory KV exporters, and optional camera-pose conditioning) from user-supplied local
  weights. Dense attention routing supports both offline bidirectional consolidation
  (`build_memory`) and online causal group extension (`extend`) for strictly fewer than 32
  cumulative views, refusing cumulative `>= 32` views before mutating state, with explicit
  `reset()` to clear memory and decoder caches. Navigation decoding is not included.
- **The camera app** is barz's first application, on a phone: take a photo, ask the model
  about it, have it box what it finds, and have it follow the boxes in live video. Its logic
  is Rust, so its platform code only draws. The photo is sharper than the video frames it
  follows boxes through; a thing that itself moves is followed, not only a scene the camera
  moves through; the app's memory is measured in the app; its camera and screen are checked
  without a person.
- **The Mac mirror app** runs live front-camera dense semantic features and visual effects
  locally on macOS. All display settings live in Rust as one validated visualization program
  with monotonic revisions, atomic updates, undo (restoring prior settings and target
  selection together), and reset, so the UI controls and Metal renderer only reflect applied
  state and report paused effects honestly under Reduce Motion. Particles stay spread over
  the clicked region and can optionally pull gently toward LiftFeat fine detail and carry
  with LiftFeat in-region motion (`0.0` by default for each, identical to region-only
  particles when off, sharing one LiftFeat pass per frame on a dedicated worker only while
  particles are active). An optional, collapsed-by-default
  chat panel drives the same validated program through Gemma 4 E2B on its own worker thread
  with image-free turns (never seeing camera frames in chat history), single-active-request
  gating, honest cancellation, and discrete undo steps that never coalesce with hand edits.
  Optional click-grounded `"What's this?"` descriptions (off by default, choosing between
  concrete vision models with each model's memory stated upfront before lazy loading on a
  single dedicated worker thread—at most one describer model loaded at a time, switching
  closes the previous model before opening the next—with explicit Cancel and Unload) answer
  directly from the unmirrored source still pinned when the click was accepted—via a direct
  button or E2B's zero-argument `describe_click` handoff forwarding the user's verbatim
  question—printing the vision model's answer verbatim with its model label.

## Local features and tracking

On macOS and `x86_64-linux`, a single RGB frame can be mapped to relative inverse depth, with larger values nearer.

For keeping a box on a thing while the camera moves: the captured image is the reference,
and each later frame is matched against it, by a local feature model run on the GPU and
matching that is exactly the reference implementation's (every tie fixed). On macOS and
`x86_64-linux`, LiftFeat runs natively on MLX (in float32 or float16, with no LiteRT
dependency required when only the `mlx` feature is enabled) alongside the existing LiteRT
backend, exposing the same keypoints, descriptors, dense descriptor grid, pooled heatmap, and
box-tracking interface. A box is drawn
only on evidence from the thing itself, strong evidence marked apart from weak, and nothing
is drawn otherwise. Matching keeps up with the camera's frames on the phone: a small part of
a frame, not the larger.

## Correctness

A model's outputs are measured against the model's own, as transformers computes it in
float32 on the weights it was made from. Everything above `CausalLm` is the same barz code
for every backend, so a difference there can only come from the forward pass.

- **A reference for each float source**: a conversion is judged against the weights it was
  made from; models are compared with each other by their perplexity on the texts. Where a
  model in float32 is more than a machine holds (Qwen4's 227 GB), transformers runs it one
  decoder layer at a time, each layer's weights widened and freed in turn.
- **The measures**: top-1 agreement; KL over the reference's top tokens; the perplexity
  ratio (1 for a faithful copy, above it worse, well below it another model); the absolute
  perplexities; and a prefilled cache against the decoded one, at cuts through every text.
- **Depth**: the references reach the context a conversation uses. An agent conversation of
  a dozen turns and more, with tool calls and results, tens of thousands of tokens long in
  the model's chat template, computed by transformers in float32 in chunks, is run as an
  agent runs it (its inputs prefilled, what the model writes decoded) and measured by depth
  (0–1k, 1–4k, 4–16k, 16k on), and at every tool call whether the model opens it and makes
  it as the reference does.
- **Every seam above the trait** is checked against Hugging Face's own component:
  tokenizer ids exact, chat templates string-exact, image preprocessing byte-exact.
- **Bounds are set from measurement and shown by planted faults to catch real breakage.** A
  measurement recorded in decisions.md names the commit and the command that reproduce it.
- **GPU tests prove they ran on the GPU**, and tests run on the devices barz targets.

Free-running generations are not compared, since they part at the first differing token and
hide where it came from.

## Platforms

- **macOS and Linux**: the libraries, the tests and the GPU on each (Metal on macOS; Vulkan
  through WebGPU for LiteRT and AMD ROCm for MLX on `x86_64-linux`).
- **iOS**: barz built for a device and the simulator as XCFrameworks an Xcode project links,
  Rust tests run on a phone and BarzCamera's event tests in the simulator. Keep phone data to what the
  tests read and package applications for the App Store (LiteRT's libraries as
  frameworks). What Nix can pin it pins; the machine's Xcode builds only what needs it, and
  a new Xcode is noticed as a change.
- **Android**: all of it Nix's; the libraries and tests built for a device and run on one,
  Kotlin over the C interface, and an application.

## Reproducibility and distribution

- Converting a model is a pure function of the checkpoint, the converter and the recipe: a
  Nix derivation, deterministic, every input a converter would decide for itself stated.
  Converted models come from the binary cache like any other build, never compressed.
- A gated checkpoint's token is a named provable credential, never a value in the flake.
- `main` is gated by provable on the Mac, and a commit lands only once it has passed on
  every system barz is checked on: `aarch64-darwin`, `x86_64-linux` and `aarch64-linux`. The
  other machines' passes reach the gate signed, through the binary cache, and the gate itself
  pushes what it admits.
- Every garbage-collection root is provable's.
- LiteRT, barz and the converted models are offered to other repositories through a channel,
  when one needs them.
