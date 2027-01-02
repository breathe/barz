{
  description = "barz: a small Rust runtime for on-device generative models, checked, built and gated by provable";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    # The repository is private, so it is fetched over SSH with the key each machine has.
    provable.url = "git+ssh://git@github.com/breathe/provable";
    provable.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      self,
      nixpkgs,
      provable,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      system = pkgs: pkgs.stdenv.hostPlatform.system;

      # cargo, rustc, clippy and rustfmt at the version provable gives every project, with the
      # standard libraries of the `targets` barz is compiled for beside the machine's own.
      rust = pkgs: targets: provable.lib.rust { inherit self pkgs targets; };
      litert = pkgs: pkgs.callPackage ./nix/litert { };
      # The Android NDK, where Google publishes one. It is under the Android SDK's licence,
      # which nixpkgs asks each user to accept before it builds anything of the SDK: accepted
      # here (by the repository's owner, 2026-12-19), in a package set of its own that nothing
      # but the NDK is taken from.
      androidSystems = [
        "aarch64-darwin"
        "x86_64-linux"
      ];
      androidNdk =
        pkgs:
        let
          accepted = import nixpkgs {
            system = system pkgs;
            config.android_sdk.accept_license = true;
            # The SDK's parts are unfree, and only they are built from this set.
            config.allowUnfree = true;
          };
          sdk = accepted.androidenv.composeAndroidPackages { includeNDK = true; };
        in
        "${sdk.ndk-bundle}/libexec/android-sdk/ndk-bundle";
      # barz for Android (arm64): LiteRT built with the NDK, and Rust with Android's
      # standard library.
      android =
        pkgs:
        nixpkgs.lib.optionalAttrs (builtins.elem (system pkgs) androidSystems) {
          litert-android = (litert pkgs).android {
            ndk = androidNdk pkgs;
            api = androidApi;
          };
          rust-android = rust pkgs [ "aarch64-linux-android" ];
        };
      # The oldest Android barz is built for: 9 (API 28). Google's accelerator is built for
      # 7 (API 24), so it is no older than this allows.
      androidApi = 28;
      # What builds barz for Android: that Rust, a compiler for build scripts (the host's),
      # and the NDK's compiler as the linker, and LiteRT for Android to link.
      androidShell =
        pkgs:
        let
          host = if pkgs.stdenv.hostPlatform.isDarwin then "darwin-x86_64" else "linux-x86_64";
          tools = "${androidNdk pkgs}/toolchains/llvm/prebuilt/${host}/bin";
        in
        pkgs.mkShell {
          packages = [ (android pkgs).rust-android ];
          LITERT_LIB_DIR = "${(android pkgs).litert-android}/lib";
          CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = "${tools}/aarch64-linux-android${toString androidApi}-clang";
          CC_aarch64_linux_android = "${tools}/aarch64-linux-android${toString androidApi}-clang";
          AR_aarch64_linux_android = "${tools}/llvm-ar";
        };
      # MLX runs on macOS (Metal, ./nix/mlx/default.nix) and x86_64-linux (AMD ROCm, ./nix/mlx/rocm.nix).
      hasMlx = pkgs: pkgs.stdenv.hostPlatform.isDarwin || system pkgs == "x86_64-linux";
      # MLX with its C interface, on a Mac: a second runtime under barz, being tried
      # (nix/mlx, crates/barz-mlx-sys).
      mlx = pkgs: pkgs.callPackage ./nix/mlx { };
      # The model converters, on the systems Google publishes their native wheels for.
      converterSystems = [
        "aarch64-darwin"
        "x86_64-linux"
      ];
      converters =
        pkgs:
        nixpkgs.lib.optionalAttrs (builtins.elem (system pkgs) converterSystems) rec {
          litert-torch = pkgs.callPackage ./models/converters/litert-torch { };
          # A tiny module converted by it, with torch's outputs: its end-to-end test.
          litert-torch-tiny = pkgs.callPackage ./models/converters/litert-torch/tiny {
            inherit litert-torch;
          };
          # Gemma 4 E2B, text and images, as a LiteRT-LM bundle (models/conversions/).
          gemma-4-e2b-it-litertlm = pkgs.callPackage ./models/conversions/gemma-4-e2b-it.nix {
            inherit litert-torch;
            gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
          };
          # LiftFeat, a local feature network, as a LiteRT model, with PyTorch's outputs and
          # the reference post-processing for two photographs (models/converters/liftfeat/).
          liftfeat-litert = pkgs.callPackage ./models/converters/liftfeat {
            inherit litert-torch;
            liftfeat-source = pkgs.callPackage ./models/sources/liftfeat.nix { };
          };
          # LiftFeat inference weights exported to safetensors (~4.3 MiB) for native macOS MLX
          # inference without requiring LiteRT.
          liftfeat-mlx = pkgs.callPackage ./models/converters/liftfeat/mlx.nix {
            inherit litert-torch;
            liftfeat-source = pkgs.callPackage ./models/sources/liftfeat.nix { };
          };
        };
      # What every shell carries: light, so the development shell, loaded before each command,
      # is quick to realise.
      shellEnv =
        pkgs:
        {
          # barz-litert-sys links against this LiteRT (its build.rs reads the variable).
          LITERT_LIB_DIR = "${litert pkgs}/lib";
        }
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isDarwin {
          # barz-mlx-sys links against this MLX (its build.rs reads the variable).
          MLX_LIB_DIR = "${mlx pkgs}/lib";
        }
        // pkgs.lib.optionalAttrs (system pkgs == "x86_64-linux") {
          # barz-mlx-sys links against MLX with AMD ROCm on x86_64-linux.
          MLX_LIB_DIR = "${self.packages.${system pkgs}.mlx-rocm}/lib";
        }
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          # Every binary finds libLiteRt (and on x86_64-linux, libmlxc) at run time.
          # (macOS: by its absolute install name.)
          RUSTFLAGS =
            "-C link-arg=-Wl,-rpath,${litert pkgs}/lib"
            + pkgs.lib.optionalString (system pkgs == "x86_64-linux")
              " -C link-arg=-Wl,-rpath,${self.packages.${system pkgs}.mlx-rocm}/lib";
        };

      # Test data light enough for the development shell too.
      lightTestEnv = pkgs: {
        # LiteRT's own small test models, read by the tests at run time.
        BARZ_LITERT_TESTDATA = (litert pkgs).testdata;
        # SentencePiece models and Google's encodings of the tokenizer's test inputs.
        BARZ_SPM_TESTDATA = pkgs.callPackage ./nix/testdata/spm.nix { };
      };

      # Test data made with the converters, or converted models: heavy to realise (the
      # converter environment is ~4 GB, a Gemma 4 bundle 2.8 GB), so no shell carries it:
      # each check is given what its tests read (testVariables). Tests that read it skip,
      # saying so, where it is not set; `provable run <check>` runs one with its data.
      testEnv =
        pkgs:
        pkgs.lib.optionalAttrs (converters pkgs ? litert-torch-tiny) {
          # A module litert-torch converted, with torch's outputs, read by barz-infer's tests.
          BARZ_CONVERTED_TESTDATA = (converters pkgs).litert-torch-tiny;
          # LiftFeat converted, with PyTorch's outputs and the reference's keypoints, matches
          # and followed boxes for two photographs, read by barz-track's tests.
          BARZ_SILERO_TESTDATA = pkgs.callPackage ./nix/testdata/silero.nix {
            inherit (converters pkgs) litert-torch;
            inherit (self.packages.${system pkgs}) silero-vad;
          };
          BARZ_LIFTFEAT_TESTDATA = (converters pkgs).liftfeat-litert;
          BARZ_LIFTFEAT_MLX = (converters pkgs).liftfeat-mlx;
          BARZ_DA2_SMALL = self.packages.${system pkgs}.da2-small;
          BARZ_DA2_REFERENCE = self.packages.${system pkgs}.da2-reference;
          # Gemma 4's tokenizer, and Hugging Face's encodings of the tokenizer's test inputs.
          BARZ_GEMMA4_TOKENIZER_TESTDATA = pkgs.callPackage ./nix/testdata/gemma4-tokenizer.nix {
            inherit (converters pkgs) litert-torch;
            gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
          };
          # Gemma 4 E2B converted to a LiteRT-LM bundle (model.litertlm), read by the tests.
          BARZ_GEMMA4_BUNDLE = (converters pkgs).gemma-4-e2b-it-litertlm;
          # Gemma 4's chat template rendering barz's test conversations, via transformers.
          BARZ_GEMMA4_CHAT_TESTDATA = pkgs.callPackage ./nix/testdata/gemma4-chat.nix {
            inherit (converters pkgs) litert-torch;
            gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
          };
          # Gemma 4 12B's chat template rendering barz's test conversations (strings + token
          # ids), via transformers; reads only the 3 small tokenizer/template files.
          BARZ_GEMMA4_12B_CHAT_TESTDATA = pkgs.callPackage ./nix/testdata/gemma4-12b-chat.nix {
            inherit (converters pkgs) litert-torch;
            gemma-4-12b-it-hf = pkgs.callPackage ./models/sources/gemma-4-12b-it.nix { };
          };
          # Gemma 4's next-token distributions over barz's reference texts, by transformers
          # on the original weights in float32: what barz's runs of it are measured against.
          BARZ_GEMMA4_REFERENCE_TESTDATA = pkgs.callPackage ./nix/testdata/gemma4-reference.nix {
            inherit (converters pkgs) litert-torch;
            gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
          };
          # The same over a long agent conversation, some 26,000 tokens of tool calls and
          # results: what barz is measured against at depth.
          BARZ_GEMMA4_LONG_REFERENCE_TESTDATA = pkgs.callPackage ./nix/testdata/gemma4-long-reference.nix {
            inherit (converters pkgs) litert-torch;
            gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
          };
          # Gemma 4's image input by transformers: test images, the processor's outputs and
          # prompts, the vision tower's outputs, and distributions over image prompts.
          BARZ_GEMMA4_VISION_REFERENCE_TESTDATA =
            pkgs.callPackage ./nix/testdata/gemma4-vision-reference.nix
              {
                inherit (converters pkgs) litert-torch;
                gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
              };
          # transformers as a live runtime (barz_gen::transformers): a Python that has torch
          # and transformers, the converter's, and Gemma 4's original weights for it to load.
          # Qwen4-35B-A3B's published LiteRT-LM bundle (model.litertlm, 29 GB), read by the
          # tests, and Hugging Face's encodings of the tokenizer's test inputs under its
          # vocabulary.
          BARZ_QWEN4_BUNDLE = pkgs.callPackage ./models/sources/qwen4-35b-a3b-litertlm-google.nix { };
          BARZ_QWEN4_TOKENIZER_TESTDATA = pkgs.callPackage ./nix/testdata/qwen4-tokenizer.nix {
            inherit (converters pkgs) litert-torch;
            qwen4-35b-a3b-hf = pkgs.callPackage ./models/sources/qwen4-35b-a3b.nix { };
          };
          # Qwen4's chat template (the bundle's) rendering barz's test conversations.
          BARZ_QWEN4_CHAT_TESTDATA = pkgs.callPackage ./nix/testdata/qwen4-chat.nix {
            inherit (converters pkgs) litert-torch;
          };
          BARZ_TRANSFORMERS_PYTHON = "${(converters pkgs).litert-torch}/bin/python3";
          BARZ_GEMMA4_HF = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
        }
        // pkgs.lib.optionalAttrs (hasMlx pkgs) {
          # Gemma 4 E2B rounded to 4 bits for MLX, read by the tests of barz on MLX.
          BARZ_GEMMA4_MLX = self.packages.${system pkgs}.gemma-4-e2b-it-mlx-4bit;
          # The same from the quantization-aware trained weights, exactly.
          BARZ_GEMMA4_MLX_QAT = self.packages.${system pkgs}.gemma-4-e2b-it-qat-mlx-4bit;
          # Those weights as Google publishes them, and transformers' distributions on them
          # in float32 over the reference texts: the reference a conversion of them is
          # measured against, as the published model's is for its own.
          BARZ_GEMMA4_QAT_HF = pkgs.callPackage ./models/sources/gemma-4-e2b-it-qat.nix { };
          BARZ_GEMMA4_QAT_REFERENCE_TESTDATA = pkgs.callPackage ./nix/testdata/gemma4-reference.nix {
            inherit (converters pkgs) litert-torch;
            gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it-qat.nix { };
          };
          # Gemma 4 12B (`gemma4_unified`): Google's published weights (22.3 GiB BF16), our
          # 8-bit MLX conversion (~12 GiB), and transformers' float32 distributions over the
          # reference texts.
          BARZ_GEMMA4_12B_HF = self.packages.${system pkgs}.gemma-4-12b-it-hf;
          BARZ_GEMMA4_12B_MLX_8BIT = self.packages.${system pkgs}.gemma-4-12b-it-mlx-8bit;
          BARZ_GEMMA4_12B_REFERENCE_TESTDATA = pkgs.callPackage ./nix/testdata/gemma4-12b-reference.nix {
            qwen4-transformers = pkgs.callPackage ./nix/testdata/qwen4-transformers.nix { };
            gemma-4-12b-it-hf = self.packages.${system pkgs}.gemma-4-12b-it-hf;
          };
          # Separate derivation for positions past 12B's 1,024 sliding window (~1,315 tokens).
          BARZ_GEMMA4_12B_SLIDING_REFERENCE_TESTDATA =
            pkgs.callPackage ./nix/testdata/gemma4-12b-sliding-reference.nix
              {
                qwen4-transformers = pkgs.callPackage ./nix/testdata/qwen4-transformers.nix { };
                gemma-4-12b-it-hf = self.packages.${system pkgs}.gemma-4-12b-it-hf;
              };
          # Gemma 4 12B (`gemma4_unified`) image embedder outputs and bidirectional-vision
          # decoder distributions (single-image, two-image, and 1,024 sliding-window straddle).
          BARZ_GEMMA4_12B_VISION_REFERENCE_TESTDATA =
            pkgs.callPackage ./nix/testdata/gemma4-12b-vision-reference.nix
              {
                qwen4-transformers = pkgs.callPackage ./nix/testdata/qwen4-transformers.nix { };
                gemma-4-12b-it-hf = self.packages.${system pkgs}.gemma-4-12b-it-hf;
              };
          # Gemma 4 12B (`gemma4_unified`) audio projection outputs, causal-audio decoder
          # distributions (including 1,024 straddle and mixed image+audio), and float32
          # greedy transcriptions over CC0 speech clips.
          BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA =
            self.packages.${system pkgs}.gemma4-12b-audio-reference;
          # Gemma 4 E2B audio mel features, per-layer Conformer intermediates, causal-audio
          # decoder distributions (including 512 straddle and mixed image+audio), greedy
          # transcriptions, and two-prompt no-speech probes.
          BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA =
            self.packages.${system pkgs}.gemma4-e2b-audio-reference;
          # Qwen4-35B-A3B as Alibaba publishes it (114 GB), read by barz on MLX, and
          # transformers' distributions on it in float32 over the reference texts, with the
          # residual streams after each layer for the first text's first tokens.
          BARZ_QWEN4_HF = self.packages.${system pkgs}.qwen4-35b-a3b-hf;
          BARZ_QWEN4_REFERENCE_TESTDATA = pkgs.callPackage ./nix/testdata/qwen4-reference.nix {
            qwen4-transformers = pkgs.callPackage ./nix/testdata/qwen4-transformers.nix { };
            qwen4-35b-a3b-hf = self.packages.${system pkgs}.qwen4-35b-a3b-hf;
          };
          # The same over the long agent conversation, past where Qwen4's indexer selects.
          BARZ_QWEN4_LONG_REFERENCE_TESTDATA = pkgs.callPackage ./nix/testdata/qwen4-long-reference.nix {
            inherit (converters pkgs) litert-torch;
            qwen4-transformers = pkgs.callPackage ./nix/testdata/qwen4-transformers.nix { };
            qwen4-35b-a3b-hf = self.packages.${system pkgs}.qwen4-35b-a3b-hf;
          };
          # The same with images in the texts, and each image's embeddings.
          BARZ_QWEN4_VISION_REFERENCE_TESTDATA = pkgs.callPackage ./nix/testdata/qwen4-vision-reference.nix {
            qwen4-transformers = pkgs.callPackage ./nix/testdata/qwen4-transformers.nix { };
            qwen4-35b-a3b-hf = self.packages.${system pkgs}.qwen4-35b-a3b-hf;
          };
        };

      # The test data each test binary reads, by the binary's name in `tests.<name>`: all its
      # check is given, so new data runs only the tests that read it again, and is fetched
      # only when they run. A binary that reads a variable not listed for it here fails
      # (BARZ_DATA_REQUIRED, below); a name that is no variable is an error of evaluation.
      testVariables =
        pkgs:
        let
          withMlx = pkgs.lib.optionals (hasMlx pkgs);
          reads =
            {
              "barz-gen.sentencepiece" = [ "BARZ_SPM_TESTDATA" ];
              "barz-infer.litert" = [ "BARZ_LITERT_TESTDATA" ];
              "barz-litert.simple_model" = [ "BARZ_LITERT_TESTDATA" ];
              "barz-litert-sys.smoke" = [ "BARZ_LITERT_TESTDATA" ];
            }
            // pkgs.lib.optionalAttrs (converters pkgs ? litert-torch-tiny) {
              "barz-agent.gemma4_agent" = [
                "BARZ_GEMMA4_BUNDLE"
                "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA"
              ];
              # The images are Gemma 4's.
              "barz-agent.qwen4_agent" = [
                "BARZ_QWEN4_BUNDLE"
                "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA"
              ];
              "barz-agent.gemma4_12b_mlx_agent" = withMlx [
                "BARZ_GEMMA4_12B_MLX_8BIT"
                "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA"
                "BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA"
              ];
              "barz-agent.qwen4_mlx_agent" = withMlx [
                "BARZ_QWEN4_HF"
                "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA"
              ];
              "barz-camera.session" = [
                "BARZ_GEMMA4_BUNDLE"
                "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA"
                "BARZ_LIFTFEAT_TESTDATA"
                "BARZ_QWEN4_BUNDLE"
              ];
              "barz-ffi.c" = [
                "BARZ_GEMMA4_BUNDLE"
                "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA"
                "BARZ_LIFTFEAT_TESTDATA"
                "BARZ_QWEN4_BUNDLE"
              ]
              ++ withMlx [
                "BARZ_GEMMA4_MLX_QAT"
                "BARZ_GEMMA4_12B_MLX_8BIT"
                "BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA"
                "BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA"
                "BARZ_QWEN4_HF"
              ];
              "barz-gen.gemma4" = [ "BARZ_GEMMA4_TOKENIZER_TESTDATA" ];
              "barz-gen.gemma4_agent" = [
                "BARZ_GEMMA4_BUNDLE"
                "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA"
              ];
              "barz-gen.gemma4_chat" = [
                "BARZ_GEMMA4_CHAT_TESTDATA"
                "BARZ_GEMMA4_12B_CHAT_TESTDATA"
              ];
              "barz-gen.gemma4_litert" = [
                "BARZ_GEMMA4_BUNDLE"
                "BARZ_GEMMA4_TOKENIZER_TESTDATA"
              ];
              "barz-gen.gemma4_litert_audio" = [
                "BARZ_GEMMA4_BUNDLE"
              ]
              ++ withMlx [
                "BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA"
              ];
              "barz-gen.gemma4_long" = [
                "BARZ_GEMMA4_BUNDLE"
                "BARZ_GEMMA4_LONG_REFERENCE_TESTDATA"
              ]
              ++ withMlx [
                "BARZ_GEMMA4_HF"
                "BARZ_GEMMA4_MLX"
                "BARZ_GEMMA4_MLX_QAT"
              ];
              "barz-gen.gemma4_mlx" = withMlx [
                "BARZ_GEMMA4_HF"
                "BARZ_GEMMA4_MLX"
                "BARZ_GEMMA4_MLX_QAT"
                "BARZ_GEMMA4_QAT_HF"
                "BARZ_GEMMA4_QAT_REFERENCE_TESTDATA"
                "BARZ_GEMMA4_REFERENCE_TESTDATA"
              ];
              # Gate runs 8-bit only (~15.2 GiB peak); whole-model float32 (~48 GiB) is #[ignore]
              # and run by hand with BARZ_GEMMA4_12B_HF.
              "barz-gen.gemma4_12b_mlx" = withMlx [
                "BARZ_GEMMA4_12B_MLX_8BIT"
                "BARZ_GEMMA4_12B_REFERENCE_TESTDATA"
                "BARZ_GEMMA4_12B_SLIDING_REFERENCE_TESTDATA"
              ];
              "barz-gen.gemma4_12b_vision" = withMlx [
                "BARZ_GEMMA4_12B_MLX_8BIT"
                "BARZ_GEMMA4_12B_VISION_REFERENCE_TESTDATA"
              ];
              "barz-gen.gemma4_12b_audio" = withMlx [
                "BARZ_GEMMA4_12B_MLX_8BIT"
                "BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA"
              ];
              "barz-gen.gemma4_e2b_mel_reference" = withMlx [
                "BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA"
              ];
              "barz-gen.gemma4_e2b_audio" = withMlx [
                "BARZ_GEMMA4_HF"
                "BARZ_GEMMA4_MLX"
                "BARZ_GEMMA4_MLX_QAT"
                "BARZ_GEMMA4_E2B_AUDIO_REFERENCE_TESTDATA"
              ];
              "barz-gen.gemma4_reference" = [
                "BARZ_GEMMA4_BUNDLE"
                "BARZ_GEMMA4_REFERENCE_TESTDATA"
              ];
              "barz-gen.gemma4_transformers" = [
                "BARZ_GEMMA4_BUNDLE"
                "BARZ_GEMMA4_HF"
                "BARZ_GEMMA4_REFERENCE_TESTDATA"
                "BARZ_TRANSFORMERS_PYTHON"
              ];
              "barz-gen.gemma4_vision" = [ "BARZ_GEMMA4_BUNDLE" ];
              "barz-gen.gemma4_vision_reference" = [
                "BARZ_GEMMA4_BUNDLE"
                "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA"
              ]
              ++ withMlx [
                "BARZ_GEMMA4_HF"
                "BARZ_GEMMA4_MLX"
                "BARZ_GEMMA4_MLX_QAT"
              ];
              "barz-gen.qwen4" = [ "BARZ_QWEN4_TOKENIZER_TESTDATA" ];
              "barz-gen.qwen4_chat" = [ "BARZ_QWEN4_CHAT_TESTDATA" ];
              "barz-gen.qwen4_mlx" = withMlx [
                "BARZ_QWEN4_HF"
                "BARZ_QWEN4_REFERENCE_TESTDATA"
              ];
              "barz-gen.qwen4_long" = withMlx [
                "BARZ_QWEN4_HF"
                "BARZ_QWEN4_LONG_REFERENCE_TESTDATA"
              ];
              "barz-gen.qwen4_mlx_vision" = withMlx [
                "BARZ_QWEN4_HF"
                "BARZ_QWEN4_VISION_REFERENCE_TESTDATA"
              ];
              "barz-gen.qwen4_litert" = [
                "BARZ_QWEN4_BUNDLE"
                "BARZ_QWEN4_TOKENIZER_TESTDATA"
              ];
              "barz-gen.qwen4_reference" = withMlx [
                "BARZ_QWEN4_BUNDLE"
                "BARZ_QWEN4_REFERENCE_TESTDATA"
              ];
              "barz-gen.qwen4_litert_long" = withMlx [
                "BARZ_QWEN4_BUNDLE"
                "BARZ_QWEN4_LONG_REFERENCE_TESTDATA"
              ];
              # The images are Gemma 4's here too.
              "barz-gen.qwen4_vision" = [
                "BARZ_QWEN4_BUNDLE"
                "BARZ_GEMMA4_VISION_REFERENCE_TESTDATA"
              ];
              "barz-infer.converted" = [ "BARZ_CONVERTED_TESTDATA" ];
              "barz-litertlm.gemma4_bundle" = [
                "BARZ_GEMMA4_BUNDLE"
                "BARZ_GEMMA4_TOKENIZER_TESTDATA"
              ];
              "barz-vad.stream" = [ "BARZ_SILERO_TESTDATA" ];
              "barz-track" = [ "BARZ_LIFTFEAT_TESTDATA" ];
              "barz-track.liftfeat" = [ "BARZ_LIFTFEAT_TESTDATA" ];
              "barz-track.liftfeat_mlx" = pkgs.lib.optionals pkgs.stdenv.hostPlatform.isDarwin [
                "BARZ_LIFTFEAT_MLX"
                "BARZ_LIFTFEAT_TESTDATA"
              ];
              "barz-track.da2" = withMlx [
                "BARZ_DA2_SMALL"
                "BARZ_DA2_REFERENCE"
              ];
            };
        in
        builtins.mapAttrs (_: names: {
          env = pkgs.lib.getAttrs names (lightTestEnv pkgs // testEnv pkgs);
        }) reads;

      # What the checks run with: the toolchain, and no test data (testVariables). The provable
      # command is not in it, so a new provable makes every check run again only when it brings
      # a new Rust.
      toolchain =
        pkgs:
        pkgs.mkShell (
          shellEnv pkgs
          // {
            # A test that finds a data variable unset fails and does not skip
            # (barz_testing::absent), so a check cannot pass having tested nothing. Here, for
            # every test alike, and not among the variables given to each: a provable too old
            # to read those gives none, and the tests then fail and do not skip.
            BARZ_DATA_REQUIRED = "1";
            packages = [
              (rust pkgs [ ])
              pkgs.cargo-nextest
              # For LiteRT built for iOS with Xcode's compiler (nix/litert/build-ios.sh).
              pkgs.cmake
              pkgs.ninja
            ];
          }
        );

      # Only what the crates read, so editing docs or Nix files builds nothing.
      cargoFiles = nixpkgs.lib.fileset.unions [
        ./Cargo.toml
        ./Cargo.lock
        ./rustfmt.toml
        ./.config/nextest.toml
        ./crates
        ./apps/camera/core
        ./apps/mirror/core
      ];
      cargoSrc = nixpkgs.lib.fileset.toSource {
        root = ./.;
        fileset = cargoFiles;
      };

      # Cargo's configuration for the vendored dependencies, for a check with no network.
      cargoSources =
        pkgs:
        let
          vendor = pkgs.rustPlatform.importCargoLock { lockFile = ./Cargo.lock; };
        in
        pkgs.runCommand "barz-cargo-sources.toml" { } ''
          sed 's|directory = "cargo-vendor-dir"|directory = "${vendor}"|' ${vendor}/.cargo/config.toml > $out
        '';

      # What barz for iOS is built from: the crates, the applications with their Swift, and
      # the scripts that build and run them.
      iosSrc = nixpkgs.lib.fileset.toSource {
        root = ./.;
        fileset = nixpkgs.lib.fileset.unions [
          ./Cargo.toml
          ./Cargo.lock
          ./rustfmt.toml
          ./crates
          # Not the Mac applications: an edit to one builds nothing for iOS.
          (nixpkgs.lib.fileset.difference ./apps ./apps/macos)
          ./scripts/ios
          ./nix/litert/build-ios.sh
        ];
      };
      # What Nix pins of an iOS build, by name, for a check that has no Nix to ask
      # (scripts/ios/build.sh --pinned).
      iosPinned =
        pkgs:
        pkgs.linkFarm "barz-ios-pinned" {
          rust = self.packages.${system pkgs}.rust-ios;
          litert-source = (litert pkgs).iosSource;
          accelerator-iphoneos = (litert pkgs).sources.iosAccelerators.iphoneos;
          accelerator-iphonesimulator = (litert pkgs).sources.iosAccelerators.iphonesimulator;
          inherit (pkgs) xcodegen cmake ninja;
        };
      # Standalone std-only host developer tool (`tools/barz-dev`), kept out of the Cargo
      # workspace so tool edits do not invalidate `cargoSrc` or `iosSrc`. Builds solely from
      # its own source plus `rustfmt.toml`, verifying rustfmt, clippy, and unit tests.
      barzDevSrc = nixpkgs.lib.fileset.toSource {
        root = ./.;
        fileset = nixpkgs.lib.fileset.unions [
          ./rustfmt.toml
          ./tools/barz-dev
        ];
      };
      barzDev =
        pkgs:
        pkgs.runCommandCC "barz-dev"
          {
            nativeBuildInputs = [ (rust pkgs [ ]) ];
          }
          ''
            cp -R ${barzDevSrc}/. work
            chmod -R u+w work
            export HOME="$PWD/.home"
            mkdir -p "$HOME"
            cd work/tools/barz-dev
            rustfmt --config-path ../../rustfmt.toml --check src/*.rs
            cargo clippy --offline --all-targets -- -D warnings
            cargo test --offline
            cargo build --offline --release
            mkdir -p "$out/bin"
            cp target/release/barz-dev "$out/bin/barz-dev"
          '';
      # The test data a phone can use: all of it but transformers, the original weights and
      # the model too large for one.
      iosTestData =
        pkgs:
        builtins.removeAttrs (lightTestEnv pkgs // testEnv pkgs) [
          "BARZ_DA2_SMALL"
          "BARZ_DA2_REFERENCE"
          "BARZ_TRANSFORMERS_PYTHON"
          "BARZ_GEMMA4_HF"
          "BARZ_GEMMA4_MLX"
          "BARZ_GEMMA4_MLX_QAT"
          "BARZ_GEMMA4_QAT_HF"
          "BARZ_GEMMA4_QAT_REFERENCE_TESTDATA"
          "BARZ_GEMMA4_12B_HF"
          "BARZ_GEMMA4_12B_MLX_8BIT"
          "BARZ_GEMMA4_12B_REFERENCE_TESTDATA"
          "BARZ_GEMMA4_12B_SLIDING_REFERENCE_TESTDATA"
          "BARZ_GEMMA4_12B_AUDIO_REFERENCE_TESTDATA"
          # 29 GB, and a model no phone runs.
          "BARZ_QWEN4_BUNDLE"
        ];
    in
    {
      packages = forSystems (
        pkgs:
        {
          silero-vad = pkgs.callPackage ./models/sources/silero-vad.nix { };
          litert = litert pkgs;
          barz-dev = barzDev pkgs;
        }
        // pkgs.lib.optionalAttrs (system pkgs == "x86_64-linux") {
          rocm-therock = pkgs.callPackage ./nix/rocm { };
          mlx-rocm = pkgs.callPackage ./nix/mlx/rocm.nix {
            inherit (self.packages.${system pkgs}) rocm-therock;
          };
        }
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isDarwin {
          mlx = mlx pkgs;
          # Rust with iOS's standard libraries, device and simulator, for barz built for iOS
          # (scripts/ios).
          rust-ios = rust pkgs [
            "aarch64-apple-ios"
            "aarch64-apple-ios-sim"
          ];
        }
        // pkgs.lib.optionalAttrs (hasMlx pkgs) {
          # Gemma 4 E2B's text model rounded to 4 bits as MLX holds it, for barz on MLX.
          gemma-4-e2b-it-mlx-4bit = pkgs.callPackage ./models/conversions/gemma-4-e2b-it-mlx.nix {
            name = "gemma-4-e2b-it-mlx-4bit";
            source = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
          };
          # Google's quantization-aware trained weights as MLX's 4 bits, nothing lost: what
          # `mlx-lm` makes of them in the groups of 32 they were trained for, every matrix
          # written again exactly from them.
          gemma-4-e2b-it-qat-mlx-4bit =
            let
              source = pkgs.callPackage ./models/sources/gemma-4-e2b-it-qat.nix { };
            in
            pkgs.callPackage ./models/conversions/gemma-4-e2b-it-qat-mlx.nix {
              inherit source;
              rounded = pkgs.callPackage ./models/conversions/gemma-4-e2b-it-mlx.nix {
                name = "gemma-4-e2b-it-qat-mlx-4bit-rounded";
                inherit source;
                groupSize = 32;
              };
            };
          # Gemma 4 12B (`gemma4_unified`) quantized to 8 bits (groups of 64) for barz on MLX,
          # keeping the 10 vision embedder/projection tensors and the 1 audio projection
          # tensor (`model.embed_audio.embedding_projection.weight`, 4.9 MB) in bfloat16.
          gemma-4-12b-it-mlx-8bit = pkgs.callPackage ./models/conversions/gemma-4-12b-it-mlx.nix {
            name = "gemma-4-12b-it-mlx-8bit";
            source = pkgs.callPackage ./models/sources/gemma-4-12b-it.nix { };
          };
          # Gemma 4 12B (`gemma4_unified`) audio test clips (CC0 speech + synthetic boundaries)
          # and float32 transformers 5.27.1 audio reference.
          gemma4-12b-audio-clips = pkgs.callPackage ./nix/testdata/gemma4-12b-audio-clips.nix { };
          gemma4-12b-audio-reference = pkgs.callPackage ./nix/testdata/gemma4-12b-audio-reference.nix {
            qwen4-transformers = pkgs.callPackage ./nix/testdata/qwen4-transformers.nix { };
            gemma-4-12b-it-hf = self.packages.${system pkgs}.gemma-4-12b-it-hf;
          };
          # Gemma 4 E2B audio test clips (12B clips + E2B boundaries + 4 no-speech clips)
          # and float32 transformers 5.27.1 audio reference.
          gemma4-e2b-audio-clips = pkgs.callPackage ./nix/testdata/gemma4-e2b-audio-clips.nix {
            inherit (self.packages.${system pkgs}) gemma4-12b-audio-clips;
          };
          gemma4-e2b-audio-reference = pkgs.callPackage ./nix/testdata/gemma4-e2b-audio-reference.nix {
            qwen4-transformers = pkgs.callPackage ./nix/testdata/qwen4-transformers.nix { };
            gemma-4-e2b-it-hf = self.packages.${system pkgs}.gemma-4-e2b-it-hf;
            inherit (self.packages.${system pkgs}) gemma4-e2b-audio-clips;
          };
        }
        // {
          # The flatc LiteRT is built with, which also generates barz's FlatBuffers readers.
          flatc = (litert pkgs).flatc;
          # Gemma 4 E2B as Google publishes it, every file pinned (models/sources/).
          gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
          # The same, quantization-aware trained for 4 bits, its weights in 16-bit floats.
          gemma-4-e2b-it-qat-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it-qat.nix { };
          # Gemma 4 E2B as Google publishes it for LiteRT-LM, quantization-aware trained, to
          # measure beside barz's own conversion.
          gemma-4-e2b-it-litertlm-google =
            pkgs.callPackage ./models/sources/gemma-4-e2b-it-litertlm-google.nix
              { };
          # Gemma 4 12B (`gemma4_unified`) as Google publishes it (22.3 GiB BF16, Apache 2.0).
          gemma-4-12b-it-hf = pkgs.callPackage ./models/sources/gemma-4-12b-it.nix { };
          # Qwen4-35B-A3B as Alibaba publishes it: its weights (114 GB), tokenizer and settings.
          qwen4-35b-a3b-hf = pkgs.callPackage ./models/sources/qwen4-35b-a3b.nix { };
          # Qwen4-35B-A3B as published for LiteRT-LM: the second family, on a laptop.
          qwen4-35b-a3b-litertlm-google =
            pkgs.callPackage ./models/sources/qwen4-35b-a3b-litertlm-google.nix
              { };
          da2-small = pkgs.callPackage ./models/sources/da2-small.nix { };
          da2-reference = pkgs.callPackage ./nix/testdata/da2-reference.nix {
            da2-small = self.packages.${system pkgs}.da2-small;
          };
          # DINOv3 ViT-S/16 (gated on Hugging Face, Meta DINOv3 License): requireFile source
          # and float32 transformers reference, kept strictly in packages (never in
          # provable.builds, testEnv, devShells, or any gate target).
          dinov3-vits16 = pkgs.callPackage ./models/sources/dinov3-vits16.nix { };
          dinov3-vits16-reference = pkgs.callPackage ./nix/testdata/dinov3-reference.nix {
            qwen4-transformers = pkgs.callPackage ./nix/testdata/qwen4-transformers.nix { };
            dinov3-vits16 = self.packages.${system pkgs}.dinov3-vits16;
          };
        }
        // converters pkgs
        // android pkgs
      );

      devShells = forSystems (
        pkgs:
        nixpkgs.lib.optionalAttrs (android pkgs != { }) { android = androidShell pkgs; }
        // {
          checks = toolchain pkgs;
          # The toolchain, plus provable to run the checks and rust-analyzer for editors.
          default = pkgs.mkShell (
            shellEnv pkgs
            // lightTestEnv pkgs
            // {
              inputsFrom = [ (toolchain pkgs) ];
              packages = [
                provable.packages.${system pkgs}.provable
                pkgs.rust-analyzer
                # macOS: /usr/bin/git is an xcrun shim, which the shell's Apple SDK settings break.
                pkgs.git
              ];
            }
          );
        }
      );

      # `fmt`, `clippy`, `compile`, and `tests.<binary>` for each test binary.
      # The GPU tests (every test named `*gpu*`) are a family of their own, `tests-gpu`, the
      # only checks given the machine's GPU: on Linux a confined check's /dev otherwise holds
      # no render device, and Vulkan finds only a software one, too small for Gemma 4.
      # On macOS, the three whole-model Qwen4 float32 tests are split into `tests-float32`
      # (`on.every` weekly, outside the `main` gate; docs/decisions.md), with `float32-split`
      # checking the partition in the gate so a misspelt or renamed test fails immediately.
      provable.checks = forSystems (
        pkgs:
        let
          isDarwin = pkgs.stdenv.hostPlatform.isDarwin;
          # What the tests read from the tree when they run: only what nextest needs. They
          # take their data from the store, by the BARZ_* variables each is given (`members`),
          # or embed it when compiled; so an edit that leaves a test's binary as it was
          # runs it again for nothing, and a test that reads more fails here.
          testData = nixpkgs.lib.fileset.toSource {
            root = ./.;
            fileset = ./.config/nextest.toml;
          };
          # Exact `(binary, test)` pairs moved from `tests-gpu` to `tests-float32` on macOS.
          # This check lists each binary with its own metadata from
          # `provable.lib.cargo`, where `binary_id(...)` errors on every other binary, so the
          # filter matches by exact unique `test(=...)` name and `float32-split` verifies both
          # `binary_id` and `test` across the compiled workspace.
          float32Tests = [
            {
              binary = "barz-gen::qwen4_long";
              test = "a_long_conversation_in_float32_on_the_gpu_follows_the_reference";
            }
            {
              binary = "barz-gen::qwen4_mlx";
              test = "qwen4_next_token_distributions_in_float32_on_the_gpu_are_the_references";
            }
            {
              binary = "barz-gen::qwen4_mlx_vision";
              test = "distributions_with_images_in_float32_on_the_gpu_are_the_references";
            }
          ];
          float32Filter = pkgs.lib.concatMapStringsSep " | " (t: "test(=${t.test})") float32Tests;
          gpuFilter = if isDarwin then "test(/gpu/) & not (${float32Filter})" else "test(/gpu/)";
          defaultFilter =
            if isDarwin then "not ((${float32Filter}) | (${gpuFilter}))" else "not ((test(/gpu/)))";
          checks = provable.lib.cargo {
            inherit pkgs;
            src = cargoSrc;
            shell = self.devShells.${system pkgs}.checks;
            data = testData;
            members = testVariables pkgs;
            # Given the GPU, and saying so: with BARZ_GPU_REQUIRED a GPU test that finds no
            # device, or whose delegate chose a software renderer, fails (barz-testing).
            apart = {
              gpu = {
                filter = gpuFilter;
                gpu =
                  if isDarwin then
                    [ "metal" ]
                  else if hasMlx pkgs then
                    [
                      "vulkan"
                      "rocm"
                    ]
                  else
                    [ "vulkan" ];
                env.BARZ_GPU_REQUIRED = "1";
              };
            }
            // pkgs.lib.optionalAttrs isDarwin {
              float32 = {
                filter = float32Filter;
                gpu = [ "metal" ];
                env.BARZ_GPU_REQUIRED = "1";
              };
            };
          };
          float32SplitScript =
            let
              jq = "${pkgs.jq}/bin/jq";
              core = "${pkgs.coreutils}/bin";
              diff = "${pkgs.diffutils}/bin/diff";
              expectedTests = pkgs.lib.concatMapStringsSep "\n" (t: "${t.binary}::${t.test}") float32Tests;
              expectedMembers = pkgs.lib.concatMapStringsSep "\n" (
                t: builtins.replaceStrings [ "::" "/" ] [ "." "-" ] t.binary
              ) float32Tests;
            in
            pkgs.writeShellScript "barz-float32-split" ''
              set -euo pipefail
              # nextest needs a workspace marker even with supplied metadata.
              # Keep unrelated workspace membership out of every test's inputs.
              [ -e Cargo.toml ] || : > Cargo.toml
              default_filter=${pkgs.lib.escapeShellArg defaultFilter}
              gpu_filter=${pkgs.lib.escapeShellArg gpuFilter}
              f32_filter=${pkgs.lib.escapeShellArg float32Filter}

              printf '%s\n' ${pkgs.lib.escapeShellArg expectedTests} | ${core}/sort > "$TMPDIR/expected_f32"
              printf '%s\n' ${pkgs.lib.escapeShellArg expectedMembers} | ${core}/sort -u > "$TMPDIR/expected_f32_members"

              : > "$TMPDIR/all"
              : > "$TMPDIR/fam_tests"
              : > "$TMPDIR/fam_gpu"
              : > "$TMPDIR/fam_f32"

              matched_from_json() {
                ${jq} -r '."rust-suites" | to_entries[] | .key as $b
                  | .value.testcases | to_entries[]
                  | select((.value.ignored | not) and ((.value."filter-match".status // "matches") == "matches"))
                  | "\($b)::\(.key)"'
              }

              all_from_json() {
                ${jq} -r '."rust-suites" | to_entries[] | .key as $b
                  | .value.testcases | to_entries[]
                  | select(.value.ignored | not)
                  | "\($b)::\(.key)"'
              }

              for item in "$COMPILED/items"/*; do
                [ -d "$item" ] || continue
                member=$(${core}/basename "$item")
                package=$(${jq} -r '."rust-binaries"[]."package-id"' "$item/binaries.json")
                folder=$(${jq} -r --arg p "$package" '.workspace_root as $root | .packages[]
                  | select(.id == $p) | .manifest_path | ltrimstr($root + "/") | rtrimstr("Cargo.toml")' \
                  "$item/cargo.json")
                ${core}/mkdir -p "./$folder"

                list_json() {
                  cargo nextest list --binaries-metadata "$item/binaries.json" \
                    --cargo-metadata "$item/cargo.json" --target-dir-remap "$item/target" \
                    --workspace-remap "$PWD" --message-format json -E "$1"
                }

                list_json "$default_filter" > "$TMPDIR/out_tests.json"
                list_json "$gpu_filter" > "$TMPDIR/out_gpu.json"
                list_json "$f32_filter" > "$TMPDIR/out_f32.json"

                all_from_json < "$TMPDIR/out_tests.json" >> "$TMPDIR/all"
                matched_from_json < "$TMPDIR/out_tests.json" > "$TMPDIR/m_tests"
                matched_from_json < "$TMPDIR/out_gpu.json" > "$TMPDIR/m_gpu"
                matched_from_json < "$TMPDIR/out_f32.json" > "$TMPDIR/m_f32"

                ${core}/cat "$TMPDIR/m_tests" >> "$TMPDIR/fam_tests"
                ${core}/cat "$TMPDIR/m_gpu" >> "$TMPDIR/fam_gpu"
                ${core}/cat "$TMPDIR/m_f32" >> "$TMPDIR/fam_f32"

                for pair in "tests:m_tests" "tests-gpu:m_gpu" "tests-float32:m_f32"; do
                  fam="''${pair%%:*}"
                  file="$TMPDIR/''${pair#*:}"
                  if [ -s "$file" ]; then
                    if [ ! -e "$COMPILED/$fam/$member" ]; then
                      echo "float32-split: $member has tests in $fam but is missing from $COMPILED/$fam" >&2
                      exit 1
                    fi
                  else
                    if [ -e "$COMPILED/$fam/$member" ]; then
                      echo "float32-split: $member has no tests in $fam but is present in $COMPILED/$fam" >&2
                      exit 1
                    fi
                  fi
                done
              done

              for f in all fam_tests fam_gpu fam_f32; do
                ${core}/sort "$TMPDIR/$f" > "$TMPDIR/$f.sorted"
                ${core}/mv "$TMPDIR/$f.sorted" "$TMPDIR/$f"
              done

              if ! ${diff} -u "$TMPDIR/expected_f32" "$TMPDIR/fam_f32" >&2; then
                echo "float32-split: tests-float32 does not match declared float32Tests (misspelt or renamed test?)" >&2
                exit 1
              fi

              if [ ! -d "$COMPILED/tests-float32" ]; then
                echo "float32-split: $COMPILED/tests-float32 directory is missing" >&2
                exit 1
              fi
              (cd "$COMPILED/tests-float32" && ${core}/ls -1) | ${core}/sort > "$TMPDIR/actual_f32_members"
              if ! ${diff} -u "$TMPDIR/expected_f32_members" "$TMPDIR/actual_f32_members" >&2; then
                echo "float32-split: tests-float32 member binaries do not match expected float32Tests" >&2
                exit 1
              fi

              check_disjoint() {
                local a="$1" b="$2"
                local overlap
                overlap=$(${core}/comm -12 "$TMPDIR/fam_$a" "$TMPDIR/fam_$b")
                if [ -n "$overlap" ]; then
                  echo "float32-split: overlap between $a and $b:" >&2
                  printf '%s\n' "$overlap" >&2
                  exit 1
                fi
              }
              check_disjoint tests gpu
              check_disjoint tests f32
              check_disjoint gpu f32

              ${core}/sort -u "$TMPDIR/fam_tests" "$TMPDIR/fam_gpu" "$TMPDIR/fam_f32" > "$TMPDIR/union"
              if ! ${diff} -u "$TMPDIR/all" "$TMPDIR/union" >&2; then
                echo "float32-split: union of tests, tests-gpu and tests-float32 differs from all non-ignored tests" >&2
                exit 1
              fi

              printf 'float32-split ok: tests=%d tests-gpu=%d tests-float32=%d total=%d\n' \
                "$(${core}/wc -l < "$TMPDIR/fam_tests")" \
                "$(${core}/wc -l < "$TMPDIR/fam_gpu")" \
                "$(${core}/wc -l < "$TMPDIR/fam_f32")" \
                "$(${core}/wc -l < "$TMPDIR/all")"
            '';
        in
        checks
        // {
          # One at a time on the machine, whichever binary: nextest's rule (.config/nextest.toml)
          # holds within one binary only, and with two of these at once macOS stopped a
          # command buffer of the other's as too slow (a GPU timeout, loading Gemma 4 in
          # float32 on MLX).
          tests-gpu = checks.tests-gpu // { exclusive = [ "gpu" ]; };
          # Host developer tool (`tools/barz-dev`): its Nix derivation checks rustfmt, clippy
          # and unit tests before installing the binary.
          barz-dev = {
            command = [
              "${barzDev pkgs}/bin/barz-dev"
              "--version"
            ];
            inputs = barzDevSrc;
            timeout = 300;
          };
        }
        // pkgs.lib.optionalAttrs isDarwin {
          # The three whole-model Qwen4 float32 GPU tests run on a weekly schedule (`on.every`)
          # and before MLX/float32 landings, outside the `main` gate (docs/decisions.md).
          tests-float32 = checks.tests-float32 // {
            exclusive = [ "gpu" ];
            on.every = 7 * 86400;
            needs = [ "float32-split" ];
          };
          # Proves the `tests` / `tests-gpu` / `tests-float32` split on the compiled test
          # binaries so a misspelt or renamed test fails in the gate instead of disappearing.
          float32-split = {
            shell = self.devShells.${system pkgs}.checks;
            inputs = testData;
            consumes.COMPILED = "compile";
            command = [ float32SplitScript ];
            timeout = 300;
          };
        }
        # barz for Android (arm64), built: the libraries an app links and every test binary,
        # with the NDK and LiteRT for Android, all of them Nix's. A commit that breaks the
        # build does not land. Nothing runs: there is no device to run it on yet.
        // pkgs.lib.optionalAttrs (android pkgs != { }) {
          android-build =
            let
              crates = cargoSources pkgs;
            in
            {
              shell = self.devShells.${system pkgs}.android;
              command = [
                (pkgs.writeShellScript "barz-android-build" ''
                  set -euo pipefail
                  cargo=(--config ${crates} --offline --target aarch64-linux-android)
                  cargo build --release "''${cargo[@]}" -p barz-ffi -p barz-camera
                  cargo test --no-run --release "''${cargo[@]}" --workspace
                '')
              ];
              inputs = cargoSrc;
              cache = [ "CARGO_TARGET_DIR" ];
              cacheSlot = "android";
              timeout = 3600;
            };
        }
        # Qwen4's conversations under each history, written down on the GPU by one check and
        # scored by another from what the first wrote: about half an hour, then a moment. Run
        # when named: `provable prove history-score` records only if what the recording is made
        # from changed. The scorer and the tests are no part of that.
        // pkgs.lib.optionalAttrs (pkgs.stdenv.hostPlatform.isDarwin && converters pkgs ? litert-torch-tiny) (
          let
            crates = cargoSources pkgs;
            history =
              script: more:
              {
                shell = self.devShells.${system pkgs}.checks;
                command = [
                  (pkgs.writeShellScript "barz-history" ''
                    set -euo pipefail
                    example() {
                      cargo build --release --config ${crates} --offline -p barz-agent --example "$1"
                    }
                    ${script}
                  '')
                ];
                cache = [ "CARGO_TARGET_DIR" ];
                on.named = true;
              }
              // more;
          in
          {
            history-recording =
              history
                ''
                  example history_bench
                  record() {
                    "$CARGO_TARGET_DIR/release/examples/history_bench" "$BARZ_QWEN4_HF" "$OUT/$1.jsonl" 4 "$2" \
                      everything,drop-65,note
                  }
                  export BARZ_LEAK_TESTS=1
                  record plain 8192
                  BARZ_THINKING=256 record think 8448
                ''
                {
                  inputs = nixpkgs.lib.fileset.toSource {
                    root = ./.;
                    fileset = nixpkgs.lib.fileset.difference cargoFiles (
                      nixpkgs.lib.fileset.unions [
                        ./crates/barz-agent/examples/history_score
                        ./crates/barz-agent/tests
                      ]
                    );
                  };
                  env.BARZ_QWEN4_HF = (testEnv pkgs).BARZ_QWEN4_HF;
                  gpu = true;
                  exclusive = [ "gpu" ];
                  outputs = "OUT";
                  timeout = 7200;
                };
            history-score =
              history
                ''
                  example history_score
                  "$CARGO_TARGET_DIR/release/examples/history_score" "$RECORDING"/*.jsonl | tee "$TABLES/history.md"
                ''
                {
                  inputs = cargoSrc;
                  consumes.RECORDING = "history-recording";
                  outputs = "TABLES";
                  timeout = 3600;
                };
          }
        )
        # barz for iOS, on the Mac. Host checks: Xcode's compiler, linker and SDKs are the
        # machine's, and so is the phone.
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isDarwin {
          # The machine's Xcode is that of the committed file, which `ios-build` reads: a new
          # Xcode fails this until `provable update xcode` writes it there, and barz is then
          # built with it before a commit lands. It asks each time.
          xcode = provable.lib.xcode {
            inherit pkgs;
            root = ./.;
            file = "scripts/ios/xcode";
          };
          # Everything of barz that is built for iOS, built: the libraries for a device and
          # the simulator as XCFrameworks, the camera app from them (unsigned), and every
          # test binary for a device. A commit that breaks any of it does not land.
          ios-build = {
            host = true;
            command = [
              "/bin/bash"
              "scripts/ios/build.sh"
              "--pinned"
              (iosPinned pkgs)
              "check"
            ];
            inputs = iosSrc;
            needs = [ "xcode" ];
            cache = [ "BARZ_IOS_OUT" ];
            timeout = 3600;
          };
          # Zero-model BarzCamera synthetic-event and label-layout checks on a fresh
          # ephemeral iOS Simulator (isolated CoreSimulator --set under BARZ_IOS_OUT/sim-sets,
          # deleted once verified empty or retained with a warning on uncertain cleanup).
          ios-sim-tests = {
            host = true;
            command = [
              "/bin/bash"
              "scripts/ios/sim-tests.sh"
              "--pinned"
              (iosPinned pkgs)
            ];
            inputs = iosSrc;
            cache = [ "BARZ_IOS_OUT" ];
            cacheSlot = "ios-build";
            needs = [ "ios-build" ];
            timeout = 1800;
          };
          # The tests themselves, on the attached iPhone (~/.barz/device): run when named
          # (`provable prove ios-tests`), since it needs the phone attached and unlocked,
          # and "not now" without it. One at a time on a machine: there is one phone.
          ios-tests = {
            host = true;
            command = [
              "${barzDev pkgs}/bin/barz-dev"
              "ios"
              "device-tests"
              "--pinned"
              (iosPinned pkgs)
              "--build"
            ]
            ++ pkgs.lib.concatLists (
              pkgs.lib.mapAttrsToList (variable: folder: [
                "--data"
                variable
                folder
              ]) (iosTestData pkgs)
            );
            inputs = iosSrc;
            cache = [ "BARZ_IOS_OUT" ];
            cacheSlot = "ios-build";
            needs = [ "ios-build" ];
            on.named = true;
            exclusive = [ "iphone" ];
            notNow = 75;
            summary = "SUMMARY";
            timeout = 7200;
          };
        }
      );

      # What is signed of this repository names it, so that no other project's passes or
      # commits are taken for its.
      provable.project = "barz";

      provable.homes = [ "CARGO_HOME" ];

      # The org's private binary cache, nix-code's too. provable reaches it only as these
      # named authorities, which a machine holds in its own routes file; each machine gives
      # the cache's URL and its routes file in its ~/.config/provable/machine.json (written by
      # its configuration), or PROVABLE_BINARY_CACHE as a deliberate per-machine override.
      provable.binaryCache = {
        publicKeys = [
          "m5-max-toast-build-1:uHf1KcNWBuq1v4+GXp6KslPsFmCAGI9+ldHvHjdzY+4="
          "max-framework-build-2:8+qr3/oFHdEJTkdJm5mb4beOx7DPMHIs7a07W2P8zEg="
        ];
        readAuthority = "nix-cache-read";
        writeAuthority = "nix-cache-write";
        signAuthority = "nix-cache-sign";
        # ML models are pushed as they are, never compressed (AGENTS.md): weights barely
        # compress, and xz spent most of an hour on Gemma 4's before uploading a byte. Each
        # one's closure is model files only (LiftFeat's, the model and its test tensors).
        uncompressed = [
          "da2-small"
          "gemma-4-e2b-it-hf"
          "gemma-4-e2b-it-litertlm"
          "gemma-4-e2b-it-litertlm-google"
          "gemma-4-e2b-it-mlx-4bit"
          "gemma-4-e2b-it-qat-hf"
          "gemma-4-e2b-it-qat-mlx-4bit"
          "gemma-4-12b-it-hf"
          "gemma-4-12b-it-mlx-8bit"
          "qwen4-35b-a3b-hf"
          "qwen4-35b-a3b-litertlm-google"
          "liftfeat-litert"
          "liftfeat-mlx"
        ];
      };

      # Built once per change, pushed to the binary cache and read back; at a clean commit
      # provable's lock holds their outputs as the store's garbage-collection roots. Every root
      # barz keeps is provable's: these, the shells it loads, and the outputs of passes. The
      # Gemma 4 sources (10 GB of weights), Qwen4's (114 GB) and the bundle are here so that
      # none is collected and fetched or converted again.
      provable.builds = forSystems (
        pkgs:
        let
          env = testEnv pkgs;
        in
        {
          inherit (self.packages.${system pkgs})
            litert
            gemma-4-e2b-it-hf
            gemma-4-e2b-it-qat-hf
            gemma-4-e2b-it-litertlm-google
            qwen4-35b-a3b-litertlm-google
            ;
          # PyTorch float32 reference testdata: tiny outputs (~40-75 MB) that take 15-45 min
          # of CPU PyTorch to compute; kept here so they are GC-rooted, cached, and rebuilt
          # only when their reference derivation inputs or scripts change.
          gemma4-reference = env.BARZ_GEMMA4_REFERENCE_TESTDATA;
          gemma4-long-reference = env.BARZ_GEMMA4_LONG_REFERENCE_TESTDATA;
          gemma4-vision-reference = env.BARZ_GEMMA4_VISION_REFERENCE_TESTDATA;
        }
        // converters pkgs
        // android pkgs
        # MLX models, converted weights, and PyTorch float32 references, rooted on macOS and
        # x86_64-linux alike so GC does not collect and re-fetch/re-compute them between builds.
        // pkgs.lib.optionalAttrs (hasMlx pkgs) {
          inherit (self.packages.${system pkgs})
            da2-small
            da2-reference
            gemma-4-e2b-it-mlx-4bit
            gemma-4-e2b-it-qat-mlx-4bit
            gemma-4-12b-it-hf
            gemma-4-12b-it-mlx-8bit
            gemma4-12b-audio-reference
            gemma4-e2b-audio-reference
            qwen4-35b-a3b-hf
            ;
          gemma4-qat-reference = env.BARZ_GEMMA4_QAT_REFERENCE_TESTDATA;
          gemma4-12b-reference = env.BARZ_GEMMA4_12B_REFERENCE_TESTDATA;
          gemma4-12b-sliding-reference = env.BARZ_GEMMA4_12B_SLIDING_REFERENCE_TESTDATA;
          gemma4-12b-vision-reference = env.BARZ_GEMMA4_12B_VISION_REFERENCE_TESTDATA;
          qwen4-reference = env.BARZ_QWEN4_REFERENCE_TESTDATA;
          qwen4-long-reference = env.BARZ_QWEN4_LONG_REFERENCE_TESTDATA;
          qwen4-vision-reference = env.BARZ_QWEN4_VISION_REFERENCE_TESTDATA;
        }
        // pkgs.lib.optionalAttrs (system pkgs == "x86_64-linux") {
          inherit (self.packages.${system pkgs})
            rocm-therock
            mlx-rocm
            ;
        }
        # What barz is built for iOS from on the Mac (scripts/ios, nix/litert/build-ios.sh):
        # rooted here like the rest, so a collection does not take them between builds.
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isDarwin {
          inherit (self.packages.${system pkgs})
            rust-ios
            mlx
            ;
          litert-ios-source = (litert pkgs).iosSource;
          litert-ios-accelerator = (litert pkgs).sources.iosAccelerators.iphoneos;
          litert-ios-simulator-accelerator = (litert pkgs).sources.iosAccelerators.iphonesimulator;
          ios-pinned = iosPinned pkgs;
        }
      );

      # The gate is the Mac's. It asks max-framework for x86_64-linux's part, and takes the
      # passes that machine signed from the binary cache. No aarch64-linux machine checks barz.
      provable.targets.main = {
        # Every check of these systems, but those declared with `on` (named, or scheduled).
        systems = [
          "aarch64-darwin"
          "x86_64-linux"
        ];
        # Ask max-framework for Linux checks and push admitted commits to the same remote.
        remote = "origin";
        land = "main";
        # Sign requests without publishing a channel.
        channel.keys = import ./nix/channel-keys.nix;
        passKeys = import ./nix/pass-keys.nix;
        # Seconds. x86_64-linux with nothing to reuse has taken 37 to 66 minutes, and
        # max-framework proves for other repositories at the same time.
        wait = 7200;
      };
    };
}
