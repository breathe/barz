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
      # The systems a commit must have passed on before it lands. A gate reads only its own
      # machine's passes until the target shares them (passKeys, through the binary cache), so
      # this is the gating Mac's system. x86_64-linux passes on max-framework, by hand for now;
      # no aarch64-linux machine checks barz yet.
      mainSystems = [ "aarch64-darwin" ];
      forSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      system = pkgs: pkgs.stdenv.hostPlatform.system;

      litert = pkgs: pkgs.callPackage ./nix/litert { };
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
        };
      shellEnv =
        pkgs:
        {
          # barz-litert-sys links against this LiteRT (its build.rs reads the variable).
          LITERT_LIB_DIR = "${litert pkgs}/lib";
          # LiteRT's own small test models, read by the tests at run time.
          BARZ_LITERT_TESTDATA = (litert pkgs).testdata;
          # SentencePiece models and Google's encodings of the tokenizer's test inputs.
          BARZ_SPM_TESTDATA = pkgs.callPackage ./nix/testdata/spm.nix { };
        }
        // pkgs.lib.optionalAttrs (converters pkgs ? litert-torch-tiny) {
          # A module litert-torch converted, with torch's outputs, read by barz-infer's tests.
          BARZ_CONVERTED_TESTDATA = (converters pkgs).litert-torch-tiny;
          # Gemma 4's tokenizer, and Hugging Face's encodings of the tokenizer's test inputs.
          BARZ_GEMMA4_TOKENIZER_TESTDATA = pkgs.callPackage ./nix/testdata/gemma4-tokenizer.nix {
            inherit (converters pkgs) litert-torch;
            gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
          };
          # Gemma 4's chat template rendering barz's test conversations, via transformers.
          BARZ_GEMMA4_CHAT_TESTDATA = pkgs.callPackage ./nix/testdata/gemma4-chat.nix {
            inherit (converters pkgs) litert-torch;
            gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
          };
        }
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          # Every binary finds libLiteRt at run time. (macOS: by its absolute install name.)
          RUSTFLAGS = "-C link-arg=-Wl,-rpath,${litert pkgs}/lib";
        };

      # What the checks run with. provable is not in it, so a new provable does not make
      # every check run again. The Python oracle joins this as it lands (docs/design.md,
      # "Build"); of the converters, only their outputs do (BARZ_CONVERTED_TESTDATA).
      toolchain =
        pkgs:
        pkgs.mkShell (
          shellEnv pkgs
          // {
            packages = [
              pkgs.cargo
              pkgs.rustc
              pkgs.rustfmt
              pkgs.clippy
              pkgs.cargo-nextest
            ];
          }
        );

      # Only what the crates read, so editing docs or Nix files builds nothing.
      cargoSrc = nixpkgs.lib.fileset.toSource {
        root = ./.;
        fileset = nixpkgs.lib.fileset.unions [
          ./Cargo.toml
          ./Cargo.lock
          ./rustfmt.toml
          ./crates
        ];
      };
    in
    {
      packages = forSystems (
        pkgs:
        {
          litert = litert pkgs;
          # Gemma 4 E2B as Google publishes it, every file pinned (models/sources/).
          gemma-4-e2b-it-hf = pkgs.callPackage ./models/sources/gemma-4-e2b-it.nix { };
        }
        // converters pkgs
      );

      devShells = forSystems (pkgs: {
        checks = toolchain pkgs;
        # The toolchain, plus provable to run the checks and rust-analyzer for editors.
        default = pkgs.mkShell (
          shellEnv pkgs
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
      });

      # `fmt`, `clippy`, `compile`, and `tests.<binary>` for each test binary.
      provable.checks = forSystems (
        pkgs:
        provable.lib.cargo {
          inherit pkgs;
          src = cargoSrc;
          shell = self.devShells.${system pkgs}.checks;
        }
      );

      provable.homes = [ "CARGO_HOME" ];

      # Built once per change and pushed to the binary cache, which each machine names
      # (PROVABLE_BINARY_CACHE): the cache is the org's own and private.
      provable.builds = forSystems (
        pkgs:
        {
          inherit (self.packages.${system pkgs}) litert;
        }
        // converters pkgs
      );

      provable.targets.main.checks = nixpkgs.lib.genAttrs mainSystems (_: [
        "fmt"
        "clippy"
        "compile"
        "tests"
      ]);
    };
}
