{
  description = "barz: a small Rust runtime for on-device generative models, checked, built and gated by provable";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    provable.url = "git+https://github.com/breathe/provable";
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
      # The systems a commit must have passed on before it lands.
      mainSystems = systems;
      forSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      system = pkgs: pkgs.stdenv.hostPlatform.system;

      # What the checks run with. provable is not in it, so a new provable does not make
      # every check run again. LiteRT, the model converters and the Python oracle join this
      # as they land (docs/design.md, "Build").
      toolchain =
        pkgs:
        pkgs.mkShell {
          packages = [
            pkgs.cargo
            pkgs.rustc
            pkgs.rustfmt
            pkgs.clippy
            pkgs.cargo-nextest
          ];
        };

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
      packages = forSystems (pkgs: {
        litert = pkgs.callPackage ./nix/litert { };
      });

      devShells = forSystems (pkgs: {
        checks = toolchain pkgs;
        # The toolchain, plus provable to run the checks and rust-analyzer for editors.
        default = pkgs.mkShell {
          inputsFrom = [ (toolchain pkgs) ];
          packages = [
            provable.packages.${system pkgs}.provable
            pkgs.rust-analyzer
          ];
        };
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
      provable.builds = forSystems (pkgs: {
        inherit (self.packages.${system pkgs}) litert;
      });

      provable.targets.main.checks = nixpkgs.lib.genAttrs mainSystems (_: [
        "fmt"
        "clippy"
        "compile"
        "tests"
      ]);
    };
}
