# litert-torch (formerly ai-edge-torch), Google's PyTorch → LiteRT converter, as a Python
# environment: `python -c 'import litert_torch'`, and the export_hf command line for Hugging
# Face models (`python -m litert_torch.generative.export_hf`).
#
# nixpkgs' python3 packages give everything heavy (torch, jax, transformers, numpy…), from
# cache.nixos.org. The few Google packages nixpkgs lacks, or has at another version, are the
# wheels PyPI publishes, each pinned by hash in ./wheels.nix; the two native ones are
# Google's binaries (as nixpkgs' own ai-edge-litert is), patched to nixpkgs' libraries on
# Linux.
{
  lib,
  stdenv,
  python3,
  fetchurl,
  autoPatchelfHook,
}:
let
  pins = import ./wheels.nix;
  system = stdenv.hostPlatform.system;
  py = python3.pkgs;

  wheel =
    pname: args:
    let
      pin = pins.${pname};
      src =
        pin.src.${system} or (if pin.src ? url then pin.src else throw "${pname}: no wheel for ${system}");
    in
    py.buildPythonPackage (
      {
        inherit pname;
        inherit (pin) version;
        format = "wheel";
        src = fetchurl src;
        # Each wheel's own requirement ranges lag nixpkgs; the conversion test is the check.
        pythonRelaxDeps = true;
      }
      // args
    );

  native = {
    nativeBuildInputs = lib.optionals stdenv.hostPlatform.isLinux [ autoPatchelfHook ];
    buildInputs = lib.optionals stdenv.hostPlatform.isLinux [ stdenv.cc.cc.lib ];
  };

  xdsl = wheel "xdsl" {
    dependencies = with py; [
      immutabledict
      ordered-set
      typing-extensions
    ];
  };

  ai-edge-litert = wheel "ai-edge-litert" (
    native
    // {
      dependencies = with py; [
        flatbuffers
        numpy
        protobuf
        tqdm
        typing-extensions
        # model-utils
        lark
        ml-dtypes
        xdsl
      ];
      # Backports StrEnum to Python < 3.11 only.
      pythonRemoveDeps = [ "backports.strenum" ];
      # The NPU dispatch libraries are each vendor's SDK, which barz does not use.
      autoPatchelfIgnoreMissingDeps = [
        "libQnn*"
        "libopenvino*"
      ];
    }
  );

  litert-converter = wheel "litert-converter" (
    native
    // {
      dependencies = with py; [
        flatbuffers
        numpy
        protobuf
        tqdm
        typing-extensions
        lark
        ml-dtypes
        xdsl
      ];
      pythonRemoveDeps = [ "backports.strenum" ];
    }
  );

  litert-lm-builder = wheel "litert-lm-builder" {
    dependencies = with py; [
      protobuf
      flatbuffers
      absl-py
      tomli
      numpy
    ];
  };

  litert-quantizer = wheel "litert-quantizer" {
    dependencies = with py; [
      absl-py
      immutabledict
      numpy
      scipy
      ml-dtypes
      ai-edge-litert
      litert-lm-builder
    ];
  };

  litert-torch = wheel "litert-torch" {
    dependencies = with py; [
      absl-py
      numpy
      scipy
      safetensors
      huggingface-hub
      multipledispatch
      transformers
      typer
      kagglehub
      tabulate
      torch
      ai-edge-litert
      litert-quantizer
      litert-converter
      torchao
      jax
      jaxtyping
      fire
      sentencepiece
      rich
      litert-lm-builder
      pillow
    ];
    pythonImportsCheck = [ "litert_torch" ];
  };
in
(python3.withPackages (_: [ litert-torch ])).overrideAttrs (old: {
  name = "litert-torch-env-${litert-torch.version}";
  passthru = (old.passthru or { }) // {
    inherit litert-torch;
    inherit (litert-torch) version;
  };
})
