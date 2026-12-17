# Gemma 4 E2B as Google publishes it for LiteRT-LM on Hugging Face (litert-community,
# Apache-2.0, not gated): the bundle its benchmarks run on CPU and GPU, quantized by
# Google's quantization-aware training to a mix of 2-, 4- and 8-bit weights, 2.48 GB. Pinned
# by its sha256 at one commit, under the name barz's own bundle has (model.litertlm), so
# whatever reads one reads the other: barz measures it beside its own conversion
# (models/conversions/gemma-4-e2b-it.nix).
{ fetchurl, linkFarm }:
let
  repo = "litert-community/gemma-4-E2B-it-litert-lm";
  commit = "ee5aff3ceb300961612fa38b314dd4ff8dfabea0";
in
(linkFarm "gemma-4-e2b-it-litertlm-google" {
  "model.litertlm" = fetchurl {
    name = "gemma-4-e2b-it-litertlm-google";
    url = "https://huggingface.co/${repo}/resolve/${commit}/gemma-4-E2B-it.litertlm";
    sha256 = "3bbd6af6e175fec302cf1a0ebbbf13a0dd15a446215e20abec980042d9f27415";
  };
}).overrideAttrs
  {
    passthru = {
      inherit repo commit;
    };
  }
