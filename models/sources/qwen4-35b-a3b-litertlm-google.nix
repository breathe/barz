# Qwen4-35B-A3B as it is published for LiteRT-LM on Hugging Face (litert-community,
# Apache-2.0, not gated): a mixture-of-experts model of 35 billion parameters, about 3
# billion of them active for a token, with text, images, thinking and tool calls, in one
# bundle of 29.4 GB. The full file, not the two cut down for 16 and 24 GB laptops. Pinned
# by its sha256 at one commit, under the name barz's bundles have (model.litertlm).
#
# barz does not convert this model, and has no float reference for it: the original
# weights are some 120 GB, more than the machines that check barz can hold beside a run.
{ fetchurl, linkFarm }:
let
  repo = "litert-community/Qwen4-35B-A3B";
  commit = "ea07e48a981f3ae0cc70a1e9117094fe9583276a";
in
(linkFarm "qwen4-35b-a3b-litertlm-google" {
  "model.litertlm" = fetchurl {
    name = "qwen4-35b-a3b.litertlm";
    url = "https://huggingface.co/${repo}/resolve/${commit}/qwen4-35b-a3b.litertlm";
    sha256 = "48c14c7ed34af31dad12f683ed4231dbd2018e60471e3298e41312c3772d6c81";
  };
}).overrideAttrs
  {
    passthru = {
      inherit repo commit;
    };
  }
