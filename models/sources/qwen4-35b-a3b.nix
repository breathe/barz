# Qwen4-35B-A3B as Alibaba publishes it on Hugging Face (Apache-2.0, not gated): of the
# repository at one commit, the files barz reads, each pinned by its sha256. Not the
# weights: some 120 GB, more than the machines that check barz can hold beside a run, so
# barz has no float reference for this model and runs it from its published LiteRT-LM bundle
# (qwen4-35b-a3b-litertlm-google.nix).
#
# The model's own tokenizer is tiktoken's, with code of the repository's; `tokenizer-compat`
# is the same vocabulary as a Hugging Face tokenizer.json, which is what a LiteRT-LM bundle
# carries and what Hugging Face's tokenizers library reads.
{ fetchurl, linkFarm }:
let
  repo = "Qwen/Qwen4-35B-A3B";
  commit = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
  file =
    path: sha256:
    fetchurl {
      name = "qwen4-35b-a3b-${builtins.replaceStrings [ "/" ] [ "-" ] path}";
      url = "https://huggingface.co/${repo}/resolve/${commit}/${path}";
      inherit sha256;
    };
  files = {
    "tokenizer-compat/tokenizer.json" = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e";
  };
  fetched = builtins.mapAttrs file files;
in
(linkFarm "qwen4-35b-a3b" (
  builtins.attrValues (
    builtins.mapAttrs (path: fetched: {
      name = path;
      path = fetched;
    }) fetched
  )
)).overrideAttrs
  {
    passthru = {
      inherit repo commit;
      files = fetched;
    };
  }
