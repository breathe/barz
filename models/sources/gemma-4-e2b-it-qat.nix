# Gemma 4 E2B, instruction-tuned and then quantization-aware trained for 4 bits (Q4_0:
# symmetric, in groups of 32), as Google publishes it on Hugging Face (Apache-2.0, not
# gated): the weights in 16-bit floats, "unquantized", for a conversion to round. Every file
# of the repository barz reads at one commit, each pinned by its sha256, in the layout of
# `gemma-4-e2b-it.nix`. Its chat template and processor are the published model's; its
# tokenizer has a few merges more.
{ fetchurl, linkFarm }:
let
  repo = "google/gemma-4-E2B-it-qat-q4_0-unquantized";
  commit = "6befbaca7398925921802abd1f277b495b78b738";
  file =
    path: sha256:
    fetchurl {
      name = "gemma-4-e2b-it-qat-${builtins.replaceStrings [ "/" ] [ "-" ] path}";
      url = "https://huggingface.co/${repo}/resolve/${commit}/${path}";
      inherit sha256;
    };
  files = {
    "config.json" = "bbeff1e2fd3fe282536e7ace02309d43e0dbd9b6ac4b6a149b97e3ab6942a878";
    "generation_config.json" = "b69207f9be617e982d13cc273cce6fd88c98dda99a4bdc5e2d52ffe0a0d9f0a9";
    "processor_config.json" = "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c";
    "chat_template.jinja" = "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5";
    "tokenizer.json" = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f";
    "tokenizer_config.json" = "3ab5c7b94dc97d65ca7064496fa69b88ff875378e1cb7ee3e43070c3a8170999";
    # 10.2 GB of weights.
    "model.safetensors" = "33fe0cece08fb527ffefbd1a3a9ce73bd71073727993a283506293e5c6bf0137";
  };
  fetched = builtins.mapAttrs file files;
in
(linkFarm "gemma-4-e2b-it-qat" fetched).overrideAttrs {
  passthru = {
    inherit repo commit;
    files = fetched;
  };
}
