# Gemma 4 12B (`gemma4_unified`), instruction-tuned, as Google publishes it on Hugging Face
# (Apache-2.0, not gated): every file of the repository at one commit, each pinned by its
# sha256, assembled into the directory layout transformers and barz on MLX read.
{ fetchurl, linkFarm }:
let
  repo = "google/gemma-4-12B-it";
  commit = "43c9d014b231474fa7212dbb48a762566c2b255d";
  file =
    path: sha256:
    fetchurl {
      name = "gemma-4-12b-it-${builtins.replaceStrings [ "/" ] [ "-" ] path}";
      url = "https://huggingface.co/${repo}/resolve/${commit}/${path}";
      inherit sha256;
    };
  files = {
    "config.json" = "478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9";
    "generation_config.json" = "a8349d9bd64cc5841297fcb5002f0fdc4749c473c8f1b10ea337f9ce4ee7014e";
    "processor_config.json" = "6b938e76555b3e9946890770e1abcd442a4718f34041a58e8139dc8ad34545c9";
    "chat_template.jinja" = "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4";
    "tokenizer.json" = "9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb";
    "tokenizer_config.json" = "a62f4e85a47c0c136edaaa3a4f591fd6783717299a9def47e5ad03a49f6a5eb9";
    # 23.92 GB (22.28 GiB) of bfloat16 weights.
    "model.safetensors" = "5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d";
  };
  fetched = builtins.mapAttrs file files;
in
(linkFarm "gemma-4-12b-it" fetched).overrideAttrs {
  # Each file on its own too, so what reads only the tokenizer does not fetch the weights.
  passthru = {
    inherit repo commit;
    files = fetched;
  };
}
