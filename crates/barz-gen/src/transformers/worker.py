# The process behind barz_gen::transformers::Transformers: a model loaded by Hugging Face
# transformers on its original weights, in float32 on the CPU, holding one sequence's cache
# and doing what barz asks of it over a pipe. Run by that module (which embeds this file) as
#
#   python3 -I -c <this file> MODEL_DIR MODEL_CLASS THREADS
#
# MODEL_CLASS is a class of transformers (Gemma4ForConditionalGeneration, AutoModelForCausalLM);
# THREADS is torch's thread count, 0 for its default.
#
# The pipe is this process's standard input and output; everything else it prints goes to
# standard error. Integers are little-endian u32, logits little-endian f32.
#
# At start, once the model is loaded: b"BARZ", a length, and that many bytes of JSON saying
# what was loaded (protocol, vocab_size, model_class, transformers, torch, dtype, threads,
# and stages, the names b"S" takes).
#
# Then requests, each answered before the next is read:
#
#   b"T" position          forget every position from `position` on
#   b"P" n id*n            append n tokens; no logits
#   b"D" id                append one token; answer with the next token's logits
#   b"S" n name            a stage's values for the token last decoded (n bytes of name);
#                          answer with a count and that many values
#
# The stages: "embedding", the token's input embedding; "per_layer_embedding", where the
# model has per-layer inputs (Gemma 4), those of the token before they are projected; and
# "key.L" and "value.L", what cache layer L holds for the token.
#
# An answer is one byte: 0, then for b"D" vocab_size logits; or 1, a length and that many
# bytes of a message saying what went wrong. After an answer of 1 the cache is whatever the
# failed step left: truncate before using it again. The process exits when its input closes.
import json
import os
import struct
import sys


def main():
    model_dir, model_class, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
    # The pipe keeps the descriptor standard output had; from here on anything printed, by
    # this file or a library, goes to standard error.
    pipe = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    requests = sys.stdin.buffer

    import torch
    import transformers

    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    if threads:
        torch.set_num_threads(threads)
    # Eager attention and float32 on the CPU: what barz's stored reference is computed with
    # (nix/testdata/hf_reference.py), so the two are the same yardstick.
    model = getattr(transformers, model_class).from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()
    vocab_size = model.get_output_embeddings().weight.shape[0]

    # The module that makes per-layer inputs from a token, where the model has them.
    per_layer = next((m for m in model.modules() if hasattr(m, "get_per_layer_inputs")), None)
    if per_layer is not None and not getattr(per_layer, "hidden_size_per_layer_input", 0):
        per_layer = None
    # How many layers keep a cache is known once one token has been through it.
    warm = transformers.DynamicCache()
    model.base_model(input_ids=torch.tensor([[0]]), past_key_values=warm, use_cache=True)
    stages = ["embedding"] + (["per_layer_embedding"] if per_layer is not None else [])
    for layer in range(len(warm.layers)):
        stages += [f"key.{layer}", f"value.{layer}"]
    del warm

    hello = json.dumps(
        {
            "protocol": 2,
            "stages": stages,
            "vocab_size": vocab_size,
            "model_class": type(model).__name__,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "dtype": "float32",
            "threads": torch.get_num_threads(),
        }
    ).encode()
    pipe.write(b"BARZ" + struct.pack("<I", len(hello)) + hello)
    pipe.flush()

    def read(n):
        data = requests.read(n)
        if len(data) != n:
            raise EOFError
        return data

    def u32():
        return struct.unpack("<I", read(4))[0]

    # A cache made without the model's config keeps every position in every layer, so it can
    # be cut back to any of them; the model's masks, not the cache, apply a sliding window.
    cache = transformers.DynamicCache()
    position = 0
    last = None  # the token last decoded, until anything else is fed or forgotten

    def stage(name):
        if last is None:
            raise ValueError("stages are of the token last decoded, and the last input was not")
        if name not in stages:
            raise ValueError(f"no stage {name!r}")
        ids = torch.tensor([[last]])
        if name == "embedding":
            return model.get_input_embeddings()(ids)[0, 0]
        if name == "per_layer_embedding":
            return per_layer.get_per_layer_inputs(ids, model.get_input_embeddings()(ids))[0, 0]
        kind, layer = name.split(".")
        held = cache.layers[int(layer)]
        return (held.keys if kind == "key" else held.values)[0, :, -1, :]

    while True:
        op = requests.read(1)
        if not op:
            return
        try:
            if op == b"S":
                values = stage(read(u32()).decode()).to(torch.float32).reshape(-1)
                answer = struct.pack("<I", values.numel()) + values.numpy().astype("<f4").tobytes()
            elif op == b"T":
                to = u32()
                if to > position:
                    raise ValueError(f"truncating to {to}, past the {position} positions held")
                if to == 0:
                    cache = transformers.DynamicCache()
                elif to < position:
                    cache.crop(to - position)  # a negative count: that many dropped from the end
                position = to
                last = None
                answer = b""
            elif op in (b"P", b"D"):
                n = u32() if op == b"P" else 1
                ids = list(struct.unpack(f"<{n}I", read(4 * n)))
                # Out of range, torch's embedding lookup would abort the process.
                if ids and max(ids) >= vocab_size:
                    raise ValueError(f"token {max(ids)} is past the vocabulary of {vocab_size}")
                inputs = {
                    "input_ids": torch.tensor([ids]),
                    "attention_mask": torch.ones((1, position + n), dtype=torch.long),
                    "past_key_values": cache,
                    "use_cache": True,
                }
                if op == b"P":
                    # The model without its output projection: a prefill's logits are not
                    # wanted, and over a long prompt they are gigabytes.
                    model.base_model(**inputs)
                    answer = b""
                else:
                    logits = model(**inputs).logits[0, -1]
                    answer = logits.to(torch.float32).numpy().astype("<f4").tobytes()
                position += n
                last = ids[0] if op == b"D" else None
            else:
                raise ValueError(f"unknown request {op!r}")
        except EOFError:
            return
        except Exception as e:  # noqa: BLE001: every failure is the caller's to hear
            message = f"{type(e).__name__}: {e}".encode()
            pipe.write(b"\x01" + struct.pack("<I", len(message)) + message)
            pipe.flush()
            continue
        pipe.write(b"\x00" + answer)
        pipe.flush()


main()
