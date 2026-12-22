# Qwen4's next-token distributions over barz's reference texts, by transformers on the
# original weights in float32: the reference barz's own runs of the model are measured
# against. Run by qwen4-reference.nix; usage:
# hf_qwen4_reference.py MODEL_DIR TEXTS FILES_JSON OUT [ATTENTION [IMAGES_DIR]]
#
# ATTENTION is transformers' attention: eager unless given. Over a long text sdpa, which
# does not hold every head's scores at once.
#
# A text may show images, of those in IMAGES_DIR: each `<|image_pad|>` in it is one, in the
# order of its `images` ({"image", "tokens"}: the file, and the most tokens it may take). An
# image is resized as barz sizes it (qwen4/image.rs), its patches made by the model's own
# image processor and encoded by transformers' vision model in float32; its rows then stand
# where its tokens would, at the positions transformers gives them in three axes. One with a
# `second` image is two frames of a video, encoded together, and its place `<|video_pad|>`.
#
# The whole model in float32 would be 227 GB, more than a Mac has, so it is not loaded
# whole: transformers' own modules for Qwen4 run one decoder layer at a time, that layer's
# bf16 weights read and made float32, over every text, then freed. What each computes is
# what Qwen4MoeForConditionalGeneration computes on text alone, with no cache, teacher-
# forced: one pass over each text. The n-gram embedding (41 GB in bf16) is read row by row,
# only the rows the texts look up. For each position p (predicting token p + 1), OUT gets
#
# - in index.json, per text: the token ids, and per position the log-probability of the
#   actual next token and the logsumexp of the raw logits; for a text marked `conversation`,
#   where the model's own writing is: each span from the end of its (empty) thought to the
#   `<|im_end|>` that ends its turn, inclusive;
# - in {name}.top: per position, the TOP_K most likely next tokens, most likely first, each
#   a little-endian u32 id and f32 log-probability (8 bytes; TOP_K * 8 per position);
# - for each image, in index.json its size and files: {image}_{tokens}.u8, the resized pixels
#   (height x width x 3 RGB bytes, then a second frame's), and {image}_{tokens}.f32, its
#   rows (tokens x hidden);
# - for each text with images, in {name}.full.f32: the residual streams after the first layer
#   of full attention, for its last FULL_TOKENS positions, position by position: past where
#   the indexer selects, whether it selects the same;
# - in layers.f32, for the first text's first LAYER_TOKENS positions: the residual streams
#   (hc_count × hidden floats) after each decoder layer, layer by layer, then position by
#   position, little-endian f32: where a port of the model first departs from it.
import functools
import gc
import hashlib
import json
import math
import re
import sys
import time
import types

import tokenizers
import torch
import transformers
from safetensors import safe_open
from torch import nn
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

TOP_K = 64
LAYER_TOKENS = 16
FULL_TOKENS = 64
# The positions whose logits are held at once.
LOGITS_AT_ONCE = 2048

model_dir, texts_path, files_path, out, *rest = sys.argv[1:]
attention, images_dir = [*rest, "eager", None][:2] if len(rest) != 1 else [rest[0], None]
torch.manual_seed(0)
torch.set_grad_enabled(False)

config = transformers.AutoConfig.from_pretrained(model_dir)
text_config = config.text_config
text_config._attn_implementation = attention
if config.model_type != "qwen4_moe":
    sys.exit(f"not Qwen4: {config.model_type}")

weight_map = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
files = {}


def opened(name):
    file = weight_map[name]
    if file not in files:
        files[file] = safe_open(f"{model_dir}/{file}", framework="pt")
    return files[file]


def tensor(name):
    return opened(name).get_tensor(name)


def module_weights(module, prefix, skip=()):
    """The module's parameters and buffers, as the checkpoint has them, in float32 but for
    integer buffers."""
    state = {}
    for name, value in [*module.named_parameters(), *module.named_buffers()]:
        if any(name.startswith(s) for s in skip):
            continue
        t = tensor(prefix + name)
        state[name] = t if not t.is_floating_point() else t.to(torch.float32)
        if tuple(state[name].shape) != tuple(value.shape):
            sys.exit(f"{prefix}{name}: {tuple(state[name].shape)}, the module has {tuple(value.shape)}")
    return state


class Rows(nn.Module):
    """The n-gram embedding, read from the checkpoint's shards only at the rows looked up,
    in float32: what nn.Embedding over the concatenated shards gives, shard_0 first."""

    def __init__(self, prefix, rows, dim, parts):
        super().__init__()
        self.names = [f"{prefix}shard_{i}.weight" for i in range(parts)]
        self.per_part = opened(self.names[0]).get_slice(self.names[0]).get_shape()[0]
        for name in self.names:
            shape = opened(name).get_slice(name).get_shape()
            if shape != [self.per_part, dim]:
                sys.exit(f"{name}: {shape}, not [{self.per_part}, {dim}]")
        if self.per_part * parts != rows:
            sys.exit(f"{parts} shards of {self.per_part} rows are not the embedding's {rows}")
        self.dim = dim
        # What the embedding's forward asks of its table: where it is.
        self.weight = torch.empty(0)

    def forward(self, ids):
        unique, inverse = torch.unique(ids, return_inverse=True)
        table = torch.empty(len(unique), self.dim)
        for i, row in enumerate(unique.tolist()):
            name = self.names[row // self.per_part]
            local = row % self.per_part
            table[i] = opened(name).get_slice(name)[local : local + 1][0].to(torch.float32)
        return table[inverse]


def decoder_layer(index):
    prefix = f"model.language_model.layers.{index}."
    with torch.device("meta"):
        layer = qwen4.Qwen4MoeTextDecoderLayer(text_config, index)
    skip = ()
    if layer.ple is not None:
        embedding = layer.ple.ple_embedding
        rows, dim = embedding.ngram_embedding.weight.shape
        lookup = Rows(f"{prefix}ple.ple_embedding.ngram_embedding.", rows, dim, text_config.split_ngram_parts)
        skip = ("ple.ple_embedding.ngram_embedding.",)
    state = module_weights(layer, prefix, skip)
    if layer.ple is not None:
        embedding.ngram_embedding = lookup
        # The checkpoint's hashing constants are what the module computes from the config.
        e = "ple.ple_embedding."
        expected = {
            "layer_multipliers": qwen4._build_layer_multipliers(
                embedding.unigram_vocab_size, embedding.ngram_size, embedding.ple_layer_index, embedding.seed
            ),
            "ngram_heads_vocab_sizes": torch.tensor(embedding.head_vocab_sizes, dtype=torch.long),
            "ngram_heads_offsets": torch.tensor(embedding.head_offsets, dtype=torch.long),
        }
        for name, value in expected.items():
            if not torch.equal(state[e + name], value):
                sys.exit(f"{prefix}{e}{name} is not what the config gives")
    layer.load_state_dict(state, strict=True, assign=True)
    return layer.eval()


SQUARE = 32


def barz_size(height, width, tokens):
    """The size barz gives an image that may take `tokens` tokens (qwen4/image.rs)."""
    factor = math.sqrt(tokens * SQUARE * SQUARE / (height * width))
    size = [math.floor(factor * side / SQUARE) * SQUARE for side in (height, width)]
    if 0 in size:
        sys.exit(f"an image of {width}x{height} at {tokens} tokens: too thin for a reference")
    return size


def encoded_images(wanted):
    """Each (image, tokens, second) of `wanted`: its record for index.json, its grid and its rows."""
    import numpy as np
    from PIL import Image
    from torchvision.transforms.v2 import InterpolationMode, functional

    processor = transformers.Qwen2VLImageProcessor.from_pretrained(model_dir, do_resize=False)
    vision_config = config.vision_config
    vision_config._attn_implementation = "eager"
    vision = qwen4.Qwen4MoeVisionModel(vision_config).to(torch.float32)
    vision.load_state_dict(module_weights(vision, "model.visual.", computed(vision)), strict=True)
    vision.eval()
    encoded = {}
    for key in wanted:
        name, tokens, second = key
        frames, patches, size = [], [], None
        for frame in filter(None, (name, second)):
            source = np.array(Image.open(f"{images_dir}/{frame}.png").convert("RGB"))
            # A second frame comes to the first's size.
            size = size or barz_size(*source.shape[:2], tokens)
            pixels = functional.resize(
                torch.from_numpy(source).permute(2, 0, 1),
                size,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ).permute(1, 2, 0).numpy()
            made = processor(images=[Image.fromarray(pixels)], return_tensors="pt")
            grid = made["image_grid_thw"]
            if grid.tolist() != [[1, size[0] // 16, size[1] // 16]]:
                sys.exit(f"{frame}: the processor's grid is {grid.tolist()} for {size}")
            frames.append(pixels)
            # Patches x channels x frames x height x width; an image is both its frames.
            patches.append(made["pixel_values"].to(torch.float32).view(-1, 3, 2, 16, 16))
        both = torch.stack([patches[0][:, :, 0], patches[-1][:, :, 1]], dim=2)
        rows = vision(both.flatten(1), grid_thw=grid).pooler_output
        file = f"{name}_{second}_{tokens}" if second else f"{name}_{tokens}"
        np.stack(frames).tofile(f"{out}/{file}.u8")
        rows.contiguous().numpy().astype("<f4").tofile(f"{out}/{file}.f32")
        print(f"{file}: {size[1]}x{size[0]}, {len(rows)} rows", flush=True)
        record = {
            "name": file,
            "image": name,
            "second": second,
            "tokens": tokens,
            "size": size,
            "rows": len(rows),
            "pixels": f"{file}.u8",
            "embeddings": f"{file}.f32",
        }
        encoded[key] = (record, grid[0], rows)
    return encoded


def computed(module):
    """The module's buffers that no checkpoint holds: it computes them from its config."""
    held = module.state_dict()
    return tuple(name for name, _ in module.named_buffers() if name not in held)


start = time.monotonic()
tokenizer = tokenizers.Tokenizer.from_file(f"{model_dir}/tokenizer-compat/tokenizer.json")
texts = json.load(open(texts_path, encoding="utf-8"))
shown = [[(i["image"], i["tokens"], i.get("second")) for i in case.get("images", [])] for case in texts]
wanted = list(dict.fromkeys(key for keys in shown for key in keys))
images = encoded_images(wanted) if wanted else {}


def expanded(case, keys):
    """The text's tokens, each image's or pair of frames' pad as many times as it has rows."""
    parts = re.split(r"(<\|(?:image|video)_pad\|>)", case["text"])
    pads = ["<|video_pad|>" if second else "<|image_pad|>" for _, _, second in keys]
    if parts[1::2] != pads:
        sys.exit(f"{case['name']}: places {parts[1::2]} for {keys}")
    parts[1::2] = [pad * len(images[key][2]) for pad, key in zip(pads, keys)]
    return tokenizer.encode("".join(parts), add_special_tokens=False).ids


ids = [expanded(case, keys) for case, keys in zip(texts, shown)]

embed = tensor("model.language_model.embed_tokens.weight")
rotary = qwen4.Qwen4MoeTextRotaryEmbedding(text_config)
streams, inputs = [], []
placing = types.SimpleNamespace(config=config)
placing.get_vision_position_ids = functools.partial(qwen4.Qwen4MoeModel.get_vision_position_ids, placing)
for tokens, keys in zip(ids, shown):
    input_ids = torch.tensor([tokens])
    embeds = embed[input_ids].to(torch.float32)
    mask = torch.ones_like(input_ids)
    # As Qwen4MoeTextModel.forward makes them for text: one position for each of the
    # three rotary axes, the compression counts and the (absent) recurrent mask.
    position_ids = torch.arange(len(tokens)).view(1, 1, -1).expand(3, 1, -1)
    if keys:
        # As Qwen4MoeModel.forward does for images: their rows in their tokens' places, and
        # their positions by row and column.
        kinds = (input_ids == config.image_token_id).int() + 2 * (input_ids == config.video_token_id).int()
        embeds[kinds > 0] = torch.cat([images[key][2] for key in keys])
        grids = [[images[key][1] for key in keys if bool(key[2]) == video] for video in (False, True)]
        image_grids, video_grids = [torch.stack(grid) if grid else None for grid in grids]
        position_ids, _ = qwen4.Qwen4MoeModel.get_rope_index(
            placing,
            input_ids,
            mm_token_type_ids=kinds,
            image_grid_thw=image_grids,
            video_grid_thw=video_grids,
        )
    attention = create_compression_mask(config=text_config, inputs_embeds=embeds, attention_mask=mask)
    conv_mask = create_recurrent_attention_mask(config=text_config, inputs_embeds=embeds, attention_mask=mask)
    assert conv_mask is None
    inputs.append((input_ids, rotary(embeds, position_ids), attention))
    streams.append(embeds.repeat(1, 1, text_config.hc_count))
del embed
print(f"embedded {sum(map(len, ids))} tokens in {time.monotonic() - start:.0f} s", flush=True)

layer_streams = []
first_full = next(i for i, kind in enumerate(text_config.layer_types) if kind != "linear_attention")
for index in range(text_config.num_hidden_layers):
    t0 = time.monotonic()
    layer = decoder_layer(index)
    for i, (input_ids, rotation, attention) in enumerate(inputs):
        streams[i] = layer(
            streams[i],
            position_embeddings=rotation,
            attention_mask=attention,
            conv_mask=None,
            cache=None,
            ple_input_ids=input_ids,
        )
    layer_streams.append(streams[0][0, :LAYER_TOKENS].clone())
    if index == first_full:
        for case, stream, keys in zip(texts, streams, shown):
            if keys:
                last = stream[0, -FULL_TOKENS:].contiguous().numpy()
                last.astype("<f4").tofile(f"{out}/{case['name']}.full.f32")
    del layer
    gc.collect()
    norm = max(s.abs().max().item() for s in streams)
    print(f"layer {index}: {time.monotonic() - t0:.1f} s, largest |x| {norm:.1f}", flush=True)

with torch.device("meta"):
    mixer = qwen4.Qwen4MoeTextGatedResidual(text_config, use_combine=False)
mixer.load_state_dict(
    module_weights(mixer, "model.language_model.hyper_connection_mixer."), strict=True, assign=True
)
lm_head = tensor("lm_head.weight").to(torch.float32)


def model_spans(tokens):
    """The first and last token of each stretch the model writes in a conversation."""
    opening = tokenizer.encode("<|im_start|>assistant\n<think></think>", add_special_tokens=False).ids
    end = tokenizer.token_to_id("<|im_end|>")
    starts = [
        i + len(opening) for i in range(len(tokens)) if tokens[i : i + len(opening)] == opening
    ]
    return [[first, tokens.index(end, first)] for first in starts]


index = []
for case, tokens, stream, keys in zip(texts, ids, streams, shown):
    name = case["name"]
    mixed = mixer(stream)[0, :-1]  # position p predicts token p + 1
    target = torch.tensor(tokens[1:])
    parts = []
    for at in range(0, len(target), LOGITS_AT_ONCE):
        logits = mixed[at : at + LOGITS_AT_ONCE] @ lm_head.T
        lse = torch.logsumexp(logits, dim=-1)
        logprobs = logits - lse[:, None]
        chosen = logprobs.gather(1, target[at : at + LOGITS_AT_ONCE, None])[:, 0]
        parts.append((lse, chosen, *logprobs.topk(TOP_K, dim=-1)))
    lse, target_logprob, top_lp, top_ids = (torch.cat(part) for part in zip(*parts))
    records = torch.stack([top_ids.to(torch.int32).view(torch.float32), top_lp], dim=-1)
    with open(f"{out}/{name}.top", "wb") as f:
        f.write(records.contiguous().numpy().astype("<f4").tobytes())
    top1 = (top_ids[:, 0] == target).float().mean().item()
    nll = -target_logprob.mean().item()
    print(f"{name}: {len(tokens)} tokens, nll {nll:.4f}, top-1 {top1:.3f}", flush=True)
    index.append(
        {
            "name": name,
            "ids": tokens,
            "target_logprob": target_logprob.tolist(),
            "logsumexp": lse.tolist(),
            "top": f"{name}.top",
        }
        | ({"spans": model_spans(tokens)} if case.get("conversation") else {})
        | (
            {
                "images": [images[key][0]["name"] for key in keys],
                "full": {"file": f"{case['name']}.full.f32", "layer": first_full, "tokens": FULL_TOKENS},
            }
            if keys
            else {}
        )
    )

with open(f"{out}/layers.f32", "wb") as f:
    f.write(torch.stack(layer_streams).contiguous().numpy().astype("<f4").tobytes())

texts_sha256 = hashlib.sha256(open(texts_path, "rb").read()).hexdigest()
json.dump(
    {
        "top_k": TOP_K,
        "model": json.load(open(files_path)),
        "texts_sha256": texts_sha256,
        "versions": {"transformers": transformers.__version__, "torch": torch.__version__},
        "dtype": "float32",
        "attention": text_config._attn_implementation,
        "layers": {
            "file": "layers.f32",
            "text": texts[0]["name"],
            "tokens": min(LAYER_TOKENS, len(ids[0])),
            "layers": text_config.num_hidden_layers,
            "width": text_config.hc_count * text_config.hidden_size,
        },
        "texts": index,
    }
    | ({"images": [images[key][0] for key in wanted]} if wanted else {}),
    open(f"{out}/index.json", "w"),
    indent=1,
)
print(f"done in {time.monotonic() - start:.0f} s", flush=True)
