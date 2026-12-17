# Gemma 4's image input as transformers handles it: the reference barz's image preprocessing,
# image prompts and vision models are measured against
# (crates/barz-gen/tests/gemma4_vision_reference.rs). Run by gemma4-vision-reference.nix; usage:
# hf_vision_reference.py MODEL_DIR IMAGES_DIR CASES FILES_JSON OUT
#
# For each image (IMAGES_DIR/images.json) at each budget of soft tokens (max_soft_tokens), a
# user message of the image then the image's question (CASES), rendered by the chat template
# and expanded by the processor (AutoProcessor, its default torchvision backend), OUT gets in
# index.json the prompt (text and input_ids), the resized size, and the counts; and in files of
# raw little-endian arrays:
#
# - pixels/{image}_{budget}.u8: the resized image, height x width x 3 (RGB) bytes. The
#   processor's pixel_values are these bytes as patches (checked here, bit for bit):
#   f32(byte) * f32(1/255), each 16x16 patch row-major with its pixels' RGB interleaved
#   (768 values), patches row-major over the image, then zero rows up to budget * 9;
# - positions/{image}_{budget}.i32: image_position_ids, budget * 9 rows of (x, y), (-1, -1) for
#   padding;
# - vision/{image}_{budget}.f32: the vision tower's output, the valid soft tokens x 768 (pooled,
#   scaled, padding stripped);
# - embeddings/{image}_{budget}.f32: those projected to the language model (embed_vision), the
#   valid soft tokens x 1536: what the image's <|image|> positions take as input embeddings.
#
# Then teacher-forced next-token distributions, on the CPU in float32 with eager attention,
# over a few image prompts followed by the reference's own greedy answer (CASES, references),
# in the format of hf_reference.py: per position the log-probability of the next token and the
# logsumexp in index.json, and in references/{image}_{budget}.top the top 64 (u32 id, f32
# log-probability) pairs.
#
# Every claim about the processor this data documents is asserted here, so a transformers or
# torch that behaves otherwise fails the build instead of changing the reference silently.
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torchvision
import transformers
from PIL import Image
from transformers.models.gemma4 import image_processing_gemma4 as gemma4_images

TOP_K = 64
PATCH = 16
POOL = 3
IMAGE_TOKEN, BOI, EOI, PAD = 258880, 255999, 258882, 0

model_dir, images_dir, cases_path, files_path, out = sys.argv[1:]
torch.manual_seed(0)
torch.set_grad_enabled(False)
for d in ("pixels", "positions", "vision", "embeddings", "references"):
    os.makedirs(f"{out}/{d}", exist_ok=True)

processor = transformers.AutoProcessor.from_pretrained(model_dir)
if type(processor.image_processor).__name__ != "Gemma4ImageProcessor":
    sys.exit(f"the processor's image processor is {type(processor.image_processor).__name__}, not torchvision's")
pil_processor = transformers.AutoImageProcessor.from_pretrained(model_dir, backend="pil")
tokenizer = processor.tokenizer
start = time.monotonic()
model = transformers.Gemma4ForConditionalGeneration.from_pretrained(
    model_dir, dtype=torch.float32, attn_implementation="eager"
)
model.eval()
print(f"loaded {type(model).__name__} in {time.monotonic() - start:.0f} s", flush=True)
config = model.config
assert config.text_config.use_bidirectional_attention is None, "E2B's decoder mask is causal over images"


# The resize, written out: torch's antialiased bicubic on uint8 (what torchvision's resize
# runs for a uint8 image on the CPU), checked here against torchvision on every image. Like
# PIL's: a separable filter, the width first, then the height, each pass rounding to uint8.
def cubic(x, a=-0.5):
    x = abs(x)
    if x < 1:
        return ((a + 2) * x - (a + 3)) * x * x + 1
    if x < 2:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def resample_axis(image, size, axis):
    insize = image.shape[axis]
    scale = insize / size
    support = 2.0 * scale if scale >= 1.0 else 2.0
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    taps = []
    for i in range(size):
        center = scale * (i + 0.5)
        lo = max(int(center - support + 0.5), 0)
        hi = min(int(center + support + 0.5), insize)
        w = [cubic((j + lo - center + 0.5) * invscale) for j in range(hi - lo)]
        total = sum(w)
        taps.append((lo, [x / total for x in w]))
    # Fixed point: the most fractional bits (up to 22) that keep the largest weight in an i16.
    largest = max(max(w) for _, w in taps)
    bits = 0
    while bits < 22 and int(0.5 + largest * (1 << (bits + 1))) < (1 << 15):
        bits += 1
    src = np.moveaxis(image.astype(np.int64), axis, 0)
    dst = np.empty((size,) + src.shape[1:], np.int64)
    for i, (lo, w) in enumerate(taps):
        acc = np.full(src.shape[1:], 1 << (bits - 1), np.int64)
        for j, x in enumerate(w):
            # Rounded half away from zero.
            acc += src[lo + j] * int(math.copysign(math.floor(abs(x) * (1 << bits) + 0.5), x))
        dst[i] = np.clip(acc >> bits, 0, 255)
    return np.moveaxis(dst, 0, axis).astype(np.uint8)


def resize(rgb, height, width):
    if rgb.shape[:2] == (height, width):
        return rgb
    if rgb.shape[1] != width:
        rgb = resample_axis(rgb, width, 1)
    if rgb.shape[0] != height:
        rgb = resample_axis(rgb, height, 0)
    return rgb


def patches_of(pixels):
    """pixels (H, W, 3) uint8 -> the processor's patches, (H/16 * W/16, 768) float32."""
    h, w, _ = pixels.shape
    x = torch.from_numpy(pixels).to(torch.float32) * np.float32(1 / 255)
    return x.reshape(h // PATCH, PATCH, w // PATCH, PATCH, 3).permute(0, 2, 1, 3, 4).reshape(-1, PATCH * PATCH * 3)


def save(path, array, dtype):
    np.ascontiguousarray(array, dtype=dtype).tofile(f"{out}/{path}")
    return path


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


cases = json.load(open(cases_path, encoding="utf-8"))
images = json.load(open(f"{images_dir}/images.json"))
rendered = {}
processed = []
for image in images:
    name = image["name"]
    source = Image.open(f"{images_dir}/{image['file']}")
    rgb = np.array(source.convert("RGB"))
    question = cases["questions"][name]
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    for budget in cases["budgets"]:
        t0 = time.monotonic()
        inputs = processor(text=[text], images=[[source]], max_soft_tokens=budget, return_tensors="pt")
        max_patches = budget * POOL * POOL
        height, width = gemma4_images.get_aspect_ratio_preserving_size(
            rgb.shape[0], rgb.shape[1], PATCH, max_patches, POOL
        )
        pixels = resize(rgb, height, width)
        tv = torchvision.transforms.v2.functional.resize(
            torch.from_numpy(rgb).permute(2, 0, 1),
            [height, width],
            interpolation=torchvision.transforms.InterpolationMode.BICUBIC,
            antialias=True,
        )
        if not np.array_equal(tv.permute(1, 2, 0).numpy(), pixels):
            sys.exit(f"{name} at {budget}: the written-out resize differs from torchvision's")
        patches = patches_of(pixels)
        n_patches = patches.shape[0]
        n_soft = n_patches // (POOL * POOL)
        pixel_values = inputs["pixel_values"][0]
        assert pixel_values.shape == (max_patches, 768), pixel_values.shape
        assert torch.equal(pixel_values[:n_patches], patches), f"{name} {budget}: pixel_values"
        assert bool((pixel_values[n_patches:] == 0).all()), f"{name} {budget}: padding"
        pw, ph = width // PATCH, height // PATCH
        ys, xs = np.divmod(np.arange(n_patches), pw)
        positions = np.full((max_patches, 2), -1, np.int64)
        positions[:n_patches, 0], positions[:n_patches, 1] = xs, ys
        assert np.array_equal(inputs["image_position_ids"][0].numpy(), positions), f"{name} {budget}: positions"

        # The prompt: the template's <|image|>, expanded by the processor.
        expanded = text.replace("<|image|>", "<|image>" + "<|image|>" * n_soft + "<image|>")
        ids = inputs["input_ids"][0].tolist()
        assert tokenizer(expanded, add_special_tokens=False)["input_ids"] == ids, f"{name} {budget}: expansion"
        assert ids.count(IMAGE_TOKEN) == n_soft
        mm_types = inputs["mm_token_type_ids"][0].tolist()
        assert mm_types == [int(i == IMAGE_TOKEN) for i in ids]

        # The vision tower; its pooler's mask of valid soft tokens is a prefix of the budget.
        position_ids = inputs["image_position_ids"]
        vision = model.model.vision_tower(pixel_values=inputs["pixel_values"], pixel_position_ids=position_ids)
        vision = vision.last_hidden_state
        _, pool_mask = model.model.vision_tower.pooler._avg_pool_by_positions(
            torch.zeros(1, max_patches, 768), position_ids, budget
        )
        assert pool_mask[0].tolist() == [i < n_soft for i in range(budget)], f"{name} {budget}: pooler mask"
        embeddings = model.model.embed_vision(inputs_embeds=vision)
        assert vision.shape == (n_soft, 768) and embeddings.shape == (n_soft, 1536)

        # transformers' other image backend, PIL: how far a correct resize may land.
        pil = pil_processor(images=[source], max_soft_tokens=budget, return_tensors="pt")["pixel_values"][0]
        pil_bytes = (pil[:n_patches] * 255).round()
        pil_diff = (pil_bytes - patches_of(pixels) * 255).round().abs()

        key = f"{name}_{budget}"
        rendered[key] = (inputs, ids)
        processed.append(
            {
                "image": name,
                "max_soft_tokens": budget,
                "question": question,
                "text": text,
                "expanded": expanded,
                "ids": ids,
                "resized": [height, width],
                "patches": [ph, pw],
                "max_patches": max_patches,
                "num_patches": n_patches,
                "num_soft_tokens": n_soft,
                "pixels": save(f"pixels/{key}.u8", pixels, np.uint8),
                "positions": save(f"positions/{key}.i32", positions, "<i4"),
                "vision": save(f"vision/{key}.f32", vision.numpy(), "<f4"),
                "embeddings": save(f"embeddings/{key}.f32", embeddings.numpy(), "<f4"),
                "pil_backend": {
                    "max_abs_diff": int(pil_diff.max()),
                    "fraction_differing": float((pil_diff > 0).float().mean()),
                },
            }
        )
        print(
            f"{key}: {rgb.shape[1]}x{rgb.shape[0]} -> {width}x{height}, {n_patches} patches, "
            f"{n_soft}/{budget} soft tokens, {len(ids)} ids, PIL backend differs by <= {int(pil_diff.max())} "
            f"in {float((pil_diff > 0).float().mean()):.2%}, {time.monotonic() - t0:.1f} s",
            flush=True,
        )

# Teacher-forced distributions over image prompts and the reference's own answers.
references = []
softcap = config.text_config.final_logit_softcapping
for case in cases["references"]:
    key = f"{case['image']}_{case['max_soft_tokens']}"
    inputs, prompt = rendered[key]
    ids = prompt + case["answer_ids"]
    t0 = time.monotonic()
    input_ids = torch.tensor([ids])
    logits = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        pixel_values=inputs["pixel_values"],
        image_position_ids=inputs["image_position_ids"],
        mm_token_type_ids=torch.tensor([[int(i == IMAGE_TOKEN) for i in ids]]),
        use_cache=False,
    ).logits
    logits = logits[0, :-1].to(torch.float32)  # position p predicts token p + 1
    lse = torch.logsumexp(logits, dim=-1)
    logprobs = logits - lse[:, None]
    target = torch.tensor(ids[1:])
    target_logprob = logprobs.gather(1, target[:, None])[:, 0]
    top_lp, top_ids = logprobs.topk(TOP_K, dim=-1)
    records = torch.stack([top_ids.to(torch.int32).view(torch.float32), top_lp], dim=-1)
    top = f"references/{key}.top"
    with open(f"{out}/{top}", "wb") as f:
        f.write(records.contiguous().numpy().astype("<f4").tobytes())
    answer = slice(len(prompt) - 1, len(ids) - 1)
    greedy = (top_ids[answer, 0] == target[answer]).float().mean().item()
    print(f"{key}: {len(ids)} tokens, {time.monotonic() - t0:.1f} s, answer's greedy agreement {greedy:.3f}", flush=True)
    references.append(
        {
            "image": case["image"],
            "max_soft_tokens": case["max_soft_tokens"],
            "ids": ids,
            "prompt_len": len(prompt),
            "answer_greedy_agreement": greedy,
            "target_logprob": target_logprob.tolist(),
            "logsumexp": lse.tolist(),
            "top": top,
        }
    )

# The image's delimiters are ordinary tokens: their embeddings are the scaled token embeddings.
special = model.model.language_model.embed_tokens(torch.tensor([BOI, EOI]))
json.dump(
    {
        "top_k": TOP_K,
        "model": json.load(open(files_path)),
        "cases_sha256": sha256(cases_path),
        "versions": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
        },
        "dtype": "float32",
        "tokens": {"boi": BOI, "image": IMAGE_TOKEN, "eoi": EOI, "pad": PAD},
        # The images, copied to OUT/images by the derivation.
        "images": [{**i, "file": f"images/{i['file']}"} for i in images],
        "processed": processed,
        "special_embeddings": {
            "tokens": [BOI, EOI],
            "file": save("special_embeddings.f32", special.numpy(), "<f4"),
        },
        "references": references,
    },
    open(f"{out}/index.json", "w"),
    indent=1,
)
