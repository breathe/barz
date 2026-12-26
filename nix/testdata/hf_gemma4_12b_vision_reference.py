# Gemma 4 12B (`gemma4_unified`) image input and bidirectional-vision decoder reference, by
# transformers on Google's published weights in float32 on the CPU: the reference barz's 12B
# image preprocessing, unified vision embedder, and bidirectional attention masks (including
# multi-image and sliding-window straddle cases) are measured against
# (crates/barz-gen/tests/gemma4_12b_vision.rs).
#
# Run by gemma4-12b-vision-reference.nix; usage:
#   hf_gemma4_12b_vision_reference.py MODEL_DIR IMAGES_DIR CASES_JSON TEXTS_JSON FILES_JSON OUT
#
# Output:
# - pixels/{image}_{budget}.u8: resized RGB8 image (height x width x 3);
# - positions/{image}_{budget}.i32: merged 48x48 grid (x, y) positions (n_soft x 2);
# - vision/{image}_{budget}.f32: Gemma4UnifiedVisionEmbedder.last_hidden_state (n_soft x 3840);
# - embeddings/{image}_{budget}.f32: Gemma4UnifiedVisionEmbedder.pooler_output (n_soft x 3840);
# - special_embeddings.f32: scaled token embeddings of [<|image>, <image|>] (2 x 3840);
# - references/{name}.top: teacher-forced top-64 (u32 id, f32 logprob) per position, for:
#     coffee_140, coffee_280, text_280, tall_280, two_images_70, straddle_1024.
import hashlib
import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch
import torchvision
import transformers
from PIL import Image
from transformers.models.gemma4_unified import (
    image_processing_gemma4_unified as g4u_images,
)

TOP_K = 64
PATCH = 16
POOL = 3
MERGED = PATCH * POOL  # 48
IMAGE_TOKEN, BOI, EOI, PAD = 258880, 255999, 258882, 0

model_dir, images_dir, cases_path, texts_path, files_path, out = sys.argv[1:]
t_total0 = time.monotonic()
torch.manual_seed(0)
torch.set_grad_enabled(False)
torch.set_num_threads(12)

for d in ("pixels", "positions", "vision", "embeddings", "references"):
    os.makedirs(f"{out}/{d}", exist_ok=True)

processor = transformers.AutoProcessor.from_pretrained(model_dir)
if type(processor.image_processor).__name__ != "Gemma4UnifiedImageProcessor":
    sys.exit(
        f"image processor is {type(processor.image_processor).__name__}, expected Gemma4UnifiedImageProcessor"
    )
tokenizer = processor.tokenizer

start = time.monotonic()
model = transformers.Gemma4UnifiedForConditionalGeneration.from_pretrained(
    model_dir, dtype=torch.float32, attn_implementation="eager", use_kernels=False
)
model.eval()
load_s = time.monotonic() - start
print(f"loaded {type(model).__name__} in {load_s:.1f} s", flush=True)

config = model.config
assert config.text_config.use_bidirectional_attention == "vision", config.text_config.use_bidirectional_attention
assert config.vision_config.model_patch_size == MERGED, config.vision_config.model_patch_size
assert config.text_config.sliding_window == 1024, config.text_config.sliding_window
hidden = config.text_config.hidden_size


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
    largest = max(max(w) for _, w in taps)
    bits = 0
    while bits < 22 and int(0.5 + largest * (1 << (bits + 1))) < (1 << 15):
        bits += 1
    src = np.moveaxis(image.astype(np.int64), axis, 0)
    dst = np.empty((size,) + src.shape[1:], np.int64)
    for i, (lo, w) in enumerate(taps):
        acc = np.full(src.shape[1:], 1 << (bits - 1), np.int64)
        for j, x in enumerate(w):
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


def merged_48_of(pixels):
    """pixels (H, W, 3) uint8 -> row-major 48x48x3 merged patches, (H/48 * W/48, 6912) float32."""
    h, w, _ = pixels.shape
    x = torch.from_numpy(pixels).to(torch.float32) * np.float32(1 / 255)
    return x.reshape(h // MERGED, MERGED, w // MERGED, MERGED, 3).permute(0, 2, 1, 3, 4).reshape(
        -1, MERGED * MERGED * 3
    )


def save(path, array, dtype):
    np.ascontiguousarray(array, dtype=dtype).tofile(f"{out}/{path}")
    return path


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run_teacher_forced(name, ids, pixel_values, image_position_ids, image_specs, prompt_len):
    t0 = time.monotonic()
    input_ids = torch.tensor([ids], dtype=torch.long)
    mm_types = [int(i == IMAGE_TOKEN) for i in ids]
    mm_tensor = torch.tensor([mm_types], dtype=torch.long)
    # Record exact contiguous image spans [start, end) from mm_token_type_ids.
    spans = []
    idx = 0
    while idx < len(mm_types):
        if mm_types[idx] == 1:
            s = idx
            while idx < len(mm_types) and mm_types[idx] == 1:
                idx += 1
            spans.append([s, idx])
        else:
            idx += 1
    logits = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        pixel_values=pixel_values,
        image_position_ids=image_position_ids,
        mm_token_type_ids=mm_tensor,
        use_cache=False,
    ).logits
    logits = logits[0, :-1].to(torch.float32)
    lse = torch.logsumexp(logits, dim=-1)
    logprobs = logits - lse[:, None]
    target = torch.tensor(ids[1:], dtype=torch.long)
    target_logprob = logprobs.gather(1, target[:, None])[:, 0]
    top_lp, top_ids = logprobs.topk(TOP_K, dim=-1)
    records = torch.stack([top_ids.to(torch.int32).view(torch.float32), top_lp], dim=-1)
    top_path = save(f"references/{name}.top", records.contiguous().numpy(), "<f4")
    dt = time.monotonic() - t0
    top1 = (top_ids[:, 0] == target).float().mean().item()
    nll = -target_logprob.mean().item()
    print(
        f"ref {name}: {len(ids)} tokens, spans={spans}, prompt_len={prompt_len}, "
        f"nll={nll:.4f}, top1={top1:.3f}, {dt:.1f} s",
        flush=True,
    )
    return {
        "name": name,
        "images": image_specs,
        "ids": ids,
        "mm_token_type_ids": mm_types,
        "image_spans": spans,
        "prompt_len": prompt_len,
        "target_logprob": target_logprob.tolist(),
        "logsumexp": lse.tolist(),
        "top": top_path,
    }


cases = json.load(open(cases_path, encoding="utf-8"))
images = json.load(open(f"{images_dir}/images.json"))
texts_by_name = {t["name"]: t["text"] for t in json.load(open(texts_path, encoding="utf-8"))}

pil_images = {}
rendered = {}
processed = []

for image in images:
    name = image["name"]
    source = Image.open(f"{images_dir}/{image['file']}")
    pil_images[name] = source
    rgb = np.array(source.convert("RGB"))
    question = cases["questions"][name]
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    for budget in cases["budgets"]:
        t0 = time.monotonic()
        inputs = processor(text=[text], images=[[source]], max_soft_tokens=budget, return_tensors="pt")
        max_patches = budget * POOL * POOL
        height, width = g4u_images.get_aspect_ratio_preserving_size(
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
            sys.exit(f"{name} at {budget}: written-out resize differs from torchvision's")

        merged = merged_48_of(pixels)
        n_soft = merged.shape[0]
        mw, mh = width // MERGED, height // MERGED
        assert n_soft == mw * mh
        pixel_values = inputs["pixel_values"][0]
        assert pixel_values.shape == (budget, MERGED * MERGED * 3), pixel_values.shape
        assert torch.equal(pixel_values[:n_soft], merged), f"{name} {budget}: merged 48x48 pixel_values mismatch"
        assert bool((pixel_values[n_soft:] == 0).all()), f"{name} {budget}: padding not zero"

        ys, xs = np.divmod(np.arange(n_soft), mw)
        positions = np.full((budget, 2), -1, np.int64)
        positions[:n_soft, 0], positions[:n_soft, 1] = xs, ys
        assert np.array_equal(inputs["image_position_ids"][0].numpy(), positions), f"{name} {budget}: positions"

        expanded = text.replace("<|image|>", "<|image>" + "<|image|>" * n_soft + "<image|>")
        ids = inputs["input_ids"][0].tolist()
        assert tokenizer(expanded, add_special_tokens=False)["input_ids"] == ids, f"{name} {budget}: expansion"
        assert ids.count(IMAGE_TOKEN) == n_soft
        mm_types = inputs["mm_token_type_ids"][0].tolist()
        assert mm_types == [int(i == IMAGE_TOKEN) for i in ids]

        v_out = model.model.embed_vision(inputs["pixel_values"], inputs["image_position_ids"], return_dict=True)
        vision = v_out.last_hidden_state[0, :n_soft]
        embeddings = v_out.pooler_output[0, :n_soft]
        assert vision.shape == (n_soft, hidden) and embeddings.shape == (n_soft, hidden)

        key = f"{name}_{budget}"
        rendered[key] = (inputs, ids, n_soft)
        processed.append(
            {
                "image": name,
                "max_soft_tokens": budget,
                "question": question,
                "text": text,
                "expanded": expanded,
                "ids": ids,
                "resized": [height, width],
                "merged_grid": [mh, mw],
                "num_soft_tokens": n_soft,
                "pixels": save(f"pixels/{key}.u8", pixels, np.uint8),
                "positions": save(f"positions/{key}.i32", positions[:n_soft], "<i4"),
                "vision": save(f"vision/{key}.f32", vision.numpy(), "<f4"),
                "embeddings": save(f"embeddings/{key}.f32", embeddings.numpy(), "<f4"),
            }
        )
        print(
            f"embed {key}: {rgb.shape[1]}x{rgb.shape[0]} -> {width}x{height} ({mw}x{mh}={n_soft}/{budget} soft), "
            f"{time.monotonic() - t0:.2f} s",
            flush=True,
        )

# Scaled token embeddings of <|image> and <image|> for sanity checking.
embed_tokens = model.model.get_input_embeddings()
special = embed_tokens(torch.tensor([BOI, EOI]))
special_file = save("special_embeddings.f32", special.numpy(), "<f4")

# Teacher-forced decoder reference cases:
# 1. Single-image cases (coffee @ 140/280, text @ 280, tall @ 280) with short deterministic continuations.
answer_by_key = {
    "coffee_140": "The image shows a cup of coffee on a saucer with a small spoon beside it.<turn|>",
    "coffee_280": "The image shows a cup of coffee on a saucer resting on a table.<turn|>",
    "text_280": "The image shows handwritten notes and equations on lined paper.<turn|>",
    "tall_280": "A tall white rocket stands upright against a dark blue sky.<turn|>",
}
references = []
for key in ("coffee_140", "coffee_280", "text_280", "tall_280"):
    img_name, budget_s = key.rsplit("_", 1)
    budget = int(budget_s)
    inputs, prompt_ids, _ = rendered[key]
    ans_ids = tokenizer(answer_by_key[key], add_special_tokens=False)["input_ids"]
    ids = prompt_ids + ans_ids
    references.append(
        run_teacher_forced(
            key,
            ids,
            inputs["pixel_values"],
            inputs["image_position_ids"],
            [{"image": img_name, "max_soft_tokens": budget}],
            len(prompt_ids),
        )
    )

# 2. Two-image case (coffee + text @ 70 each, adjacent image blocks separated by <image|><|image>).
two_msgs = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "image"},
            {"type": "text", "text": "Compare these two images in one sentence."},
        ],
    }
]
two_text = processor.apply_chat_template(two_msgs, tokenize=False, add_generation_prompt=True)
two_inputs = processor(
    text=[two_text],
    images=[[pil_images["coffee"], pil_images["text"]]],
    max_soft_tokens=70,
    return_tensors="pt",
)
two_prompt_ids = two_inputs["input_ids"][0].tolist()
two_ans_ids = tokenizer(
    "The first image shows a cup of coffee on a saucer while the second shows handwritten text.<turn|>",
    add_special_tokens=False,
)["input_ids"]
assert two_inputs["mm_token_type_ids"][0].tolist() == [int(i == IMAGE_TOKEN) for i in two_prompt_ids]
references.append(
    run_teacher_forced(
        "two_images_70",
        two_prompt_ids + two_ans_ids,
        two_inputs["pixel_values"],
        two_inputs["image_position_ids"],
        [{"image": "coffee", "max_soft_tokens": 70}, {"image": "text", "max_soft_tokens": 70}],
        len(two_prompt_ids),
    )
)

# 3. Sliding-window straddle case (~1,220 tokens):
#    - Image 1 (coffee @ 140) near the start (~pos 5..145),
#    - ~810 tokens of real prose from gemma4-reference-texts.json,
#    - Image 2 (text @ 140) around pos ~960..1,100 (straddling absolute position 1,024 during prefill!),
#    - ~120 trailing text tokens (at pos 1,029..1,169, Image 1 straddles the q-1,024 sliding boundary!).
long_body = texts_by_name["long"].removeprefix("<bos>")
prose_body = texts_by_name["prose"].removeprefix("<bos>")
mid_ids = tokenizer(long_body + "\n\n" + prose_body + "\n\n" + long_body, add_special_tokens=False)["input_ids"][:810]
tail_ids = tokenizer(prose_body + "\n\n" + long_body, add_special_tokens=False)["input_ids"][:120]

mid_text = tokenizer.decode(mid_ids, skip_special_tokens=True)
tail_text = tokenizer.decode(tail_ids, skip_special_tokens=True)
straddle_msgs = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": mid_text},
            {"type": "image"},
            {"type": "text", "text": "Summarize both images briefly."},
        ],
    }
]
straddle_text = processor.apply_chat_template(straddle_msgs, tokenize=False, add_generation_prompt=True)
straddle_inputs = processor(
    text=[straddle_text],
    images=[[pil_images["coffee"], pil_images["text"]]],
    max_soft_tokens=140,
    return_tensors="pt",
)
straddle_prompt_ids = straddle_inputs["input_ids"][0].tolist()
straddle_ids = straddle_prompt_ids + tail_ids
# Verify BOTH straddle invariants explicitly!
straddle_mm = [int(i == IMAGE_TOKEN) for i in straddle_ids]
s_spans = []
k = 0
while k < len(straddle_mm):
    if straddle_mm[k] == 1:
        s0 = k
        while k < len(straddle_mm) and straddle_mm[k] == 1:
            k += 1
        s_spans.append((s0, k))
    else:
        k += 1
assert len(s_spans) == 2, f"expected 2 spans, got {s_spans}"
assert s_spans[0][0] < 32 and s_spans[0][1] < 200, f"image 1 span unexpected: {s_spans[0]}"
assert s_spans[1][0] < 1024 < s_spans[1][1], f"image 2 must straddle 1024, got {s_spans[1]}"
assert len(straddle_ids) > s_spans[0][1] + 1024 - 40, f"tail must sweep across image 1 sliding boundary: len={len(straddle_ids)}, s0={s_spans[0]}"

references.append(
    run_teacher_forced(
        "straddle_1024",
        straddle_ids,
        straddle_inputs["pixel_values"],
        straddle_inputs["image_position_ids"],
        [{"image": "coffee", "max_soft_tokens": 140}, {"image": "text", "max_soft_tokens": 140}],
        len(straddle_prompt_ids),
    )
)

wall_s = time.monotonic() - t_total0
# macOS ru_maxrss is in bytes; Linux is in KiB.
rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_rss_mib = (rss_raw / (1024.0 * 1024.0)) if sys.platform == "darwin" else (rss_raw / 1024.0)
print(f"DONE in {wall_s:.1f} s, peak_rss={peak_rss_mib:.0f} MiB", flush=True)

json.dump(
    {
        "top_k": TOP_K,
        "model": json.load(open(files_path)),
        "cases_sha256": sha256(cases_path),
        "texts_sha256": sha256(texts_path),
        "versions": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
        },
        "dtype": "float32",
        "hidden_size": hidden,
        "sliding_window": config.text_config.sliding_window,
        "images": images,
        "processed": processed,
        "references": references,
        "special_embeddings": {"tokens": [BOI, EOI], "file": special_file},
        "build_stats": {"wall_s": round(wall_s, 1), "peak_rss_mib": round(peak_rss_mib, 1)},
    },
    open(f"{out}/index.json", "w"),
    indent=1,
)
