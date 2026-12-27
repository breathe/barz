# Gemma 4 12B (`gemma4_unified`) audio input and causal-audio decoder reference, by
# transformers 5.27.1 on Google's published weights in float32 on the CPU: the reference
# barz's 12B audio framing, float32 audio projection (`model.embed_audio`), causal audio
# attention (including sliding-window straddle and mixed image+audio prompts), and speech
# transcription WER are measured against.
#
# Run by gemma4-12b-audio-reference.nix; usage:
#   hf_gemma4_12b_audio_reference.py MODEL_DIR CLIPS_DIR IMAGES_DIR TEXTS_JSON FILES_JSON OUT
#
# Output:
# - clips/: copied WAV files + clips.json;
# - images/coffee.png: copied image used by mixed_image_audio;
# - embeddings/{clip}.f32: Gemma4UnifiedMultimodalEmbedder output (n_tokens x 3840 float32);
# - special_embeddings.f32: scaled token embeddings of [<|audio>, <audio|>] (2 x 3840);
# - references/{name}.top: teacher-forced top-64 (u32 id, f32 logprob) per position, for:
#     andrew_keen, jim_stolze, silence_zero, quiet_tone, straddle_1024, mixed_image_audio;
# - index.json: deterministic metadata (no timings or host stats), processor/mask
#     assertions, embedder output scale stats, teacher-forced reference metadata
#     (>= 200 scored post-prompt answer positions), and float32 greedy transcriptions
#     (with WER against the unverified clip transcripts) plus chord probe.
import hashlib
import json
import math
import os
import re
import resource
import struct
import sys
import time

import numpy as np
import torch
import transformers
from PIL import Image
from transformers.models.gemma4_unified.modeling_gemma4_unified import (
    get_block_sequence_ids_for_mask,
)

TOP_K = 64
SAMPLE_RATE = 16000
SAMPLES_PER_TOKEN = 640
MAX_TOKENS = 750
IMAGE_TOKEN = 258880
AUDIO_TOKEN = 258881
BOA = 256000
EOA = 258883
EOS_TOKENS = {1, 106}  # <eos>, <turn|>

model_dir, clips_dir, images_dir, texts_path, files_path, out = sys.argv[1:]
t_total0 = time.monotonic()
torch.manual_seed(0)
torch.set_grad_enabled(False)
torch.set_num_threads(12)

for d in ("embeddings", "references"):
    os.makedirs(f"{out}/{d}", exist_ok=True)

processor = transformers.AutoProcessor.from_pretrained(model_dir)
if type(processor.feature_extractor).__name__ != "Gemma4UnifiedAudioFeatureExtractor":
    sys.exit(
        f"feature extractor is {type(processor.feature_extractor).__name__}, "
        f"expected Gemma4UnifiedAudioFeatureExtractor"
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
assert config.audio_config.model_type == "gemma4_unified_audio", config.audio_config.model_type
assert config.audio_config.audio_samples_per_token == SAMPLES_PER_TOKEN, config.audio_config.audio_samples_per_token
assert config.audio_config.output_proj_dims == SAMPLES_PER_TOKEN, config.audio_config.output_proj_dims
assert abs(config.audio_config.rms_norm_eps - 1e-6) < 1e-12, config.audio_config.rms_norm_eps
assert config.audio_token_id == AUDIO_TOKEN == tokenizer.convert_tokens_to_ids("<|audio|>")
assert config.boa_token_id == BOA == tokenizer.convert_tokens_to_ids("<|audio>")
assert config.eoa_token_index == EOA == tokenizer.convert_tokens_to_ids("<audio|>")
assert config.text_config.use_bidirectional_attention == "vision", config.text_config.use_bidirectional_attention
assert config.text_config.sliding_window == 1024, config.text_config.sliding_window
hidden = config.text_config.hidden_size


def read_wav_f32(path):
    """Read 16 kHz mono 16-bit PCM (scaled by 1/32768) or 32-bit IEEE float WAV."""
    raw = open(path, "rb").read()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE file")
    pos = 12
    fmt = None
    data = None
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        size = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        pos += 8
        chunk = raw[pos : pos + size]
        pos += size + (size & 1)
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", chunk[:16])
        elif cid == b"data":
            data = chunk
    if fmt is None or data is None:
        raise ValueError(f"{path}: missing fmt or data chunk")
    tag, channels, sr, _, _, bps = fmt
    if sr != SAMPLE_RATE or channels != 1:
        raise ValueError(f"{path}: expected 16000 Hz mono, got {sr} Hz {channels} ch")
    if tag == 1 and bps == 16:
        arr = np.frombuffer(data, dtype="<i2").astype(np.float32) / np.float32(32768.0)
    elif tag == 3 and bps == 32:
        arr = np.frombuffer(data, dtype="<f4").copy()
    else:
        raise ValueError(f"{path}: unsupported WAV format tag={tag}, bps={bps}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: non-finite samples")
    return arr


def frame_waveform(waveform):
    pad_len = (-len(waveform)) % SAMPLES_PER_TOKEN
    if pad_len:
        waveform = np.pad(waveform, (0, pad_len), mode="constant", constant_values=0.0)
    return waveform.reshape(-1, SAMPLES_PER_TOKEN).astype(np.float32)


def save(path, array, dtype):
    np.ascontiguousarray(array, dtype=dtype).tofile(f"{out}/{path}")
    return path


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def normalize_words(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]+", " ", text)
    return text.split()


def word_error_rate(reference, hypothesis):
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev = dp[0]
        dp[0] = i
        for j, h in enumerate(hyp, 1):
            cur = dp[j]
            cost = 0 if r == h else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / len(ref)


def find_spans(ids, token_id):
    spans = []
    i = 0
    while i < len(ids):
        if ids[i] == token_id:
            s = i
            while i < len(ids) and ids[i] == token_id:
                i += 1
            spans.append([s, i])
        else:
            i += 1
    return spans


def run_teacher_forced(
    name,
    ids,
    mm_types,
    prompt_len,
    clip_specs,
    image_specs,
    input_features,
    input_features_mask,
    pixel_values=None,
    image_position_ids=None,
):
    t0 = time.monotonic()
    input_ids = torch.tensor([ids], dtype=torch.long)
    mm_tensor = torch.tensor([mm_types], dtype=torch.long)
    block_ids = get_block_sequence_ids_for_mask(mm_tensor, device=torch.device("cpu"))[0].tolist()
    audio_spans = find_spans(ids, AUDIO_TOKEN)
    image_spans = find_spans(ids, IMAGE_TOKEN)

    # Assert causal attention over every audio position (block_sequence_ids == -1) and
    # bidirectional vision blocks ONLY over image positions.
    for s, e in audio_spans:
        assert all(b == -1 for b in block_ids[s:e]), f"{name}: audio span [{s}, {e}) not causal: {set(block_ids[s:e])}"
    for group_idx, (s, e) in enumerate(image_spans):
        assert all(b == group_idx for b in block_ids[s:e]), f"{name}: image span [{s}, {e}) wrong block id"
    non_image_positions = [i for i, tid in enumerate(ids) if tid != IMAGE_TOKEN]
    assert all(block_ids[i] == -1 for i in non_image_positions), f"{name}: non-image position has bidirectional block"

    kwargs = dict(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        input_features=input_features,
        input_features_mask=input_features_mask,
        mm_token_type_ids=mm_tensor,
        use_cache=False,
    )
    if pixel_values is not None:
        kwargs["pixel_values"] = pixel_values
        kwargs["image_position_ids"] = image_position_ids

    logits = model(**kwargs).logits
    logits = logits[0, :-1].to(torch.float32)
    assert bool(torch.isfinite(logits).all()), f"{name}: non-finite logits"
    lse = torch.logsumexp(logits, dim=-1)
    logprobs = logits - lse[:, None]
    target = torch.tensor(ids[1:], dtype=torch.long)
    target_logprob = logprobs.gather(1, target[:, None])[:, 0]
    top_lp, top_ids = logprobs.topk(TOP_K, dim=-1)
    records = torch.stack([top_ids.to(torch.int32).view(torch.float32), top_lp], dim=-1)
    top_path = save(f"references/{name}.top", records.contiguous().numpy(), "<f4")
    dt = time.monotonic() - t0
    post_slice = slice(prompt_len - 1, len(ids) - 1)
    post_top1 = (top_ids[post_slice, 0] == target[post_slice]).float().mean().item()
    post_nll = -target_logprob[post_slice].mean().item()
    n_post = len(ids) - prompt_len
    print(
        f"ref {name}: {len(ids)} tokens (post_prompt={n_post}), audio_spans={audio_spans}, "
        f"image_spans={image_spans}, post_nll={post_nll:.4f}, post_top1={post_top1:.3f}, {dt:.1f} s",
        flush=True,
    )
    return {
        "name": name,
        "clips": clip_specs,
        "images": image_specs,
        "ids": ids,
        "mm_token_type_ids": mm_types,
        "audio_spans": audio_spans,
        "image_spans": image_spans,
        "prompt_len": prompt_len,
        "post_prompt_positions": n_post,
        "target_logprob": target_logprob.tolist(),
        "logsumexp": lse.tolist(),
        "top": top_path,
    }


def greedy_generate(inputs, max_new_tokens=96):
    """Exact argmax greedy decode with KV cache, stopping on <eos> or <turn|>."""
    t0 = time.monotonic()
    out_obj = model(
        input_ids=inputs["input_ids"],
        attention_mask=torch.ones_like(inputs["input_ids"]),
        input_features=inputs["input_features"],
        input_features_mask=inputs["input_features_mask"],
        mm_token_type_ids=inputs["mm_token_type_ids"],
        use_cache=True,
    )
    past = out_obj.past_key_values
    next_id = int(out_obj.logits[0, -1].to(torch.float32).argmax().item())
    generated = [next_id]
    while next_id not in EOS_TOKENS and len(generated) < max_new_tokens:
        step = model(
            input_ids=torch.tensor([[next_id]], dtype=torch.long),
            past_key_values=past,
            use_cache=True,
        )
        past = step.past_key_values
        next_id = int(step.logits[0, -1].to(torch.float32).argmax().item())
        generated.append(next_id)
    dt = time.monotonic() - t0
    content_ids = [t for t in generated if t not in EOS_TOKENS]
    decoded = tokenizer.decode(content_ids, skip_special_tokens=True).strip()
    return generated, decoded, dt


clips = json.load(open(f"{clips_dir}/clips.json", encoding="utf-8"))
clips_by_name = {c["name"]: c for c in clips}
texts_by_name = {t["name"]: t["text"] for t in json.load(open(texts_path, encoding="utf-8"))}

waveforms = {}
processed = []
audio_mm_type_seen = set()
all_nonzero_row_rms = []

for clip in clips:
    name = clip["name"]
    t0 = time.monotonic()
    wav = read_wav_f32(f"{clips_dir}/{clip['file']}")
    assert len(wav) == clip["num_samples"], f"{name}: sample count mismatch"
    waveforms[name] = wav
    frames = frame_waveform(wav)
    n_tokens = frames.shape[0]
    assert n_tokens == clip["num_tokens"] <= MAX_TOKENS

    question = "Describe what you hear in this audio clip."
    messages = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], audio=[wav], return_tensors="pt")

    in_feats = inputs["input_features"]
    in_mask = inputs["input_features_mask"]
    assert in_feats.shape == (1, n_tokens, SAMPLES_PER_TOKEN), f"{name}: bad input_features {in_feats.shape}"
    assert in_mask.shape == (1, n_tokens) and bool(in_mask.all()), f"{name}: bad input_features_mask"
    assert torch.equal(in_feats[0], torch.from_numpy(frames)), f"{name}: framed input_features mismatch"

    expanded = text.replace("<|audio|>", "<|audio>" + "<|audio|>" * n_tokens + "<audio|>")
    ids = inputs["input_ids"][0].tolist()
    assert tokenizer(expanded, add_special_tokens=False)["input_ids"] == ids, f"{name}: expansion mismatch"
    assert ids.count(AUDIO_TOKEN) == n_tokens

    mm_types = inputs["mm_token_type_ids"][0].tolist()
    audio_pos_types = {mm_types[i] for i, tid in enumerate(ids) if tid == AUDIO_TOKEN}
    assert len(audio_pos_types) == 1, f"{name}: mixed audio mm_token_type_ids {audio_pos_types}"
    audio_mm_id = next(iter(audio_pos_types))
    assert audio_mm_id == 3, f"{name}: expected audio mm_token_type_id=3, got {audio_mm_id}"
    audio_mm_type_seen.add(audio_mm_id)
    non_audio_types = {mm_types[i] for i, tid in enumerate(ids) if tid != AUDIO_TOKEN}
    assert non_audio_types == {0}, f"{name}: unexpected non-audio mm_token_type_ids {non_audio_types}"

    block_ids = get_block_sequence_ids_for_mask(inputs["mm_token_type_ids"], device=torch.device("cpu"))
    assert bool((block_ids == -1).all()), f"{name}: audio must attend causally (block_sequence_ids == -1)"

    a_out = model.model.get_audio_features(in_feats, in_mask, return_dict=True)
    emb = a_out.pooler_output[0]
    assert emb.shape == (n_tokens, hidden), emb.shape
    assert bool(torch.isfinite(emb).all()), f"{name}: non-finite audio embedding"

    row_rms = emb.pow(2).mean(dim=-1).sqrt()
    overall_rms = emb.pow(2).mean().sqrt().item()
    max_abs = emb.abs().max().item()
    all_nonzero_row_rms.extend(v for v in row_rms.tolist() if v > 0.0)

    emb_path = save(f"embeddings/{name}.f32", emb.numpy(), "<f4")
    processed.append(
        {
            "clip": name,
            "file": clip["file"],
            "format": clip["format"],
            "num_samples": len(wav),
            "num_tokens": n_tokens,
            "text": text,
            "expanded": expanded,
            "ids": ids,
            "audio_mm_token_type_id": audio_mm_id,
            "embeddings": emb_path,
            "scale": {
                "row_rms_min": float(row_rms.min().item()),
                "row_rms_median": float(row_rms.median().item()),
                "row_rms_max": float(row_rms.max().item()),
                "overall_rms": float(overall_rms),
                "max_abs": float(max_abs),
            },
        }
    )
    print(
        f"embed {name}: {len(wav)} samples -> {n_tokens} tokens, "
        f"row_rms=[{row_rms.min().item():.4g}, {row_rms.median().item():.4g}, {row_rms.max().item():.4g}], "
        f"max_abs={max_abs:.4g}, {time.monotonic() - t0:.2f} s",
        flush=True,
    )

assert len(audio_mm_type_seen) == 1
audio_mm_type_id = next(iter(audio_mm_type_seen))
overall_scale = {
    "nonzero_row_rms_min": float(min(all_nonzero_row_rms)),
    "nonzero_row_rms_median": float(np.median(all_nonzero_row_rms)),
    "nonzero_row_rms_max": float(max(all_nonzero_row_rms)),
}
print(f"audio mm_token_type_id={audio_mm_type_id}, overall_scale={overall_scale}", flush=True)

# Scaled token embeddings of <|audio> and <audio|>.
embed_tokens = model.model.get_input_embeddings()
special = embed_tokens(torch.tensor([BOA, EOA]))
special_file = save("special_embeddings.f32", special.numpy(), "<f4")

# Greedy float32 transcriptions on the two CC0 speech clips + honest music probe on C-major triad.
greedy_specs = [
    (
        "andrew_keen",
        "Transcribe the speech in this audio clip verbatim. Reply with only the transcript.",
        clips_by_name["andrew_keen"]["unverified_transcript"],
        clips_by_name["andrew_keen"]["transcript_source"],
    ),
    (
        "jim_stolze",
        "Transcribe the speech in this audio clip verbatim. Reply with only the transcript.",
        clips_by_name["jim_stolze"]["unverified_transcript"],
        clips_by_name["jim_stolze"]["transcript_source"],
    ),
    (
        "chord_c_major",
        "Describe what you hear in this audio clip in one short sentence.",
        None,
        None,
    ),
]
greedy_results = []
for clip_name, prompt_text, unverified_transcript, transcript_source in greedy_specs:
    msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt_text}]}]
    t = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = processor(text=[t], audio=[waveforms[clip_name]], return_tensors="pt")
    gen_ids, decoded, dt = greedy_generate(inp, max_new_tokens=96)
    wer = word_error_rate(unverified_transcript, decoded) if unverified_transcript is not None else None
    rec = {
        "clip": clip_name,
        "prompt": prompt_text,
        "prompt_ids": inp["input_ids"][0].tolist(),
        "generated_ids": gen_ids,
        "decoded": decoded,
        "unverified_transcript": unverified_transcript,
        "transcript_source": transcript_source,
        "wer_against_unverified_transcript": round(wer, 6) if wer is not None else None,
    }
    greedy_results.append(rec)
    print(
        f"greedy {clip_name} ({dt:.1f} s, {len(gen_ids)} tok, "
        f"wer_unverified={rec['wer_against_unverified_transcript']}): {decoded!r}",
        flush=True,
    )

# Teacher-forced decoder reference cases (>= 200 total post-prompt answer positions).
references = []

single_cases = [
    (
        "andrew_keen",
        "andrew_keen",
        "Transcribe the speech in this audio clip verbatim, then briefly say where the speaker is based.",
        (
            "My name is Andrew Keen. I am an entrepreneur and writer based in Santa Rosa in California.\n\n"
            "The speaker is based in Santa Rosa, California, and describes himself as an entrepreneur and writer.<turn|>"
        ),
    ),
    (
        "jim_stolze",
        "jim_stolze",
        "Transcribe the speech in this audio clip verbatim, then briefly say what event he organizes and since when.",
        (
            "My name is Jim Stolze. I'm the organizer of TEDxAmsterdam. I was born on November 30th in 1973, "
            "and I've been organizing TEDx events since 2009.\n\n"
            "He organizes TEDxAmsterdam and has been organizing TEDx events since 2009.<turn|>"
        ),
    ),
    (
        "silence_zero",
        "silence_zero",
        "Describe what you hear in this audio clip.",
        (
            "This audio clip is completely silent from start to finish. There is no speech, music, or background "
            "sound audible anywhere in the recording.<turn|>"
        ),
    ),
    (
        "quiet_tone",
        "quiet_tone",
        "Describe what you hear in this audio clip.",
        (
            "This audio clip contains a very quiet, steady musical tone with no spoken words or other background "
            "sounds audible in the recording.<turn|>"
        ),
    ),
]

for ref_name, clip_name, prompt_text, answer_text in single_cases:
    msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt_text}]}]
    t = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = processor(text=[t], audio=[waveforms[clip_name]], return_tensors="pt")
    p_ids = inp["input_ids"][0].tolist()
    p_mm = inp["mm_token_type_ids"][0].tolist()
    a_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    references.append(
        run_teacher_forced(
            ref_name,
            p_ids + a_ids,
            p_mm + [0] * len(a_ids),
            len(p_ids),
            [clip_name],
            [],
            inp["input_features"],
            inp["input_features_mask"],
        )
    )

# 5. Sliding-window straddle case (~1,220 tokens):
#    ~360 tokens of prose before `max_480000` (750 audio tokens) so the audio span
#    straddles absolute position 1,024 (`start < 1024 < end`), followed by ~65 answer tokens.
long_body = texts_by_name["long"].removeprefix("<bos>")
prefix_ids = tokenizer(long_body, add_special_tokens=False)["input_ids"][:360]
prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=True)
straddle_msgs = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": prefix_text + "\n\nListen to the following 30-second recording:\n"},
            {"type": "audio"},
            {"type": "text", "text": "\nSummarize who speaks at the beginning and at the end of the clip."},
        ],
    }
]
straddle_text = processor.apply_chat_template(straddle_msgs, tokenize=False, add_generation_prompt=True)
straddle_inp = processor(text=[straddle_text], audio=[waveforms["max_480000"]], return_tensors="pt")
s_p_ids = straddle_inp["input_ids"][0].tolist()
s_p_mm = straddle_inp["mm_token_type_ids"][0].tolist()
s_ans_ids = tokenizer(
    "At the beginning of the recording, Jim Stolze introduces himself as the organizer of TEDxAmsterdam, "
    "born on November 30th, 1973, organizing TEDx events since 2009. After a silent middle section, "
    "Andrew Keen introduces himself at the end as an entrepreneur and writer based in Santa Rosa, California.<turn|>",
    add_special_tokens=False,
)["input_ids"]
s_audio_spans = find_spans(s_p_ids, AUDIO_TOKEN)
assert len(s_audio_spans) == 1, s_audio_spans
assert s_audio_spans[0][0] < 1024 < s_audio_spans[0][1], f"audio span must straddle 1024: {s_audio_spans}"
references.append(
    run_teacher_forced(
        "straddle_1024",
        s_p_ids + s_ans_ids,
        s_p_mm + [0] * len(s_ans_ids),
        len(s_p_ids),
        ["max_480000"],
        [],
        straddle_inp["input_features"],
        straddle_inp["input_features_mask"],
    )
)

# 6. Mixed image + audio prompt: verifies vision stays a single bidirectional block while
#    audio in the same prompt remains strictly causal (block_sequence_ids == -1).
coffee_pil = Image.open(f"{images_dir}/coffee.png")
mixed_msgs = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "audio"},
            {"type": "text", "text": "Briefly describe the image and say who is speaking in the audio."},
        ],
    }
]
mixed_text = processor.apply_chat_template(mixed_msgs, tokenize=False, add_generation_prompt=True)
mixed_inp = processor(
    text=[mixed_text],
    images=[[coffee_pil]],
    audio=[waveforms["andrew_keen"]],
    max_soft_tokens=70,
    return_tensors="pt",
)
m_p_ids = mixed_inp["input_ids"][0].tolist()
m_p_mm = mixed_inp["mm_token_type_ids"][0].tolist()
m_ans_ids = tokenizer(
    "The image shows a cup of coffee on a saucer with a spoon beside it. "
    "In the audio clip, Andrew Keen introduces himself as an entrepreneur and writer based in Santa Rosa, California.<turn|>",
    add_special_tokens=False,
)["input_ids"]
assert len(find_spans(m_p_ids, IMAGE_TOKEN)) == 1
assert len(find_spans(m_p_ids, AUDIO_TOKEN)) == 1
references.append(
    run_teacher_forced(
        "mixed_image_audio",
        m_p_ids + m_ans_ids,
        m_p_mm + [0] * len(m_ans_ids),
        len(m_p_ids),
        ["andrew_keen"],
        [{"image": "coffee", "file": "images/coffee.png", "max_soft_tokens": 70}],
        mixed_inp["input_features"],
        mixed_inp["input_features_mask"],
        pixel_values=mixed_inp["pixel_values"],
        image_position_ids=mixed_inp["image_position_ids"],
    )
)

total_post_prompt = sum(r["post_prompt_positions"] for r in references)
assert total_post_prompt >= 200, f"expected >= 200 scored post-prompt positions, got {total_post_prompt}"

wall_s = time.monotonic() - t_total0
rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_rss_mib = (rss_raw / (1024.0 * 1024.0)) if sys.platform == "darwin" else (rss_raw / 1024.0)
print(
    f"DONE in {wall_s:.1f} s, peak_rss={peak_rss_mib:.0f} MiB, "
    f"total_post_prompt_positions={total_post_prompt}",
    flush=True,
)

json.dump(
    {
        "top_k": TOP_K,
        "model": json.load(open(files_path)),
        "texts_sha256": sha256(texts_path),
        "versions": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        },
        "dtype": "float32",
        "hidden_size": hidden,
        "sliding_window": config.text_config.sliding_window,
        "audio_config": {
            "model_type": config.audio_config.model_type,
            "audio_samples_per_token": config.audio_config.audio_samples_per_token,
            "output_proj_dims": config.audio_config.output_proj_dims,
            "rms_norm_eps": config.audio_config.rms_norm_eps,
            "sampling_rate": SAMPLE_RATE,
            "audio_seq_length": MAX_TOKENS,
            "boa_token_id": BOA,
            "audio_token_id": AUDIO_TOKEN,
            "eoa_token_index": EOA,
            "audio_mm_token_type_id": audio_mm_type_id,
        },
        "overall_scale": overall_scale,
        "total_post_prompt_positions": total_post_prompt,
        "clips": clips,
        "processed": processed,
        "greedy": greedy_results,
        "references": references,
        "special_embeddings": {"tokens": [BOA, EOA], "file": special_file},
    },
    open(f"{out}/index.json", "w", encoding="utf-8"),
    indent=1,
)
