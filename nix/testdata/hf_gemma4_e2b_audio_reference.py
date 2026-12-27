# Gemma 4 E2B audio front end, per-layer Conformer intermediates, causal-audio decoder
# distributions, greedy speech transcriptions, and two-prompt no-speech probes, computed by
# transformers 5.27.1 on Google's published weights in float32 on the CPU.
#
# Run by gemma4-e2b-audio-reference.nix; usage:
#   hf_gemma4_e2b_audio_reference.py MODEL_DIR CLIPS_DIR IMAGES_DIR TEXTS_JSON FILES_JSON OUT
import hashlib
import json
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
from transformers.masking_utils import create_bidirectional_mask
from transformers.models.gemma4.modeling_gemma4 import sliding_window_mask_function

TOP_K = 64
SAMPLE_RATE = 16000
MAX_TOKENS = 750
IMAGE_TOKEN = 258880
AUDIO_TOKEN = 258881
BOA = 256000
EOA = 258883
EOS_TOKENS = {1, 106}  # <eos>, <turn|>

# Clips for which full per-layer Conformer intermediates (sscp, layer_00..11, output_proj)
# are saved so isolated per-stage verification covers speech, boundary, silence, and all
# three pure-sine conditioning clips.
LAYER_DUMP_CLIPS = ("andrew_keen", "len_321", "silence_zero", "quiet_tone", "chord_c_major", "max_480000")

# Two fixed prompts for measuring invented-speech rates across all 7 no-speech clips.
NO_SPEECH_PROMPTS = [
    (
        "no_speech_allowed",
        'Transcribe any spoken words in this audio. If there is no speech, say "No speech."',
    ),
    (
        "plain_transcribe",
        "Transcribe this audio.",
    ),
]

model_dir, clips_dir, images_dir, texts_path, files_path, out = sys.argv[1:]
t_total0 = time.monotonic()
torch.manual_seed(0)
torch.set_grad_enabled(False)
torch.set_num_threads(12)

for d in ("mel", "layers", "embeddings", "references"):
    os.makedirs(f"{out}/{d}", exist_ok=True)

processor = transformers.AutoProcessor.from_pretrained(model_dir)
if type(processor.feature_extractor).__name__ != "Gemma4AudioFeatureExtractor":
    sys.exit(
        f"feature extractor is {type(processor.feature_extractor).__name__}, "
        f"expected Gemma4AudioFeatureExtractor"
    )
tokenizer = processor.tokenizer

start = time.monotonic()
model = transformers.Gemma4ForConditionalGeneration.from_pretrained(
    model_dir, dtype=torch.float32, attn_implementation="eager", use_kernels=False
)
model.eval()
print(f"loaded {type(model).__name__} in {time.monotonic() - start:.1f} s", flush=True)

config = model.config
ac = config.audio_config
tc = config.text_config
assert ac.model_type == "gemma4_audio", ac.model_type
assert ac.hidden_size == 1024, ac.hidden_size
assert ac.num_hidden_layers == 12, ac.num_hidden_layers
assert ac.num_attention_heads == 8, ac.num_attention_heads
assert ac.attention_chunk_size == 12, ac.attention_chunk_size
assert ac.attention_context_left == 13, ac.attention_context_left
assert ac.attention_context_right == 0, ac.attention_context_right
assert ac.conv_kernel_size == 5, ac.conv_kernel_size
assert ac.output_proj_dims == 1536, ac.output_proj_dims
assert list(ac.subsampling_conv_channels) == [128, 32], ac.subsampling_conv_channels
assert ac.use_clipped_linears is True, ac.use_clipped_linears
assert abs(ac.rms_norm_eps - 1e-6) < 1e-12, ac.rms_norm_eps
assert abs(ac.residual_weight - 0.5) < 1e-12, ac.residual_weight
assert abs(ac.attention_logit_cap - 50.0) < 1e-12, ac.attention_logit_cap
assert config.audio_token_id == AUDIO_TOKEN == tokenizer.convert_tokens_to_ids("<|audio|>")
assert config.boa_token_id == BOA == tokenizer.convert_tokens_to_ids("<|audio>")
assert config.eoa_token_index == EOA == tokenizer.convert_tokens_to_ids("<audio|>")
assert tc.use_bidirectional_attention is None, tc.use_bidirectional_attention
assert tc.sliding_window == 512, tc.sliding_window
assert tc.hidden_size_per_layer_input == 256, tc.hidden_size_per_layer_input
hidden = tc.hidden_size
assert hidden == 1536, hidden


def e2b_formula_tokens(n):
    if n < 161:
        return 0
    valid_mel = (n - 161) // 160 + 1
    return (valid_mel + 3) // 4


def read_wav_f32(path):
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


# Assert exact token count formula against Gemma4Processor at every edge from 1 to 480,000.
edge_checks = []
for n in (1, 160, 161, 320, 321, 640, 641, 800, 801, 479360, 479361, 479840, 479841, 480000):
    wav_edge = np.zeros(n, dtype=np.float32)
    out_p = processor(text=["<|audio|>"], audio=[wav_edge], return_tensors="pt")
    n_tok = int((out_p["input_ids"][0] == AUDIO_TOKEN).sum().item())
    n_frames = int(out_p["input_features"].shape[1])
    n_valid = int(out_p["input_features_mask"][0].sum().item())
    want_tok = e2b_formula_tokens(n)
    assert n_tok == want_tok, f"edge n={n}: processor gave {n_tok} tokens, formula gave {want_tok}"
    edge_checks.append(
        {"num_samples": n, "num_frames": n_frames, "valid_frames": n_valid, "num_tokens": n_tok}
    )
print(f"verified {len(edge_checks)} processor boundary lengths (1..=480000)", flush=True)


def run_audio_with_layers(in_feats, in_mask):
    """Runs Gemma4AudioModel + embed_audio step by step and verifies bit-identity with
    model.model.get_audio_features()."""
    tower = model.model.audio_tower
    h, out_mask = tower.subsample_conv_projection(in_feats, in_mask)
    pos_emb = tower.rel_pos_enc(h)
    attn_mask = create_bidirectional_mask(
        config=tower.config,
        inputs_embeds=h,
        attention_mask=out_mask,
        and_mask_function=sliding_window_mask_function(
            (tower.config.attention_context_left - 1, tower.config.attention_context_right)
        ),
    )
    if attn_mask is not None:
        attn_mask = tower._convert_4d_mask_to_blocked_5d(attn_mask)

    sscp_out = h[0].detach().clone()
    layer_outs = []
    for layer in tower.layers[: tower.config.num_hidden_layers]:
        h = layer(h, attention_mask=attn_mask, position_embeddings=pos_emb)
        layer_outs.append(h[0].detach().clone())
    proj_out = tower.output_proj(h)
    emb_full = model.model.embed_audio(inputs_embeds=proj_out)

    # Verify exact identity against model.model.get_audio_features.
    ref_out = model.model.get_audio_features(in_feats, in_mask, return_dict=True)
    assert torch.equal(emb_full, ref_out.pooler_output), "step-by-step Conformer diverged from get_audio_features"
    assert torch.equal(out_mask, ref_out.attention_mask), "subsampling mask diverged"

    valid_emb = emb_full[out_mask]
    return valid_emb, out_mask[0], sscp_out, layer_outs, proj_out[0]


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
    audio_spans = find_spans(ids, AUDIO_TOKEN)
    image_spans = find_spans(ids, IMAGE_TOKEN)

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
    t0 = time.monotonic()
    out_obj = model(
        input_ids=inputs["input_ids"],
        attention_mask=torch.ones_like(inputs["input_ids"]),
        input_features=inputs["input_features"],
        input_features_mask=inputs["input_features_mask"],
        mm_token_type_ids=inputs["mm_token_type_ids"],
        use_cache=True,
    )
    past = getattr(out_obj, "past_key_values", None)
    if past is None:
        past = out_obj.cache
    next_id = int(out_obj.logits[0, -1].to(torch.float32).argmax().item())
    generated = [next_id]
    while next_id not in EOS_TOKENS and len(generated) < max_new_tokens:
        step = model(
            input_ids=torch.tensor([[next_id]], dtype=torch.long),
            past_key_values=past,
            use_cache=True,
        )
        past = getattr(step, "past_key_values", None)
        if past is None:
            past = step.cache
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
    wav = read_wav_f32(f"{clips_dir}/{clip['file']}")
    assert len(wav) == clip["num_samples"], f"{name}: sample count mismatch"
    waveforms[name] = wav
    n_tokens = e2b_formula_tokens(len(wav))
    assert n_tokens == clip["num_tokens"] <= MAX_TOKENS

    if n_tokens == 0:
        # Sub-161-sample clips (len_1, len_160): assert processor yields 0 tokens and skip encoder.
        out_p = processor(text=["<|audio|>"], audio=[wav], return_tensors="pt")
        assert int((out_p["input_ids"][0] == AUDIO_TOKEN).sum().item()) == 0
        continue

    t0 = time.monotonic()
    question = "Describe what you hear in this audio clip."
    messages = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], audio=[wav], return_tensors="pt")

    in_feats = inputs["input_features"]
    in_mask = inputs["input_features_mask"]
    num_mel_frames = int(in_feats.shape[1])
    valid_mel_frames = int(in_mask[0].sum().item())
    assert in_feats.shape == (1, num_mel_frames, 128), in_feats.shape

    expanded = text.replace("<|audio|>", "<|audio>" + "<|audio|>" * n_tokens + "<audio|>")
    ids = inputs["input_ids"][0].tolist()
    assert tokenizer(expanded, add_special_tokens=False)["input_ids"] == ids, f"{name}: expansion mismatch"
    assert ids.count(AUDIO_TOKEN) == n_tokens

    mm_types = inputs["mm_token_type_ids"][0].tolist()
    audio_pos_types = {mm_types[i] for i, tid in enumerate(ids) if tid == AUDIO_TOKEN}
    assert audio_pos_types == {3}, f"{name}: expected audio mm_token_type_id=3, got {audio_pos_types}"
    audio_mm_type_seen.add(3)

    # Save float32 mel features and mask for standalone Rust mel front-end testing.
    mel_path = save(f"mel/{name}.f32", in_feats[0].numpy(), "<f4")
    mel_mask_path = save(f"mel/{name}.mask.u8", in_mask[0].to(torch.uint8).numpy(), "<u1")

    dump_layers = name in LAYER_DUMP_CLIPS
    if dump_layers:
        emb, enc_mask, sscp_out, layer_outs, proj_out = run_audio_with_layers(in_feats, in_mask)
        ldir = f"layers/{name}"
        os.makedirs(f"{out}/{ldir}", exist_ok=True)
        layer_files = {
            "enc_frames": int(enc_mask.shape[0]),
            "enc_valid": int(enc_mask.sum().item()),
            "enc_mask": save(f"{ldir}/enc_mask.u8", enc_mask.to(torch.uint8).numpy(), "<u1"),
            "sscp": save(f"{ldir}/sscp.f32", sscp_out.numpy(), "<f4"),
            "layers": [
                save(f"{ldir}/layer_{idx:02d}.f32", lo.numpy(), "<f4")
                for idx, lo in enumerate(layer_outs)
            ],
            "output_proj": save(f"{ldir}/output_proj.f32", proj_out.numpy(), "<f4"),
        }
    else:
        a_out = model.model.get_audio_features(in_feats, in_mask, return_dict=True)
        emb = a_out.pooler_output[a_out.attention_mask]
        layer_files = None

    assert emb.shape == (n_tokens, hidden), f"{name}: {emb.shape} vs {(n_tokens, hidden)}"
    assert bool(torch.isfinite(emb).all()), f"{name}: non-finite audio embedding"

    row_rms = emb.pow(2).mean(dim=-1).sqrt()
    overall_rms = emb.pow(2).mean().sqrt().item()
    max_abs = emb.abs().max().item()
    all_nonzero_row_rms.extend(v for v in row_rms.tolist() if v > 0.0)

    emb_path = save(f"embeddings/{name}.f32", emb.numpy(), "<f4")
    rec = {
        "clip": name,
        "file": clip["file"],
        "format": clip["format"],
        "num_samples": len(wav),
        "num_mel_frames": num_mel_frames,
        "valid_mel_frames": valid_mel_frames,
        "num_tokens": n_tokens,
        "text": text,
        "expanded": expanded,
        "ids": ids,
        "audio_mm_token_type_id": 3,
        "mel": mel_path,
        "mel_mask": mel_mask_path,
        "embeddings": emb_path,
        "scale": {
            "row_rms_min": float(row_rms.min().item()),
            "row_rms_median": float(row_rms.median().item()),
            "row_rms_max": float(row_rms.max().item()),
            "overall_rms": float(overall_rms),
            "max_abs": float(max_abs),
        },
    }
    if layer_files is not None:
        rec["layer_dumps"] = layer_files
    processed.append(rec)
    print(
        f"embed {name}: {len(wav)} samples -> {num_mel_frames} mel ({valid_mel_frames} valid) -> "
        f"{n_tokens} tokens, row_rms=[{row_rms.min().item():.4g}, {row_rms.median().item():.4g}, "
        f"{row_rms.max().item():.4g}], {time.monotonic() - t0:.2f} s",
        flush=True,
    )

# Verify decoder causality directly: perturbing the last audio frame leaves earlier logits identical.
caus_msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Hi"}]}]
caus_text = processor.apply_chat_template(caus_msgs, tokenize=False, add_generation_prompt=True)
caus_a = processor(text=[caus_text], audio=[waveforms["len_801"]], return_tensors="pt")
wav_b = waveforms["len_801"].copy()
wav_b[-10:] = -wav_b[-10:]
caus_b = processor(text=[caus_text], audio=[wav_b], return_tensors="pt")
a_span = find_spans(caus_a["input_ids"][0].tolist(), AUDIO_TOKEN)[0]
assert a_span[1] - a_span[0] == 2, a_span
logits_a = model(
    input_ids=caus_a["input_ids"],
    attention_mask=torch.ones_like(caus_a["input_ids"]),
    input_features=caus_a["input_features"],
    input_features_mask=caus_a["input_features_mask"],
    mm_token_type_ids=caus_a["mm_token_type_ids"],
    use_cache=False,
).logits[0]
logits_b = model(
    input_ids=caus_b["input_ids"],
    attention_mask=torch.ones_like(caus_b["input_ids"]),
    input_features=caus_b["input_features"],
    input_features_mask=caus_b["input_features_mask"],
    mm_token_type_ids=caus_b["mm_token_type_ids"],
    use_cache=False,
).logits[0]
# Earlier audio token (position a_span[0]) must be unchanged when only the later samples change.
early_diff = (logits_a[: a_span[0] + 1] - logits_b[: a_span[0] + 1]).abs().max().item()
late_diff = (logits_a[a_span[1] - 1 :] - logits_b[a_span[1] - 1 :]).abs().max().item()
assert early_diff == 0.0, f"decoder audio is not strictly causal: early_diff={early_diff}"
assert late_diff > 0.0, "perturbing tail audio had zero effect"
print(f"verified E2B decoder causality: early_diff={early_diff}, late_diff={late_diff:.4g}", flush=True)

overall_scale = {
    "nonzero_row_rms_min": float(min(all_nonzero_row_rms)),
    "nonzero_row_rms_median": float(np.median(all_nonzero_row_rms)),
    "nonzero_row_rms_max": float(max(all_nonzero_row_rms)),
}

# Scaled token embeddings of <|audio> and <audio|>.
special = model.model.get_input_embeddings()(torch.tensor([BOA, EOA]))
special_file = save("special_embeddings.f32", special.numpy(), "<f4")

# Greedy float32 transcriptions on the two CC0 speech clips.
greedy_results = []
for clip_name in ("andrew_keen", "jim_stolze"):
    prompt_text = "Transcribe the speech in this audio clip verbatim. Reply with only the transcript."
    msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt_text}]}]
    t = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = processor(text=[t], audio=[waveforms[clip_name]], return_tensors="pt")
    gen_ids, decoded, dt = greedy_generate(inp, max_new_tokens=96)
    ref_text = clips_by_name[clip_name]["unverified_transcript"]
    wer = word_error_rate(ref_text, decoded)
    rec = {
        "clip": clip_name,
        "prompt": prompt_text,
        "prompt_ids": inp["input_ids"][0].tolist(),
        "generated_ids": gen_ids,
        "decoded": decoded,
        "unverified_transcript": ref_text,
        "transcript_source": clips_by_name[clip_name]["transcript_source"],
        "wer_against_unverified_transcript": round(wer, 6),
    }
    greedy_results.append(rec)
    print(f"greedy speech {clip_name} ({dt:.1f} s, wer={wer:.4f}): {decoded!r}", flush=True)

# Two-prompt no-speech probes on all 7 no-speech clips.
no_speech_clips = [c["name"] for c in clips if c.get("no_speech")]
assert len(no_speech_clips) == 7, no_speech_clips
no_speech_results = []
for clip_name in no_speech_clips:
    for prompt_id, prompt_text in NO_SPEECH_PROMPTS:
        msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": prompt_text}]}]
        t = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[t], audio=[waveforms[clip_name]], return_tensors="pt")
        gen_ids, decoded, dt = greedy_generate(inp, max_new_tokens=64)
        no_speech_results.append(
            {
                "clip": clip_name,
                "prompt_id": prompt_id,
                "prompt": prompt_text,
                "prompt_ids": inp["input_ids"][0].tolist(),
                "generated_ids": gen_ids,
                "decoded": decoded,
            }
        )
        print(f"no_speech {clip_name} [{prompt_id}] ({dt:.1f} s): {decoded!r}", flush=True)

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

# 5. Sliding-window straddle case: max_480000 (750 audio tokens) straddles E2B's sliding_window=512.
long_body = texts_by_name["long"].removeprefix("<bos>")
prefix_ids = tokenizer(long_body, add_special_tokens=False)["input_ids"][:120]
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
assert len(s_audio_spans) == 1 and s_audio_spans[0][0] < 512 < s_audio_spans[0][1], s_audio_spans
references.append(
    run_teacher_forced(
        "straddle_512",
        s_p_ids + s_ans_ids,
        s_p_mm + [0] * len(s_ans_ids),
        len(s_p_ids),
        ["max_480000"],
        [],
        straddle_inp["input_features"],
        straddle_inp["input_features_mask"],
    )
)

# 6. Mixed image + audio prompt.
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
        "sliding_window": tc.sliding_window,
        "audio_config": {
            "model_type": ac.model_type,
            "hidden_size": ac.hidden_size,
            "num_hidden_layers": ac.num_hidden_layers,
            "num_attention_heads": ac.num_attention_heads,
            "attention_chunk_size": ac.attention_chunk_size,
            "attention_context_left": ac.attention_context_left,
            "attention_context_right": ac.attention_context_right,
            "conv_kernel_size": ac.conv_kernel_size,
            "output_proj_dims": ac.output_proj_dims,
            "subsampling_conv_channels": list(ac.subsampling_conv_channels),
            "use_clipped_linears": ac.use_clipped_linears,
            "rms_norm_eps": ac.rms_norm_eps,
            "residual_weight": ac.residual_weight,
            "attention_logit_cap": ac.attention_logit_cap,
            "sampling_rate": SAMPLE_RATE,
            "audio_seq_length": MAX_TOKENS,
            "boa_token_id": BOA,
            "audio_token_id": AUDIO_TOKEN,
            "eoa_token_index": EOA,
            "audio_mm_token_type_id": 3,
        },
        "edge_checks": edge_checks,
        "overall_scale": overall_scale,
        "total_post_prompt_positions": total_post_prompt,
        "clips": clips,
        "processed": processed,
        "greedy": greedy_results,
        "no_speech_prompts": [{"id": pid, "prompt": p} for pid, p in NO_SPEECH_PROMPTS],
        "no_speech": no_speech_results,
        "references": references,
        "special_embeddings": {"tokens": [BOA, EOA], "file": special_file},
    },
    open(f"{out}/index.json", "w", encoding="utf-8"),
    indent=1,
)
