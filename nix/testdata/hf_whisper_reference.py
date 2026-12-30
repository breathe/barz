#!/usr/bin/env python3
"""Local CPU float32 reference generator for `barz-whisper` using Hugging Face `transformers`
(Apache-2.0 `WhisperForConditionalGeneration`, `WhisperFeatureExtractor`, `WhisperTokenizer`).

Produces a `.safetensors` reference file plus a JSON manifest containing:
  - exact log-mel features (`[3000, 128]` time-major) for each clip,
  - encoder hidden states (`[1500, d_model]`) for each clip,
  - first-token decoder logits after each prefix,
  - greedy transcripts and token IDs with and without `initial_prompt`.

Model weights (`openai/whisper-large-v3-turbo`, MIT license) are supplied locally via `--model`
and never committed to Git.
"""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
import transformers
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer


def load_wav_16k_mono_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        n = w.getnframes()
        raw = w.readframes(n)
    if sr != 16000 or ch != 1 or sw != 2:
        raise ValueError(f"{path}: expected 16 kHz mono 16-bit PCM WAV, got sr={sr} ch={ch} sw={sw}")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Local Whisper checkpoint directory")
    ap.add_argument("--clip", action="append", required=True, help="NAME=WAV_PATH or NAME=silence|tone|noise")
    ap.add_argument("--prompt", default="", help="Optional initial_prompt to evaluate alongside unprompted decoding")
    ap.add_argument("--out-dir", required=True, help="Directory for reference.safetensors and manifest.json")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fe = WhisperFeatureExtractor.from_pretrained(args.model, local_files_only=True)
    tok = WhisperTokenizer.from_pretrained(args.model, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=torch.float32, local_files_only=True).eval()

    prompt_ids = tok.get_prompt_ids(args.prompt).tolist() if args.prompt.strip() else []
    sot = int(model.generation_config.decoder_start_token_id)
    en = int(model.generation_config.lang_to_id["<|en|>"])
    transcribe = int(model.generation_config.task_to_id["transcribe"])
    no_ts = int(model.generation_config.no_timestamps_token_id)
    no_speech = tok.convert_tokens_to_ids("<|nospeech|>")
    eos = int(model.generation_config.eos_token_id)
    suppress = set(int(x) for x in (model.generation_config.suppress_tokens or []))
    begin_suppress = set(int(x) for x in (model.generation_config.begin_suppress_tokens or []))

    base_prefix = [sot, en, transcribe, no_ts]
    prompted_prefix = prompt_ids + base_prefix if prompt_ids else []

    tensors = {}
    manifest = {
        "versions": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        },
        "initial_prompt": args.prompt,
        "prompt_ids": prompt_ids,
        "clips": [],
    }

    rng = np.random.default_rng(12345)
    for spec in args.clip:
        name, src = spec.split("=", 1)
        if src == "silence":
            audio = np.zeros(16000 * 3, dtype=np.float32)
        elif src == "tone":
            t = np.arange(16000 * 3, dtype=np.float32) / 16000.0
            audio = (0.03 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        elif src == "noise":
            audio = rng.normal(0.0, 0.005, size=16000 * 3).astype(np.float32)
        else:
            audio = load_wav_16k_mono_f32(Path(src))

        if not 0 < audio.size <= 480000:
            raise ValueError(f"{name}: expected 1 to 480000 audio samples")
        feats = fe(audio, sampling_rate=16000, return_tensors="pt").input_features  # [1, 128, 3000]
        tensors[f"{name}_audio"] = torch.from_numpy(audio.copy()).contiguous()
        tensors[f"{name}_mel_tm"] = feats.squeeze(0).transpose(0, 1).contiguous()  # [3000, 128]

        with torch.no_grad():
            enc_out = model.model.encoder(feats).last_hidden_state  # [1, 1500, d]
        tensors[f"{name}_enc"] = enc_out.squeeze(0).contiguous()

        modes = [("plain", base_prefix)]
        if prompted_prefix:
            modes.append(("prompted", prompted_prefix))

        clip_entry = {"name": name, "num_samples": int(audio.shape[0]), "runs": {}}
        for mode_name, prefix in modes:
            # Greedy decode matching suppress_tokens & begin_suppress_tokens.
            dec_ids = list(prefix)
            gen = []
            tok_lps = []
            sum_lp = 0.0
            scored_steps = 0
            max_gen = min(128, int(model.config.max_target_positions) - len(prefix))
            with torch.no_grad():
                for step in range(max_gen):
                    inp = torch.tensor([dec_ids], dtype=torch.long)
                    logits = model(encoder_outputs=(enc_out,), decoder_input_ids=inp).logits[0, -1].clone()
                    for tid in suppress:
                        logits[tid] = float("-inf")
                    if step == 0:
                        for tid in begin_suppress:
                            logits[tid] = float("-inf")
                    nxt = int(torch.argmax(logits).item())
                    # Accumulate softmax in float64 to avoid ~1.3e-4 f32 tail-sum drift over 51,866 tokens.
                    lp = float(torch.log_softmax(logits.double(), dim=-1)[nxt].item())
                    sum_lp += lp
                    scored_steps += 1
                    if nxt == eos:
                        break
                    gen.append(nxt)
                    tok_lps.append(lp)
                    dec_ids.append(nxt)
                # Save full-sequence logits over the prefix for exact parity & no_speech_prob.
                all_prefix_logits = model(
                    encoder_outputs=(enc_out,),
                    decoder_input_ids=torch.tensor([prefix], dtype=torch.long),
                ).logits[0]
                prefix_logits = all_prefix_logits[-1].contiguous()
                sot_idx = len(prefix) - 1 - list(reversed(prefix)).index(sot)
                no_speech_prob = (
                    float(torch.softmax(all_prefix_logits[sot_idx].double(), dim=-1)[no_speech].item())
                    if no_speech is not None and no_speech >= 0
                    else None
                )

            avg_logprob = (sum_lp / scored_steps) if scored_steps > 0 else None
            text = tok.decode(gen, skip_special_tokens=True).strip()
            tensors[f"{name}_{mode_name}_first_logits"] = prefix_logits
            clip_entry["runs"][mode_name] = {
                "prefix_ids": prefix,
                "token_ids": gen,
                "token_logprobs": tok_lps,
                "avg_logprob": avg_logprob,
                "no_speech_prob": no_speech_prob,
                "text": text,
            }
            print(
                f"{name} [{mode_name}]: {text!r} ({len(gen)} tokens, avg_lp={avg_logprob:.4f}, ns={no_speech_prob:.6f})",
                flush=True,
            )

        manifest["clips"].append(clip_entry)

    save_file(tensors, str(out_dir / "reference.safetensors"))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out_dir}/reference.safetensors and manifest.json", flush=True)


if __name__ == "__main__":
    main()
