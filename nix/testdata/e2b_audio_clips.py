# Builds barz's deterministic 16 kHz mono WAV audio test clips for Gemma 4 E2B audio
# reference testing (run by gemma4-e2b-audio-clips.nix):
# - Copies metadata for all 10 clips from gemma4-12b-audio-clips (recomputing E2B token counts).
# - Adds E2B mel/SSCP framing boundary WAVs: 160, 161, 320, 321, 800, 801 samples.
# - Adds four deterministic synthesised no-speech clips (pink/brown room-tone noise,
#   120 BPM kick/snare/hi-hat drum groove, slow ambient FM pad progression, and a
#   220->1760 Hz logarithmic sine chirp sweep) to measure invented-speech rates alongside
#   silence_zero, quiet_tone, and chord_c_major (7 no-speech clips total).
import json
import math
import os
import struct
import sys
import wave

SAMPLE_RATE = 16000
MAX_SAMPLES = 480000
NO_SPEECH_NAMES = {
    "silence_zero",
    "quiet_tone",
    "chord_c_major",
    "noise_pink",
    "drums_groove",
    "ambient_pad",
    "chirp_sweep",
}


def e2b_token_count(num_samples):
    if num_samples < 161:
        return 0
    valid_mel = (num_samples - 161) // 160 + 1
    return (valid_mel + 3) // 4


def clamp_i16(x):
    v = int(round(x * 32768.0))
    return max(-32768, min(32767, v))


def write_wav_pcm16(path, int16_samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(struct.pack(f"<{len(int16_samples)}h", *int16_samples))
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1 and w.getframerate() == SAMPLE_RATE and w.getsampwidth() == 2
        assert w.getnframes() == len(int16_samples)


class Lcg:
    """Deterministic portable PRNG (zero dependence on Python's random version)."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def uniform(self):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return ((self.state >> 11) * (1.0 / (1 << 53))) * 2.0 - 1.0


def synth_pink_noise(n):
    # Paul Kellet's 3-pole pink filter on deterministic white noise, scaled to ~-24 dBFS room tone.
    rng = Lcg(0xE2B0_0001)
    b0 = b1 = b2 = 0.0
    out = []
    for _ in range(n):
        white = rng.uniform()
        b0 = 0.99765 * b0 + white * 0.0990460
        b1 = 0.96300 * b1 + white * 0.2965164
        b2 = 0.57000 * b2 + white * 1.0526913
        pink = b0 + b1 + b2 + white * 0.1848
        out.append(clamp_i16(0.035 * pink))
    return out


def synth_drums_groove(n):
    # 120 BPM drum-only pattern (4.0 s = 8 beats): kick on 1 & 3, snare on 2 & 4, 8th-note hats.
    rng = Lcg(0xE2B0_0002)
    beat_s = 0.5
    eighth_s = 0.25
    out = []
    for i in range(n):
        t = i / SAMPLE_RATE
        beat_idx = int(t / beat_s)
        tb = t - beat_idx * beat_s
        te = t - int(t / eighth_s) * eighth_s
        v = 0.0
        # Kick on beats 0, 2, 4, 6
        if beat_idx % 2 == 0 and tb < 0.20:
            freq = 55.0 + 95.0 * math.exp(-tb * 35.0)
            v += 0.55 * math.sin(2.0 * math.pi * freq * tb) * math.exp(-tb * 14.0)
        # Snare on beats 1, 3, 5, 7 (noise burst + 190 Hz body)
        if beat_idx % 2 == 1 and tb < 0.18:
            v += 0.30 * rng.uniform() * math.exp(-tb * 24.0)
            v += 0.18 * math.sin(2.0 * math.pi * 190.0 * tb) * math.exp(-tb * 28.0)
        # Closed hi-hat on every eighth note (high-passed short noise click)
        if te < 0.04:
            v += 0.12 * rng.uniform() * math.exp(-te * 90.0)
        out.append(clamp_i16(v))
    return out


def synth_ambient_pad(n):
    # 4.0 s slow ambient FM pad chord progression (Cmaj7 -> Am7, 2 s each), soft attack/release.
    chords = [
        [261.63, 329.63, 392.00, 493.88],  # Cmaj7
        [220.00, 261.63, 329.63, 392.00],  # Am7
    ]
    out = []
    for i in range(n):
        t = i / SAMPLE_RATE
        c_idx = 0 if t < 2.0 else 1
        tc = t - c_idx * 2.0
        env = min(1.0, tc / 0.25) * min(1.0, (2.0 - tc) / 0.25)
        v = 0.0
        for f0 in chords[c_idx]:
            mod = 0.35 * math.sin(2.0 * math.pi * (f0 * 2.0) * t)
            v += 0.12 * math.sin(2.0 * math.pi * f0 * t + mod)
        out.append(clamp_i16(env * v))
    return out


def synth_chirp_sweep(n):
    # 3.0 s logarithmic sine sweep from 220 Hz to 1760 Hz (3 octaves), Hann fade-in/out 50 ms.
    f0, f1 = 220.0, 1760.0
    dur = n / SAMPLE_RATE
    k = math.log(f1 / f0) / dur
    out = []
    for i in range(n):
        t = i / SAMPLE_RATE
        phase = 2.0 * math.pi * f0 * (math.exp(k * t) - 1.0) / k
        fade = min(1.0, t / 0.05) * min(1.0, (dur - t) / 0.05)
        out.append(clamp_i16(0.28 * fade * math.sin(phase)))
    return out


def main():
    base_clips_json, out = sys.argv[1], sys.argv[2]
    base_clips = json.load(open(base_clips_json, encoding="utf-8"))
    clips = []
    for c in base_clips:
        c2 = dict(c)
        c2["num_tokens"] = e2b_token_count(c2["num_samples"])
        c2["no_speech"] = c2["name"] in NO_SPEECH_NAMES
        clips.append(c2)

    # E2B mel/SSCP boundary clips: 160 (0 tokens), 161 (1 token), 320, 321, 800, 801 samples.
    for n in (160, 161, 320, 321, 800, 801):
        s = [
            clamp_i16(
                0.25 * math.cos(2.0 * math.pi * 440.0 * i / SAMPLE_RATE)
                + 0.15 * math.sin(2.0 * math.pi * 770.0 * i / SAMPLE_RATE)
            )
            for i in range(n)
        ]
        fname = f"len_{n}.wav"
        write_wav_pcm16(os.path.join(out, fname), s)
        clips.append(
            {
                "name": f"len_{n}",
                "file": fname,
                "format": "pcm16",
                "sample_rate": SAMPLE_RATE,
                "num_samples": n,
                "num_tokens": e2b_token_count(n),
                "no_speech": False,
                "licence": "CC0-1.0 (synthesised)",
                "source_url": None,
                "unverified_transcript": None,
                "transcript_source": None,
            }
        )

    # Four deterministic synthesised no-speech clips for hallucinated-speech measurement.
    no_speech_specs = [
        ("noise_pink", "noise_pink.wav", 3 * SAMPLE_RATE, synth_pink_noise),
        ("drums_groove", "drums_groove.wav", 4 * SAMPLE_RATE, synth_drums_groove),
        ("ambient_pad", "ambient_pad.wav", 4 * SAMPLE_RATE, synth_ambient_pad),
        ("chirp_sweep", "chirp_sweep.wav", 3 * SAMPLE_RATE, synth_chirp_sweep),
    ]
    for name, fname, n, fn in no_speech_specs:
        write_wav_pcm16(os.path.join(out, fname), fn(n))
        clips.append(
            {
                "name": name,
                "file": fname,
                "format": "pcm16",
                "sample_rate": SAMPLE_RATE,
                "num_samples": n,
                "num_tokens": e2b_token_count(n),
                "no_speech": True,
                "licence": "CC0-1.0 (synthesised)",
                "source_url": None,
                "unverified_transcript": None,
                "transcript_source": None,
            }
        )

    with open(os.path.join(out, "clips.json"), "w", encoding="utf-8") as f:
        json.dump(clips, f, indent=2)
    print(f"wrote {len(clips)} E2B audio clips to {out}", flush=True)


if __name__ == "__main__":
    main()
