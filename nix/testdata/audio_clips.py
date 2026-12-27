# Builds barz's deterministic 16 kHz mono WAV audio test clips for Gemma 4 12B audio
# reference testing (run by gemma4-12b-audio-clips.nix):
# - Validates the two CC0 1.0 Wikimedia Commons Voice Intro Project speech WAVs decoded
#   by ffmpeg-headless (`andrew_keen.wav`, `jim_stolze.wav`).
# - Synthesises boundary, silence, quiet-RMSNorm, 30-second max-length, and triad-chord
#   WAVs in both 16-bit PCM and 32-bit IEEE float formats.
# - Writes `clips.json` recording each clip's metadata, licence, source URL, and
#   an unverified transcript (transcribed by an agent listening to the audio; not
#   human-verified) where applicable.
import json
import math
import os
import struct
import sys
import wave

SAMPLE_RATE = 16000
SAMPLES_PER_TOKEN = 640
MAX_SAMPLES = 480000  # 30.0 s = 750 audio tokens


def read_wav_pcm16(path):
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1, f"{path}: expected mono, got {w.getnchannels()}"
        assert w.getframerate() == SAMPLE_RATE, f"{path}: expected {SAMPLE_RATE} Hz, got {w.getframerate()}"
        assert w.getsampwidth() == 2, f"{path}: expected 16-bit PCM, got {w.getsampwidth() * 8}"
        n = w.getnframes()
        raw = w.readframes(n)
    samples = struct.unpack(f"<{n}h", raw)
    return list(samples)


def write_wav_pcm16(path, int16_samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(struct.pack(f"<{len(int16_samples)}h", *int16_samples))
    # Round-trip sanity check.
    back = read_wav_pcm16(path)
    assert back == list(int16_samples), f"{path}: PCM16 round-trip mismatch"


def write_wav_f32(path, float_samples):
    data = struct.pack(f"<{len(float_samples)}f", *float_samples)
    # Standard minimal RIFF/WAVE with IEEE float (format tag 3).
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        3,  # WAVE_FORMAT_IEEE_FLOAT
        1,  # mono
        SAMPLE_RATE,
        SAMPLE_RATE * 4,
        4,  # block align
        32,  # bits per sample
    )
    data_chunk = struct.pack("<4sI", b"data", len(data)) + data
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
    with open(path, "wb") as f:
        f.write(riff + fmt_chunk + data_chunk)
    # Round-trip sanity check.
    raw = open(path, "rb").read()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    fmt_tag, ch, sr, _, _, bps = struct.unpack("<HHIIHH", raw[20:36])
    assert (fmt_tag, ch, sr, bps) == (3, 1, SAMPLE_RATE, 32)
    n = struct.unpack("<I", raw[40:44])[0] // 4
    assert n == len(float_samples)


def clamp_i16(x):
    v = int(round(x * 32768.0))
    return max(-32768, min(32767, v))


def sine_pcm16(n, freq_hz, amp):
    return [clamp_i16(amp * math.sin(2.0 * math.pi * freq_hz * i / SAMPLE_RATE)) for i in range(n)]


def main():
    out = sys.argv[1]
    andrew_samples = read_wav_pcm16(os.path.join(out, "andrew_keen.wav"))
    jim_samples = read_wav_pcm16(os.path.join(out, "jim_stolze.wav"))
    assert 0 < len(andrew_samples) <= MAX_SAMPLES
    assert 0 < len(jim_samples) <= MAX_SAMPLES

    # 1. Exact all-zero silence (1.00 s = 16,000 samples = 25 tokens).
    silence_zero = [0] * SAMPLE_RATE
    write_wav_pcm16(os.path.join(out, "silence_zero.wav"), silence_zero)

    # 2. Very quiet tone in 32-bit IEEE float WAV (1.02 s = 16,320 samples = 26 tokens,
    #    partial last frame pad_len = 320; amplitude 1e-4 so rms = 7.07e-5 << sqrt(1e-6)).
    quiet_n = 16320
    quiet_f32 = [1e-4 * math.sin(2.0 * math.pi * 440.0 * i / SAMPLE_RATE) for i in range(quiet_n)]
    write_wav_f32(os.path.join(out, "quiet_tone.wav"), quiet_f32)

    # 3. Framing boundary clips: 1, 639, 640, and 641 samples.
    boundaries = {}
    for n in (1, 639, 640, 641):
        # Deterministic non-zero waveform (440 Hz + 770 Hz mix, offset phase so sample 0 != 0).
        s = [
            clamp_i16(
                0.25 * math.cos(2.0 * math.pi * 440.0 * i / SAMPLE_RATE)
                + 0.15 * math.sin(2.0 * math.pi * 770.0 * i / SAMPLE_RATE)
            )
            for i in range(n)
        ]
        fname = f"len_{n}.wav"
        write_wav_pcm16(os.path.join(out, fname), s)
        boundaries[n] = (fname, len(s))

    # 4. Exact 30.0 s maximum length (480,000 samples = 750 tokens):
    #    starts with Jim Stolze's CC0 speech, silent middle, ends with Andrew Keen's CC0
    #    speech so real speech occupies both the beginning and the tail past position 1,024.
    mid_gap = MAX_SAMPLES - len(jim_samples) - len(andrew_samples)
    assert mid_gap > 0, f"combined speech exceeds 30 s: {len(jim_samples)} + {len(andrew_samples)}"
    max_480000 = jim_samples + ([0] * mid_gap) + andrew_samples
    assert len(max_480000) == MAX_SAMPLES
    write_wav_pcm16(os.path.join(out, "max_480000.wav"), max_480000)

    # 5. Synthesised C-major triad chord (2.00 s = 32,000 samples = 50 tokens): C4, E4, G4
    #    with smooth 50 ms cosine fade-in/out for the single honest music probe.
    chord_n = 2 * SAMPLE_RATE
    fade = int(0.05 * SAMPLE_RATE)
    chord_samples = []
    for i in range(chord_n):
        env = 1.0
        if i < fade:
            env = 0.5 * (1.0 - math.cos(math.pi * i / fade))
        elif i >= chord_n - fade:
            env = 0.5 * (1.0 - math.cos(math.pi * (chord_n - 1 - i) / fade))
        val = env * 0.20 * (
            math.sin(2.0 * math.pi * 261.6256 * i / SAMPLE_RATE)
            + math.sin(2.0 * math.pi * 329.6276 * i / SAMPLE_RATE)
            + math.sin(2.0 * math.pi * 391.9954 * i / SAMPLE_RATE)
        )
        chord_samples.append(clamp_i16(val))
    write_wav_pcm16(os.path.join(out, "chord_c_major.wav"), chord_samples)

    def entry(name, file, fmt, num_samples, source, licence, **extra):
        rec = {
            "name": name,
            "file": file,
            "format": fmt,
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "num_samples": num_samples,
            "num_tokens": math.ceil(num_samples / SAMPLES_PER_TOKEN),
            "source": source,
            "licence": licence,
        }
        rec.update(extra)
        return rec

    clips = [
        entry(
            "andrew_keen",
            "andrew_keen.wav",
            "pcm16",
            len(andrew_samples),
            "Wikimedia Commons Voice Intro Project (Andrew Keen)",
            "CC0 1.0",
            url="https://upload.wikimedia.org/wikipedia/commons/4/4d/Andrew_Keen_-_voice_-_en.flac",
            licence_url="https://commons.wikimedia.org/wiki/File:Andrew_Keen_-_voice_-_en.flac",
            source_sha256="2357bb6188dd10ee6f59ee3e8f6c0b4dc6d72dcc9a606017eb6cdbe0f19f15f5",
            unverified_transcript="My name is Andrew Keen. I am an entrepreneur and writer based in Santa Rosa in California.",
            transcript_source="agent-transcribed from direct audio listening; not human-verified",
        ),
        entry(
            "jim_stolze",
            "jim_stolze.wav",
            "pcm16",
            len(jim_samples),
            "Wikimedia Commons Voice Intro Project (Jim Stolze)",
            "CC0 1.0",
            url="https://upload.wikimedia.org/wikipedia/commons/e/e4/Jim_Stolze_-_voice_-_en.flac",
            licence_url="https://commons.wikimedia.org/wiki/File:Jim_Stolze_-_voice_-_en.flac",
            source_sha256="c91b0bc339332b6f37a50cb6b2508dd7cb9ca52d5c55709f21e1aeb83ce361ef",
            unverified_transcript="My name is Jim Stolze. I'm the organizer of TEDxAmsterdam. I was born on November 30th in 1973, and I've been organizing TEDx events since 2009.",
            transcript_source="agent-transcribed from direct audio listening; not human-verified",
        ),
        entry(
            "silence_zero",
            "silence_zero.wav",
            "pcm16",
            len(silence_zero),
            "Synthesised all-zero silence (1.00 s)",
            "CC0 1.0 (synthesised)",
        ),
        entry(
            "quiet_tone",
            "quiet_tone.wav",
            "f32",
            quiet_n,
            "Synthesised 440 Hz sine at amplitude 1e-4 in 32-bit float WAV (1.02 s, partial last frame)",
            "CC0 1.0 (synthesised)",
        ),
        entry(
            "len_1",
            boundaries[1][0],
            "pcm16",
            1,
            "Synthesised 1-sample framing boundary",
            "CC0 1.0 (synthesised)",
        ),
        entry(
            "len_639",
            boundaries[639][0],
            "pcm16",
            639,
            "Synthesised 639-sample framing boundary (1 token, 1 pad sample)",
            "CC0 1.0 (synthesised)",
        ),
        entry(
            "len_640",
            boundaries[640][0],
            "pcm16",
            640,
            "Synthesised 640-sample framing boundary (1 full token, 0 pad)",
            "CC0 1.0 (synthesised)",
        ),
        entry(
            "len_641",
            boundaries[641][0],
            "pcm16",
            641,
            "Synthesised 641-sample framing boundary (2 tokens, 639 pad samples)",
            "CC0 1.0 (synthesised)",
        ),
        entry(
            "max_480000",
            "max_480000.wav",
            "pcm16",
            MAX_SAMPLES,
            "30.00 s maximum-length clip (jim_stolze + silence + andrew_keen)",
            "CC0 1.0",
        ),
        entry(
            "chord_c_major",
            "chord_c_major.wav",
            "pcm16",
            chord_n,
            "Synthesised 2.00 s C-major triad (C4 + E4 + G4) for music probe",
            "CC0 1.0 (synthesised)",
        ),
    ]

    with open(os.path.join(out, "clips.json"), "w", encoding="utf-8") as f:
        json.dump(clips, f, indent=1)
    print(f"wrote {len(clips)} audio clips to {out}", flush=True)


if __name__ == "__main__":
    main()
