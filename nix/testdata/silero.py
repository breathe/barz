"""Official MIT TorchScript (models/sources/silero-vad.nix) on existing CC0
speech (gemma4-12b-audio-clips.nix), preceded and followed by 640 ms silence."""
import sys
import wave
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
model = torch.jit.load(sys.argv[1], map_location="cpu").eval()
out = Path(sys.argv[3])
# Check the lightweight ZIP extraction against the actual state dictionary.
weights = b"".join(t.numpy().astype("<f4").tobytes() for t in model._model.state_dict().values())
assert (out / "model").read_bytes() == b"SVAD6300" + weights
with wave.open(str(Path(sys.argv[2]) / "andrew_keen.wav")) as wav:
    assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (16000, 2, 1)
    audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype("f") / 32768
frames = np.pad(audio, (10240, 10240 + (-len(audio) % 512))).reshape(-1, 512)
with torch.no_grad():
    scores = [model(torch.from_numpy(frame), 16000).item() for frame in frames]
frames.astype("<f4").tofile(out / "frames")
np.asarray(scores, dtype="<f4").tofile(out / "scores")
