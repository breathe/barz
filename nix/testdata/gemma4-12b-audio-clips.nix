# barz's test audio clips for Gemma 4's audio input (audio_clips.py):
# two CC0 1.0 Wikimedia Commons Voice Intro Project speech recordings fetched by sha256
# and decoded deterministically to 16 kHz mono 16-bit PCM WAV with ffmpeg-headless, plus
# deterministic synthetic clips (all-zero silence, quiet 32-bit float tone, 1/639/640/641
# framing boundaries, exact 480,000-sample 30 s maximum clip, and a C-major triad).
{
  runCommand,
  fetchurl,
  ffmpeg-headless,
  python3,
}:
let
  # Andrew Keen (Wikimedia Commons Voice Intro Project), CC0 1.0 Universal:
  # https://commons.wikimedia.org/wiki/File:Andrew_Keen_-_voice_-_en.flac
  # https://creativecommons.org/publicdomain/zero/1.0/deed.en
  andrewKeen = fetchurl {
    url = "https://upload.wikimedia.org/wikipedia/commons/4/4d/Andrew_Keen_-_voice_-_en.flac";
    sha256 = "2357bb6188dd10ee6f59ee3e8f6c0b4dc6d72dcc9a606017eb6cdbe0f19f15f5";
  };

  # Jim Stolze (Wikimedia Commons Voice Intro Project), CC0 1.0 Universal:
  # https://commons.wikimedia.org/wiki/File:Jim_Stolze_-_voice_-_en.flac
  # https://creativecommons.org/publicdomain/zero/1.0/deed.en
  jimStolze = fetchurl {
    url = "https://upload.wikimedia.org/wikipedia/commons/e/e4/Jim_Stolze_-_voice_-_en.flac";
    sha256 = "c91b0bc339332b6f37a50cb6b2508dd7cb9ca52d5c55709f21e1aeb83ce361ef";
  };
in
runCommand "barz-gemma4-12b-audio-clips"
  {
    nativeBuildInputs = [
      ffmpeg-headless
      python3
    ];
  }
  ''
    mkdir -p "$out"
    ffmpeg -v error -i ${andrewKeen} -ac 1 -ar 16000 -c:a pcm_s16le \
      -bitexact -fflags +bitexact -flags:a +bitexact "$out/andrew_keen.wav"
    ffmpeg -v error -i ${jimStolze} -ac 1 -ar 16000 -c:a pcm_s16le \
      -bitexact -fflags +bitexact -flags:a +bitexact "$out/jim_stolze.wav"
    python3 -I ${./audio_clips.py} "$out"
  ''
