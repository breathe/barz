# barz's test audio clips for Gemma 4 E2B audio (e2b_audio_clips.py):
# reuses every clip from gemma4-12b-audio-clips (two CC0 1.0 Wikimedia Commons speech
# recordings, silence, quiet 32-bit float tone, 1/639/640/641 boundaries, 480,000-sample 30 s
# clip, and C-major triad), and adds E2B mel/SSCP boundary clips (160/161/320/321/800/801
# samples) plus four deterministic synthesised no-speech clips (pink room-tone noise,
# 120 BPM drum groove, ambient FM pad progression, and frequency-modulated sine sweep).
{
  runCommand,
  python3,
  gemma4-12b-audio-clips,
}:
runCommand "barz-gemma4-e2b-audio-clips"
  {
    nativeBuildInputs = [ python3 ];
  }
  ''
    mkdir -p "$out"
    cp ${gemma4-12b-audio-clips}/*.wav "$out/"
    chmod -R u+w "$out"
    python3 -I ${./e2b_audio_clips.py} ${gemma4-12b-audio-clips}/clips.json "$out"
  ''
