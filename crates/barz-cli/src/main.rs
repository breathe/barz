//! The barz command line: run a model over one or more questions from a terminal, with an
//! optional audio clip (`--audio FILE.wav`) and/or photo (`--photo FILE.png`) attached to the
//! first turn. Plain answer text goes to stdout; errors and usage go to stderr.

use barz_agent::assistant::{Assistant, Config};
use barz_agent::{Audio, Event, Image, Media};
use serde_json::json;
use std::env;
use std::fs::File;
use std::io::{self, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
usage: barz --model PATH [--audio FILE.wav] [--photo FILE.png] QUESTION...

Media (--audio, --photo) are attached to the first QUESTION; each later QUESTION
continues the same conversation. Plain answer text is written to stdout.";

#[derive(Debug, PartialEq, Eq)]
enum Action {
    Help,
    Version,
    Run(Args),
}

#[derive(Debug, PartialEq, Eq)]
struct Args {
    model: PathBuf,
    audio: Option<PathBuf>,
    photo: Option<PathBuf>,
    questions: Vec<String>,
}

fn parse_args(raw: &[String]) -> Result<Action, (u8, String)> {
    let usage_err = |msg: String| (2u8, format!("{msg}\n{USAGE}"));
    if raw.len() == 1 {
        match raw[0].as_str() {
            "--help" | "-h" => return Ok(Action::Help),
            "--version" | "-V" => return Ok(Action::Version),
            _ => {}
        }
    }
    let mut model: Option<PathBuf> = None;
    let mut audio: Option<PathBuf> = None;
    let mut photo: Option<PathBuf> = None;
    let mut questions: Vec<String> = Vec::new();
    let mut i = 0usize;
    let mut positional_only = false;

    while i < raw.len() {
        let arg = &raw[i];
        if !positional_only && arg == "--" {
            positional_only = true;
            i += 1;
            continue;
        }
        if !positional_only && arg.starts_with('-') {
            match arg.as_str() {
                "--help" | "-h" => return Ok(Action::Help),
                "--version" | "-V" => return Ok(Action::Version),
                "--model" => {
                    if model.is_some() {
                        return Err(usage_err("duplicate --model".into()));
                    }
                    let val = raw
                        .get(i + 1)
                        .filter(|v| !v.is_empty())
                        .ok_or_else(|| usage_err("missing path after --model".into()))?;
                    model = Some(PathBuf::from(val));
                    i += 2;
                }
                "--audio" => {
                    if audio.is_some() {
                        return Err(usage_err("duplicate --audio".into()));
                    }
                    let val = raw
                        .get(i + 1)
                        .filter(|v| !v.is_empty())
                        .ok_or_else(|| usage_err("missing WAV path after --audio".into()))?;
                    audio = Some(PathBuf::from(val));
                    i += 2;
                }
                "--photo" => {
                    if photo.is_some() {
                        return Err(usage_err("duplicate --photo".into()));
                    }
                    let val = raw
                        .get(i + 1)
                        .filter(|v| !v.is_empty())
                        .ok_or_else(|| usage_err("missing PNG path after --photo".into()))?;
                    photo = Some(PathBuf::from(val));
                    i += 2;
                }
                other => return Err(usage_err(format!("unknown option {other:?}"))),
            }
        } else {
            questions.push(arg.clone());
            i += 1;
        }
    }

    let model = model.ok_or_else(|| usage_err("missing required --model PATH".into()))?;
    if questions.is_empty() {
        return Err(usage_err("expected at least one QUESTION".into()));
    }
    Ok(Action::Run(Args {
        model,
        audio,
        photo,
        questions,
    }))
}

fn load_audio(path: &Path) -> Result<Audio, String> {
    Audio::from_wav_file(path).map_err(|e| {
        if e.contains("Hz") || e.contains("channels") || e.contains("WAV format") || e.contains("not a RIFF/WAVE") {
            format!(
                "{e}\nconvert to 16 kHz mono WAV with:\n  afconvert -f WAVE -d LEI16@16000 -c 1 '{}' out.wav",
                path.display().to_string().replace('\'', r"'\''")
            )
        } else {
            e
        }
    })
}

fn load_photo(path: &Path) -> Result<Image, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::STRIP_16 | png::Transformations::EXPAND);
    let mut reader = decoder.read_info().map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = vec![
        0u8;
        reader
            .output_buffer_size()
            .ok_or_else(|| format!("{}: PNG image is too large", path.display()))?
    ];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let bytes = &buf[..info.buffer_size()];
    let rgb: Vec<u8> = match info.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Rgba => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
        png::ColorType::Grayscale => bytes.iter().flat_map(|&g| [g, g, g]).collect(),
        png::ColorType::GrayscaleAlpha => bytes.as_chunks::<2>().0.iter().flat_map(|&[g, _]| [g, g, g]).collect(),
        other => return Err(format!("{}: unsupported PNG colour type {other:?}", path.display())),
    };
    Image::from_rgb(&rgb, info.width as usize, info.height as usize)
}

fn run(args: Args) -> Result<(), (u8, String)> {
    let err = |msg: String| (1u8, msg);
    let mut first_media: Vec<Media> = Vec::new();
    if let Some(photo_path) = &args.photo {
        first_media.push(Media::Image(load_photo(photo_path).map_err(err)?));
    }
    if let Some(audio_path) = &args.audio {
        first_media.push(Media::Audio(load_audio(audio_path).map_err(err)?));
    }

    let model_str = args
        .model
        .to_str()
        .ok_or_else(|| err(format!("{}: model path is not valid UTF-8", args.model.display())))?;
    let config = Config::from_json(&json!({ "model": model_str }).to_string()).map_err(err)?;
    let mut assistant = Assistant::open(&config, |_| {}).map_err(err)?;

    let mut stdout = io::stdout().lock();
    for (idx, question) in args.questions.iter().enumerate() {
        let media = if idx == 0 { first_media.as_slice() } else { &[] };
        let mut write_err: Option<io::Error> = None;
        let reply = assistant
            .agent()
            .send_with(question, media, |event| {
                if write_err.is_some() {
                    return;
                }
                if let Event::TextDelta(delta) = event
                    && let Err(e) = write!(stdout, "{delta}").and_then(|()| stdout.flush())
                {
                    write_err = Some(e);
                }
            })
            .map_err(|e| err(format!("turn {}: {e}", idx + 1)))?;
        if let Some(e) = write_err {
            return Err(err(format!("stdout: {e}")));
        }
        if !reply.text.ends_with('\n') {
            writeln!(stdout).map_err(|e| err(format!("stdout: {e}")))?;
        }
        stdout.flush().map_err(|e| err(format!("stdout: {e}")))?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let raw: Vec<String> = env::args().skip(1).collect();
    match parse_args(&raw) {
        Ok(Action::Help) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Action::Version) => {
            println!("barz {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(Action::Run(args)) => match run(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err((code, msg)) => {
                eprintln!("error: {msg}");
                ExitCode::from(code)
            }
        },
        Err((code, msg)) => {
            eprintln!("error: {msg}");
            ExitCode::from(code)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|&x| x.to_string()).collect()
    }

    #[test]
    fn argument_parsing_accepts_valid_forms_and_rejects_bad_ones() {
        assert_eq!(parse_args(&s(&["--help"])), Ok(Action::Help));
        assert_eq!(parse_args(&s(&["-h"])), Ok(Action::Help));
        assert_eq!(parse_args(&s(&["--version"])), Ok(Action::Version));

        assert_eq!(
            parse_args(&s(&[
                "--model", "m", "--audio", "clip.wav", "--photo", "pic.png", "first?", "second?",
            ])),
            Ok(Action::Run(Args {
                model: PathBuf::from("m"),
                audio: Some(PathBuf::from("clip.wav")),
                photo: Some(PathBuf::from("pic.png")),
                questions: s(&["first?", "second?"]),
            }))
        );

        // `--` lets a question begin with `-`.
        assert_eq!(
            parse_args(&s(&["--model", "m", "--", "-what?"])),
            Ok(Action::Run(Args {
                model: PathBuf::from("m"),
                audio: None,
                photo: None,
                questions: s(&["-what?"]),
            }))
        );

        for bad in [
            &[][..],
            &["question"],
            &["--model"],
            &["--model", "m"],
            &["--model", "m", "--audio"],
            &["--model", "m", "--photo"],
            &["--model", "m", "--model", "m2", "q"],
            &["--model", "m", "--audio", "a", "--audio", "b", "q"],
            &["--model", "m", "--bogus", "q"],
        ] {
            let err = parse_args(&s(bad)).unwrap_err();
            assert_eq!(err.0, 2, "expected exit code 2 for {bad:?}, got {err:?}");
        }
    }

    fn make_wav(channels: u16, sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let block_align = channels * 2;
        let byte_rate = sample_rate * block_align as u32;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(4u32 + 24 + 8 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn wrong_rate_or_stereo_wav_suggests_afconvert_and_converted_file_loads() {
        let tmp = env::temp_dir().join(format!("barz-cli-wav-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let stereo_44k = tmp.join("stereo_44k.wav");
        // 0.1 s of 44.1 kHz stereo.
        std::fs::write(&stereo_44k, make_wav(2, 44_100, &vec![1000i16; 8820])).unwrap();

        let err = load_audio(&stereo_44k).unwrap_err();
        assert!(err.contains("2 channels"), "{err}");
        assert!(
            err.contains("afconvert -f WAVE -d LEI16@16000 -c 1"),
            "expected afconvert hint: {err}"
        );

        // Also check a wrong-rate mono WAV gives the same afconvert hint.
        let mono_44k = tmp.join("mono_44k.wav");
        std::fs::write(&mono_44k, make_wav(1, 44_100, &vec![1000i16; 4410])).unwrap();
        let err_sr = load_audio(&mono_44k).unwrap_err();
        assert!(err_sr.contains("44100 Hz"), "{err_sr}");
        assert!(
            err_sr.contains("afconvert -f WAVE -d LEI16@16000 -c 1"),
            "expected afconvert hint: {err_sr}"
        );

        // A 16 kHz mono WAV with an afconvert-style `FLLR` padding chunk loads cleanly.
        let mut mono_16k = make_wav(1, 16_000, &vec![1000i16; 1600]);
        let fllr = [b'F', b'L', b'L', b'R', 4, 0, 0, 0, 0, 0, 0, 0];
        mono_16k.splice(36..36, fllr);
        let ok_wav = tmp.join("mono_16k.wav");
        std::fs::write(&ok_wav, &mono_16k).unwrap();
        let clip = load_audio(&ok_wav).unwrap();
        assert_eq!(clip.sample_rate, 16_000);
        assert_eq!(clip.samples.len(), 1600);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
