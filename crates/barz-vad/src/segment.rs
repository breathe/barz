use super::{FRAME, Stream};
use std::io;

/// Durations in whole 32 ms frames. 10 frames of history plus the three
/// triggering frames preserve short onsets. 13 quiet frames end a command.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub start: f32,
    pub stop: f32,
    pub pre_roll: usize,
    pub min_speech: usize,
    pub silence: usize,
    /// Bound the output for Whisper's 30 second window.
    pub max_frames: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            start: 0.5,
            stop: 0.35,
            pre_roll: 10,
            min_speech: 3,
            silence: 13,
            max_frames: 937,
        }
    }
}

/// Feed arbitrary microphone chunks. Each callback receives one contiguous
/// utterance suitable for Whisper, including pre-roll and trailing silence.
#[derive(Debug)]
pub struct Segmenter<'a> {
    stream: Stream<'a>,
    settings: Settings,
    pending: Vec<f32>,
    audio: Vec<f32>,
    active: bool,
    consecutive: usize,
}

impl<'a> Segmenter<'a> {
    pub fn new(stream: Stream<'a>, settings: Settings) -> io::Result<Self> {
        let s = settings;
        if !(0.0..s.start).contains(&s.stop)
            || s.start > 1.
            || s.stop == 0.
            || s.max_frames > 937
            || s.min_speech == 0
            || s.silence == 0
            || s.silence > s.max_frames
            || s.pre_roll.saturating_add(s.min_speech) > s.max_frames
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid VAD settings"));
        }
        Ok(Self {
            stream,
            settings,
            pending: Vec::with_capacity(FRAME),
            audio: Vec::with_capacity(s.max_frames * FRAME),
            active: false,
            consecutive: 0,
        })
    }

    pub fn push(&mut self, mut pcm: &[f32], mut emit: impl FnMut(&[f32])) -> io::Result<()> {
        if !pcm.iter().all(|v| (-1.0..=1.0).contains(v)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected normalized mono PCM",
            ));
        }
        while !pcm.is_empty() {
            let n = pcm.len().min(FRAME - self.pending.len());
            self.pending.extend_from_slice(&pcm[..n]);
            pcm = &pcm[n..];
            if self.pending.len() == FRAME {
                self.process(&mut emit)?;
            }
        }
        Ok(())
    }

    fn process(&mut self, emit: &mut impl FnMut(&[f32])) -> io::Result<()> {
        let valid = self.pending.len();
        self.pending.resize(FRAME, 0.);
        let p = self.stream.score(self.pending.as_slice().try_into().unwrap())?;
        self.audio.extend_from_slice(&self.pending[..valid]);
        self.pending.clear();
        let s = self.settings;
        if self.active {
            self.consecutive = if p < s.stop { self.consecutive + 1 } else { 0 };
            if self.consecutive >= s.silence {
                self.active = false;
                self.consecutive = 0;
                emit(&self.audio);
                self.audio.clear();
            }
        } else {
            self.consecutive = if p >= s.start { self.consecutive + 1 } else { 0 };
            if self.consecutive >= s.min_speech {
                self.active = true;
                self.consecutive = 0;
            } else {
                let keep = (s.pre_roll + self.consecutive) * FRAME;
                if self.audio.len() > keep {
                    self.audio.drain(..self.audio.len() - keep);
                }
            }
        }
        // Continue active speech across a forced split without dropping samples.
        if self.audio.len() == s.max_frames * FRAME {
            emit(&self.audio);
            self.audio.clear();
        }
        Ok(())
    }

    /// End the input, scoring a partial frame with zero padding, then reset.
    /// Padding is never included in the callback.
    pub fn finish(&mut self, mut emit: impl FnMut(&[f32])) -> io::Result<()> {
        if !self.pending.is_empty() {
            self.process(&mut emit)?;
        }
        if self.active && !self.audio.is_empty() {
            emit(&self.audio);
        }
        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.stream.reset();
        self.pending.clear();
        self.audio.clear();
        self.active = false;
        self.consecutive = 0;
    }
}
