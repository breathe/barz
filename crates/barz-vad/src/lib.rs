//! Silero v6.3 at 16 kHz. Load the Nix package's silero.bin once, then
//! create one stream per microphone. No inference runtime or audio I/O.
#![forbid(unsafe_code)]

use std::io::{self, ErrorKind};
use std::path::Path;

mod segment;
pub use segment::{Segmenter, Settings};

/// 32 ms of mono PCM at 16 kHz, normalized to [-1, 1].
pub const FRAME: usize = 512;

/// Immutable 16 kHz network shared by streams.
pub struct Model(Box<[f32]>);

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model").field("parameters", &self.0.len()).finish()
    }
}

impl Model {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// Read the versioned little-endian tensor sequence from the pinned package.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() != 1_238_540 || !bytes.starts_with(b"SVAD6300") {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "expected Silero 6.3 16 kHz weights",
            ));
        }
        let data: Box<[f32]> = bytes[8..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        if !data.iter().all(|v| v.is_finite()) {
            return Err(io::Error::new(ErrorKind::InvalidData, "non-finite Silero weight"));
        }
        Ok(Self(data))
    }

    pub fn stream(&self) -> Stream<'_> {
        Stream {
            model: self,
            context: [0.; 64],
            hidden: [0.; 128],
            cell: [0.; 128],
        }
    }
}

/// Recurrent state for a single continuous input.
#[derive(Debug)]
pub struct Stream<'a> {
    model: &'a Model,
    context: [f32; 64],
    hidden: [f32; 128],
    cell: [f32; 128],
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

// Tensor order follows the pinned state_dict. Channels are time-contiguous.
fn take<'a>(weights: &mut &'a [f32], n: usize) -> &'a [f32] {
    let (head, rest) = weights.split_at(n);
    *weights = rest;
    head
}

fn conv<const OUT: usize>(weights: &mut &[f32], input: &[f32], steps: usize, stride: usize) -> [f32; OUT] {
    let width = steps.div_ceil(stride);
    let row = input.len() / steps * 3;
    let kernels = take(weights, row * (OUT / width));
    let bias = take(weights, OUT / width);
    let mut output = [0.; OUT];
    for (ch, kernel) in kernels.chunks_exact(row).enumerate() {
        for t in 0..width {
            let center = t * stride;
            let mut value = bias[ch];
            for (x, w) in input.chunks_exact(steps).zip(kernel.as_chunks::<3>().0) {
                if center > 0 {
                    value += x[center - 1] * w[0];
                }
                value += x[center] * w[1];
                if center + 1 < steps {
                    value += x[center + 1] * w[2];
                }
            }
            output[ch * width + t] = value.max(0.);
        }
    }
    output
}

impl Stream<'_> {
    /// Forget both the waveform overlap and LSTM memory at a discontinuity.
    pub fn reset(&mut self) {
        *self = self.model.stream();
    }

    /// Speech probability for the next frame. No heap allocations.
    /// Reject non-finite or out-of-range PCM before advancing the stream.
    pub fn score(&mut self, frame: &[f32; FRAME]) -> io::Result<f32> {
        if !frame.iter().all(|v| (-1.0..=1.0).contains(v)) {
            return Err(io::Error::new(ErrorKind::InvalidInput, "expected normalized mono PCM"));
        }
        let mut w = &self.model.0[..];
        let mut audio = [0.; 640];
        audio[..64].copy_from_slice(&self.context);
        audio[64..576].copy_from_slice(frame);
        self.context.copy_from_slice(&frame[448..]);
        for i in 0..64 {
            audio[576 + i] = audio[574 - i];
        }

        // Four overlapping DFTs using Silero's windowed real and imaginary bases.
        let real = take(&mut w, 129 * 256);
        let imag = take(&mut w, 129 * 256);
        let mut mag = [0.; 129 * 4];
        for k in 0..129 {
            let bin = k * 256..(k + 1) * 256;
            for t in 0..4 {
                let window = &audio[t * 128..t * 128 + 256];
                let re = dot(window, &real[bin.clone()]);
                let im = dot(window, &imag[bin.clone()]);
                mag[k * 4 + t] = (re * re + im * im).sqrt();
            }
        }
        let a = conv::<512>(&mut w, &mag, 4, 1);
        let b = conv::<128>(&mut w, &a, 4, 2);
        let c = conv::<64>(&mut w, &b, 2, 2);
        let x = conv::<128>(&mut w, &c, 1, 1);

        // LSTMCell gate order: input, forget, candidate, output.
        let wi = take(&mut w, 512 * 128);
        let wh = take(&mut w, 512 * 128);
        let bi = take(&mut w, 512);
        let bh = take(&mut w, 512);
        let prev = self.hidden;
        let gate = |j: usize| {
            let row = j * 128..(j + 1) * 128;
            (dot(&x, &wi[row.clone()]) + bi[j]) + (dot(&prev, &wh[row]) + bh[j])
        };
        for i in 0..128 {
            self.cell[i] = sigmoid(gate(i + 128)) * self.cell[i] + sigmoid(gate(i)) * gate(i + 256).tanh();
            self.hidden[i] = sigmoid(gate(i + 384)) * self.cell[i].tanh();
        }
        debug_assert_eq!(w.len(), 129);
        Ok(sigmoid(dot(&self.hidden.map(|x| x.max(0.)), &w[..128]) + w[128]))
    }
}
