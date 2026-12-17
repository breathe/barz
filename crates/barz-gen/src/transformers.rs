//! PyTorch as a live runtime: a model run by Hugging Face transformers on its original
//! weights, as a [`CausalLm`]. It is the model's own code, so it is what a converted model's
//! outputs are compared with, step by step, through the same `Session` and the same tokens
//! ([`crate::lockstep`]). For development and checks only, never on a device.
//!
//! transformers runs in a process of its own (`transformers/worker.py`, embedded here),
//! driven over a pipe. So barz links no Python, the weights in float32 (20 GB for Gemma 4
//! E2B) are not in barz's memory, and all it needs is told at run time: a Python with torch
//! and transformers, and the model's directory. The worker holds one sequence's cache as
//! transformers keeps it, appended to by each request and cut back by `truncate`.
//!
//! Generic over model families: what differs between them is the class transformers loads
//! ([`Options::model_class`]).

use crate::causal_lm::{CausalLm, Error, Result, Stages};
use crate::tokenizer::TokenId;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

/// The worker's source, passed to Python whole.
const WORKER: &str = include_str!("transformers/worker.py");

/// The protocol this module speaks, which the worker names when it starts.
const PROTOCOL: u64 = 2;

/// How to start a model on transformers.
#[derive(Debug, Clone)]
pub struct Options {
    /// A Python interpreter whose environment has torch and transformers.
    pub python: PathBuf,
    /// The model's directory, as Hugging Face lays it out (config, weights).
    pub model: PathBuf,
    /// The class of transformers that loads it: `AutoModelForCausalLM`, or a family's own
    /// (`Gemma4ForConditionalGeneration`).
    pub model_class: String,
    /// The positions the cache may hold. transformers' cache has no fixed length; this is
    /// the limit a caller wants kept, as a converted model's is.
    pub max_positions: usize,
    /// torch's thread count, or its default.
    pub threads: Option<usize>,
}

/// What the worker loaded, as it reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    /// The class of the loaded model.
    pub model_class: String,
    pub transformers: String,
    pub torch: String,
    /// The type the weights are computed in.
    pub dtype: String,
    /// The threads torch uses.
    pub threads: usize,
}

/// A model on transformers, in a worker process, with one sequence's cache.
#[derive(Debug)]
pub struct Transformers {
    child: Child,
    /// The pipe to the worker; closed, the worker exits.
    requests: Option<ChildStdin>,
    answers: ChildStdout,
    info: Info,
    /// The stages the worker shows, as it named them.
    stages: Vec<String>,
    vocab_size: usize,
    max_positions: usize,
    position: usize,
    logits: Vec<f32>,
    /// The last logits as they came, before they are read as numbers.
    bytes: Vec<u8>,
}

fn runtime(message: impl Into<String>) -> Error {
    Error::Runtime(message.into().into())
}

impl Transformers {
    /// Starts the worker and waits until it has loaded the model.
    pub fn start(options: &Options) -> Result<Self> {
        let mut child = Command::new(&options.python)
            // -I: nothing from the caller's environment or directory reaches the interpreter.
            .args(["-I", "-c", WORKER])
            .arg(&options.model)
            .arg(&options.model_class)
            .arg(options.threads.unwrap_or(0).to_string())
            // The model is a directory already here: nothing is fetched.
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            .env("TRANSFORMERS_VERBOSITY", "error")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| runtime(format!("starting {}: {e}", options.python.display())))?;
        let requests = child.stdin.take();
        let answers = child.stdout.take().expect("the worker's output is piped");
        let mut lm = Transformers {
            child,
            requests,
            answers,
            info: Info {
                model_class: String::new(),
                transformers: String::new(),
                torch: String::new(),
                dtype: String::new(),
                threads: 0,
            },
            stages: Vec::new(),
            vocab_size: 0,
            max_positions: options.max_positions,
            position: 0,
            logits: Vec::new(),
            bytes: Vec::new(),
        };
        lm.hello()?;
        Ok(lm)
    }

    /// What the worker loaded.
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Reads what the worker says once the model is loaded.
    fn hello(&mut self) -> Result<()> {
        let mut magic = [0; 4];
        self.read(&mut magic)?;
        if &magic != b"BARZ" {
            return Err(runtime(format!(
                "the transformers worker started with {magic:?}, not its greeting"
            )));
        }
        let mut json = vec![0; self.read_u32()? as usize];
        self.read(&mut json)?;
        let hello: serde_json::Value =
            serde_json::from_slice(&json).map_err(|e| runtime(format!("the transformers worker's greeting: {e}")))?;
        let text = |key: &str| hello[key].as_str().unwrap_or_default().to_string();
        let number = |key: &str| hello[key].as_u64().unwrap_or_default();
        if number("protocol") != PROTOCOL {
            return Err(runtime(format!(
                "the transformers worker speaks protocol {}, not {PROTOCOL}",
                number("protocol")
            )));
        }
        self.vocab_size = number("vocab_size") as usize;
        if self.vocab_size == 0 {
            return Err(runtime("the transformers worker reported no vocabulary"));
        }
        self.info = Info {
            model_class: text("model_class"),
            transformers: text("transformers"),
            torch: text("torch"),
            dtype: text("dtype"),
            threads: number("threads") as usize,
        };
        self.stages = hello["stages"]
            .as_array()
            .map(|names| names.iter().filter_map(|n| n.as_str()).map(String::from).collect())
            .unwrap_or_default();
        self.bytes = vec![0; self.vocab_size * 4];
        self.logits = vec![0.0; self.vocab_size];
        Ok(())
    }

    /// Fills `buffer` from the worker, or says how the worker ended.
    fn read(&mut self, buffer: &mut [u8]) -> Result<()> {
        match self.answers.read_exact(buffer) {
            Ok(()) => Ok(()),
            Err(e) => Err(self.gone(&e)),
        }
    }

    fn read_u32(&mut self) -> Result<u32> {
        let mut bytes = [0; 4];
        self.read(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// The error for a pipe that failed: the worker's exit, if it has exited.
    fn gone(&mut self, e: &std::io::Error) -> Error {
        match self.child.try_wait() {
            Ok(Some(status)) => runtime(format!(
                "the transformers worker exited ({status}); what it said is on standard error"
            )),
            _ => runtime(format!("the transformers worker's pipe: {e}")),
        }
    }

    /// Sends one request and reads whether it was done.
    fn request(&mut self, request: &[u8]) -> Result<()> {
        let pipe = self.requests.as_mut().expect("open until dropped");
        if let Err(e) = pipe.write_all(request).and_then(|()| pipe.flush()) {
            return Err(self.gone(&e));
        }
        let mut status = [0];
        self.read(&mut status)?;
        if status[0] == 0 {
            return Ok(());
        }
        let mut message = vec![0; self.read_u32()? as usize];
        self.read(&mut message)?;
        Err(runtime(format!("transformers: {}", String::from_utf8_lossy(&message))))
    }

    /// Refuses tokens the cache has no room for, or that are past the vocabulary.
    fn check(&self, tokens: &[TokenId]) -> Result<()> {
        if self.position + tokens.len() > self.max_positions {
            return Err(Error::ContextFull {
                needed: self.position + tokens.len(),
                max: self.max_positions,
            });
        }
        match tokens.iter().find(|&&t| t as usize >= self.vocab_size) {
            Some(t) => Err(Error::Invalid(format!(
                "token {t} is past the vocabulary of {}",
                self.vocab_size
            ))),
            None => Ok(()),
        }
    }
}

impl CausalLm for Transformers {
    fn max_positions(&self) -> usize {
        self.max_positions
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn position(&self) -> usize {
        self.position
    }

    fn truncate(&mut self, position: usize) -> Result<()> {
        if position > self.position {
            return Err(Error::Invalid(format!(
                "truncating to {position}, past the {} positions held",
                self.position
            )));
        }
        let mut request = vec![b'T'];
        request.extend_from_slice(&(position as u32).to_le_bytes());
        self.request(&request)?;
        self.position = position;
        Ok(())
    }

    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.check(tokens)?;
        let mut request = vec![b'P'];
        request.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        for token in tokens {
            request.extend_from_slice(&token.to_le_bytes());
        }
        self.request(&request)?;
        self.position += tokens.len();
        Ok(())
    }

    fn decode(&mut self, token: TokenId) -> Result<&[f32]> {
        self.check(&[token])?;
        let mut request = vec![b'D'];
        request.extend_from_slice(&token.to_le_bytes());
        self.request(&request)?;
        let mut bytes = std::mem::take(&mut self.bytes);
        let read = self.read(&mut bytes);
        self.bytes = bytes;
        read?;
        let (floats, _) = self.bytes.as_chunks::<4>();
        for (logit, bytes) in self.logits.iter_mut().zip(floats) {
            *logit = f32::from_le_bytes(*bytes);
        }
        self.position += 1;
        Ok(&self.logits)
    }
}

/// transformers' own embeddings of the token, and what each layer of its cache holds for it.
impl Stages for Transformers {
    fn stages(&self) -> Vec<String> {
        self.stages.clone()
    }

    fn stage(&mut self, stage: &str) -> Result<Vec<f32>> {
        let mut request = vec![b'S'];
        request.extend_from_slice(&(stage.len() as u32).to_le_bytes());
        request.extend_from_slice(stage.as_bytes());
        self.request(&request)?;
        let mut bytes = vec![0; self.read_u32()? as usize * 4];
        self.read(&mut bytes)?;
        let (floats, _) = bytes.as_chunks::<4>();
        Ok(floats.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }
}

impl Drop for Transformers {
    /// Closes the pipe, at which the worker exits, and waits for it.
    fn drop(&mut self) {
        drop(self.requests.take());
        let _ = self.child.wait();
    }
}
