//! What the tests that measure a Gemma 4 against the float reference share
//! (nix/testdata/gemma4-reference.nix): reading it, the measures of a run of positions, and
//! the run itself over any causal LM.
#![allow(dead_code)]

use barz_gen::causal_lm::CausalLm;
use barz_gen::tokenizer::Tokenizer;
use std::path::Path;

/// Whether this test's data is absent: the checks' shell sets it (flake.nix, `testEnv`), the
/// development shell does not, to stay light. A plain `cargo test` there skips the test, saying
/// so; `provable prove` always runs it.
pub fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

/// The positions of the long text decoded after prefilling the rest.
pub const TAIL: usize = 64;

/// One text of the reference: its tokens, and per position (predicting the token after it)
/// the reference's top tokens.
pub struct Text {
    pub name: String,
    pub text: String,
    pub ids: Vec<u32>,
    pub target_logprob: Vec<f64>,
    /// Per position, `top_k` (id, log-probability), most likely first.
    pub top: Vec<Vec<(u32, f32)>>,
}

pub fn reference(dir: &Path) -> Vec<Text> {
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let index: serde_json::Value = serde_json::from_slice(&read("index.json")).unwrap();
    let texts: serde_json::Value = serde_json::from_slice(&read("texts.json")).unwrap();
    let top_k = index["top_k"].as_u64().unwrap() as usize;
    let floats = |v: &serde_json::Value| {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    index["texts"]
        .as_array()
        .unwrap()
        .iter()
        .zip(texts.as_array().unwrap())
        .map(|(t, source)| {
            let name = t["name"].as_str().unwrap().to_string();
            assert_eq!(source["name"].as_str(), Some(name.as_str()));
            let ids: Vec<u32> = t["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let bytes = read(t["top"].as_str().unwrap());
            let top: Vec<Vec<(u32, f32)>> = bytes
                .chunks_exact(8 * top_k)
                .map(|position| {
                    let (records, _) = position.as_chunks::<8>();
                    records
                        .iter()
                        .map(|r| {
                            let id = u32::from_le_bytes(r[..4].try_into().unwrap());
                            (id, f32::from_le_bytes(r[4..].try_into().unwrap()))
                        })
                        .collect()
                })
                .collect();
            assert_eq!(top.len(), ids.len() - 1, "{name}: positions in the top file");
            Text {
                text: source["text"].as_str().unwrap().to_string(),
                target_logprob: floats(&t["target_logprob"]),
                name,
                ids,
                top,
            }
        })
        .collect()
}

/// The measures of one run of positions.
#[derive(Default)]
pub struct Measures {
    pub positions: usize,
    pub top1: usize,
    pub kl_sum: f64,
    pub kl_max: f64,
    pub kl_max_at: usize,
    pub nll_barz: f64,
    pub nll_ref: f64,
}

impl std::ops::AddAssign<&Measures> for Measures {
    fn add_assign(&mut self, other: &Measures) {
        self.positions += other.positions;
        self.top1 += other.top1;
        self.kl_sum += other.kl_sum;
        if other.kl_max > self.kl_max {
            (self.kl_max, self.kl_max_at) = (other.kl_max, other.kl_max_at);
        }
        self.nll_barz += other.nll_barz;
        self.nll_ref += other.nll_ref;
    }
}

impl Measures {
    /// Adds position `p` of `text`, whose next-token logits barz gave as `logits`.
    pub fn add(&mut self, text: &Text, p: usize, logits: &[f32]) {
        let lse = logsumexp(logits);
        let logprob = |id: u32| logits[id as usize] as f64 - lse;
        let top = &text.top[p];
        let argmax = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap();
        self.top1 += (argmax as u32 == top[0].0) as usize;
        // KL over the reference's top tokens and one bucket for the rest.
        let (mut kl, mut p_in, mut q_in) = (0.0, 0.0, 0.0);
        for &(id, ref_lp) in top {
            let (lp, lq) = (ref_lp as f64, logprob(id));
            kl += lp.exp() * (lp - lq);
            p_in += lp.exp();
            q_in += lq.exp();
        }
        let (p_rest, q_rest) = ((1.0 - p_in).max(0.0), (1.0 - q_in).max(f64::MIN_POSITIVE));
        if p_rest > 0.0 {
            kl += p_rest * (p_rest.ln() - q_rest.ln());
        }
        self.kl_sum += kl;
        if kl > self.kl_max {
            (self.kl_max, self.kl_max_at) = (kl, p);
        }
        self.nll_barz -= logprob(text.ids[p + 1]);
        self.nll_ref -= text.target_logprob[p];
        self.positions += 1;
    }

    pub fn top1(&self) -> f64 {
        self.top1 as f64 / self.positions as f64
    }

    pub fn mean_kl(&self) -> f64 {
        self.kl_sum / self.positions as f64
    }

    /// The perplexity of the text's own next tokens: this model's, and the reference's.
    pub fn ppl(&self) -> (f64, f64) {
        let per = |nll: f64| (nll / self.positions as f64).exp();
        (per(self.nll_barz), per(self.nll_ref))
    }

    pub fn ppl_ratio(&self) -> f64 {
        ((self.nll_barz - self.nll_ref) / self.positions as f64).exp()
    }
}

pub fn logsumexp(logits: &[f32]) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    max + logits.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln()
}

/// Measures `lm` against the reference: a row per text, the long text's prefilled tail, and
/// last the row of all decoded positions. Prints the table.
pub fn measure(lm: &mut dyn CausalLm, texts: &[Text], tokenizer: &Tokenizer) -> Vec<(String, usize, Measures)> {
    let mut rows = Vec::new();
    let mut all = Measures::default();
    for text in texts {
        let ids = tokenizer.encode(&text.text);
        assert!(
            ids == text.ids,
            "{}: barz's tokenizer and transformers' disagree on the text, so nothing after is comparable \
             (first difference at token {:?})",
            text.name,
            ids.iter().zip(&text.ids).position(|(a, b)| a != b)
        );
        lm.truncate(0).unwrap();
        let mut m = Measures::default();
        for p in 0..text.ids.len() - 1 {
            let logits = lm.decode(text.ids[p]).unwrap();
            m.add(text, p, logits);
        }
        all += &m;
        rows.push((text.name.clone(), text.ids.len(), m));
    }

    // The long text through prefill: all but its last TAIL tokens at once, then decoded.
    let long = texts.iter().max_by_key(|t| t.ids.len()).unwrap();
    let start = long.ids.len() - 1 - TAIL;
    lm.truncate(0).unwrap();
    lm.prefill(&long.ids[..start]).unwrap();
    let mut m = Measures::default();
    for p in start..long.ids.len() - 1 {
        let logits = lm.decode(long.ids[p]).unwrap();
        m.add(long, p, logits);
    }
    rows.push((format!("{} (prefilled, last {TAIL})", long.name), long.ids.len(), m));
    let total = texts.iter().map(|t| t.ids.len()).sum();
    rows.push(("all decoded".to_string(), total, all));

    eprintln!(
        "{:<28} {:>6} {:>6} {:>8} {:>8} {:>6} {:>9} {:>8} {:>8}",
        "text", "tokens", "top-1", "KL mean", "KL max", "at", "ppl ratio", "ppl", "ref ppl"
    );
    for (name, tokens, m) in &rows {
        eprintln!(
            "{:<28} {:>6} {:>6.3} {:>8.4} {:>8.3} {:>6} {:>9.4} {:>8.2} {:>8.2}",
            name,
            tokens,
            m.top1(),
            m.mean_kl(),
            m.kl_max,
            m.kl_max_at,
            m.ppl_ratio(),
            m.ppl().0,
            m.ppl().1
        );
    }
    rows
}
