//! What the tests that measure a Gemma 4 against the float reference share
//! (nix/testdata/gemma4-reference.nix): reading it, the measures of a run of positions, and
//! the run itself over any causal LM.
#![allow(dead_code)]

use barz_gen::causal_lm::CausalLm;
use barz_gen::tokenizer::Tokenizer;
pub use barz_testing::absent;
use std::path::Path;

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
    /// Where the model writes, in a conversation: each span's first and last token, inclusive.
    /// None for the plain texts.
    pub spans: Vec<[usize; 2]>,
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
                spans: t["spans"]
                    .as_array()
                    .map(|spans| {
                        spans
                            .iter()
                            .map(|s| [s[0].as_u64().unwrap() as usize, s[1].as_u64().unwrap() as usize])
                            .collect()
                    })
                    .unwrap_or_default(),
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

/// The cuts through each text where it is prefilled and its next token decoded.
pub const CUTS: usize = 4;

/// How far a model's distributions after a prefill are from its own after decoding the same
/// tokens one at a time, at the same positions: the two ways a cache is filled, set against
/// each other, apart from how far either is from the reference.
#[derive(Default, Clone)]
pub struct Paths {
    pub positions: usize,
    /// Positions where the two most likely tokens are one.
    pub top1: usize,
    /// KL(decoded || prefilled) over the whole vocabulary, in nats.
    pub kl_sum: f64,
    pub kl_max: f64,
}

impl Paths {
    fn add(&mut self, decoded: &[f32], prefilled: &[f32]) {
        let argmax = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
        self.top1 += (argmax(decoded) == argmax(prefilled)) as usize;
        let (ld, lp) = (logsumexp(decoded), logsumexp(prefilled));
        let kl: f64 = decoded
            .iter()
            .zip(prefilled)
            .map(|(&d, &p)| {
                let (d, p) = (d as f64 - ld, p as f64 - lp);
                d.exp() * (d - p)
            })
            .sum();
        let kl = kl.max(0.0);
        self.kl_sum += kl;
        self.kl_max = self.kl_max.max(kl);
        self.positions += 1;
    }

    pub fn top1(&self) -> f64 {
        self.top1 as f64 / self.positions as f64
    }

    pub fn mean_kl(&self) -> f64 {
        self.kl_sum / self.positions as f64
    }
}

/// What [`measure`] found: a row per text, the long text's prefilled tail, the cuts
/// prefilled, and last the row of all decoded positions; and the cuts against decoding.
pub struct Measured {
    pub rows: Vec<(String, usize, Measures)>,
    pub paths: Paths,
}

/// Measures `lm` against the reference, and its prefilled distributions against its decoded
/// ones. Every text decoded one token at a time from its start; the long text prefilled but
/// for its last `TAIL` tokens, which are decoded; and each text cut at `CUTS` points evenly
/// through it (the long one's last two past Gemma 4's window of 512), prefilled to the cut and
/// the token there decoded. Prints the tables.
pub fn measure(lm: &mut dyn CausalLm, texts: &[Text], tokenizer: &Tokenizer) -> Measured {
    let cuts = |text: &Text| -> Vec<usize> {
        let last = text.ids.len() - 1;
        (1..=CUTS).map(|k| k * last / (CUTS + 1)).collect()
    };
    let mut rows = Vec::new();
    let mut all = Measures::default();
    // Per text, its cuts' decoded logits, to set the prefilled ones against.
    let mut decoded_at: Vec<Vec<Vec<f32>>> = Vec::new();
    for text in texts {
        let ids = tokenizer.encode(&text.text);
        assert!(
            ids == text.ids,
            "{}: barz's tokenizer and transformers' disagree on the text, so nothing after is comparable \
             (first difference at token {:?})",
            text.name,
            ids.iter().zip(&text.ids).position(|(a, b)| a != b)
        );
        let at = cuts(text);
        let mut kept = Vec::new();
        lm.truncate(0).unwrap();
        let mut m = Measures::default();
        for p in 0..text.ids.len() - 1 {
            let logits = lm.decode(text.ids[p]).unwrap();
            m.add(text, p, logits);
            if at.contains(&p) {
                kept.push(logits.to_vec());
            }
        }
        decoded_at.push(kept);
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

    // Each text prefilled to each cut, the token there decoded.
    let mut cut = Measures::default();
    let mut paths = Paths::default();
    let mut path_rows = Vec::new();
    for (text, decoded) in texts.iter().zip(&decoded_at) {
        let mut own = Paths::default();
        for (&p, decoded) in cuts(text).iter().zip(decoded) {
            lm.truncate(0).unwrap();
            lm.prefill(&text.ids[..p]).unwrap();
            let logits = lm.decode(text.ids[p]).unwrap();
            cut.add(text, p, logits);
            own.add(decoded, logits);
            paths.add(decoded, logits);
        }
        path_rows.push((text.name.clone(), cuts(text), own));
    }
    let cut_positions = texts.len() * CUTS;
    rows.push((format!("prefilled at {CUTS} cuts a text"), cut_positions, cut));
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
    eprintln!("\nprefilled against decoded, at the cuts (KL over the whole vocabulary)");
    eprintln!(
        "{:<12} {:<22} {:>6} {:>10} {:>10}",
        "text", "cuts", "top-1", "KL mean", "KL max"
    );
    for (name, at, p) in path_rows.iter().chain([&("all".to_string(), vec![], paths.clone())]) {
        eprintln!(
            "{:<12} {:<22} {:>6.3} {:>10.6} {:>10.6}",
            name,
            format!("{at:?}"),
            p.top1(),
            p.mean_kl(),
            p.kl_max
        );
    }
    Measured { rows, paths }
}

/// Asserts that prefilling and decoding agree as closely as `top1`, `mean_kl` and `max_kl`
/// say, at the cuts.
pub fn assert_paths(paths: &Paths, top1: f64, mean_kl: f64, max_kl: f64) {
    assert!(
        paths.top1() >= top1,
        "prefilled against decoded: top-1 {:.3} < {top1}",
        paths.top1()
    );
    assert!(
        paths.mean_kl() <= mean_kl,
        "prefilled against decoded: mean KL {:.6} > {mean_kl}",
        paths.mean_kl()
    );
    assert!(
        paths.kl_max <= max_kl,
        "prefilled against decoded: largest KL {:.6} > {max_kl}",
        paths.kl_max
    );
}

/// The depths a conversation's positions are measured in, as [from, to).
pub const BANDS: [(usize, usize); 4] = [(0, 1024), (1024, 4096), (4096, 16384), (16384, 32768)];

/// A tool call the model makes in a conversation, as barz made it against the reference.
pub struct Call {
    /// Where the call's first token is.
    pub at: usize,
    /// Whether barz's likeliest token there is the reference's, which opens the call.
    pub starts: bool,
    /// Whether barz's likeliest token is the reference's at every position of the call, to the
    /// token after which the tools answer: the same call, written the same way.
    pub same: bool,
    /// Positions where barz's argmax differed from the reference's top-1: `(pos, ref_id, got_id)`.
    pub diffs: Vec<(usize, u32, u32)>,
}

/// What [`measure_conversation`] found: each band's measures, over the positions where the
/// model writes, and each tool call.
pub struct Conversed {
    pub bands: Vec<((usize, usize), Measures)>,
    pub all: Measures,
    pub calls: Vec<Call>,
}

/// Measures `lm` over a conversation as an agent runs it: what the user and the tools supply
/// prefilled, what the model writes decoded one token at a time, its cache growing through the
/// whole conversation. Each position that predicts a token the model writes is measured
/// against the reference, by its depth; and at each span that opens a tool call with `open`,
/// whether barz opens it too and writes the same call, to `handed`, the token that ends it.
/// Prints the tables.
pub fn measure_conversation(
    lm: &mut dyn CausalLm,
    text: &Text,
    tokenizer: &Tokenizer,
    [open, handed]: [&str; 2],
) -> Conversed {
    let ids = tokenizer.encode(&text.text);
    assert!(
        ids == text.ids,
        "{}: barz's tokenizer and transformers' disagree on the conversation (first difference at token {:?})",
        text.name,
        ids.iter().zip(&text.ids).position(|(a, b)| a != b)
    );
    assert!(!text.spans.is_empty(), "{}: no spans of the model's", text.name);
    let [open, handed] = [open, handed].map(|piece| tokenizer.piece_to_id(piece).expect("a piece"));
    let argmax = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
    let mut bands: Vec<((usize, usize), Measures)> = BANDS.iter().map(|&b| (b, Measures::default())).collect();
    let mut all = Measures::default();
    let mut calls = Vec::new();
    lm.truncate(0).unwrap();
    let mut held = 0;
    for &[first, last] in &text.spans {
        // What comes before the span, but its last token, whose logits predict the span's first.
        if first - 1 > held {
            lm.prefill(&text.ids[held..first - 1]).unwrap();
        }
        let is_call = text.ids[first] == open;
        let (mut starts, mut same) = (false, true);
        let mut diffs = Vec::new();
        for p in first - 1..last {
            let logits = lm.decode(text.ids[p]).unwrap();
            let mut m = Measures::default();
            m.add(text, p, logits);
            all += &m;
            if let Some((_, band)) = bands.iter_mut().find(|((from, to), _)| (*from..*to).contains(&p)) {
                *band += &m;
            }
            if is_call {
                let got = argmax(logits);
                let want = text.top[p][0].0;
                let agrees = got == want;
                if p == first - 1 {
                    starts = agrees;
                }
                // The call, to the token that hands over to the tools.
                if text.ids[p] != handed {
                    same &= agrees;
                    if !agrees {
                        diffs.push((p, want, got));
                    }
                }
            }
        }
        if is_call {
            calls.push(Call {
                at: first,
                starts,
                same,
                diffs,
            });
        }
        held = last;
    }

    eprintln!(
        "{:<16} {:>9} {:>6} {:>8} {:>8} {:>6} {:>9}",
        "depth", "positions", "top-1", "KL mean", "KL max", "at", "ppl ratio"
    );
    let rows = bands
        .iter()
        .map(|((from, to), m)| (format!("{from}-{to}"), m))
        .chain([("all".to_string(), &all)]);
    for (name, m) in rows {
        if m.positions == 0 {
            continue;
        }
        eprintln!(
            "{:<16} {:>9} {:>6.3} {:>8.4} {:>8.3} {:>6} {:>9.4}",
            name,
            m.positions,
            m.top1(),
            m.mean_kl(),
            m.kl_max,
            m.kl_max_at,
            m.ppl_ratio()
        );
    }
    eprintln!("\ntool calls: at, opened as the reference does, the same call");
    for c in &calls {
        eprintln!("  {:>6} {:>6} {:>6}", c.at, c.starts, c.same);
        if !c.diffs.is_empty() {
            if let Some(&[first, last]) = text.spans.iter().find(|s| s[0] == c.at) {
                let call_text = tokenizer.decode(&text.ids[first..=last]).unwrap_or_default();
                eprintln!("    call: {call_text:?}");
            }
            for &(p, want, got) in &c.diffs {
                let want_s = tokenizer.decode(&[want]).unwrap_or_else(|_| want.to_string());
                let got_s = tokenizer.decode(&[got]).unwrap_or_else(|_| got.to_string());
                let actual_s = tokenizer
                    .decode(&[text.ids[p + 1]])
                    .unwrap_or_else(|_| text.ids[p + 1].to_string());
                eprintln!("    diff at {p} (actual {actual_s:?}): ref {want_s:?} ({want}) vs barz {got_s:?} ({got})");
            }
        }
    }
    Conversed { bands, all, calls }
}
