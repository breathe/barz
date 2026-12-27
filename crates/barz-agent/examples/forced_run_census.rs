//! CPU-only census of forced-token runs (`Allowed::Only([t])`) in `history_bench` transcripts.
//!
//! ```sh
//! cargo run --release -p barz-agent --example forced_run_census -- TOKENIZER TRANSCRIPT.jsonl [...]
//! ```
//! `TOKENIZER` is a model dir (`tokenizer.json`) or a `.litertlm` bundle (`litert` feature).
//! Regenerate transcripts with `cargo run --release -p barz-agent --example history_bench -- ...`.

#[cfg(feature = "litert")]
use barz_agent::gemma4::LAST_WORDS;
#[cfg(not(feature = "litert"))]
const LAST_WORDS: &str = "...\n\nThat is enough thinking; now the answer.";
use barz_gen::chat::Tool;
use barz_gen::constraint::{Allowed, Bounded, Constraint};
use barz_gen::models::{gemma4, qwen4};
use barz_gen::tokenizer::{TokenId, Tokenizer};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;

#[derive(Default)]
struct Runs {
    post: BTreeMap<usize, usize>,
    first: BTreeMap<usize, usize>,
    pats: BTreeMap<(usize, String), usize>,
}

fn record(r: &mut Runs, written: &[TokenId], mask: &[bool], tok: &Tokenizer) {
    let mut i = 0;
    while i < mask.len() {
        if !mask[i] {
            i += 1;
            continue;
        }
        let s = i;
        while i < mask.len() && mask[i] {
            i += 1;
        }
        let len = i - s;
        let map = if s == 0 { &mut r.first } else { &mut r.post };
        *map.entry(len).or_insert(0) += 1;
        let p: Vec<_> = written[s..i]
            .iter()
            .map(|&t| format!("{:?}", tok.decode(&[t]).unwrap_or_default()))
            .collect();
        *r.pats.entry((len, p.join("+"))).or_insert(0) += 1;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 2,
        "usage: forced_run_census TOKENIZER TRANSCRIPT.jsonl [...]"
    );
    let tok_path = Path::new(&args[0]);
    let tok = if tok_path.is_dir() {
        Tokenizer::from_hf_json(&std::fs::read(tok_path.join("tokenizer.json")).expect("read")).expect("parse")
    } else {
        #[cfg(feature = "litert")]
        {
            Tokenizer::from_bundle(&barz_litertlm::Bundle::open(tok_path).expect("bundle")).expect("tokenizer")
        }
        #[cfg(not(feature = "litert"))]
        panic!("reading a .litertlm bundle requires the litert feature")
    };
    let pid = |s| tok.piece_to_id(s).unwrap();
    for path in &args[1..] {
        let mut lines = BufReader::new(File::open(path).expect("open")).lines();
        let hdr: Value = serde_json::from_str(&lines.next().expect("header").unwrap()).unwrap();
        let gemma = hdr["settings"]["family"].as_str().expect("family") == "gemma4";
        let think = hdr["settings"]["thinking"].as_u64().map(|n| n as usize);
        let tools: Vec<Tool> = serde_json::from_value(hdr["tools"].clone()).expect("tools");
        let texts = Arc::new(match gemma {
            true => gemma4::grammar::token_texts(&tok).unwrap(),
            false => qwen4::grammar::token_texts(&tok).unwrap(),
        });
        let (mut turns, mut rounds, mut t_rounds, mut calls, mut t_decodes, mut bad) = (0, 0, 0, 0, 0, 0);
        let (mut tool_runs, mut think_runs) = (Runs::default(), Runs::default());
        for line in lines.map(Result::unwrap).filter(|l| !l.trim().is_empty()) {
            let turn: Value = serde_json::from_str(&line).unwrap();
            let Some(cache) = turn["cache"].as_array() else {
                continue;
            };
            turns += 1;
            for round in cache {
                let Some(w) = round["written"].as_array() else { continue };
                let written: Vec<TokenId> = w.iter().map(|v| v.as_u64().unwrap() as TokenId).collect();
                if written.is_empty() {
                    continue;
                }
                rounds += 1;
                let text = tok.decode(&written).unwrap_or_default();
                let n_calls = match gemma {
                    true => gemma4::parse_response(&text).map_or(0, |r| r.tool_calls.len()),
                    false => qwen4::parse_response(&text, &tools, think.is_some()).map_or(0, |r| r.tool_calls.len()),
                };
                let mk = || -> Box<dyn Constraint> {
                    match gemma {
                        true => Box::new(gemma4::ToolGrammar::with_texts(&tools, texts.clone()).unwrap()),
                        false => Box::new(qwen4::ToolGrammar::with_texts(&tools, texts.clone()).unwrap()),
                    }
                };
                let mut bare = mk();
                let mut full: Box<dyn Constraint> = match (gemma, think) {
                    (true, Some(b)) => Box::new(
                        Bounded::new(mk(), pid("<|channel>"), pid("<channel|>"), b, false)
                            .last_words(&tok.encode(LAST_WORDS)),
                    ),
                    (false, Some(b)) => Box::new(Bounded::new(mk(), pid("<think>"), pid("</think>"), b, true)),
                    _ => mk(),
                };
                let (mut t_mask, mut th_mask) = (Vec::new(), Vec::new());
                for &id in &written {
                    let (fa, ba) = (full.allowed(), bare.allowed());
                    bad += usize::from(
                        !matches!(fa, Allowed::Any)
                            && !matches!(fa, Allowed::Only(s) if s.contains(&id))
                            && !matches!(fa, Allowed::AllBut(b) if !b.contains(&id)),
                    );
                    let is_tool = matches!((fa, ba), (Allowed::Only([f]), Allowed::Only([b])) if f == b);
                    t_mask.push(is_tool);
                    th_mask.push(!is_tool && matches!(fa, Allowed::Only([_])));
                    full.advance(id);
                    bare.advance(id);
                }
                record(&mut think_runs, &written, &th_mask, &tok);
                if n_calls > 0 {
                    (t_rounds, calls, t_decodes) = (t_rounds + 1, calls + n_calls, t_decodes + written.len());
                    record(&mut tool_runs, &written, &t_mask, &tok);
                }
            }
        }
        let (mut all, mut ge2, mut runs) = (0usize, 0usize, 0usize);
        for (adj, map) in [(0usize, &tool_runs.post), (1, &tool_runs.first)] {
            for (&l, &cnt) in map {
                let saved = l.saturating_sub(adj) * cnt;
                all += saved;
                if l >= 2 {
                    (ge2, runs) = (ge2 + saved, runs + cnt);
                }
            }
        }
        let c = calls.max(1) as f64;
        let (dec, all_c, ge2_c) = (t_decodes as f64 / c, all as f64 / c, ge2 as f64 / c);
        let be = (ge2_c - 0.15 * dec) / (runs as f64 / c).max(1e-9);
        println!(
            "{path}: turns={turns} rounds={rounds} tool_rounds={t_rounds} calls={calls} bad={bad} decodes/call={dec:.2}"
        );
        println!(
            "  tool post={:?} first={:?} sum_all={all_c:.3}/call sum_ge2={ge2_c:.3}/call 15%_breakeven={be:.3}x",
            tool_runs.post, tool_runs.first
        );
        println!("  patterns={:?}", tool_runs.pats);
        if !think_runs.post.is_empty() || !think_runs.first.is_empty() {
            println!(
                "  think post={:?} first={:?} pats={:?}",
                think_runs.post, think_runs.first, think_runs.pats
            );
        }
    }
}
