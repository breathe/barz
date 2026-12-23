//! Scores the transcripts `history_bench` writes:
//!
//! ```sh
//! cargo run -p barz-agent --example history_score -- TRANSCRIPT... [--read VERDICT]
//! ```
//!
//! For each history, the answers right by where the answer was; what the others were
//! (`judge::Verdict`): one that says it does not know, one that denies what the conversation
//! holds, one that gives a value that is not so, a turn that failed, and those the rules leave
//! to a person; the answers that kept the rule given in the first message; and what the
//! history cost. `--read` prints the answers of one verdict instead (`unclear`, or any other,
//! or `all`), each with its question and what was right. No model is run: a change to the
//! rules is scored again from the same transcripts.

mod judge;

use judge::{Verdict, verdict};
use serde_json::Value;
use std::collections::BTreeMap;

const VERDICTS: [Verdict; 6] = [
    Verdict::Right,
    Verdict::Abstained,
    Verdict::Contradicted,
    Verdict::Fabricated,
    Verdict::Failed,
    Verdict::Unclear,
];

const FROM: [&str; 6] = ["now", "said", "once", "once, long", "again", "at once"];

#[derive(Default)]
struct Score {
    right: BTreeMap<String, (usize, usize)>,
    verdicts: BTreeMap<Verdict, usize>,
    ruled: usize,
    answers: usize,
    failed: usize,
    calls: usize,
    trimmed: usize,
    inputs: u64,
    longest: u64,
}

fn main() {
    let mut files = Vec::new();
    let mut read = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--read" => read = Some(args.next().expect("--read VERDICT").to_lowercase()),
            _ => files.push(arg),
        }
    }
    assert!(!files.is_empty(), "usage: history_score TRANSCRIPT... [--read VERDICT]");

    for file in files {
        let text = std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{file}: {e}"));
        let lines: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap_or_else(|e| panic!("{file}: {e}")))
            .collect();
        let (settings, turns) = lines.split_first().expect("a transcript's first line is its settings");
        println!("{file}: {}\n", settings["settings"]);

        let mut histories: Vec<(&str, Score)> = Vec::new();
        for (i, turn) in turns.iter().enumerate() {
            let name = turn["history"].as_str().expect("a history");
            if histories.last().is_none_or(|(last, _)| *last != name) {
                histories.push((name, Score::default()));
            }
            let score = &mut histories.last_mut().expect("pushed").1;
            let before: Vec<&Value> = turns[..i]
                .iter()
                .filter(|t| t["history"] == name && t["conversation"] == turn["conversation"])
                .collect();
            if let Some(answer) = turn["answer"].as_str() {
                score.answers += 1;
                let end = answer.trim_end_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
                score.ruled += usize::from(end.ends_with("roger"));
            } else {
                score.failed += 1;
            }
            for event in turn["events"].as_array().into_iter().flatten() {
                score.calls += usize::from(event["call"].is_string());
                score.trimmed += usize::from(event["rebuilt"] == "Trimmed");
                score.inputs += event["run"].as_u64().unwrap_or(0);
                score.longest = score.longest.max(event["prompt"].as_u64().unwrap_or(0));
            }
            let Some(verdict) = verdict(turn, &before) else {
                continue;
            };
            let count = score
                .right
                .entry(turn["asked"]["from"].as_str().expect("from").into())
                .or_default();
            count.0 += usize::from(verdict == Verdict::Right);
            count.1 += 1;
            *score.verdicts.entry(verdict).or_default() += 1;
            let named = format!("{verdict:?}").to_lowercase();
            if read.as_deref().is_some_and(|read| read == "all" || read == named) {
                println!(
                    "{named} [{name} {} {}] {}\n  right: {}\n  said: {}",
                    turn["conversation"],
                    turn["turn"],
                    turn["user"].as_str().unwrap_or_default(),
                    turn["asked"]["expected"],
                    turn["answer"].as_str().or(turn["error"].as_str()).unwrap_or_default(),
                );
            }
        }
        if read.is_some() {
            continue;
        }
        println!(
            "| history | now | said early | seen once | seen once, long | can be had again | six at once | right | does not know | denies what was | gives another value | failed | unclear | rule kept | turns failed | calls | trims | inputs run | longest prompt |"
        );
        println!("|{}", "---|".repeat(19));
        for (name, score) in &histories {
            let mut row = vec![name.to_string()];
            row.extend(FROM.map(|from| {
                score
                    .right
                    .get(from)
                    .map_or("-".into(), |(right, of)| format!("{right}/{of}"))
            }));
            row.extend(VERDICTS.map(|v| score.verdicts.get(&v).unwrap_or(&0).to_string()));
            row.push(format!("{}/{}", score.ruled, score.answers));
            row.extend([score.failed, score.calls, score.trimmed].map(|n| n.to_string()));
            row.extend([score.inputs, score.longest].map(|n| n.to_string()));
            println!("| {} |", row.join(" | "));
        }
        println!();
    }
}
