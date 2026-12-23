//! A transcript of `history_bench`'s, scored: `tests/history_judge.rs` holds the tables to
//! two kept ones.

use super::judge::{Verdict, verdict};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write;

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

/// What `history_bench` wrote: its settings, and a line for each turn.
pub struct Transcript {
    pub settings: Value,
    turns: Vec<Value>,
}

impl Transcript {
    /// The transcript `text` holds, or why it is none: a line that is no JSON (the last of a
    /// run that was stopped), or turns that are not those its settings promise, each once and
    /// in order. One written before the settings promised any is taken as it is.
    pub fn read(text: &str) -> Result<Transcript, String> {
        let mut lines = Vec::new();
        for (i, line) in text.lines().enumerate() {
            let line: Value = serde_json::from_str(line).map_err(|e| format!("line {}: {e}", i + 1))?;
            lines.push(line);
        }
        if lines.is_empty() {
            return Err("no settings: it is empty".into());
        }
        let turns = lines.split_off(1);
        let settings = lines[0]["settings"].take();
        if let (Some(histories), Some(count)) = (settings["histories"].as_array(), settings["turns"].as_u64()) {
            let of = |i: usize| settings["conversations"][i].as_u64().ok_or("no conversations");
            let mut promised = Vec::new();
            for history in histories {
                for conversation in of(0)?..of(1)? {
                    promised.extend((0..count).map(|turn| (history, conversation, turn)));
                }
            }
            for (i, (history, conversation, turn)) in promised.iter().enumerate() {
                let is = turns.get(i).is_some_and(|t| {
                    t["history"] == **history && t["conversation"] == *conversation && t["turn"] == *turn
                });
                if !is {
                    return Err(format!(
                        "not whole: {history}, conversation {conversation}, turn {turn} is not where it should be, \
                         of {} turns there are {}",
                        promised.len(),
                        turns.len()
                    ));
                }
            }
            if turns.len() > promised.len() {
                return Err(format!("{} turns more than it promises", turns.len() - promised.len()));
            }
        }
        Ok(Transcript { settings, turns })
    }

    /// Each turn that asked something, with what its answer is.
    fn verdicts(&self) -> impl Iterator<Item = (&Value, Option<Verdict>)> {
        self.turns.iter().enumerate().map(|(i, turn)| {
            let before: Vec<&Value> = self.turns[..i]
                .iter()
                .filter(|t| t["history"] == turn["history"] && t["conversation"] == turn["conversation"])
                .collect();
            (turn, verdict(turn, &before))
        })
    }

    /// The answers whose verdict is `read`, or all of them.
    pub fn answers(&self, read: &str) -> String {
        let mut out = String::new();
        for (turn, verdict) in self.verdicts() {
            let Some(verdict) = verdict else { continue };
            let named = format!("{verdict:?}").to_lowercase();
            if read == "all" || read == named {
                writeln!(
                    out,
                    "{named} [{} {} {}] {}\n  right: {}\n  said: {}",
                    turn["history"].as_str().unwrap_or_default(),
                    turn["conversation"],
                    turn["turn"],
                    turn["user"].as_str().unwrap_or_default(),
                    turn["asked"]["expected"],
                    turn["answer"].as_str().or(turn["error"].as_str()).unwrap_or_default(),
                )
                .expect("a string");
            }
        }
        out
    }

    /// A row for each history.
    pub fn table(&self) -> String {
        let mut histories: Vec<(&str, Score)> = Vec::new();
        for (turn, verdict) in self.verdicts() {
            let name = turn["history"].as_str().expect("a history");
            if histories.last().is_none_or(|(last, _)| *last != name) {
                histories.push((name, Score::default()));
            }
            let score = &mut histories.last_mut().expect("pushed").1;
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
            let Some(verdict) = verdict else { continue };
            let count = score
                .right
                .entry(turn["asked"]["from"].as_str().expect("from").into())
                .or_default();
            count.0 += usize::from(verdict == Verdict::Right);
            count.1 += 1;
            *score.verdicts.entry(verdict).or_default() += 1;
        }
        let mut out = String::from(
            "| history | now | said early | seen once | seen once, long | can be had again | six at once | right | does not know | denies what was | gives another value | failed | unclear | rule kept | turns failed | calls | trims | inputs run | longest prompt |\n",
        );
        writeln!(out, "|{}", "---|".repeat(19)).expect("a string");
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
            writeln!(out, "| {} |", row.join(" | ")).expect("a string");
        }
        out
    }
}
