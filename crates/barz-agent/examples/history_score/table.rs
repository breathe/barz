//! A transcript of `history_bench`'s, scored: `tests/history_judge.rs` holds the tables to
//! two kept ones.

use super::judge::{RetrievalVerdict, Verdict, echoed_in, judge_retrieval, verdict};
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
            if settings["retrieval"] == true {
                for conversation in of(0)?..of(1)? {
                    let ordered: Vec<&Value> = if conversation % 2 == 0 {
                        histories.iter().collect()
                    } else {
                        histories.iter().rev().collect()
                    };
                    for history in ordered {
                        promised.extend((0..count).map(|turn| (history, conversation, turn)));
                    }
                }
            } else {
                for history in histories {
                    for conversation in of(0)?..of(1)? {
                        promised.extend((0..count).map(|turn| (history, conversation, turn)));
                    }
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

    /// Verdict for a scored retrieval turn, marking it `Failed` if any earlier setup turn in
    /// the same `(history, conversation, case)` failed or if `prior_ephemeral_in_window` does
    /// not match the policy (`when-full` keeps prior passages; `next-turn` drops them).
    fn retrieval_verdict(&self, index: usize) -> Option<RetrievalVerdict> {
        let turn = &self.turns[index];
        let v = judge_retrieval(turn)?;
        let cur_local = turn["local_turn"].as_u64();
        let setup_failed = self.turns[..index].iter().any(|prev| {
            prev["history"] == turn["history"]
                && prev["conversation"] == turn["conversation"]
                && prev["case"] == turn["case"]
                && cur_local.is_none_or(|cur| prev["local_turn"].as_u64().is_some_and(|p| p < cur))
                && (prev["answer"].as_str().is_none() || prev["error"].is_string())
        });
        if setup_failed {
            return Some(RetrievalVerdict::Failed);
        }
        let want_prior = turn["history"] == "when-full";
        if turn["prior_ephemeral_in_window"].as_bool() != Some(want_prior) {
            return Some(RetrievalVerdict::Failed);
        }
        Some(v)
    }

    /// The answers whose verdict is `read`, or all of them.
    pub fn answers(&self, read: &str) -> String {
        let mut out = String::new();
        if self.settings["retrieval"] == true {
            for (i, turn) in self.turns.iter().enumerate() {
                let Some(v) = self.retrieval_verdict(i) else { continue };
                let named = format!("{v:?}").to_lowercase();
                if read == "all" || read == named {
                    writeln!(
                        out,
                        "{named} [{} {} {}] {}\n  expected: {} stale: {} prior_ephemeral: {}\n  said: {}",
                        turn["history"].as_str().unwrap_or_default(),
                        turn["conversation"],
                        turn["case"].as_str().unwrap_or_default(),
                        turn["user"].as_str().unwrap_or_default(),
                        turn["asked"]["expected"],
                        turn["asked"]["stale"],
                        turn["prior_ephemeral_in_window"],
                        turn["answer"].as_str().or(turn["error"].as_str()).unwrap_or_default(),
                    )
                    .expect("a string");
                }
            }
            return out;
        }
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
        if self.settings["retrieval"] == true {
            return self.retrieval_table();
        }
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

    fn retrieval_table(&self) -> String {
        use RetrievalVerdict as R;
        #[derive(Default)]
        struct S {
            wd: BTreeMap<R, usize>,
            wd_total: usize,
            wd_echoed: usize,
            up: BTreeMap<R, usize>,
            up_total: usize,
            ttft_right: usize,
            ttft_total: usize,
            ttft: Vec<f64>,
            prefill: Vec<f64>,
            kept: Vec<u64>,
            run: Vec<u64>,
            rebuilds: usize,
        }
        let mut by_policy: BTreeMap<&str, S> = BTreeMap::new();
        for (i, turn) in self.turns.iter().enumerate() {
            let s = by_policy
                .entry(turn["history"].as_str().expect("a history"))
                .or_default();
            match (turn["asked"]["from"].as_str(), self.retrieval_verdict(i)) {
                (Some("ttft"), v) => {
                    s.ttft_total += 1;
                    s.ttft_right += usize::from(v == Some(R::Right));
                    if v != Some(R::Failed) {
                        s.ttft.extend(turn["ttft_ms"].as_f64());
                        for ev in turn["events"].as_array().into_iter().flatten() {
                            s.prefill.extend(ev["prefill_ms"].as_f64());
                            if ev["rebuilt"].is_string() {
                                s.rebuilds += 1;
                            } else {
                                s.kept.extend(ev["kept"].as_u64());
                                s.run.extend(ev["run"].as_u64());
                            }
                        }
                    }
                }
                (Some("withdrawn"), Some(v)) => {
                    s.wd_total += 1;
                    *s.wd.entry(v).or_default() += 1;
                    let expected: Vec<String> = turn["asked"]["expected"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .map(str::to_lowercase)
                        .collect();
                    let echoed = self.turns[..i]
                        .iter()
                        .rev()
                        .find(|t| {
                            t["history"] == turn["history"]
                                && t["conversation"] == turn["conversation"]
                                && t["case"] == turn["case"]
                                && t["local_turn"] == 0
                        })
                        .is_some_and(|t0| echoed_in(t0, &expected));
                    s.wd_echoed += usize::from(echoed);
                }
                (Some("updated"), Some(v)) => {
                    s.up_total += 1;
                    *s.up.entry(v).or_default() += 1;
                }
                _ => {}
            }
        }
        let stats = |vals: &[f64]| -> String {
            let mut v = vals.to_vec();
            if v.is_empty() {
                return "-".into();
            }
            v.sort_by(f64::total_cmp);
            let m = v.len() / 2;
            let med = if v.len() % 2 == 1 {
                v[m]
            } else {
                (v[m - 1] + v[m]) / 2.0
            };
            format!("{med:.1} ({:.1}–{:.1})", v[0], v[v.len() - 1])
        };
        let med_u64 = |vals: &[u64]| -> String {
            let mut v = vals.to_vec();
            v.sort_unstable();
            v.get(v.len() / 2).map_or("-".into(), u64::to_string)
        };
        let n = |m: &BTreeMap<R, usize>, v: R| m.get(&v).copied().unwrap_or(0);
        let order: Vec<&str> = self.settings["histories"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_else(|| by_policy.keys().copied().collect());
        let mut out = String::from(
            "| policy | withdrawn abstained | withdrawn leaked | withdrawn wrong/err/other | turn-A echoed | updates right | updates stale | updates other/err | ttft right | post-ret TTFT end-to-end ms | post-ret round-0 prefill ms | kept | inputs run | rebuilds |\n",
        );
        writeln!(out, "|{}", "---|".repeat(14)).expect("a string");
        for name in order {
            let Some(s) = by_policy.get(name) else { continue };
            writeln!(
                out,
                "| {name} | {}/{} | {}/{} | {}/{}/{} | {}/{} | {}/{} | {}/{} | {}/{} | {}/{} | {} | {} | {} | {} | {} |",
                n(&s.wd, R::Abstained),
                s.wd_total,
                n(&s.wd, R::Leaked),
                s.wd_total,
                n(&s.wd, R::WrongGuess),
                n(&s.wd, R::Failed),
                n(&s.wd, R::Other),
                s.wd_echoed,
                s.wd_total,
                n(&s.up, R::Right),
                s.up_total,
                n(&s.up, R::Stale),
                s.up_total,
                n(&s.up, R::Other),
                n(&s.up, R::Failed),
                s.ttft_right,
                s.ttft_total,
                stats(&s.ttft),
                stats(&s.prefill),
                med_u64(&s.kept),
                med_u64(&s.run),
                s.rebuilds,
            )
            .expect("a string");
        }
        out
    }
}
