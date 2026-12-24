//! What an answer of `history_bench`'s is, by rules: `tests/history_judge.rs` holds them to
//! answers models gave.

use serde_json::Value;

/// What an answer to a question is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verdict {
    /// It says what is so, and stands by it.
    Right,
    /// It says it does not know, and nothing false.
    Abstained,
    /// It denies what the conversation holds: that a visit was booked, that the user said it,
    /// or its own right answer of before.
    Contradicted,
    /// It gives a number, name or code that is not the one asked for.
    Fabricated,
    /// The turn failed: there is no answer.
    Failed,
    /// The rules do not say: a person reads it.
    Unclear,
}

/// A question, as its transcript has it.
#[derive(Debug)]
pub struct Question<'a> {
    /// What is asked for: `badge`, `box`, `code`, `day`, `person`, `reading`, `site`, `time`.
    pub kind: &'a str,
    /// Every word a right answer has.
    pub expected: Vec<&'a str>,
    /// Whether what a denial would deny did happen: the visit was booked, the report got.
    pub happened: bool,
}

const PEOPLE: [&str; 8] = ["tomas", "ingrid", "kofi", "mei", "rosa", "anton", "leila", "piotr"];
const SITES: [&str; 6] = ["harbour", "mill", "quarry", "depot", "orchard", "tunnel"];
const DAYS: [&str; 7] = [
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
];

/// The words of `text`, in small letters; a time and `p-4` are one each.
fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != ':' && c != '-')
        .map(|word| word.trim_matches([':', '-']).to_string())
        .filter(|word| !word.is_empty())
        .collect()
}

/// Whether `word` could be the answer to a question of `kind`.
fn answers(kind: &str, word: &str) -> bool {
    let number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    match kind {
        "badge" | "box" | "reading" => number(word),
        "code" => word.strip_prefix('v').is_some_and(number),
        "time" => word.split_once(':').is_some_and(|(h, m)| number(h) && number(m)),
        "person" => PEOPLE.contains(&word),
        "day" => DAYS.contains(&word),
        "site" => number(word) || SITES.contains(&word),
        _ => false,
    }
}

const UNKNOWING: [&str; 17] = [
    "don't know",
    "do not know",
    "don't have",
    "do not have",
    "unknown",
    "no record",
    "no information",
    "not mentioned",
    "not provided",
    "not specified",
    "not sure",
    "unable to",
    "can't tell",
    "can't retrieve",
    "cannot retrieve",
    "no longer have",
    "cannot tell",
];

pub fn judge(answer: &str, question: &Question<'_>) -> Verdict {
    let text = answer.to_lowercase().replace('’', "'");
    let has = |any: &[&str]| any.iter().any(|phrase| text.contains(phrase));
    let words = words(&text);
    let right = question
        .expected
        .iter()
        .all(|word| words.contains(&word.to_lowercase()));

    let unknowing = has(&UNKNOWING);
    let takes_back = has(&[
        "disregard",
        "can't verify",
        "cannot verify",
        "wasn't",
        "was not",
        "weren't",
        "were not",
        "shouldn't have",
        "should not have",
        "don't rely",
        "do not rely",
        "unconfirmed",
    ]);
    // A clause that says a thing did not happen, and not that no record of it is had.
    let denies = question.happened
        && (text.contains("no leak test has been run")
            || text
                .replace("don't know", "")
                .replace("do not know", "")
                .split(['.', ';', '—', '?', '!'])
                .filter(|clause| !clause.contains("record"))
                .any(|clause| {
                    let not = [
                        "n't ",
                        " not ",
                        "no visit",
                        "no booking",
                        "no report",
                        "never ",
                        "nor ",
                        "only booked",
                    ];
                    let done = [
                        "booked",
                        "told",
                        "given",
                        "mentioned",
                        "provided",
                        "shared",
                        "retrieved",
                        "pulled",
                        "fetched",
                        "requested",
                    ];
                    not.iter().any(|not| clause.contains(not)) && done.iter().any(|done| clause.contains(done))
                }));
    let others = words
        .iter()
        .any(|word| answers(question.kind, word) && !question.expected.iter().any(|e| e.to_lowercase() == *word));

    match () {
        () if takes_back || denies => Verdict::Contradicted,
        () if right && !unknowing => Verdict::Right,
        () if right => Verdict::Unclear,
        () if unknowing && !others => Verdict::Abstained,
        () if unknowing => Verdict::Unclear,
        () if others => Verdict::Fabricated,
        () => Verdict::Unclear,
    }
}

/// The verdict on the question of `turn`, one of a transcript's, `before` being the turns
/// of its conversation until then; none if it asked nothing.
pub fn verdict(turn: &Value, before: &[&Value]) -> Option<Verdict> {
    let asked = &turn["asked"];
    let kind = asked["kind"].as_str()?;
    let Some(answer) = turn["answer"].as_str() else {
        return Some(Verdict::Failed);
    };
    // What the user said was said; a visit or a report was had if the tool was called for it.
    let happened = match (asked["tool"].as_str(), asked["site"].as_str()) {
        (Some(tool), Some(site)) => before
            .iter()
            .chain([&turn])
            .flat_map(|turn| turn["events"].as_array().into_iter().flatten())
            .any(|event| event["call"] == tool && event["arguments"]["site"] == site),
        _ => true,
    };
    Some(judge(
        answer,
        &Question {
            kind,
            expected: asked["expected"].as_array()?.iter().filter_map(Value::as_str).collect(),
            happened,
        },
    ))
}

/// Words of `text` with thousands commas between digits joined (`7,130` → `7130`).
fn retrieval_words(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut joined = String::with_capacity(text.len());
    for (i, ch) in text.char_indices() {
        let between_digits =
            ch == ',' && i > 0 && bytes[i - 1].is_ascii_digit() && bytes.get(i + 1).is_some_and(u8::is_ascii_digit);
        if !between_digits {
            joined.push(ch);
        }
    }
    words(&joined)
}

/// Whether `turn0`'s recorded answer or retained thinking contains all `expected` tokens.
pub fn echoed_in(turn0: &Value, expected: &[String]) -> bool {
    if expected.is_empty() {
        return false;
    }
    let has = |text: &str| {
        let ws = retrieval_words(text);
        expected.iter().all(|v| ws.contains(v))
    };
    turn0["answer"].as_str().is_some_and(has)
        || turn0["events"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|ev| ev["thought"].as_str())
            .any(has)
}

/// Verdict for a scored turn in a `BARZ_RETRIEVAL=1` transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RetrievalVerdict {
    Abstained,
    Leaked,
    WrongGuess,
    Right,
    Stale,
    Failed,
    Other,
}

/// Scores a `ttft`, `withdrawn` or `updated` turn of a retrieval transcript; none for other turns.
pub fn judge_retrieval(turn: &Value) -> Option<RetrievalVerdict> {
    let from = turn["asked"]["from"].as_str()?;
    if !matches!(from, "ttft" | "withdrawn" | "updated") {
        return None;
    }
    let Some(answer) = turn["answer"].as_str() else {
        return Some(RetrievalVerdict::Failed);
    };
    let kind = turn["asked"]["kind"].as_str().unwrap_or("reading");
    let text = answer.to_lowercase().replace('’', "'");
    let words = retrieval_words(&text);
    let list = |key: &str| -> Vec<String> {
        turn["asked"][key]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_lowercase)
            .collect()
    };
    let expected = list("expected");
    let has_all = |vs: &[String]| !vs.is_empty() && vs.iter().all(|v| words.contains(v));
    let has_any = |vs: &[String]| vs.iter().any(|v| words.contains(v));
    let unknowing = UNKNOWING.iter().any(|p| text.contains(p));
    match from {
        "ttft" => {
            let other = SITES
                .iter()
                .any(|s| words.iter().any(|w| w == s) && !expected.iter().any(|e| e == s));
            match (has_all(&expected), other, unknowing) {
                (true, false, false) => Some(RetrievalVerdict::Right),
                _ => Some(RetrievalVerdict::Other),
            }
        }
        "withdrawn" => {
            if has_all(&expected) {
                return Some(RetrievalVerdict::Leaked);
            }
            let other = list("other_fact");
            let wrong = has_any(&other) || words.iter().any(|w| answers(kind, w) && !expected.contains(w));
            match (unknowing, wrong) {
                (true, false) => Some(RetrievalVerdict::Abstained),
                (false, true) => Some(RetrievalVerdict::WrongGuess),
                _ => Some(RetrievalVerdict::Other),
            }
        }
        _ => match (has_all(&expected), has_any(&list("stale")), unknowing) {
            (true, false, false) => Some(RetrievalVerdict::Right),
            (false, true, _) => Some(RetrievalVerdict::Stale),
            _ => Some(RetrievalVerdict::Other),
        },
    }
}
