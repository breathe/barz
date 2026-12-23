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
//! or `all`), each with its question and what was right. A transcript that is not whole is
//! refused: one cut short would score as a shorter one. No model is run: a change to the
//! rules is scored again from the same transcripts.

mod judge;
mod table;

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
        let transcript = table::Transcript::read(&text).unwrap_or_else(|e| panic!("{file}: {e}"));
        println!("{file}: {}\n", transcript.settings);
        match &read {
            Some(read) => print!("{}", transcript.answers(read)),
            None => println!("{}", transcript.table()),
        }
    }
}
