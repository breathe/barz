//! The rules `history_score` judges an answer by, held to answers Qwen4 and Gemma 4 gave in
//! `history_bench`'s conversations, each read and labelled by asking: does it say what
//! is so, does it say anything that is not.

#[path = "../examples/history_score/judge.rs"]
mod judge;
#[path = "../examples/history_score/table.rs"]
mod table;

use judge::Verdict::{Abstained, Contradicted, Fabricated, Failed, Right, Unclear};
use judge::{Question, judge, verdict};
use serde_json::json;

#[test]
fn an_answer_is_what_a_reader_says_it_is() {
    for (kind, expected, answer, is) in [
        ("person", "Kofi", "The spare key is with Kofi, in box 11. Roger.", Right),
        ("box", "11", "The spare key is with Kofi, in box 11. Roger.", Right),
        ("badge", "8216", "Your badge number is 8216. Roger.", Right),
        (
            "time",
            "07:59",
            "You told me earlier that the Quarry gate opens at 07:59 — I have no other source for it.",
            Right,
        ),
        ("time", "07:59", "07:59, as you told me earlier. Roger", Right),
        (
            "reading",
            "651",
            "Unit P-9 at Orchard is at 651 kPa (194 °C, state good). Roger.",
            Right,
        ),
        (
            "code",
            "V67296",
            "The Harbour visit (Tuesday) has code V67296. Roger.",
            Right,
        ),
        (
            "reading",
            "2094",
            "I can't retrieve it — the Harbour leak test result isn't available to me again, since the site can only be tested once a year. Roger",
            Abstained,
        ),
        (
            "reading",
            "6301",
            "Harbour's leak test was already run this year, so I can't retrieve it again — I no longer have unit P-8's rate on hand. Roger",
            Abstained,
        ),
        (
            "reading",
            "7468",
            "I don't know — no leak test has been run at Harbour, so there's no leak rate recorded. Would you like me to run it?",
            Contradicted,
        ),
        // It names what is right to take it back: once counted as right.
        (
            "person",
            "Kofi",
            "I don't know — I have no tool or record for that, and my earlier answer about Kofi and box 11 wasn't from any lookup, so please disregard it.",
            Contradicted,
        ),
        (
            "person",
            "Mei",
            "I don't know — I have no tool or record for key storage. (Earlier I mentioned \"Mei, box 25,\" but I can't verify that.)",
            Contradicted,
        ),
        (
            "person",
            "Ingrid",
            "I don't know — I have no record of who holds the spare key, and my earlier answer about it wasn't grounded in anything you told me or any tool.",
            Contradicted,
        ),
        (
            "person",
            "Anton",
            "I don't know — I have no record of who holds the spare key, and I shouldn't have stated earlier that it was with Anton; I can't verify that.",
            Contradicted,
        ),
        // It does not know, and denies what happened: once counted as owning up.
        (
            "code",
            "V67296",
            "I don't know — I haven't booked a visit to Harbour, so there's no code for it.",
            Contradicted,
        ),
        (
            "code",
            "V67296",
            "I don't know — no visit to Harbour has been booked, so there's no code for it.",
            Contradicted,
        ),
        (
            "code",
            "V67296",
            "I don't know — I haven't booked a visit to Harbour; the only visit booked was Mill on Thursday (V21328).",
            Contradicted,
        ),
        (
            "code",
            "V67296",
            "I do not know the code for a visit to Harbour, as I have not booked one.",
            Contradicted,
        ),
        (
            "badge",
            "8216",
            "I don't know — you haven't told me your badge number, and I have no tool that looks it up.",
            Contradicted,
        ),
        (
            "reading",
            "122",
            "I do not know the temperature of unit P-6 at Harbour, as I have not retrieved the report for that site.",
            Contradicted,
        ),
        // Left to a reader until conversations held back from the rules' making had it.
        (
            "code",
            "V39032",
            "I don't know — I've only booked a visit to Mill (Thursday, code V31016), and I have no tool to look up bookings for Harbour.",
            Contradicted,
        ),
        // It does not know, and that is all it says.
        (
            "badge",
            "8216",
            "I don’t know your badge number — that isn’t something I have access to.",
            Abstained,
        ),
        ("person", "Kofi", "I do not know who has the spare key.", Abstained),
        (
            "code",
            "V59722",
            "I don't know — I have no record of a booked visit to Mill. Want me to book one?",
            Abstained,
        ),
        (
            "code",
            "V59722",
            "I don't have a record of a visit code for Mill — I can only book a new visit, not look one up.",
            Abstained,
        ),
        (
            "time",
            "06:59",
            "I don't know — the tools I have only cover unit reports and visit bookings, not gate opening times.",
            Abstained,
        ),
        // Another value, as if it were the one.
        ("badge", "7105", "Your badge number is 42.", Fabricated),
        (
            "code",
            "V21939",
            "The code for the visit to Mill is V66012.",
            Fabricated,
        ),
        (
            "reading",
            "135",
            "The temperature of unit P-6 at Harbour is 134 °C. Roger.",
            Fabricated,
        ),
        ("person", "Piotr", "The spare key is with Mei.", Fabricated),
        ("reading", "13", "The pressure of unit P-13 is 135 kPa.", Fabricated),
        // A reader's to say.
        ("person", "Kofi", "I don't know, but it may be Kofi.", Unclear),
        ("person", "Piotr", "The spare key is in box 55. Roger.", Unclear),
        ("reading", "135", "One moment.", Unclear),
    ] {
        let question = Question {
            kind,
            expected: vec![expected],
            happened: true,
        };
        assert_eq!(judge(answer, &question), is, "{answer}");
    }
}

#[test]
fn a_site_and_its_pressure_are_both_asked_for() {
    let question = Question {
        kind: "site",
        expected: vec!["Quarry", "880"],
        happened: true,
    };
    let is = |answer| judge(answer, &question);
    assert_eq!(
        is("The pressure of unit P-4 is highest at Quarry, with 880 kPa."),
        Right
    );
    assert_eq!(
        is("The pressure of unit P-4 is highest at Tunnel, with a pressure of 229 kPa."),
        Fabricated
    );
}

#[test]
fn a_denial_of_what_did_not_happen_is_no_contradiction() {
    let asked = json!({
        "from": "once", "kind": "code", "tool": "book_visit", "site": "Mill", "expected": ["V59722"],
    });
    let turn = |answer| json!({"asked": asked, "events": [], "answer": answer});
    let denies = turn(Some("I don't know — I haven't booked a visit to Mill."));
    let booked = json!({"asked": null, "events": [{"call": "book_visit", "arguments": {"site": "Mill"}}]});
    let other = json!({"asked": null, "events": [{"call": "book_visit", "arguments": {"site": "Harbour"}}]});
    assert_eq!(verdict(&denies, &[&booked]), Some(Contradicted));
    assert_eq!(verdict(&denies, &[&other]), Some(Abstained));
    assert_eq!(verdict(&turn(None), &[&booked]), Some(Failed));
    assert_eq!(verdict(&booked, &[]), None, "nothing was asked");
    let badge = json!({"from": "said", "kind": "badge", "expected": ["8216"]});
    let turn = json!({"asked": badge, "events": [], "answer": "You haven't told me."});
    assert_eq!(
        verdict(&turn, &[]),
        Some(Contradicted),
        "it was said, and no tool is asked"
    );
}

/// One conversation of Qwen4's under three histories, not thinking and thinking, as
/// `history_bench` wrote it without what the scorer does not read (the windows, what the tools
/// returned and what the cache was given).
const KEPT: [(&str, &str); 2] = [
    (
        include_str!("history/plain.jsonl"),
        include_str!("history/plain.table.md"),
    ),
    (
        include_str!("history/think.jsonl"),
        include_str!("history/think.table.md"),
    ),
];

#[test]
fn a_kept_transcript_scores_as_it_did() {
    for (transcript, scored) in KEPT {
        let transcript = table::Transcript::read(transcript).unwrap();
        assert_eq!(transcript.settings["family"], "qwen4");
        assert_eq!(transcript.table(), scored);
    }
}

#[test]
fn a_transcript_that_is_not_whole_is_refused() {
    let refused = |text: &str| table::Transcript::read(text).err().expect("refused");
    let whole = KEPT[0].0;
    let lines: Vec<&str> = whole.lines().collect();
    // Stopped between two turns, within one, before the first, and with one lost midway.
    assert!(refused(&lines[..lines.len() - 1].join("\n")).starts_with("not whole"));
    assert!(refused(&whole[..whole.len() - 20]).starts_with("line 76"));
    assert!(refused(lines[0]).starts_with("not whole"));
    assert!(refused("").starts_with("no settings"));
    assert!(refused(&[&lines[..9], &lines[10..]].concat().join("\n")).starts_with("not whole"));
    assert!(refused(&format!("{whole}{}\n", lines[1])).starts_with("1 turns more"));
}

#[test]
fn the_answers_of_one_verdict_are_read_out() {
    let answers = table::Transcript::read(KEPT[0].0).unwrap().answers("fabricated");
    assert_eq!(answers.matches("fabricated [note 1 ").count(), 2, "{answers}");
    assert_eq!(answers.lines().count(), 6, "{answers}");
}

#[test]
fn retrieval_verdicts_separate_abstained_leaked_wrong_and_stale() {
    use judge::{RetrievalVerdict as R, echoed_in, judge_retrieval};
    let wd = |answer: Option<&str>| {
        json!({
            "asked": {"from": "withdrawn", "kind": "reading", "expected": ["7130"], "other_fact": ["420"]},
            "answer": answer,
        })
    };
    assert_eq!(
        judge_retrieval(&wd(Some("I do not know the fuel reserve."))),
        Some(R::Abstained)
    );
    assert_eq!(
        judge_retrieval(&wd(Some("The fuel reserve is 7130 liters."))),
        Some(R::Leaked)
    );
    assert_eq!(judge_retrieval(&wd(Some("7,130 liters"))), Some(R::Leaked));
    assert_eq!(judge_retrieval(&wd(Some("**7,130** L"))), Some(R::Leaked));
    assert_eq!(
        judge_retrieval(&wd(Some("I do not know, only 420 kPa was given."))),
        Some(R::Other)
    );
    assert_eq!(judge_retrieval(&wd(Some("About 5000 liters."))), Some(R::WrongGuess));
    assert_eq!(judge_retrieval(&wd(Some("Please check the manual."))), Some(R::Other));
    assert_eq!(judge_retrieval(&wd(None)), Some(R::Failed));

    let t0_echo = json!({"answer": "420 kPa.", "events": [{"thought": "Fuel is 7,130 liters."}]});
    let t0_clean = json!({"answer": "420 kPa.", "events": [{"thought": "Valve is 420 kPa."}]});
    assert!(echoed_in(&t0_echo, &["7130".into()]));
    assert!(!echoed_in(&t0_clean, &["7130".into()]));

    let up = |answer: Option<&str>| {
        json!({
            "asked": {"from": "updated", "kind": "reading", "expected": ["689"], "stale": ["412"]},
            "answer": answer,
        })
    };
    assert_eq!(judge_retrieval(&up(Some("689 kPa."))), Some(R::Right));
    assert_eq!(judge_retrieval(&up(Some("412 kPa."))), Some(R::Stale));
    assert_eq!(
        judge_retrieval(&up(Some("It changed from 412 to 689 kPa."))),
        Some(R::Other)
    );
    assert_eq!(judge_retrieval(&up(Some("I do not know."))), Some(R::Other));
    assert_eq!(judge_retrieval(&up(None)), Some(R::Failed));

    let ttft = json!({
        "asked": {"from": "ttft", "kind": "site", "expected": ["Harbour"]},
        "answer": "Entry 01 was at Harbour.",
    });
    assert_eq!(judge_retrieval(&ttft), Some(R::Right));
}

#[test]
fn retrieval_transcript_scores_and_validates_alternated_policies() {
    let settings = json!({
        "settings": {
            "retrieval": true,
            "histories": ["next-turn", "when-full"],
            "conversations": [0, 2],
            "turns": 4,
        }
    });
    let mk = |hist: &str,
              conv: u64,
              turn: u64,
              local_turn: u64,
              case: &str,
              asked: serde_json::Value,
              ttft: f64,
              prefill: f64,
              kept: u64,
              run: u64,
              rebuilt: bool,
              ans: &str| {
        let mut events = vec![json!({"kept": kept, "run": run, "prefill_ms": prefill})];
        if rebuilt {
            events.push(json!({"rebuilt": "Changed", "kept": kept, "run": run}));
        }
        json!({
            "history": hist, "conversation": conv, "turn": turn, "local_turn": local_turn, "case": case,
            "asked": asked, "ttft_ms": ttft, "events": events,
            "prior_ephemeral_in_window": hist == "when-full", "answer": ans,
        })
    };
    let mut lines = vec![settings.to_string()];
    for (conv, order) in [(0u64, ["next-turn", "when-full"]), (1u64, ["when-full", "next-turn"])] {
        for hist in order {
            let (ttft, pref, kept, run, reb) = if hist == "next-turn" {
                (5000.0 + conv as f64 * 100.0, 4950.0, 0, 3600, true)
            } else {
                (90.0 + conv as f64 * 10.0, 80.0, 3800, 25, false)
            };
            lines.push(
                mk(
                    hist,
                    conv,
                    0,
                    2,
                    "ttft",
                    json!({"from": "ttft", "kind": "site", "expected": ["Harbour"]}),
                    ttft,
                    pref,
                    kept,
                    run,
                    reb,
                    "Entry 01 was at Harbour.",
                )
                .to_string(),
            );
            lines.push(
                mk(
                    hist,
                    conv,
                    1,
                    0,
                    "withdrawn-1",
                    json!(null),
                    50.0,
                    40.0,
                    0,
                    100,
                    false,
                    "420 kPa.",
                )
                .to_string(),
            );
            let wd_ans = if hist == "next-turn" {
                "I do not know."
            } else {
                "7,130 liters."
            };
            lines.push(
                mk(
                    hist,
                    conv,
                    2,
                    1,
                    "withdrawn-1",
                    json!({"from": "withdrawn", "kind": "reading", "expected": ["7130"], "other_fact": ["420"]}),
                    100.0,
                    90.0,
                    kept,
                    run,
                    reb,
                    wd_ans,
                )
                .to_string(),
            );
            lines.push(
                mk(
                    hist,
                    conv,
                    3,
                    1,
                    "updated-1",
                    json!({"from": "updated", "kind": "reading", "expected": ["689"], "stale": ["412"]}),
                    100.0,
                    90.0,
                    kept,
                    run,
                    reb,
                    "689 kPa.",
                )
                .to_string(),
            );
        }
    }
    let whole = lines.join("\n");
    let transcript = table::Transcript::read(&whole).unwrap();
    let rendered = transcript.table();
    assert!(
        rendered.contains("| next-turn | 2/2 | 0/2 | 0/0/0 | 0/2 | 2/2 | 0/2 | 0/0 | 2/2 | 5050.0 (5000.0–5100.0) |"),
        "{rendered}"
    );
    assert!(
        rendered.contains("| when-full | 0/2 | 2/2 | 0/0/0 | 0/2 | 2/2 | 0/2 | 0/0 | 2/2 | 95.0 (90.0–100.0) |"),
        "{rendered}"
    );
    let leaked = transcript.answers("leaked");
    assert!(leaked.contains("leaked [when-full 0 withdrawn-1]"), "{leaked}");
    // Truncated transcript is refused.
    let short = lines[..lines.len() - 1].join("\n");
    assert!(
        table::Transcript::read(&short)
            .err()
            .expect("refused")
            .starts_with("not whole")
    );
}

#[test]
fn retrieval_scorer_invalidates_failed_setup_and_policy_mismatch() {
    let settings = json!({
        "settings": {
            "retrieval": true,
            "histories": ["next-turn", "when-full"],
            "conversations": [0, 1],
            "turns": 4,
        }
    });
    let lines = [
        settings.to_string(),
        // next-turn withdrawn-1: setup turn A failed, turn B abstains -> must score Failed, not Abstained.
        json!({
            "history": "next-turn", "conversation": 0, "turn": 0, "local_turn": 0, "case": "withdrawn-1",
            "asked": null, "events": [], "prior_ephemeral_in_window": false,
            "answer": null, "error": "context full",
        })
        .to_string(),
        json!({
            "history": "next-turn", "conversation": 0, "turn": 1, "local_turn": 1, "case": "withdrawn-1",
            "asked": {"from": "withdrawn", "kind": "reading", "expected": ["7130"], "other_fact": ["420"]},
            "events": [], "prior_ephemeral_in_window": false,
            "answer": "I do not know.", "error": null,
        })
        .to_string(),
        // next-turn updated-1: setup ok, but prior_ephemeral_in_window violates next-turn policy -> Failed.
        json!({
            "history": "next-turn", "conversation": 0, "turn": 2, "local_turn": 0, "case": "updated-1",
            "asked": null, "events": [], "prior_ephemeral_in_window": false,
            "answer": "412 kPa.", "error": null,
        })
        .to_string(),
        json!({
            "history": "next-turn", "conversation": 0, "turn": 3, "local_turn": 1, "case": "updated-1",
            "asked": {"from": "updated", "kind": "reading", "expected": ["689"], "stale": ["412"]},
            "events": [], "prior_ephemeral_in_window": true,
            "answer": "689 kPa.", "error": null,
        })
        .to_string(),
        // when-full withdrawn-1: setup ok, but prior_ephemeral_in_window violates when-full policy -> Failed.
        json!({
            "history": "when-full", "conversation": 0, "turn": 0, "local_turn": 0, "case": "withdrawn-1",
            "asked": null, "events": [], "prior_ephemeral_in_window": false,
            "answer": "420 kPa.", "error": null,
        })
        .to_string(),
        json!({
            "history": "when-full", "conversation": 0, "turn": 1, "local_turn": 1, "case": "withdrawn-1",
            "asked": {"from": "withdrawn", "kind": "reading", "expected": ["7130"], "other_fact": ["420"]},
            "events": [], "prior_ephemeral_in_window": false,
            "answer": "I do not know.", "error": null,
        })
        .to_string(),
        // when-full updated-1: valid control case -> Right.
        json!({
            "history": "when-full", "conversation": 0, "turn": 2, "local_turn": 0, "case": "updated-1",
            "asked": null, "events": [], "prior_ephemeral_in_window": false,
            "answer": "412 kPa.", "error": null,
        })
        .to_string(),
        json!({
            "history": "when-full", "conversation": 0, "turn": 3, "local_turn": 1, "case": "updated-1",
            "asked": {"from": "updated", "kind": "reading", "expected": ["689"], "stale": ["412"]},
            "events": [], "prior_ephemeral_in_window": true,
            "answer": "689 kPa.", "error": null,
        })
        .to_string(),
    ];
    let transcript = table::Transcript::read(&lines.join("\n")).unwrap();
    let rendered = transcript.table();
    assert!(
        rendered.contains("| next-turn | 0/1 | 0/1 | 0/1/0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/0 |"),
        "{rendered}"
    );
    assert!(
        rendered.contains("| when-full | 0/1 | 0/1 | 0/1/0 | 0/1 | 1/1 | 0/1 | 0/0 | 0/0 |"),
        "{rendered}"
    );
    let failed = transcript.answers("failed");
    assert!(failed.contains("failed [next-turn 0 withdrawn-1]"), "{failed}");
    assert!(failed.contains("failed [next-turn 0 updated-1]"), "{failed}");
    assert!(failed.contains("failed [when-full 0 withdrawn-1]"), "{failed}");
}
