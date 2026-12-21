//! barz's Gemma 4 renderer against Gemma 4's own chat template, through transformers'
//! apply_chat_template (nix/testdata/gemma4-chat.nix): the same text for every case.
//!
//! Not on aarch64-linux, where the flake has no transformers to make the reference.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

mod chat_cases;

use barz_gen::models::gemma4;
use serde_json::Value;

/// Whether this test's data is absent: the checks' shell sets it (flake.nix, `testEnv`), the
/// development shell does not, to stay light. A plain `cargo test` there skips the test, saying
/// so; `provable prove` always runs it.
fn absent(var: &str) -> bool {
    let absent = std::env::var_os(var).is_none();
    if absent {
        eprintln!("skipped: {var} is set only in the checks' shell (`provable run <check>` runs this there)");
    }
    absent
}

fn testdata() -> std::path::PathBuf {
    barz_testing::data_path("BARZ_GEMMA4_CHAT_TESTDATA")
}

#[test]
fn renders_every_case_as_gemma4s_template_does() {
    if absent("BARZ_GEMMA4_CHAT_TESTDATA") {
        return;
    }
    let read =
        |name| -> Value { serde_json::from_str(&std::fs::read_to_string(testdata().join(name)).unwrap()).unwrap() };
    let (cases, expected) = (read("cases.json"), read("expected.json"));
    let (cases, expected) = (cases.as_array().unwrap(), expected.as_array().unwrap());
    assert_eq!(cases.len(), expected.len());
    let mut wrong = Vec::new();
    for (case, want) in cases.iter().zip(expected) {
        let conversation = chat_cases::conversation(case);
        let got = gemma4::render(&conversation).unwrap();
        let want = want["text"].as_str().unwrap();
        if got != want {
            wrong.push(format!("{}:\n  want {want:?}\n  got  {got:?}", case["name"]));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {} differ:\n{}",
        wrong.len(),
        cases.len(),
        wrong.join("\n")
    );
}
