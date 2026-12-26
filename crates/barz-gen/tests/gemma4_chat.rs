//! barz's Gemma 4 renderer against Gemma 4's own chat template, through transformers'
//! apply_chat_template (nix/testdata/gemma4-chat.nix): the same text for every case.
//!
//! Not on aarch64-linux, where the flake has no transformers to make the reference.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

mod chat_cases;

use barz_gen::models::gemma4;
use barz_testing::absent;
use serde_json::Value;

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

#[test]
fn renders_every_12b_case_and_tokens_as_gemma4_12bs_template_does() {
    use barz_gen::models::gemma4::RenderOptions;
    use barz_gen::tokenizer::Tokenizer;
    if absent("BARZ_GEMMA4_12B_CHAT_TESTDATA") {
        return;
    }
    let dir = barz_testing::data_path("BARZ_GEMMA4_12B_CHAT_TESTDATA");
    let options = RenderOptions::from_dir(&dir).unwrap();
    assert!(
        options.close_empty_thought,
        "12B chat_template.jinja must set close_empty_thought = true"
    );
    let tokenizer = Tokenizer::from_hf_json(&std::fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
    let read = |name| -> Value { serde_json::from_str(&std::fs::read_to_string(dir.join(name)).unwrap()).unwrap() };
    let (cases, expected) = (read("cases.json"), read("expected.json"));
    let (cases, expected) = (cases.as_array().unwrap(), expected.as_array().unwrap());
    assert_eq!(cases.len(), expected.len());
    assert!(
        cases.len() >= 23,
        "expected base + 12B extra cases, got {}",
        cases.len()
    );
    let mut wrong_text = Vec::new();
    let mut wrong_ids = Vec::new();
    for (case, want) in cases.iter().zip(expected) {
        let name = case["name"].as_str().unwrap();
        let conversation = chat_cases::conversation(case);
        let got_text = gemma4::render_with_options(&conversation, options).unwrap();
        let want_text = want["text"].as_str().unwrap();
        if got_text != want_text {
            wrong_text.push(format!("{name}:\n  want {want_text:?}\n  got  {got_text:?}"));
        }
        // Check token-for-token agreement against transformers' apply_chat_template(tokenize=True).
        // Note: cases whose user/assistant content intentionally contains raw control-token syntax
        // (such as `"thinking in content is cut out"`) are already stripped by render; plain-span
        // tokenization matches transformers on every clean conversation.
        let got_ids = gemma4::prompt_with_options(&conversation, &tokenizer, options).unwrap();
        let want_ids: Vec<u32> = want["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        if got_ids != want_ids {
            wrong_ids.push(format!(
                "{name}:\n  want {} ids: {want_ids:?}\n  got  {} ids: {got_ids:?}",
                want_ids.len(),
                got_ids.len()
            ));
        }
    }
    assert!(
        wrong_text.is_empty(),
        "{} of {} text cases differ:\n{}",
        wrong_text.len(),
        cases.len(),
        wrong_text.join("\n")
    );
    assert!(
        wrong_ids.is_empty(),
        "{} of {} token-id cases differ:\n{}",
        wrong_ids.len(),
        cases.len(),
        wrong_ids.join("\n")
    );
}
