//! barz's tokenizer on Qwen4's vocabulary (a byte-level BPE, GPT-2's kind) against Hugging
//! Face's tokenizers library: the same ids and the same decoded text for every test input
//! (nix/testdata/qwen4-tokenizer.nix).
//!
//! Not on aarch64-linux, where the flake has no converter environment to make the reference.
#![cfg(not(all(target_os = "linux", target_arch = "aarch64")))]

use barz_gen::tokenizer::Tokenizer;
use std::path::PathBuf;
use std::sync::LazyLock;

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

fn testdata() -> PathBuf {
    barz_testing::data_path("BARZ_QWEN4_TOKENIZER_TESTDATA")
}

static TOKENIZER: LazyLock<Tokenizer> =
    LazyLock::new(|| Tokenizer::from_hf_json(&std::fs::read(testdata().join("tokenizer.json")).unwrap()).unwrap());

fn lines(name: &str) -> Vec<String> {
    let text = std::fs::read_to_string(testdata().join(name)).unwrap();
    let mut lines: Vec<String> = text.split('\n').map(str::to_owned).collect();
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

#[test]
fn matches_hugging_face_on_every_input() {
    if absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let t = &*TOKENIZER;
    let (inputs, ids, decoded) = (lines("inputs.txt"), lines("ids"), lines("decoded"));
    assert_eq!((ids.len(), decoded.len()), (inputs.len(), inputs.len()));
    let mut wrong = Vec::new();
    for ((input, want_ids), want_text) in inputs.iter().zip(&ids).zip(&decoded) {
        let want: Vec<u32> = want_ids.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let got = t.encode(input);
        if got != want {
            let pieces = |ids: &[u32]| {
                ids.iter()
                    .map(|&i| t.id_to_piece(i).unwrap().to_owned())
                    .collect::<Vec<_>>()
            };
            wrong.push(format!(
                "encode {input:?}\n  want {:?}\n  got  {:?}",
                pieces(&want),
                pieces(&got)
            ));
        }
        let text = t.decode(&want).unwrap();
        if &text != want_text {
            wrong.push(format!("decode of {input:?}\n  want {want_text:?}\n  got  {text:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {} differ:\n{}",
        wrong.len(),
        inputs.len(),
        wrong.iter().take(12).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn knows_qwen4s_turn_and_tool_tokens() {
    if absent("BARZ_QWEN4_TOKENIZER_TESTDATA") {
        return;
    }
    let t = &*TOKENIZER;
    for (token, id) in [
        ("<|endoftext|>", 248044),
        ("<|im_start|>", 248045),
        ("<|im_end|>", 248046),
    ] {
        assert_eq!(t.piece_to_id(token), Some(id), "{token}");
        assert_eq!(t.encode(token), [id], "{token} encodes whole");
    }
    for token in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
        assert_eq!(t.encode(token).len(), 1, "{token} encodes whole");
    }
}
