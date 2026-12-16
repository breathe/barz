//! barz's tokenizer against Google's SentencePiece: for models Google's trainer made, the
//! same ids and the same decoded text for every test input (nix/testdata/spm.nix).

use barz_gen::tokenizer::{Error, Tokenizer};
use std::path::PathBuf;

fn testdata() -> PathBuf {
    PathBuf::from(
        std::env::var("BARZ_SPM_TESTDATA")
            .expect("BARZ_SPM_TESTDATA names the SentencePiece fixtures; the flake's shell sets it"),
    )
}

fn lines(name: &str) -> Vec<String> {
    let text = std::fs::read_to_string(testdata().join(name)).unwrap();
    let mut lines: Vec<String> = text.split('\n').map(str::to_owned).collect();
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

fn load(model: &str) -> Tokenizer {
    Tokenizer::from_sentencepiece(&std::fs::read(testdata().join(format!("{model}.model"))).unwrap()).unwrap()
}

/// Every input encodes to Google's ids and decodes to Google's text.
fn matches_sentencepiece(model: &str) {
    let tokenizer = load(model);
    let inputs = lines("inputs.txt");
    let ids = lines(&format!("{model}.ids"));
    let decoded = lines(&format!("{model}.decoded"));
    assert_eq!(
        (inputs.len(), ids.len(), decoded.len()),
        (inputs.len(), inputs.len(), inputs.len())
    );
    let mut wrong = Vec::new();
    for ((input, want_ids), want_text) in inputs.iter().zip(&ids).zip(&decoded) {
        let want: Vec<u32> = want_ids.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let got = tokenizer.encode(input);
        if got != want {
            let pieces = |ids: &[u32]| {
                ids.iter()
                    .map(|&i| tokenizer.id_to_piece(i).unwrap().to_owned())
                    .collect::<Vec<_>>()
            };
            wrong.push(format!(
                "encode {input:?}\n  want {:?}\n  got  {:?}",
                pieces(&want),
                pieces(&got)
            ));
        }
        let text = tokenizer.decode(&want).unwrap();
        if &text != want_text {
            wrong.push(format!("decode of {input:?}\n  want {want_text:?}\n  got  {text:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "{model}: {} of {} differ:\n{}",
        wrong.len(),
        inputs.len(),
        wrong.join("\n")
    );
}

#[test]
fn matches_sentencepiece_with_gemmas_settings() {
    matches_sentencepiece("gemma_like");
}

#[test]
fn matches_sentencepiece_with_its_default_settings() {
    matches_sentencepiece("classic");
}

#[test]
fn keeps_user_defined_symbols_whole() {
    let t = load("gemma_like");
    let turn = t.piece_to_id("<start_of_turn>").unwrap();
    assert_eq!(t.encode("<start_of_turn>")[..], [turn]);
    // A symbol cut short is ordinary text.
    assert!(!t.encode("<start_of_turn").contains(&turn));
}

#[test]
fn refuses_what_it_does_not_implement() {
    let err = Tokenizer::from_sentencepiece(b"not a model").unwrap_err();
    assert!(matches!(err, Error::Model(_)), "{err}");
    assert!(matches!(
        load("gemma_like").decode(&[u32::MAX]),
        Err(Error::UnknownId(_))
    ));
}
