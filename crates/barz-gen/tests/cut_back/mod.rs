//! A cache cut back and gone on from, against one that never held more: whatever was past the
//! cut must leave no trace.

use barz_gen::causal_lm::{CausalLm, Choice};
use barz_gen::constraint::Allowed;
use barz_gen::sampler::Sampler;
use barz_gen::tokenizer::Tokenizer;

/// Fills `lm` past Gemma 4's sliding window (512 positions), cuts it back to one point after
/// another, from the first token to the last but one, and goes on with other words. Each next
/// token's distribution is to be the same, to the bit, whatever stood past the cut: two texts
/// of one length, alike up to there. And it is to be that of a cache given only what was kept,
/// but for the rounding of what was kept, run there in a shorter piece: a KL of `most`.
pub fn assert_cut_back_leaves_no_trace(lm: &mut dyn CausalLm, tokenizer: &Tokenizer, most: f64) {
    const LONG: usize = 900;
    let long = |sentence: &dyn Fn(usize) -> String| -> Vec<u32> {
        let text: String = (0..80).map(sentence).collect();
        let tokens: Vec<u32> = std::iter::once(2).chain(tokenizer.encode(&text)).take(LONG).collect();
        assert_eq!(tokens.len(), LONG, "the text is too short");
        tokens
    };
    let crates = long(&|n| {
        format!(
            "Crate {} holds {} brass valves for pump {}. ",
            n * 7 + 3,
            n * n + 11,
            90 - n
        )
    });
    let birds = long(&|n| {
        format!(
            "On day {n} we counted {} grey herons by the {} lakes. ",
            500 - n,
            n * 3 + 2
        )
    });
    let on =
        tokenizer.encode("Meanwhile the harbour master wrote to her sister that the ferry had come in late again, and");
    let (given, decoded) = on.split_at(on.len() / 2);

    let greedy = Choice {
        sampler: &Sampler::Greedy,
        draw: 0.0,
        allowed: Allowed::Any,
    };
    let go_on = |lm: &mut dyn CausalLm, first: u32| -> Vec<Vec<f32>> {
        let mut told = vec![lm.decode(first).unwrap().to_vec()];
        lm.prefill(given).unwrap();
        told.extend(decoded.iter().map(|&t| lm.decode(t).unwrap().to_vec()));
        told
    };
    let (mut worst, mut traces) = (0f64, Vec::new());
    for cut in [1, 40, 265, 511, 513, 700, LONG - 1] {
        // The words gone on with begin by the token chosen just before the cut: one a runtime
        // that ran ahead has the logits of, after what is cut off.
        let mut first = None;
        let mut after = |rest: &[u32]| {
            let text = [&crates[..cut], rest].concat();
            let (&last, body) = text.split_last().unwrap();
            lm.truncate(0).unwrap();
            lm.prefill(body).unwrap();
            let chosen = lm.decode_choosing(last, &greedy).unwrap();
            lm.truncate(cut).unwrap();
            assert_eq!(lm.position(), cut);
            go_on(lm, *first.get_or_insert(chosen))
        };
        let (one, other) = (after(&crates[cut..]), after(&birds[cut..]));
        lm.truncate(0).unwrap();
        lm.prefill(&crates[..cut]).unwrap();
        let fresh = go_on(lm, first.expect("chosen"));
        if one != other {
            traces.push(cut);
        }
        let kl = fresh.iter().zip(&one).map(|(p, q)| kl(p, q)).fold(0f64, f64::max);
        eprintln!(
            "cut back to {cut} of {LONG}: {} whatever stood there, KL at most {kl:.1e} from a cache that never \
             held more",
            if one == other { "the same" } else { "NOT the same" }
        );
        worst = worst.max(kl);
    }
    assert!(
        traces.is_empty(),
        "what stood past the cut shows, cut back to {traces:?}"
    );
    assert!(worst <= most, "KL {worst:.1e} > {most:.1e}");
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let most = logits.iter().copied().fold(f32::MIN, f32::max);
    let sum: f64 = logits.iter().map(|l| f64::from(l - most).exp()).sum();
    logits.iter().map(|l| f64::from(l - most) - sum.ln()).collect()
}

fn kl(p: &[f32], q: &[f32]) -> f64 {
    let (p, q) = (log_softmax(p), log_softmax(q));
    p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum()
}
