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
#[allow(dead_code)]
pub fn assert_cut_back_leaves_no_trace(lm: &mut dyn CausalLm, tokenizer: &Tokenizer, most: f64) {
    const LONG: usize = 900;
    let cuts = [1, 40, 265, 511, 513, 700, LONG - 1];
    let bounds: Vec<(usize, f64)> = cuts.into_iter().map(|c| (c, most)).collect();
    assert_cut_back_leaves_no_trace_per_cut(lm, tokenizer, &bounds);
}

/// Like [`assert_cut_back_leaves_no_trace`], with an explicit KL bound per cut against a
/// fresh cache that never held more. Rejects any non-finite logit or KL before taking the
/// maximum.
#[allow(dead_code)]
pub fn assert_cut_back_leaves_no_trace_per_cut(
    lm: &mut dyn CausalLm,
    tokenizer: &Tokenizer,
    cut_bounds: &[(usize, f64)],
) {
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
    let mut traces = Vec::new();
    let mut exceeded = Vec::new();
    for &(cut, most) in cut_bounds {
        assert!(cut > 0 && cut < LONG, "cut {cut} out of range 1..{LONG}");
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
        let mut max_kl = 0.0f64;
        for (step, (p, q)) in fresh.iter().zip(&one).enumerate() {
            assert!(
                p.iter().all(|v| v.is_finite()) && q.iter().all(|v| v.is_finite()),
                "cut back to {cut} step {step}: non-finite logits"
            );
            let k = kl(p, q);
            assert!(k.is_finite(), "cut back to {cut} step {step}: non-finite KL {k}");
            if k > max_kl {
                max_kl = k;
            }
        }
        eprintln!(
            "cut back to {cut} of {LONG}: {} whatever stood there, KL at most {max_kl:.1e} from a cache that never \
             held more (bound {most:.1e})",
            if one == other { "the same" } else { "NOT the same" }
        );
        if max_kl > most {
            exceeded.push((cut, max_kl, most));
        }
    }
    assert!(
        traces.is_empty(),
        "what stood past the cut shows, cut back to {traces:?}"
    );
    assert!(
        exceeded.is_empty(),
        "cut-back KL exceeded bound against fresh cache: {exceeded:?}"
    );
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
