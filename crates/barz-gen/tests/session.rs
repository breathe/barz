//! The session against a toy causal LM whose logits are a hash of everything its cache holds:
//! whatever the session does to reach a sequence (append, rewind, switch), the logits must
//! be those of a fresh cache fed that sequence, and only positions not already held are run.

use barz_gen::causal_lm::{CausalLm, Error, Input, Result};
use barz_gen::sampler::{Sampler, SamplerState};
use barz_gen::session::{Session, Stop};
use barz_gen::tokenizer::TokenId;

const VOCAB: usize = 16;

#[derive(Debug, Default)]
struct Toy {
    cache: Vec<TokenId>,
    max: usize,
    /// Positions computed, by prefill or decode.
    computed: usize,
    logits: Vec<f32>,
    /// Whether its cache can only be emptied, not cut back to a position.
    fixed: bool,
}

impl Toy {
    fn new(max: usize) -> Self {
        Toy {
            max,
            ..Default::default()
        }
    }

    /// The logits a model with exactly `cache` would give: a deterministic hash of it.
    fn logits_for(cache: &[TokenId]) -> Vec<f32> {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &t in cache {
            h = (h ^ u64::from(t)).wrapping_mul(0x100_0000_01b3);
        }
        (0..VOCAB as u64)
            .map(|i| ((h.rotate_left(i as u32 * 4) >> 40) % 1000) as f32 / 100.0)
            .collect()
    }

    fn append(&mut self, token: TokenId) -> Result<()> {
        if self.cache.len() == self.max {
            return Err(Error::ContextFull {
                needed: self.max + 1,
                max: self.max,
            });
        }
        self.cache.push(token);
        self.computed += 1;
        Ok(())
    }
}

impl CausalLm for Toy {
    fn max_positions(&self) -> usize {
        self.max
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn position(&self) -> usize {
        self.cache.len()
    }
    fn truncate(&mut self, position: usize) -> Result<()> {
        if position > self.cache.len() {
            return Err(Error::Invalid(format!(
                "truncate to {position} past {}",
                self.cache.len()
            )));
        }
        if self.fixed && position != 0 && position != self.cache.len() {
            return Err(Error::Invalid(format!("truncate to {position}: only emptied")));
        }
        self.cache.truncate(position);
        Ok(())
    }
    fn rewindable(&self) -> bool {
        !self.fixed
    }
    fn save(&mut self) -> Result<Option<barz_gen::causal_lm::Saved>> {
        Ok(self
            .fixed
            .then(|| barz_gen::causal_lm::Saved(Box::new(self.cache.clone()))))
    }
    fn restore(&mut self, saved: &barz_gen::causal_lm::Saved) -> Result<()> {
        self.cache = saved.0.downcast_ref::<Vec<TokenId>>().expect("its own").clone();
        Ok(())
    }
    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()> {
        tokens.iter().try_for_each(|&t| self.append(t))
    }
    fn decode(&mut self, token: TokenId) -> Result<&[f32]> {
        self.append(token)?;
        self.logits = Toy::logits_for(&self.cache);
        Ok(&self.logits)
    }
}

#[test]
fn every_edit_gives_the_logits_of_a_fresh_cache_and_runs_only_what_is_new() {
    let mut s = Session::new(Toy::new(64)).unwrap();
    let system = [1, 2, 3, 4];
    let turn1 = [&system[..], &[5, 6, 7]].concat();
    let turn2 = [&turn1[..], &[8, 9]].concat();
    let trimmed = [&system[..], &[8, 9, 10]].concat();
    let other = [&system[..], &[11, 12]].concat();

    // (sequence, positions it should cost given what came before)
    let steps: [(&[TokenId], usize); 6] = [
        (&turn1, 7),   // empty cache: everything
        (&turn2, 2),   // an appended turn: only it
        (&turn2, 0),   // the same again: nothing
        (&trimmed, 3), // history trimmed after the system prompt: from the cut
        (&other, 2),   // another conversation sharing the system prompt
        (&system, 1),  // a prefix of the cache: its last token runs again for logits
    ];
    for (wanted, cost) in steps {
        let before = s.lm().computed;
        let logits = s.feed(&Input::tokens(wanted)).unwrap().to_vec();
        assert_eq!(logits, Toy::logits_for(wanted), "{wanted:?}");
        assert_eq!(s.inputs(), Input::tokens(wanted));
        assert_eq!(s.lm().computed - before, cost, "{wanted:?}");
    }
}

#[test]
fn a_cache_that_cannot_be_cut_back_is_emptied_and_run_again() {
    let mut s = Session::new(Toy {
        fixed: true,
        ..Toy::new(64)
    })
    .unwrap();
    let system = [1, 2, 3, 4];
    let turn1 = [&system[..], &[5, 6, 7]].concat();
    let turn2 = [&turn1[..], &[8, 9]].concat();
    let trimmed = [&system[..], &[8, 9, 10]].concat();
    // (sequence, positions it should cost given what came before)
    let steps: [(&[TokenId], usize); 5] = [
        (&turn1, 7),   // empty cache: everything
        (&turn2, 2),   // an appended turn: only it, as for any cache
        (&turn2, 0),   // the same again: nothing
        (&trimmed, 7), // parting from the cache: all of it again, not from the cut
        (&system, 4),  // a prefix of the cache: all of it again, not its last token
    ];
    for (wanted, cost) in steps {
        let before = s.lm().computed;
        let logits = s.feed(&Input::tokens(wanted)).unwrap().to_vec();
        assert_eq!(logits, Toy::logits_for(wanted), "{wanted:?}");
        assert_eq!(s.inputs(), Input::tokens(wanted));
        assert_eq!(s.lm().computed - before, cost, "{wanted:?}");
    }
    let plan = s.last_plan().unwrap();
    assert_eq!((plan.keep, plan.rewind, plan.prefill), (0, 7, 4));
}

#[test]
fn a_sequence_on_the_side_costs_only_itself_where_the_cache_is_saved() {
    for fixed in [true, false] {
        let mut s = Session::new(Toy { fixed, ..Toy::new(64) }).unwrap();
        let conversation = [1, 2, 3, 4, 5, 6, 7];
        s.feed(&Input::tokens(&conversation)).unwrap();
        let before = s.lm().computed;
        let side = [9, 9, 9];
        let logits = s.aside(|s| Ok(s.feed(&Input::tokens(&side))?.to_vec())).unwrap();
        assert_eq!(logits, Toy::logits_for(&side));
        assert_eq!(s.lm().computed - before, 3, "the side sequence ran whole");
        // The conversation goes on by one turn.
        let next = [&conversation[..], &[8, 9]].concat();
        let before = s.lm().computed;
        let logits = s.feed(&Input::tokens(&next)).unwrap().to_vec();
        assert_eq!(logits, Toy::logits_for(&next));
        // A cache that was saved holds the conversation again and runs only the new turn; one
        // that can be cut back holds the side sequence, and runs the conversation again.
        assert_eq!(s.lm().computed - before, if fixed { 2 } else { 9 }, "fixed: {fixed}");
    }
}

#[test]
fn generation_continues_the_cache_and_stops_where_asked() {
    let mut s = Session::new(Toy::new(64)).unwrap();
    let prompt = [1, 2, 3];
    let mut greedy = SamplerState::new(Sampler::Greedy);
    let (out, stop) = s
        .generate(&Input::tokens(&prompt), 5, &[], &mut greedy, |_| true)
        .unwrap();
    assert_eq!((out.len(), stop), (5, Stop::Length));
    assert_eq!(s.inputs(), Input::tokens(&[&prompt[..], &out].concat()));

    // Greedy is the argmax of a fresh cache at every step.
    let mut seq = prompt.to_vec();
    for &t in &out {
        let l = Toy::logits_for(&seq);
        let best = (0..VOCAB)
            .max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a)))
            .unwrap();
        assert_eq!(t as usize, best);
        seq.push(t);
    }

    // Stop at the first stop token, inclusive.
    let mut s = Session::new(Toy::new(64)).unwrap();
    let stop_at = out[2];
    let (out2, stop) = s
        .generate(&Input::tokens(&prompt), 5, &[stop_at], &mut greedy, |_| true)
        .unwrap();
    let first = out.iter().position(|&t| t == stop_at).unwrap();
    assert_eq!((out2.as_slice(), stop), (&out[..=first], Stop::Token(stop_at)));

    // The callback stops it.
    let mut s = Session::new(Toy::new(64)).unwrap();
    let (out3, stop) = s
        .generate(&Input::tokens(&prompt), 5, &[], &mut greedy, |_| false)
        .unwrap();
    assert_eq!((out3.len(), stop), (1, Stop::Callback));
}

#[test]
fn refuses_more_than_the_context_holds() {
    let mut s = Session::new(Toy::new(4)).unwrap();
    assert!(matches!(
        s.feed(&Input::tokens(&[1, 2, 3, 4, 5])),
        Err(Error::ContextFull { needed: 5, max: 4 })
    ));
    let mut greedy = SamplerState::new(Sampler::Greedy);
    let err = s
        .generate(&Input::tokens(&[1, 2, 3]), 10, &[], &mut greedy, |_| true)
        .unwrap_err();
    assert!(matches!(err, Error::ContextFull { .. }), "{err}");
    assert!(s.feed(&[]).is_err());
}

/// Fault-injecting mock with `Cell` triggers so tests can inject errors through `&Flaky`
/// (`Session::lm()`) on either a rewindable or non-rewindable cache.
#[derive(Debug, Default)]
struct Flaky {
    cache: Vec<TokenId>,
    max: usize,
    fixed: bool,
    saveable: bool,
    dirty: bool,
    computed: usize,
    logits: Vec<f32>,
    fail_prefill: std::cell::Cell<Option<bool>>, // Some(advance_first)
    fail_decode: std::cell::Cell<Option<bool>>,  // Some(advance_first)
    fail_truncate_zero: std::cell::Cell<usize>,
    fail_restore: std::cell::Cell<usize>,
}

impl Flaky {
    fn new(max: usize, fixed: bool, saveable: bool) -> Self {
        Flaky {
            max,
            fixed,
            saveable,
            ..Default::default()
        }
    }
}

impl CausalLm for Flaky {
    fn max_positions(&self) -> usize {
        self.max
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn position(&self) -> usize {
        self.cache.len()
    }
    fn truncate(&mut self, position: usize) -> Result<()> {
        if position == 0 && self.fail_truncate_zero.get() > 0 {
            self.fail_truncate_zero.set(self.fail_truncate_zero.get() - 1);
            return Err(Error::Invalid("injected truncate(0) failure".into()));
        }
        if position > self.cache.len() {
            return Err(Error::Invalid("past position".into()));
        }
        if self.dirty && position != 0 {
            return Err(Error::Invalid("dirty cache requires truncate(0)".into()));
        }
        if self.fixed && position != 0 && position != self.cache.len() {
            return Err(Error::Invalid("fixed cache only empties".into()));
        }
        self.cache.truncate(position);
        self.dirty = false;
        Ok(())
    }
    fn rewindable(&self) -> bool {
        !self.fixed
    }
    fn save(&mut self) -> Result<Option<barz_gen::causal_lm::Saved>> {
        if self.dirty {
            return Err(Error::Invalid("cannot save dirty cache".into()));
        }
        Ok(self
            .saveable
            .then(|| barz_gen::causal_lm::Saved(Box::new(self.cache.clone()))))
    }
    fn restore(&mut self, saved: &barz_gen::causal_lm::Saved) -> Result<()> {
        if self.fail_restore.get() > 0 {
            self.fail_restore.set(self.fail_restore.get() - 1);
            self.dirty = true;
            if let Some(first) = self.cache.first_mut() {
                *first ^= 0xff;
            }
            return Err(Error::Invalid("injected restore failure".into()));
        }
        self.cache = saved.0.downcast_ref::<Vec<TokenId>>().expect("its own").clone();
        self.dirty = false;
        Ok(())
    }
    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()> {
        if self.dirty {
            return Err(Error::Invalid("dirty cache".into()));
        }
        if let Some(advance) = self.fail_prefill.take() {
            self.dirty = true;
            if advance && let Some(&first) = tokens.first() {
                self.cache.push(first);
                self.computed += 1;
            }
            return Err(Error::Invalid("injected prefill failure".into()));
        }
        for &t in tokens {
            self.cache.push(t);
            self.computed += 1;
        }
        Ok(())
    }
    fn decode(&mut self, token: TokenId) -> Result<&[f32]> {
        if self.dirty {
            return Err(Error::Invalid("dirty cache".into()));
        }
        if let Some(advance) = self.fail_decode.take() {
            self.dirty = true;
            if advance {
                // Simulates a logits-read failure after decode_step already advanced position.
                self.cache.push(token);
                self.computed += 1;
            }
            return Err(Error::Invalid("injected decode failure".into()));
        }
        self.cache.push(token);
        self.computed += 1;
        self.logits = Toy::logits_for(&self.cache);
        Ok(&self.logits)
    }
}

#[test]
fn pre_mutation_errors_leave_cache_untouched_and_run_failures_reset_both_cache_kinds() {
    for fixed in [false, true] {
        let mut s = Session::new(Flaky::new(16, fixed, true)).unwrap();
        let prefix = [1, 2, 3, 4];
        let next = [1, 2, 3, 4, 5, 6, 7];

        // Failure at position 0 that marks cache dirty without advancing position -> truncate(0)
        // resets it so the retry succeeds cleanly.
        s.lm().fail_prefill.set(Some(false));
        assert!(s.feed(&Input::tokens(&prefix)).is_err());
        assert!(!s.lm().dirty, "truncate(0) cleared dirty state at position 0");
        assert_eq!(s.feed(&Input::tokens(&prefix)).unwrap(), Toy::logits_for(&prefix));

        // Pre-mutation errors (ContextFull, empty feed) leave cache and logits intact.
        let before = s.lm().computed;
        let too_long: Vec<TokenId> = (0..17).collect();
        assert!(matches!(
            s.feed(&Input::tokens(&too_long)),
            Err(Error::ContextFull { needed: 17, max: 16 })
        ));
        assert!(s.feed(&[]).is_err());
        assert_eq!(s.inputs(), Input::tokens(&prefix));
        assert_eq!(
            s.feed(&Input::tokens(&prefix)).unwrap(),
            Toy::logits_for(&prefix),
            "cached logits survived pre-mutation errors"
        );
        assert_eq!(s.lm().computed, before);

        // Failed prefill (advancing position + dirtying cache) on a nonzero shared prefix
        // triggers reset; retry matches a fresh session.
        s.lm().fail_prefill.set(Some(true));
        assert!(s.feed(&Input::tokens(&next)).is_err());
        assert!(s.inputs().is_empty());
        assert_eq!(s.lm().position(), 0);
        let logits = s.feed(&Input::tokens(&next)).unwrap().to_vec();
        assert_eq!(logits, Toy::logits_for(&next), "fixed={fixed}");

        // Failed decode (advancing position before failing, like a logits read error) during
        // feed resets and recovers cleanly on retry.
        let more = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        s.lm().fail_decode.set(Some(true));
        assert!(s.feed(&Input::tokens(&more)).is_err());
        let logits = s.feed(&Input::tokens(&more)).unwrap().to_vec();
        assert_eq!(logits, Toy::logits_for(&more), "fixed={fixed}");

        // Failed decode inside generate_with resets and recovers cleanly on retry.
        let mut greedy = SamplerState::new(Sampler::Greedy);
        s.lm().fail_decode.set(Some(true));
        assert!(
            s.generate(&Input::tokens(&more), 3, &[], &mut greedy, |_| true)
                .is_err()
        );
        assert!(s.inputs().is_empty());
        let (out, _) = s
            .generate(&Input::tokens(&more), 3, &[], &mut greedy, |_| true)
            .unwrap();
        let mut fresh = Session::new(Toy::new(16)).unwrap();
        let (want, _) = fresh
            .generate(
                &Input::tokens(&more),
                3,
                &[],
                &mut SamplerState::new(Sampler::Greedy),
                |_| true,
            )
            .unwrap();
        assert_eq!(out, want, "fixed={fixed}");
    }
}

#[test]
fn failed_reset_poisons_session_until_truncate_zero_succeeds() {
    for fixed in [false, true] {
        let mut s = Session::new(Flaky::new(32, fixed, true)).unwrap();
        let seq = [1, 2, 3, 4];
        let next = [1, 2, 3, 4, 5, 6];
        s.feed(&Input::tokens(&seq)).unwrap();

        // Fail decode AND fail the immediate reset truncate(0) AND one subsequent retry.
        s.lm().fail_decode.set(Some(true));
        s.lm().fail_truncate_zero.set(2);
        assert!(s.feed(&Input::tokens(&next)).is_err());

        // While poisoned and truncate(0) still fails, both feed and aside are refused without
        // reusing the dirty cache.
        assert!(s.feed(&Input::tokens(&seq)).is_err());
        let mut ran = false;
        s.lm().fail_truncate_zero.set(1);
        assert!(
            s.aside(|_| {
                ran = true;
                Ok(())
            })
            .is_err()
        );
        assert!(!ran, "aside must not run while session is poisoned");

        // Now truncate(0) succeeds: session clears metadata, resets cache, and matches fresh.
        let logits = s.feed(&Input::tokens(&next)).unwrap().to_vec();
        assert_eq!(logits, Toy::logits_for(&next), "fixed={fixed}");
        assert_eq!(s.inputs(), Input::tokens(&next));
    }
}

#[test]
fn nested_aside_clears_inner_poison_on_outer_restore_and_poisons_on_outer_restore_failure() {
    for fixed in [false, true] {
        let mut s = Session::new(Flaky::new(32, fixed, true)).unwrap();
        let outer = [1, 2, 3, 4];
        s.feed(&Input::tokens(&outer)).unwrap();

        // Nested aside: inner append fails in prefill AND its reset truncate(0) fails (marking
        // poisoned), then outer restore succeeds -> session is healthy again, retaining outer
        // inputs and logits.
        let inner_res: Result<()> = s.aside(|s| {
            let _: Result<()> = s.aside(|s| {
                s.lm().fail_prefill.set(Some(true));
                s.lm().fail_truncate_zero.set(1);
                s.feed(&Input::tokens(&[1, 2, 3, 4, 9, 9]))?;
                Ok(())
            });
            assert_eq!(s.lm().fail_prefill.get(), None, "inner prefill fault fired");
            assert_eq!(s.lm().fail_truncate_zero.get(), 0, "inner reset fault fired");
            // Middle aside's restore already succeeded, so outer cache is healthy here too.
            s.lm().fail_decode.set(Some(true));
            s.lm().fail_truncate_zero.set(1);
            s.feed(&Input::tokens(&[1, 2, 3, 4, 8]))?;
            Ok(())
        });
        assert!(inner_res.is_err());
        assert_eq!(s.lm().fail_decode.get(), None, "middle decode fault fired");
        assert_eq!(s.lm().fail_truncate_zero.get(), 0, "middle reset fault fired");

        // Immediate same-prompt hits cached logits (0 compute) and immediate append reuses outer!
        let before = s.lm().computed;
        assert_eq!(s.feed(&Input::tokens(&outer)).unwrap(), Toy::logits_for(&outer));
        assert_eq!(s.lm().computed, before, "same-prompt must reuse restored logits");
        let appended = [1, 2, 3, 4, 5, 6];
        let logits = s.feed(&Input::tokens(&appended)).unwrap().to_vec();
        assert_eq!(logits, Toy::logits_for(&appended), "fixed={fixed}");
        assert_eq!(s.lm().computed - before, 2, "append must reuse restored outer prefix");

        // Now fail the outer restore itself AND fail its reset truncate(0) twice -> session
        // stays poisoned until truncate(0) succeeds, then rebuilds cleanly to match fresh logits.
        assert!(
            s.aside(|s| {
                s.feed(&Input::tokens(&[7, 7]))?;
                s.lm().fail_restore.set(1);
                s.lm().fail_truncate_zero.set(2);
                Ok(())
            })
            .is_err()
        );
        assert!(s.feed(&Input::tokens(&appended)).is_err(), "still poisoned");
        let logits = s.feed(&Input::tokens(&appended)).unwrap().to_vec();
        assert_eq!(logits, Toy::logits_for(&appended), "fixed={fixed}");
    }
}
