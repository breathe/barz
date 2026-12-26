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

/// Non-rewindable mock implementing model-owned cheap checkpoints (one `Option<Vec<TokenId>>`
/// beside its live cache, round-tripped by `save`/`restore`, consumed by `truncate(k)` and
/// cleared by `truncate(0)`). Intentionally `Send + Sync` so we can statically assert
/// `Session<CheckpointToy>: Send + Sync`.
#[derive(Debug, Default)]
struct CheckpointToy {
    cache: Vec<TokenId>,
    checkpoint: Option<Vec<TokenId>>,
    max: usize,
    fixed: bool,
    supports_checkpoint: bool,
    computed: usize,
    prefill_calls: usize,
    empty_prefill_calls: usize,
    checkpoint_calls: usize,
    live_checkpoints_peak: usize,
    logits: Vec<f32>,
    fail_on_prefill_call: Option<usize>,
    fail_checkpoint: bool,
}

impl CheckpointToy {
    fn new(max: usize) -> Self {
        CheckpointToy {
            max,
            fixed: true,
            supports_checkpoint: true,
            ..Default::default()
        }
    }
}

struct SavedCheckpointToy {
    cache: Vec<TokenId>,
    checkpoint: Option<Vec<TokenId>>,
}

impl CausalLm for CheckpointToy {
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
            return Err(Error::Invalid("past position".into()));
        }
        if position == self.cache.len() {
            return Ok(());
        }
        if !self.fixed {
            self.cache.truncate(position);
            return Ok(());
        }
        if position == 0 {
            self.cache.clear();
            self.checkpoint = None;
            return Ok(());
        }
        if self.checkpoint.as_ref().is_some_and(|cp| cp.len() == position) {
            self.cache = self.checkpoint.take().expect("checked");
            return Ok(());
        }
        Err(Error::Invalid(format!("cannot truncate to {position}")))
    }
    fn rewindable(&self) -> bool {
        !self.fixed
    }
    fn can_checkpoint(&self) -> bool {
        self.supports_checkpoint
    }
    fn checkpoint(&mut self) -> Result<bool> {
        self.checkpoint_calls += 1;
        if self.fail_checkpoint {
            self.fail_checkpoint = false;
            return Err(Error::Invalid("injected checkpoint failure".into()));
        }
        if !self.supports_checkpoint || self.cache.is_empty() {
            return Ok(false);
        }
        // Drop old before replacing, so live count never exceeds 1.
        self.checkpoint = None;
        self.checkpoint = Some(self.cache.clone());
        self.live_checkpoints_peak = self.live_checkpoints_peak.max(1);
        Ok(true)
    }
    fn checkpoint_position(&self) -> Option<usize> {
        self.checkpoint.as_ref().map(Vec::len)
    }
    fn save(&mut self) -> Result<Option<barz_gen::causal_lm::Saved>> {
        Ok(Some(barz_gen::causal_lm::Saved(Box::new(SavedCheckpointToy {
            cache: self.cache.clone(),
            checkpoint: self.checkpoint.clone(),
        }))))
    }
    fn restore(&mut self, saved: &barz_gen::causal_lm::Saved) -> Result<()> {
        let saved = saved.0.downcast_ref::<SavedCheckpointToy>().expect("its own");
        self.cache = saved.cache.clone();
        self.checkpoint = saved.checkpoint.clone();
        Ok(())
    }
    fn prefill(&mut self, tokens: &[TokenId]) -> Result<()> {
        self.prefill_calls += 1;
        if tokens.is_empty() {
            self.empty_prefill_calls += 1;
        }
        if self.fail_on_prefill_call == Some(self.prefill_calls) {
            self.fail_on_prefill_call = None;
            // Partially advance before failing (simulating multi-chunk prefill failure).
            if let Some(&first) = tokens.first() {
                self.cache.push(first);
                self.computed += 1;
            }
            return Err(Error::Invalid("injected chunk prefill failure".into()));
        }
        for &t in tokens {
            self.cache.push(t);
            self.computed += 1;
        }
        Ok(())
    }
    fn decode(&mut self, token: TokenId) -> Result<&[f32]> {
        self.cache.push(token);
        self.computed += 1;
        self.logits = Toy::logits_for(&self.cache);
        Ok(&self.logits)
    }
}

#[test]
fn session_remains_send_and_sync_when_model_is() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Session<CheckpointToy>>();
}

#[test]
fn checkpoint_restores_past_divergence_chains_and_respects_capabilities() {
    // 1. [a, b, c] with K = 1 -> [a, b, d]: raw LCP is 2 (> K), unusable on non-rewindable
    //    cache, so Session restores K = 1 (keep = 1, rewind = 2, keep + rewind == old_len).
    let mut s = Session::new(CheckpointToy::new(64)).unwrap();
    s.feed_saving(&Input::tokens(&[1, 2, 3]), Some(1)).unwrap();
    assert_eq!(s.lm().checkpoint_position(), Some(1));
    // Pure append preserves K across tool rounds.
    let before = s.lm().computed;
    s.feed(&Input::tokens(&[1, 2, 3, 5])).unwrap();
    assert_eq!(s.lm().computed - before, 1);
    assert_eq!(s.lm().checkpoint_position(), Some(1));
    // Divergence after K restores K = 1 instead of rebuilding from 0.
    let before = s.lm().computed;
    let logits = s.feed(&Input::tokens(&[1, 2, 4])).unwrap().to_vec();
    assert_eq!(logits, Toy::logits_for(&[1, 2, 4]));
    assert_eq!(s.lm().computed - before, 2);
    let p = s.last_plan().unwrap();
    assert_eq!((p.keep, p.rewind, p.prefill), (1, 3, 2));
    assert_eq!(s.lm().checkpoint_position(), None, "consumed on restore");

    // 2. Restoring K(T-1) and saving K(T) in the same feed, plus skipping empty prefills
    //    when at == inputs.len() or at == n - 1, and skipping hints behind inputs.len().
    let mut s = Session::new(CheckpointToy::new(64)).unwrap();
    s.feed_saving(&Input::tokens(&[1, 2, 3, 4]), Some(2)).unwrap(); // K1 = 2
    assert_eq!(s.lm().checkpoint_position(), Some(2));
    // T2 restores K1 = 2 and saves K2 = 4 (at == n - 1, so no post-checkpoint prefill).
    let before = s.lm().computed;
    let l2 = s
        .feed_saving(&Input::tokens(&[1, 2, 10, 11, 12]), Some(4))
        .unwrap()
        .to_vec();
    assert_eq!(l2, Toy::logits_for(&[1, 2, 10, 11, 12]));
    assert_eq!(s.lm().computed - before, 3);
    assert_eq!(s.lm().checkpoint_position(), Some(4));
    // T3 restores K2 = 4 and saves K3 = 4 (at == inputs.len(), so no pre-checkpoint prefill).
    let l3 = s
        .feed_saving(&Input::tokens(&[1, 2, 10, 11, 20, 21]), Some(4))
        .unwrap()
        .to_vec();
    assert_eq!(l3, Toy::logits_for(&[1, 2, 10, 11, 20, 21]));
    assert_eq!(s.lm().checkpoint_position(), Some(4));
    assert_eq!(s.lm().empty_prefill_calls, 0, "never issued empty prefill");
    // Pure append with a hint behind inputs.len() does not re-checkpoint.
    let cp_before = s.lm().checkpoint_calls;
    s.feed_saving(&Input::tokens(&[1, 2, 10, 11, 20, 21, 22]), Some(3))
        .unwrap();
    assert_eq!(s.lm().checkpoint_calls, cp_before);
    // Prefix mismatch drops stale checkpoint and rebuilds from 0.
    let l4 = s.feed(&Input::tokens(&[9, 8, 7])).unwrap().to_vec();
    assert_eq!(l4, Toy::logits_for(&[9, 8, 7]));
    assert_eq!(s.lm().checkpoint_position(), None);
    let p = s.last_plan().unwrap();
    assert_eq!((p.keep, p.rewind, p.prefill), (0, 7, 3));

    // 3. Rewindable and non-checkpointing models never call checkpoint().
    for (fixed, supports) in [(false, true), (true, false)] {
        let mut lm = CheckpointToy::new(64);
        lm.fixed = fixed;
        lm.supports_checkpoint = supports;
        let mut s = Session::new(lm).unwrap();
        s.feed_saving(&Input::tokens(&[1, 2, 3, 4]), Some(2)).unwrap();
        assert_eq!(s.lm().checkpoint_calls, 0, "fixed={fixed} supports={supports}");
    }
}

#[test]
fn rewinding_a_rewindable_cache_to_one_token_replays_from_zero() {
    let mut s = Session::new(Toy::new(64)).unwrap();
    // Pure append from a 1-token cache (`rewind == 0`) still keeps that token.
    s.feed(&Input::tokens(&[2])).unwrap();
    s.feed(&Input::tokens(&[2, 10, 11, 12])).unwrap();
    let p_append = *s.last_plan().unwrap();
    assert_eq!((p_append.keep, p_append.rewind, p_append.prefill), (1, 0, 3));

    // Rewinding down to strictly 1 shared token (`<bos>`) replays from 0 instead of keeping
    // the stale position-0 KV entry.
    let before = s.lm().computed;
    let logits = s.feed(&Input::tokens(&[2, 99, 100])).unwrap().to_vec();
    assert_eq!(logits, Toy::logits_for(&[2, 99, 100]));
    assert_eq!(s.lm().computed - before, 3);
    let p_bos = *s.last_plan().unwrap();
    assert_eq!((p_bos.keep, p_bos.rewind, p_bos.prefill), (0, 4, 3));

    // Rewinding to >= 2 shared tokens still keeps the shared prefix.
    let before2 = s.lm().computed;
    let logits2 = s.feed(&Input::tokens(&[2, 99, 200, 201])).unwrap().to_vec();
    assert_eq!(logits2, Toy::logits_for(&[2, 99, 200, 201]));
    assert_eq!(s.lm().computed - before2, 2);
    let p_two = *s.last_plan().unwrap();
    assert_eq!((p_two.keep, p_two.rewind, p_two.prefill), (2, 1, 2));
}

#[test]
fn checkpoint_survives_aside_pre_mutation_errors_and_resets_on_chunk_or_checkpoint_failure() {
    let mut s = Session::new(CheckpointToy::new(16)).unwrap();
    s.feed_saving(&Input::tokens(&[1, 2, 3, 4, 5]), Some(2)).unwrap();
    assert_eq!(s.lm().checkpoint_position(), Some(2));

    // Pre-mutation ContextFull leaves checkpoint intact.
    let too_long: Vec<TokenId> = (0..17).collect();
    assert!(matches!(
        s.feed(&Input::tokens(&too_long)),
        Err(Error::ContextFull { needed: 17, max: 16 })
    ));
    assert_eq!(s.lm().checkpoint_position(), Some(2));

    // `aside` preserves both live cache and checkpoint across Ok and Err, even if the side
    // sequence overwrites or drops its inner checkpoint.
    for failing in [false, true] {
        let res: Result<()> = s.aside(|s| {
            s.feed_saving(&Input::tokens(&[9, 9, 9]), Some(1))?;
            if failing {
                return Err(Error::Invalid("side err".into()));
            }
            Ok(())
        });
        assert_eq!(res.is_err(), failing);
        assert_eq!(s.inputs(), Input::tokens(&[1, 2, 3, 4, 5]));
        assert_eq!(s.lm().checkpoint_position(), Some(2));
    }

    // Outer turn after aside still restores K = 2.
    let before = s.lm().computed;
    let logits = s.feed(&Input::tokens(&[1, 2, 6, 7])).unwrap().to_vec();
    assert_eq!(logits, Toy::logits_for(&[1, 2, 6, 7]));
    assert_eq!(s.lm().computed - before, 2);

    // Multi-chunk prefill failure on the second prefill chunk (after checkpointing K) resets
    // cleanly and drops the checkpoint; retry matches fresh session.
    let mut lm = CheckpointToy::new(32);
    lm.fail_on_prefill_call = Some(2); // 1st prefill reaches K=2; 2nd prefill (tail) fails!
    let mut s = Session::new(lm).unwrap();
    assert!(s.feed_saving(&Input::tokens(&[1, 2, 3, 4, 5]), Some(2)).is_err());
    assert!(s.inputs().is_empty());
    assert_eq!(s.lm().position(), 0);
    assert_eq!(s.lm().checkpoint_position(), None);
    let retry = s
        .feed_saving(&Input::tokens(&[1, 2, 3, 4, 5]), Some(2))
        .unwrap()
        .to_vec();
    assert_eq!(retry, Toy::logits_for(&[1, 2, 3, 4, 5]));

    // checkpoint() itself failing resets cleanly and recovers on retry.
    let mut lm = CheckpointToy::new(32);
    lm.fail_checkpoint = true;
    let mut s = Session::new(lm).unwrap();
    assert!(s.feed_saving(&Input::tokens(&[1, 2, 3, 4]), Some(2)).is_err());
    assert!(s.inputs().is_empty());
    let retry = s.feed(&Input::tokens(&[1, 2, 3, 4])).unwrap().to_vec();
    assert_eq!(retry, Toy::logits_for(&[1, 2, 3, 4]));
}

#[test]
fn withdrawn_passage_ab_restored_logits_are_bit_identical_to_clean_control() {
    let base_and_q1 = [1, 2, 3, 4];
    let passage_a = [10, 11, 12];
    let passage_b = [13, 14, 15, 1, 2]; // different tokens and length
    let reply_and_q2 = [5, 6, 7, 8];

    let run_with_passage = |passage: &[TokenId]| {
        let mut s = Session::new(CheckpointToy::new(64)).unwrap();
        let t1 = [&base_and_q1[..], passage].concat();
        s.feed_saving(&Input::tokens(&t1), Some(base_and_q1.len())).unwrap();
        let t2 = [&base_and_q1[..], &reply_and_q2[..]].concat();
        let logits = s.feed(&Input::tokens(&t2)).unwrap().to_vec();
        assert_eq!(s.last_plan().unwrap().keep, base_and_q1.len());
        logits
    };
    let logits_a = run_with_passage(&passage_a);
    let logits_b = run_with_passage(&passage_b);
    let clean = Toy::logits_for(&[&base_and_q1[..], &reply_and_q2[..]].concat());
    assert_eq!(
        logits_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        clean.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        logits_b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        clean.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}
