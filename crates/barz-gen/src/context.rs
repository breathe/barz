//! What the KV cache must do to hold a new rendering of the conversation.
//!
//! The cache always holds exactly the tokens it was given. Each turn the window the history
//! policy chose is rendered to tokens; whatever the cache already holds of that, as a common
//! prefix, is kept, and the rest is rewound and prefilled. An ordinary turn keeps everything
//! and prefills only the new message; a trimmed history or a switch to another conversation
//! keeps less. There are no separate "incremental" and "replay" modes. [`crate::session::Session`]
//! applies it.

/// How to bring a cache holding one token sequence to hold another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    /// Tokens kept from the start of the cache.
    pub keep: usize,
    /// Tokens the cache held past `keep`, discarded by rewinding to `keep`.
    pub rewind: usize,
    /// Tokens of the new sequence prefilled after `keep`.
    pub prefill: usize,
}

impl Plan {
    /// True when the cache already holds exactly the wanted sequence.
    pub fn is_noop(&self) -> bool {
        self.rewind == 0 && self.prefill == 0
    }
}

/// Plans the change from `cached` to `wanted`.
///
/// At least one token is always left to prefill when `wanted` is not empty, because the
/// logits for the next token come out of a prefill or decode step: a cache that already
/// holds all of `wanted` is rewound by one token so its last token is run again.
pub fn plan<T: PartialEq>(cached: &[T], wanted: &[T]) -> Plan {
    let common = cached.iter().zip(wanted).take_while(|(a, b)| a == b).count();
    let keep = if common == wanted.len() {
        common.saturating_sub(1)
    } else {
        common
    };
    Plan {
        keep,
        rewind: cached.len() - keep,
        prefill: wanted.len() - keep,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appending_a_turn_prefills_only_the_new_tokens() {
        let p = plan(&[1, 2, 3], &[1, 2, 3, 4, 5]);
        assert_eq!(
            p,
            Plan {
                keep: 3,
                rewind: 0,
                prefill: 2
            }
        );
    }

    #[test]
    fn a_trimmed_history_keeps_the_shared_prefix() {
        // System prompt [1, 2] survives; the oldest turn [3, 4] was dropped.
        let p = plan(&[1, 2, 3, 4, 5, 6], &[1, 2, 5, 6, 7]);
        assert_eq!(
            p,
            Plan {
                keep: 2,
                rewind: 4,
                prefill: 3
            }
        );
    }

    #[test]
    fn an_identical_sequence_reruns_its_last_token() {
        let p = plan(&[1, 2, 3], &[1, 2, 3]);
        assert_eq!(
            p,
            Plan {
                keep: 2,
                rewind: 1,
                prefill: 1
            }
        );
        assert!(!p.is_noop());
    }

    #[test]
    fn a_shorter_prefix_of_the_cache_rewinds_past_it() {
        let p = plan(&[1, 2, 3, 4], &[1, 2]);
        assert_eq!(
            p,
            Plan {
                keep: 1,
                rewind: 3,
                prefill: 1
            }
        );
    }

    #[test]
    fn an_empty_cache_prefills_everything() {
        let p = plan(&[], &[1, 2, 3]);
        assert_eq!(
            p,
            Plan {
                keep: 0,
                rewind: 0,
                prefill: 3
            }
        );
    }

    #[test]
    fn nothing_wanted_clears_the_cache() {
        let p = plan(&[1, 2], &[]);
        assert_eq!(
            p,
            Plan {
                keep: 0,
                rewind: 2,
                prefill: 0
            }
        );
        assert!(!p.is_noop());
        assert!(plan::<u32>(&[], &[]).is_noop());
    }
}
