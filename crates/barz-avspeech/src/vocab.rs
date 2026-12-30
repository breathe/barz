//! Model-specific vocabulary helper for encoding candidate transcripts into token IDs
//! without assuming Whisper or any fixed tokenizer.

use crate::{Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// SentencePiece-style (`▁` word-boundary) model-specific vocabulary loaded from a model's
/// `vocab.json` (`{"piece": token_id}`).
#[derive(Debug, Clone)]
pub struct TokenVocab {
    piece_to_id: BTreeMap<String, u32>,
    id_to_piece: BTreeMap<u32, String>,
    max_piece_chars: usize,
    bos_token_id: u32,
    eos_token_id: u32,
    pad_token_id: u32,
}

impl TokenVocab {
    /// Load a `vocab.json` mapping token strings to non-negative integer IDs.
    pub fn from_file(path: &Path, bos_token_id: u32, eos_token_id: u32, pad_token_id: u32) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json(&text, bos_token_id, eos_token_id, pad_token_id)
    }

    pub fn from_json(text: &str, bos_token_id: u32, eos_token_id: u32, pad_token_id: u32) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("invalid vocab JSON: {e}")))?;
        let obj = v
            .as_object()
            .ok_or_else(|| Error::Config("vocab.json root must be an object".into()))?;
        let mut pairs = Vec::with_capacity(obj.len());
        for (piece, id_val) in obj {
            let id = id_val
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| Error::Config(format!("vocab entry {piece:?} must map to u32")))?;
            pairs.push((piece.clone(), id));
        }
        Self::from_pairs(pairs, bos_token_id, eos_token_id, pad_token_id)
    }

    pub fn from_pairs(
        pairs: impl IntoIterator<Item = (String, u32)>,
        bos_token_id: u32,
        eos_token_id: u32,
        pad_token_id: u32,
    ) -> Result<Self> {
        let mut piece_to_id = BTreeMap::new();
        let mut id_to_piece = BTreeMap::new();
        let mut max_piece_chars = 0usize;
        for (piece, id) in pairs {
            max_piece_chars = max_piece_chars.max(piece.chars().count());
            piece_to_id.insert(piece.clone(), id);
            id_to_piece.insert(id, piece);
        }
        if piece_to_id.is_empty() {
            return Err(Error::Config("vocabulary must not be empty".into()));
        }
        Ok(Self {
            piece_to_id,
            id_to_piece,
            max_piece_chars,
            bos_token_id,
            eos_token_id,
            pad_token_id,
        })
    }

    pub fn len(&self) -> usize {
        self.piece_to_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.piece_to_id.is_empty()
    }

    pub fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    /// Encode normalized candidate text into model-specific token IDs using greedy longest-match
    /// subword segmentation with `▁` (`\u{2581}`) word prefixes. Refuses out-of-vocabulary
    /// characters rather than silently dropping them.
    pub fn encode_text(&self, text: &str, append_eos: bool) -> Result<Vec<u32>> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(Error::Input("candidate text must not be empty".into()));
        }
        let mut normalized = String::with_capacity(trimmed.len() + 4);
        for word in trimmed.split_whitespace() {
            normalized.push('\u{2581}');
            normalized.push_str(word);
        }

        let chars: Vec<char> = normalized.chars().collect();
        let mut ids = Vec::new();
        let mut pos = 0usize;
        while pos < chars.len() {
            let max_end = (pos + self.max_piece_chars).min(chars.len());
            let mut matched: Option<(usize, u32)> = None;
            for end in (pos + 1..=max_end).rev() {
                let candidate: String = chars[pos..end].iter().collect();
                if let Some(&id) = self.piece_to_id.get(&candidate) {
                    matched = Some((end, id));
                    break;
                }
            }
            match matched {
                Some((next_pos, id)) => {
                    ids.push(id);
                    pos = next_pos;
                }
                None => {
                    return Err(Error::Input(format!(
                        "character {:?} at offset {pos} has no token in model vocabulary",
                        chars[pos]
                    )));
                }
            }
        }
        if append_eos {
            ids.push(self.eos_token_id);
        }
        Ok(ids)
    }

    /// Decode model token IDs back into readable text (skipping BOS/EOS/PAD special IDs).
    pub fn decode_ids(&self, ids: &[u32]) -> String {
        let mut raw = String::new();
        for &id in ids {
            if id == self.bos_token_id || id == self.eos_token_id || id == self.pad_token_id {
                continue;
            }
            if let Some(piece) = self.id_to_piece.get(&id) {
                raw.push_str(piece);
            }
        }
        raw.replace('\u{2581}', " ").trim().to_string()
    }
}
