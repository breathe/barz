//! SentencePiece BPE (a `.model`, the `ModelProto` a `.litertlm` bundle also embeds), as
//! Google's SentencePiece does it: escape whitespace, split into characters and whole
//! user-defined symbols, merge the adjacent pair whose union is the highest-scoring piece
//! (the leftmost among equals), then look each piece up, falling back to its UTF-8 bytes
//! (or the unknown piece) where the vocabulary has none.

use super::proto::{self, ModelProto, PieceType};
use super::{Error, TokenId, overlaps};
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;

/// The space symbol SentencePiece writes for whitespace: U+2581, LOWER ONE EIGHTH BLOCK.
const SPACE: char = '\u{2581}';

/// A SentencePiece BPE tokenizer.
#[derive(Debug, Clone)]
pub(crate) struct SentencePiece {
    pieces: Vec<proto::Piece>,
    /// Normal, user-defined and unused pieces: those a merge may form.
    mergeable: HashMap<String, TokenId>,
    /// Control, unknown and byte pieces, which are looked up before `mergeable`.
    reserved: HashMap<String, TokenId>,
    /// User-defined symbols, matched whole (longest first) and never merged.
    user_defined: Vec<String>,
    unk: TokenId,
    /// The id of `<0xXX>` for each byte, when the model falls back to bytes.
    bytes: Option<[TokenId; 256]>,
    unk_surface: String,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

impl SentencePiece {
    /// Reads a SentencePiece model (the bytes of a `.model` file).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let m = proto::parse(bytes)?;
        refuse_what_is_not_implemented(&m)?;

        let mut mergeable = HashMap::new();
        let mut reserved = HashMap::new();
        let mut user_defined = Vec::new();
        let mut unk = None;
        for (id, p) in m.pieces.iter().enumerate() {
            let id = TokenId::try_from(id).map_err(|_| Error::Model("more than 2^32 pieces".into()))?;
            let table = match p.kind {
                PieceType::Normal | PieceType::UserDefined | PieceType::Unused => &mut mergeable,
                PieceType::Unknown | PieceType::Control | PieceType::Byte => &mut reserved,
            };
            if table.insert(p.piece.clone(), id).is_some() {
                return Err(Error::Model(format!("piece {:?} appears twice", p.piece)));
            }
            match p.kind {
                PieceType::UserDefined => user_defined.push(p.piece.clone()),
                PieceType::Unknown if unk.replace(id).is_some() => {
                    return Err(Error::Model("more than one unknown piece".into()));
                }
                _ => {}
            }
        }
        let unk = unk.ok_or_else(|| Error::Model("no unknown piece".into()))?;
        // Longest first, so the first that matches at a position is the longest.
        user_defined.sort_by_key(|s| std::cmp::Reverse(s.len()));

        let bytes = if m.byte_fallback {
            let mut ids = [0; 256];
            for (byte, id) in ids.iter_mut().enumerate() {
                let piece = format!("<0x{byte:02X}>");
                *id = match reserved.get(&piece) {
                    Some(&id) if m.pieces[id as usize].kind == PieceType::Byte => id,
                    _ => return Err(Error::Model(format!("byte fallback without the piece {piece}"))),
                };
            }
            Some(ids)
        } else {
            None
        };

        Ok(SentencePiece {
            pieces: m.pieces,
            mergeable,
            reserved,
            user_defined,
            unk,
            bytes,
            unk_surface: m.unk_surface,
            add_dummy_prefix: m.add_dummy_prefix,
            remove_extra_whitespaces: m.remove_extra_whitespaces,
            escape_whitespaces: m.escape_whitespaces,
        })
    }

    /// Control pieces written in the text (`<bos>`) become those pieces, matched whole like
    /// user-defined symbols, as a Hugging Face tokenizer treats its special tokens. Plain
    /// SentencePiece reads them as text; a chat template that writes them (Gemma's) expects
    /// them recognised.
    pub fn with_control_pieces_in_text(mut self) -> Self {
        let control = self.pieces.iter().filter(|p| p.kind == PieceType::Control);
        self.user_defined.extend(control.map(|p| p.piece.clone()));
        self.user_defined.sort_by_key(|s| std::cmp::Reverse(s.len()));
        self
    }

    /// The number of pieces, so ids are `0..vocab_size()`.
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// The id of `piece`, if the vocabulary has it.
    pub fn piece_to_id(&self, piece: &str) -> Option<TokenId> {
        self.reserved.get(piece).or_else(|| self.mergeable.get(piece)).copied()
    }

    /// The text of piece `id`.
    pub fn id_to_piece(&self, id: TokenId) -> Result<&str, Error> {
        self.piece(id).map(|p| p.piece.as_str())
    }

    /// Encodes `text`, adding no beginning or end of sequence.
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        let (normalized, _) = self.normalize_with_spans(text, &[], &[]);
        self.encode_normalized(&normalized, &[], &[], &[])
    }

    pub(crate) fn encode_with_plain_spans(
        &self,
        text: &str,
        plain_spans: &[Range<usize>],
        blocked: &[&str],
    ) -> Vec<TokenId> {
        let blocked_ids: Vec<TokenId> = blocked.iter().filter_map(|p| self.piece_to_id(p)).collect();
        if plain_spans.is_empty() || blocked_ids.is_empty() {
            return self.encode(text);
        }
        let (normalized, norm_spans) = self.normalize_with_spans(text, plain_spans, blocked);
        self.encode_normalized(&normalized, &norm_spans, blocked, &blocked_ids)
    }

    fn encode_normalized(
        &self,
        normalized: &str,
        norm_spans: &[Range<usize>],
        blocked: &[&str],
        blocked_ids: &[TokenId],
    ) -> Vec<TokenId> {
        let mut ids = Vec::new();
        let mut unknown_before = false;
        for (piece, id) in self.bpe(normalized, norm_spans, blocked, blocked_ids) {
            if id != self.unk {
                ids.push(id);
                unknown_before = false;
            } else if let Some(bytes) = &self.bytes {
                ids.extend(piece.bytes().map(|b| bytes[b as usize]));
            } else if !unknown_before {
                // Adjacent unknown pieces become one, as SentencePiece makes them.
                ids.push(id);
                unknown_before = true;
            }
        }
        ids
    }

    /// Decodes `ids` to text, as SentencePiece does: control pieces vanish, the unknown piece
    /// reads as its surface, byte pieces join into UTF-8, and the space symbol is a space.
    pub fn decode(&self, ids: &[TokenId]) -> Result<String, Error> {
        let mut text = String::new();
        let mut pending_bytes = Vec::new();
        let mut first = true;
        for &id in ids {
            let p = self.piece(id)?;
            if p.kind == PieceType::Byte {
                pending_bytes.push(byte_of(&p.piece).ok_or_else(|| Error::Model(format!("byte piece {:?}", p.piece)))?);
                continue;
            }
            if !pending_bytes.is_empty() {
                self.push_surface(&mut text, &String::from_utf8_lossy(&pending_bytes), &mut first);
                pending_bytes.clear();
            }
            match p.kind {
                PieceType::Control => {}
                PieceType::Unknown => {
                    text.push_str(&self.unk_surface);
                    first = false;
                }
                _ => self.push_surface(&mut text, &p.piece, &mut first),
            }
        }
        if !pending_bytes.is_empty() {
            self.push_surface(&mut text, &String::from_utf8_lossy(&pending_bytes), &mut first);
        }
        Ok(text)
    }

    fn push_surface(&self, text: &mut String, piece: &str, first: &mut bool) {
        let piece = if *first && self.add_dummy_prefix {
            piece.strip_prefix(SPACE).unwrap_or(piece)
        } else {
            piece
        };
        if !piece.is_empty() {
            *first = false;
        }
        if self.escape_whitespaces {
            text.extend(piece.chars().map(|c| if c == SPACE { ' ' } else { c }));
        } else {
            text.push_str(piece);
        }
    }

    fn piece(&self, id: TokenId) -> Result<&proto::Piece, Error> {
        self.pieces.get(id as usize).ok_or(Error::UnknownId(id))
    }

    /// The longest user-defined symbol at the start of `s` (at byte offset `at`) that is not
    /// blocked by `plain_spans`.
    fn user_defined_at(&self, s: &str, at: usize, plain_spans: &[Range<usize>], blocked: &[&str]) -> Option<usize> {
        self.user_defined
            .iter()
            .find(|u| {
                s.starts_with(u.as_str()) && !(blocked.contains(&u.as_str()) && overlaps(plain_spans, at, at + u.len()))
            })
            .map(String::len)
    }

    /// SentencePiece's identity normalization: user-defined symbols are kept as they are;
    /// elsewhere spaces may be trimmed and collapsed, and become the space symbol; a dummy
    /// space may lead. Maps `plain_spans` from `text` to the returned normalized buffer.
    fn normalize_with_spans(
        &self,
        text: &str,
        plain_spans: &[Range<usize>],
        blocked: &[&str],
    ) -> (String, Vec<Range<usize>>) {
        let mut out = String::with_capacity(text.len() + 3);
        let mut norm_spans: Vec<Range<usize>> = Vec::new();
        let push_span = |spans: &mut Vec<Range<usize>>, start: usize, end: usize| {
            if start >= end {
                return;
            }
            if let Some(last) = spans.last_mut()
                && last.end == start
            {
                last.end = end;
            } else {
                spans.push(start..end);
            }
        };
        let space = if self.escape_whitespaces { SPACE } else { ' ' };
        let mut rest = text;
        let mut at = 0;
        if self.remove_extra_whitespaces {
            let trimmed = rest.trim_start_matches(' ');
            at += rest.len() - trimmed.len();
            rest = trimmed;
        }
        if rest.is_empty() {
            return (out, norm_spans);
        }
        if self.add_dummy_prefix {
            out.push(space);
        }
        let mut space_before = false;
        while let Some(c) = rest.chars().next() {
            if let Some(len) = self.user_defined_at(rest, at, plain_spans, blocked) {
                let out_start = out.len();
                out.push_str(&rest[..len]);
                if overlaps(plain_spans, at, at + len) {
                    push_span(&mut norm_spans, out_start, out.len());
                }
                rest = &rest[len..];
                at += len;
                space_before = false;
                continue;
            }
            let char_len = c.len_utf8();
            let char_plain = overlaps(plain_spans, at, at + char_len);
            rest = &rest[char_len..];
            at += char_len;
            if c == ' ' {
                if self.remove_extra_whitespaces && space_before {
                    continue;
                }
                let out_start = out.len();
                out.push(space);
                if char_plain {
                    push_span(&mut norm_spans, out_start, out.len());
                }
                space_before = true;
            } else {
                let out_start = out.len();
                out.push(c);
                if char_plain {
                    push_span(&mut norm_spans, out_start, out.len());
                }
                space_before = false;
            }
        }
        if self.remove_extra_whitespaces {
            while out.ends_with(space) {
                out.pop();
            }
            let len = out.len();
            norm_spans.retain_mut(|s| {
                s.end = s.end.min(len);
                s.start < s.end
            });
        }
        (out, norm_spans)
    }

    /// SentencePiece's BPE: the pieces of `normalized`, each with its id (`unk` where the
    /// vocabulary has none). Pieces in `blocked` / `blocked_ids` are neither frozen whole nor
    /// formed by merges wherever their byte range overlaps `norm_spans`.
    fn bpe<'s>(
        &self,
        normalized: &'s str,
        norm_spans: &[Range<usize>],
        blocked: &[&str],
        blocked_ids: &[TokenId],
    ) -> Vec<(&'s str, TokenId)> {
        struct Symbol {
            start: usize,
            len: usize,
            prev: Option<usize>,
            next: Option<usize>,
            frozen: bool,
        }
        // A candidate merge of symbols[left] and the symbol after it, `len` bytes long.
        #[derive(PartialEq)]
        struct Pair {
            score: f32,
            left: usize,
            right: usize,
            len: usize,
        }
        impl Eq for Pair {}
        impl Ord for Pair {
            // Highest score first; among equal scores, the leftmost.
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.score.total_cmp(&other.score).then(other.left.cmp(&self.left))
            }
        }
        impl PartialOrd for Pair {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut symbols: Vec<Symbol> = Vec::new();
        let mut at = 0;
        while at < normalized.len() {
            let rest = &normalized[at..];
            let (len, frozen) = match self.user_defined_at(rest, at, norm_spans, blocked) {
                Some(len) => (len, true),
                None => (rest.chars().next().expect("not empty").len_utf8(), false),
            };
            let index = symbols.len();
            symbols.push(Symbol {
                start: at,
                len,
                prev: index.checked_sub(1),
                next: None,
                frozen,
            });
            if index > 0 {
                symbols[index - 1].next = Some(index);
            }
            at += len;
        }

        // Pieces a merge formed that the vocabulary marks unused: what they were made of.
        let mut unmerge: HashMap<&'s str, (&'s str, &'s str)> = HashMap::new();
        let mut agenda = BinaryHeap::new();
        let text = |s: &Symbol| &normalized[s.start..s.start + s.len];
        let consider = |symbols: &[Symbol],
                        agenda: &mut BinaryHeap<Pair>,
                        unmerge: &mut HashMap<&'s str, (&'s str, &'s str)>,
                        left: Option<usize>,
                        right: Option<usize>| {
            let (Some(left), Some(right)) = (left, right) else {
                return;
            };
            let (l, r) = (&symbols[left], &symbols[right]);
            if l.frozen || r.frozen {
                return;
            }
            let end = r.start + r.len;
            let merged = &normalized[l.start..end];
            if let Some(&id) = self.mergeable.get(merged) {
                if blocked_ids.contains(&id) && overlaps(norm_spans, l.start, end) {
                    return;
                }
                let p = &self.pieces[id as usize];
                agenda.push(Pair {
                    score: p.score,
                    left,
                    right,
                    len: merged.len(),
                });
                if p.kind == PieceType::Unused {
                    unmerge.insert(merged, (text(l), text(r)));
                }
            }
        };
        for i in 1..symbols.len() {
            consider(&symbols, &mut agenda, &mut unmerge, Some(i - 1), Some(i));
        }
        while let Some(top) = agenda.pop() {
            let (l, r) = (&symbols[top.left], &symbols[top.right]);
            // Stale: a symbol merged away since, or changed so the pair is no longer this one.
            if l.len == 0 || r.len == 0 || l.len + r.len != top.len {
                continue;
            }
            let right_next = r.next;
            symbols[top.left].len = top.len;
            symbols[top.left].next = right_next;
            if let Some(n) = right_next {
                symbols[n].prev = Some(top.left);
            }
            symbols[top.right].len = 0;
            let prev = symbols[top.left].prev;
            consider(&symbols, &mut agenda, &mut unmerge, prev, Some(top.left));
            consider(&symbols, &mut agenda, &mut unmerge, Some(top.left), right_next);
        }

        let mut out = Vec::new();
        let mut index = (!symbols.is_empty()).then_some(0);
        while let Some(i) = index {
            let s = &symbols[i];
            self.resegment(text(s), s.start, s.frozen, &unmerge, norm_spans, blocked_ids, &mut out);
            index = s.next;
        }
        out
    }

    /// A piece the vocabulary marks unused is emitted as the two pieces it was merged from.
    #[allow(clippy::too_many_arguments)]
    fn resegment<'s>(
        &self,
        piece: &'s str,
        start: usize,
        frozen: bool,
        unmerge: &HashMap<&'s str, (&'s str, &'s str)>,
        norm_spans: &[Range<usize>],
        blocked_ids: &[TokenId],
        out: &mut Vec<(&'s str, TokenId)>,
    ) {
        let mut id = self.piece_to_id(piece).unwrap_or(self.unk);
        if !frozen && blocked_ids.contains(&id) && overlaps(norm_spans, start, start + piece.len()) {
            id = self.unk;
        }
        if self.pieces[id as usize].kind == PieceType::Unused
            && let Some(&(left, right)) = unmerge.get(piece)
        {
            self.resegment(left, start, false, unmerge, norm_spans, blocked_ids, out);
            self.resegment(right, start + left.len(), false, unmerge, norm_spans, blocked_ids, out);
            return;
        }
        out.push((piece, id));
    }
}

fn refuse_what_is_not_implemented(m: &ModelProto) -> Result<(), Error> {
    let refuse = |what: &str| {
        Err(Error::Model(format!(
            "{what}, which barz's tokenizer does not implement"
        )))
    };
    if m.model_type != 2 {
        let kind = match m.model_type {
            1 => "a unigram model",
            3 => "a word model",
            4 => "a character model",
            _ => "an unknown model type",
        };
        return refuse(kind);
    }
    if !m.precompiled_charsmap.is_empty() || !m.normalization_rule_tsv.is_empty() {
        return refuse(&format!("normalization {:?} (not identity)", m.normalizer_name));
    }
    if m.treat_whitespace_as_suffix {
        return refuse("whitespace treated as a suffix");
    }
    if m.has_denormalizer {
        return refuse("a denormalizer");
    }
    Ok(())
}

/// The byte of a `<0xXX>` piece.
fn byte_of(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}
