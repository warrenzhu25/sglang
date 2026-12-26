//! Exact incremental prefix encoding for multi-turn prompts (`sglang#50501`).
//!
//! Multi-turn chat / agent workloads re-send the entire conversation history on
//! every turn, appending only a short new suffix. Re-tokenizing a 16K-token
//! prompt from scratch dominates frontend CPU latency on the TTFT critical path.
//!
//! This module caches recent encoded prompts (raw text, token IDs, and exact
//! cumulative byte offsets) and, when a new prompt extends a cached one, reuses
//! the cached token IDs up to a mathematically proven BPE-safe cut boundary and
//! encodes only the appended suffix.
//!
//! # Exactness invariant
//! Incremental encoding is enabled only when `tokenizer.json` passes a strict
//! startup proof (`IncrementalPlan::from_spec`):
//! - Standard BPE (`dropout: null`, no subword affixes, `ignore_merges: false`,
//!   `byte_level: false`), `byte_fallback: true` with complete `<0x00>..=<0xFF>`
//!   and `▁` coverage, and no `<0xXX>` token participating in any merge or added
//!   token (so no character is ever silently dropped and every byte is faithfully
//!   accounted for).
//! - Normalizer is strictly `Replace(" " -> "▁")` (no `Prepend`, `NFC`, etc.),
//!   `pre_tokenizer` is `null`, `piece_normalizer` / `truncation` / `padding` are
//!   `null`.
//! - No `added_token` uses `lstrip`, `rstrip`, or `single_word`, and no
//!   `normalized: true` added token contains spaces or `▁`.
//! - Prompts containing a literal `▁` (U+2581) bypass the cache completely.
//! - A cut at byte offset `cut` is accepted only when `bytes[cut] == b' '`,
//!   `bytes[cut - 1] != b' '`, `cut` is an exact token boundary in the cached
//!   prompt, and no vocabulary token with an interior `c▁` (`c != '▁'`) nor any
//!   multi-byte added token spans `cut`.

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

const METASPACE: char = '\u{2581}';
const ANCHOR_LEN: usize = 256;
const MIN_REUSE_BYTES: usize = 256;
const MAX_BUCKET_PROBE: usize = 16;
const MAX_VOCAB_ID: usize = 2_000_000;
/// Cap raw length so normalized length (`' '` -> 3-byte `'▁'`) always fits in `u32`.
const MAX_TEXT_BYTES: usize = (u32::MAX as usize) / 3;

pub(crate) const DEFAULT_MAX_ENTRIES: usize = 256;
pub(crate) const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

/// A vocabulary or added token that could span a `non-space | space` boundary.
#[derive(Debug, Clone)]
struct CrossPattern {
    left: Box<[u8]>,
    right: Box<[u8]>,
}

/// Startup-verified rules for exact incremental BPE encoding.
#[derive(Debug)]
pub(crate) struct IncrementalPlan {
    /// Static raw byte length per token ID; `0` is a sentinel meaning
    /// uncacheable / unknown / ambiguous.
    token_byte_lens: Box<[u16]>,
    /// Cross-boundary patterns bucketed by the byte immediately preceding `cut`.
    cross_by_prev_byte: Box<[Vec<CrossPattern>; 256]>,
}

impl IncrementalPlan {
    /// Validate `spec` (a merged `tokenizer.json` value) and build an exact
    /// incremental plan, or return `None` if the tokenizer does not satisfy
    /// every precondition.
    pub(crate) fn from_spec(
        spec: &serde_json::Value,
        lookup_id: impl Fn(&str) -> Option<u32>,
    ) -> Option<Self> {
        // 1. Version & top-level pipeline checks.
        if let Some(version) = spec.get("version").filter(|v| !v.is_null()) {
            let v = version.as_str()?;
            if v != "1.0" && v != "2.0" {
                return None;
            }
        }
        if !is_absent_or_null(spec.get("piece_normalizer"))
            || !is_absent_or_null(spec.get("pre_tokenizer"))
            || !is_absent_or_null(spec.get("truncation"))
            || !is_absent_or_null(spec.get("padding"))
        {
            return None;
        }
        if !is_space_to_metaspace_normalizer(&spec["normalizer"]) {
            return None;
        }

        // 2. BPE model checks.
        let model = spec.get("model")?;
        if model.get("type")?.as_str()? != "BPE" {
            return None;
        }
        if !is_absent_or_null(model.get("dropout"))
            || !is_absent_or_empty_str(model.get("continuing_subword_prefix"))
            || !is_absent_or_empty_str(model.get("end_of_word_suffix"))
            || !is_absent_or_false(model.get("ignore_merges"))
            || !is_absent_or_false(model.get("byte_level"))
        {
            return None;
        }
        if model.get("byte_fallback").and_then(serde_json::Value::as_bool) != Some(true) {
            return None;
        }

        let vocab = model.get("vocab")?.as_object()?;
        if vocab.get("\u{2581}").is_none() {
            return None;
        }
        for byte in 0u8..=255 {
            let key = format!("<0x{byte:02X}>");
            if vocab.get(&key).is_some() {
                continue;
            }
            // Real Gemma checkpoints may omit e.g. `<0x09>` when the single
            // ASCII character (`\t`) is directly in `vocab` (`' '` is covered
            // by `'▁'`). Non-ASCII bytes must always have `<0xNN>`.
            if byte == b' ' {
                continue;
            }
            if byte.is_ascii() {
                let mut buf = [0u8; 4];
                let ch_str = (byte as char).encode_utf8(&mut buf);
                if vocab.get(&*ch_str).is_some() {
                    continue;
                }
            }
            return None;
        }

        // 3. Reject any merge involving or producing a `<0xXX>` byte-fallback token.
        let merges = model.get("merges")?.as_array()?;
        for merge in merges {
            let (lhs, rhs) = parse_merge_pair(merge)?;
            if is_byte_fallback_token(lhs) || is_byte_fallback_token(rhs) {
                return None;
            }
            if lhs.len() + rhs.len() == 6 {
                let combined = format!("{lhs}{rhs}");
                if is_byte_fallback_token(&combined) {
                    return None;
                }
            }
        }

        // 4. Validate added_tokens and resolve their effective IDs.
        let added_entries = match spec.get("added_tokens") {
            None | Some(serde_json::Value::Null) => &[][..],
            Some(v) => v.as_array()?.as_slice(),
        };
        let mut resolved_added: Vec<(&str, u32)> = Vec::with_capacity(added_entries.len());
        for entry in added_entries {
            let content = entry.get("content")?.as_str()?;
            if content.is_empty() || is_byte_fallback_token(content) {
                return None;
            }
            if !is_absent_or_false(entry.get("lstrip"))
                || !is_absent_or_false(entry.get("rstrip"))
                || !is_absent_or_false(entry.get("single_word"))
            {
                return None;
            }
            // Conservatively treat missing `normalized` as true.
            let normalized = match entry.get("normalized") {
                Some(v) => v.as_bool()?,
                None => true,
            };
            if normalized && (content.contains(' ') || content.contains(METASPACE)) {
                return None;
            }
            let effective_id = lookup_id(content)?;
            resolved_added.push((content, effective_id));
        }

        // 5. Build static token byte-length table and cross-boundary pattern buckets.
        let unk_token = match model.get("unk_token") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => Some(v.as_str()?),
        };

        let mut max_id: usize = 0;
        for (piece, id_val) in vocab {
            if piece.is_empty() {
                return None;
            }
            let id = usize::try_from(id_val.as_u64()?).ok()?;
            if id > MAX_VOCAB_ID {
                return None;
            }
            max_id = max_id.max(id);
        }
        for &(_, id) in &resolved_added {
            let id = id as usize;
            if id > MAX_VOCAB_ID {
                return None;
            }
            max_id = max_id.max(id);
        }

        let mut token_byte_lens = vec![0u16; max_id + 1];
        let mut seen_id = vec![false; max_id + 1];
        let mut cross_by_prev_byte: Box<[Vec<CrossPattern>; 256]> =
            vec![Vec::new(); 256].into_boxed_slice().try_into().ok()?;

        for (piece, id_val) in vocab {
            let id = id_val.as_u64()? as usize;
            // Reject duplicate numeric IDs in `model.vocab`: BPE merges index by
            // token ID, so two pieces sharing an ID can alias merges across cuts.
            if seen_id[id] {
                return None;
            }
            let raw_len: u16 = if is_byte_fallback_token(piece) {
                1
            } else if unk_token == Some(piece.as_str()) {
                0
            } else {
                let raw = piece.replace(METASPACE, " ");
                u16::try_from(raw.len()).ok()?
            };
            token_byte_lens[id] = raw_len;
            seen_id[id] = true;

            // Record every interior `c▁` (c != '▁') cut inside this vocab piece.
            for (pos, ch) in piece.char_indices() {
                if pos > 0 && ch == METASPACE {
                    let prev_char = piece[..pos].chars().next_back()?;
                    if prev_char != METASPACE {
                        let left = piece[..pos].replace(METASPACE, " ").into_bytes();
                        let right = piece[pos..].replace(METASPACE, " ").into_bytes();
                        let bucket = *left.last()? as usize;
                        cross_by_prev_byte[bucket].push(CrossPattern {
                            left: left.into_boxed_slice(),
                            right: right.into_boxed_slice(),
                        });
                    }
                }
            }
        }

        for (content, id) in resolved_added {
            let id = id as usize;
            if !content.contains(METASPACE) {
                let raw_len = u16::try_from(content.len()).ok()?;
                if seen_id[id] && token_byte_lens[id] != raw_len {
                    token_byte_lens[id] = 0;
                } else {
                    token_byte_lens[id] = raw_len;
                    seen_id[id] = true;
                }
            }
            // Record every interior `non-space | space` boundary inside added_tokens.
            let bytes = content.as_bytes();
            for pos in 1..bytes.len() {
                if bytes[pos] == b' ' && bytes[pos - 1] != b' ' {
                    let bucket = bytes[pos - 1] as usize;
                    cross_by_prev_byte[bucket].push(CrossPattern {
                        left: bytes[..pos].to_vec().into_boxed_slice(),
                        right: bytes[pos..].to_vec().into_boxed_slice(),
                    });
                }
            }
        }

        Some(Self {
            token_byte_lens: token_byte_lens.into_boxed_slice(),
            cross_by_prev_byte,
        })
    }

    /// Build `end_offsets` of length `ids.len() + 1` where `end_offsets[0] == 0`
    /// and `end_offsets[k]` is the cumulative raw byte offset after `ids[..k]`.
    /// Returns `None` if any token has an unknown/ambiguous length (`0`) or the
    /// final offset does not match `expected_bytes`.
    fn build_end_offsets(&self, ids: &[i32], expected_bytes: usize) -> Option<Box<[u32]>> {
        let mut offsets = Vec::with_capacity(ids.len() + 1);
        offsets.push(0u32);
        let mut cur: usize = 0;
        for &id in ids {
            let uid = usize::try_from(id).ok()?;
            let len = *self.token_byte_lens.get(uid)? as usize;
            if len == 0 {
                return None;
            }
            cur = cur.checked_add(len)?;
            offsets.push(u32::try_from(cur).ok()?);
        }
        if cur != expected_bytes {
            return None;
        }
        Some(offsets.into_boxed_slice())
    }

    /// Whether `cut` is a proven BPE-safe boundary in `bytes` (which must not
    /// contain literal `'▁'`).
    #[inline]
    fn is_safe_cut(&self, bytes: &[u8], cut: usize) -> bool {
        if cut == 0 || cut >= bytes.len() || bytes[cut] != b' ' {
            return false;
        }
        let prev = bytes[cut - 1];
        if prev == b' ' {
            return false;
        }
        let tail_len = bytes.len() - cut;
        for pat in &self.cross_by_prev_byte[prev as usize] {
            if cut >= pat.left.len()
                && tail_len >= pat.right.len()
                && &bytes[cut - pat.left.len()..cut] == &pat.left[..]
                && &bytes[cut..cut + pat.right.len()] == &pat.right[..]
            {
                return false;
            }
        }
        true
    }
}

struct CachedPrompt {
    id: u64,
    anchor: u64,
    text: Box<str>,
    ids: Box<[i32]>,
    end_offsets: Box<[u32]>,
    byte_size: usize,
}

#[derive(Default)]
struct CacheInner {
    next_id: u64,
    total_bytes: usize,
    /// MRU at the back, LRU at the front.
    lru: VecDeque<Arc<CachedPrompt>>,
    /// Anchor hash -> entry IDs (MRU at the back).
    buckets: HashMap<u64, Vec<u64>>,
    /// Entry ID -> entry for O(1) lookup from bucket IDs.
    by_id: HashMap<u64, Arc<CachedPrompt>>,
}

impl CacheInner {
    fn clear(&mut self) {
        self.total_bytes = 0;
        self.lru.clear();
        self.buckets.clear();
        self.by_id.clear();
    }

    fn evict_lru(&mut self) {
        if let Some(evicted) = self.lru.pop_front() {
            self.total_bytes = self.total_bytes.saturating_sub(evicted.byte_size);
            self.by_id.remove(&evicted.id);
            if let Some(bucket) = self.buckets.get_mut(&evicted.anchor) {
                bucket.retain(|&id| id != evicted.id);
                if bucket.is_empty() {
                    self.buckets.remove(&evicted.anchor);
                }
            }
        }
    }

    fn promote_mru(&mut self, id: u64, anchor: u64) {
        if let Some(pos) = self.lru.iter().position(|e| e.id == id)
            && let Some(entry) = self.lru.remove(pos)
        {
            self.lru.push_back(entry);
        }
        if let Some(bucket) = self.buckets.get_mut(&anchor)
            && let Some(pos) = bucket.iter().position(|&eid| eid == id)
        {
            bucket.remove(pos);
            bucket.push(id);
        }
    }
}

pub(crate) enum LookupResult {
    Exact(Vec<i32>),
    Prefix {
        prefix_ids: Vec<i32>,
        cut_byte: usize,
    },
    Miss,
}

/// Thread-safe, bounded LRU cache of recently encoded prompts for exact
/// incremental multi-turn tokenization.
pub(crate) struct IncrementalPrefixCache {
    plan: IncrementalPlan,
    max_entries: usize,
    max_bytes: usize,
    inner: Mutex<CacheInner>,
}

impl IncrementalPrefixCache {
    pub(crate) fn new(plan: IncrementalPlan, max_entries: usize, max_bytes: usize) -> Self {
        Self {
            plan,
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(MIN_REUSE_BYTES),
            inner: Mutex::new(CacheInner::default()),
        }
    }

    #[cfg(test)]
    pub(crate) fn poison_for_test(&self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = self.inner.lock().unwrap();
            panic!("simulated panic while holding cache lock");
        }));
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, CacheInner> {
        match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                let mut g = poisoned.into_inner();
                g.clear();
                self.inner.clear_poison();
                g
            }
        }
    }

    /// Look up the longest reusable prefix for `new_text` without holding the
    /// mutex during prefix comparison or cut-point validation.
    pub(crate) fn lookup(&self, new_text: &str) -> LookupResult {
        if new_text.len() < MIN_REUSE_BYTES
            || new_text.len() > MAX_TEXT_BYTES
            || new_text.contains(METASPACE)
        {
            return LookupResult::Miss;
        }
        let anchor = anchor_hash(new_text.as_bytes());

        // Snapshot up to MAX_BUCKET_PROBE most-recent Arc candidates under lock.
        let candidates: Vec<Arc<CachedPrompt>> = {
            let guard = self.lock_inner();
            match guard.buckets.get(&anchor) {
                None => return LookupResult::Miss,
                Some(ids) => ids
                    .iter()
                    .rev()
                    .take(MAX_BUCKET_PROBE)
                    .filter_map(|id| guard.by_id.get(id).cloned())
                    .collect(),
            }
        };

        let new_bytes = new_text.as_bytes();
        let mut best: Option<(&Arc<CachedPrompt>, usize)> = None;
        for entry in &candidates {
            let lcp = common_prefix_bytes(entry.text.as_bytes(), new_bytes);
            if lcp == entry.text.len() && lcp == new_bytes.len() {
                let mut guard = self.lock_inner();
                guard.promote_mru(entry.id, entry.anchor);
                return LookupResult::Exact(entry.ids.to_vec());
            }
            if lcp >= MIN_REUSE_BYTES && best.is_none_or(|(_, best_lcp)| lcp > best_lcp) {
                best = Some((entry, lcp));
            }
        }

        let Some((entry, lcp)) = best else {
            return LookupResult::Miss;
        };

        // Binary search for largest token index `k` with `end_offsets[k] <= lcp`.
        let k_max = entry
            .end_offsets
            .partition_point(|&off| (off as usize) <= lcp)
            .saturating_sub(1);
        for k in (1..=k_max).rev() {
            let cut = entry.end_offsets[k] as usize;
            if cut < MIN_REUSE_BYTES {
                break;
            }
            if self.plan.is_safe_cut(new_bytes, cut) {
                return LookupResult::Prefix {
                    prefix_ids: entry.ids[..k].to_vec(),
                    cut_byte: cut,
                };
            }
        }

        LookupResult::Miss
    }

    /// Store `(text, ids)` in the cache if it is eligible and fits within the
    /// memory budget.
    pub(crate) fn insert(&self, text: &str, ids: &[i32]) {
        if text.len() < MIN_REUSE_BYTES
            || text.len() > MAX_TEXT_BYTES
            || text.contains(METASPACE)
        {
            return;
        }
        let Some(end_offsets) = self.plan.build_end_offsets(ids, text.len()) else {
            return;
        };
        let Some(byte_size) = ids
            .len()
            .checked_mul(4)
            .and_then(|a| end_offsets.len().checked_mul(4).and_then(|b| a.checked_add(b)))
            .and_then(|ab| ab.checked_add(text.len()))
        else {
            return;
        };
        if byte_size > self.max_bytes {
            return;
        }
        let anchor = anchor_hash(text.as_bytes());

        // Allocate boxed payload outside the lock.
        let boxed_text: Box<str> = text.into();
        let boxed_ids: Box<[i32]> = ids.into();

        let mut guard = self.lock_inner();

        // Deduplicate identical prompt already in the bucket and promote it.
        if let Some(existing_id) = guard.buckets.get(&anchor).and_then(|bucket| {
            bucket
                .iter()
                .rev()
                .take(MAX_BUCKET_PROBE)
                .copied()
                .find(|id| guard.by_id.get(id).is_some_and(|e| e.text.as_ref() == text))
        }) {
            guard.promote_mru(existing_id, anchor);
            return;
        }

        while guard.lru.len() >= self.max_entries
            || guard.total_bytes.saturating_add(byte_size) > self.max_bytes
        {
            if guard.lru.is_empty() {
                break;
            }
            guard.evict_lru();
        }

        let mut id = guard.next_id.wrapping_add(1);
        while guard.by_id.contains_key(&id) {
            id = id.wrapping_add(1);
        }
        guard.next_id = id;
        let entry = Arc::new(CachedPrompt {
            id,
            anchor,
            text: boxed_text,
            ids: boxed_ids,
            end_offsets,
            byte_size,
        });
        guard.total_bytes += byte_size;
        guard.by_id.insert(id, Arc::clone(&entry));
        guard.buckets.entry(anchor).or_default().push(id);
        guard.lru.push_back(entry);
    }
}

fn is_absent_or_null(v: Option<&serde_json::Value>) -> bool {
    matches!(v, None | Some(serde_json::Value::Null))
}

fn is_absent_or_false(v: Option<&serde_json::Value>) -> bool {
    matches!(
        v,
        None | Some(serde_json::Value::Null) | Some(serde_json::Value::Bool(false))
    )
}

fn is_absent_or_empty_str(v: Option<&serde_json::Value>) -> bool {
    match v {
        None | Some(serde_json::Value::Null) => true,
        Some(serde_json::Value::String(s)) => s.is_empty(),
        _ => false,
    }
}

fn is_space_to_metaspace_normalizer(mut norm: &serde_json::Value) -> bool {
    while norm.get("type").and_then(serde_json::Value::as_str) == Some("Sequence") {
        match norm
            .get("normalizers")
            .and_then(serde_json::Value::as_array)
            .map(Vec::as_slice)
        {
            Some([single]) => norm = single,
            _ => return false,
        }
    }
    norm.get("type").and_then(serde_json::Value::as_str) == Some("Replace")
        && norm
            .get("pattern")
            .and_then(|p| p.get("String"))
            .and_then(serde_json::Value::as_str)
            == Some(" ")
        && norm.get("content").and_then(serde_json::Value::as_str) == Some("\u{2581}")
}

fn is_byte_fallback_token(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 6
        && b[0] == b'<'
        && b[1] == b'0'
        && b[2] == b'x'
        && b[5] == b'>'
        && is_upper_hex(b[3])
        && is_upper_hex(b[4])
}

fn is_upper_hex(b: u8) -> bool {
    b.is_ascii_digit() || (b'A'..=b'F').contains(&b)
}

fn parse_merge_pair(v: &serde_json::Value) -> Option<(&str, &str)> {
    if let Some(s) = v.as_str() {
        s.split_once(' ')
    } else if let Some(arr) = v.as_array() {
        if arr.len() == 2 {
            Some((arr[0].as_str()?, arr[1].as_str()?))
        } else {
            None
        }
    } else {
        None
    }
}

fn anchor_hash(bytes: &[u8]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes[..ANCHOR_LEN.min(bytes.len())].hash(&mut hasher);
    hasher.finish()
}

fn common_prefix_bytes(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= len && a[i..i + 8] == b[i..i + 8] {
        i += 8;
    }
    while i < len && a[i] == b[i] {
        i += 1;
    }
    i
}
