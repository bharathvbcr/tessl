//! Shared crate-private BPE hashing, vocabulary index, merge table, and
//! doubly-linked min-heap merge engine used by [`crate::embedgemma2_tok`] and
//! [`crate::whisper_tok`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub(crate) const NONE: u32 = u32::MAX;
pub(crate) const EMPTY_KEY: u64 = u64::MAX;

pub(crate) fn hash_bytes(b: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ b.len() as u64;
    let (words, rest) = b.as_chunks::<8>();
    for c in words {
        let w = u64::from_le_bytes(*c);
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    for &x in rest {
        h = (h.rotate_left(5) ^ u64::from(x)).wrapping_mul(K);
    }
    h ^ (h >> 29)
}

/// Returned by [`VocabIndex::build`] when two vocabulary ids hold the same text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DuplicateVocabEntry {
    pub(crate) first_id: u32,
    pub(crate) second_id: u32,
}

/// An open-addressing table from a token's text to its id.
pub(crate) struct VocabIndex {
    pub(crate) slots: Vec<u32>,
    mask: usize,
}

impl VocabIndex {
    pub(crate) fn build(arena: &[u8], spans: &[(u32, u32)]) -> Result<Self, DuplicateVocabEntry> {
        let count = spans.iter().filter(|&&(s, _)| s != NONE).count();
        let slots = (count.max(1) * 2).next_power_of_two().max(16);
        let mask = slots - 1;
        let mut table = vec![0u32; slots];
        for (id, &(s, e)) in spans.iter().enumerate() {
            if s == NONE {
                continue;
            }
            let bytes = &arena[s as usize..e as usize];
            let mut i = hash_bytes(bytes) as usize & mask;
            loop {
                let cur = table[i];
                if cur == 0 {
                    table[i] = id as u32 + 1;
                    break;
                }
                let (cs, ce) = spans[cur as usize - 1];
                if &arena[cs as usize..ce as usize] == bytes {
                    return Err(DuplicateVocabEntry {
                        first_id: cur - 1,
                        second_id: id as u32,
                    });
                }
                i = (i + 1) & mask;
            }
        }
        Ok(Self { slots: table, mask })
    }

    #[inline]
    pub(crate) fn lookup(&self, arena: &[u8], spans: &[(u32, u32)], key: &[u8]) -> Option<u32> {
        let mut i = hash_bytes(key) as usize & self.mask;
        loop {
            let cur = self.slots[i];
            if cur == 0 {
                return None;
            }
            let (cs, ce) = spans[cur as usize - 1];
            if &arena[cs as usize..ce as usize] == key {
                return Some(cur - 1);
            }
            i = (i + 1) & self.mask;
        }
    }
}

/// One slot of the merge table: the pair, its rank, and the merged token.
#[derive(Clone, Copy)]
pub(crate) struct MergeSlot {
    key: u64,
    rank: u32,
    new: u32,
}

/// The merge table: `(left id, right id) -> (rank, merged id)`, in open
/// addressing with the key and value in one slot (one cache line per probe),
/// behind a bit filter small enough for the cache that answers most absent
/// pairs (nearly every adjacent pair of a text is absent) without touching the
/// table.
pub(crate) struct MergeTable {
    slots: Vec<MergeSlot>,
    shift: u32,
    filter: Vec<u64>,
    filter_shift: u32,
}

impl MergeTable {
    pub(crate) fn with_capacity(entries: usize) -> Self {
        let slots = (entries.max(1) * 2).next_power_of_two().max(16);
        // 16 bits per entry, at least 64.
        let bits = (entries.max(1) * 16).next_power_of_two().max(64);
        Self {
            slots: vec![
                MergeSlot {
                    key: EMPTY_KEY,
                    rank: 0,
                    new: 0,
                };
                slots
            ],
            shift: 64 - slots.trailing_zeros(),
            filter: vec![0; bits / 64],
            filter_shift: 64 - bits.trailing_zeros(),
        }
    }

    #[inline]
    fn slot(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    #[inline]
    fn filter_bit(&self, key: u64) -> usize {
        (key.wrapping_mul(0xD6E8_FEB8_6659_FD93) >> self.filter_shift) as usize
    }

    #[inline]
    fn key(a: u32, b: u32) -> u64 {
        (u64::from(a) << 32) | u64::from(b)
    }

    /// Insert; a pair already present is overwritten, as the library's
    /// `HashMap` collect does (the later merge line wins).
    pub(crate) fn insert(&mut self, a: u32, b: u32, rank: u32, new: u32) {
        let key = Self::key(a, b);
        let bit = self.filter_bit(key);
        self.filter[bit / 64] |= 1 << (bit % 64);
        let mask = self.slots.len() - 1;
        let mut i = self.slot(key);
        loop {
            let s = &mut self.slots[i];
            if s.key == EMPTY_KEY || s.key == key {
                *s = MergeSlot { key, rank, new };
                return;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn get(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let key = Self::key(a, b);
        let bit = self.filter_bit(key);
        if self.filter[bit / 64] & (1 << (bit % 64)) == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut i = self.slot(key);
        loop {
            let s = self.slots[i];
            if s.key == key {
                return Some((s.rank, s.new));
            }
            if s.key == EMPTY_KEY {
                return None;
            }
            i = (i + 1) & mask;
        }
    }
}

/// A BPE symbol in the merge list (the library's `Symbol`).
#[derive(Clone, Copy)]
pub(crate) struct Symbol {
    pub(crate) c: u32,
    pub(crate) prev: i32,
    pub(crate) next: i32,
    pub(crate) len: u32,
}

/// The working buffers of one encode, reused across its pieces.
#[derive(Default)]
pub(crate) struct Scratch {
    pub(crate) symbols: Vec<Symbol>,
    heap: BinaryHeap<Reverse<(u32, u32, u32)>>,
}

/// Link `next` pointers on `scratch.symbols`, run the min-heap BPE merge loop
/// against `merges`, and append the surviving token ids to `out`.
#[inline]
pub(crate) fn merge_symbols(merges: &MergeTable, scratch: &mut Scratch, out: &mut Vec<u32>) {
    let syms = &mut scratch.symbols;
    let n = syms.len();
    if n == 0 {
        return;
    }
    for (i, s) in syms.iter_mut().enumerate() {
        s.next = if i + 1 < n { i as i32 + 1 } else { -1 };
    }

    // The library's `Word::merge_all`: a min-heap on (rank, position).
    let heap = &mut scratch.heap;
    heap.clear();
    for i in 0..n - 1 {
        if let Some((rank, new)) = merges.get(syms[i].c, syms[i + 1].c) {
            heap.push(Reverse((rank, i as u32, new)));
        }
    }
    while let Some(Reverse((_, pos, new))) = heap.pop() {
        let pos = pos as usize;
        if syms[pos].len == 0 || syms[pos].next == -1 {
            continue;
        }
        let next_pos = syms[pos].next as usize;
        let right = syms[next_pos];
        // An entry whose pair has since changed is stale.
        match merges.get(syms[pos].c, right.c) {
            Some((_, n2)) if n2 == new => {}
            _ => continue,
        }
        syms[pos].c = new;
        syms[pos].len += right.len;
        syms[pos].next = right.next;
        syms[next_pos].len = 0;
        if right.next > -1 && (right.next as usize) < n {
            syms[right.next as usize].prev = pos as i32;
        }
        let cur = syms[pos];
        if cur.prev >= 0 {
            let prev = syms[cur.prev as usize];
            if let Some((rank, nn)) = merges.get(prev.c, cur.c) {
                heap.push(Reverse((rank, cur.prev as u32, nn)));
            }
        }
        if cur.next >= 0 && (cur.next as usize) < n {
            let next = syms[cur.next as usize];
            if let Some((rank, nn)) = merges.get(cur.c, next.c) {
                heap.push(Reverse((rank, pos as u32, nn)));
            }
        }
    }
    out.extend(syms.iter().filter(|s| s.len != 0).map(|s| s.c));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_table_handles_collisions_and_overwrites() {
        let mut t = MergeTable::with_capacity(5000);
        for i in 0..5000u32 {
            t.insert(i.wrapping_mul(2_654_435_761) >> 12, i, i, i + 1);
        }
        for i in 0..5000u32 {
            assert_eq!(t.get(i.wrapping_mul(2_654_435_761) >> 12, i), Some((i, i + 1)));
        }
        assert_eq!(t.get(7, 7_000_000), None);
        t.insert(1, 2, 10, 20);
        t.insert(1, 2, 11, 21);
        assert_eq!(t.get(1, 2), Some((11, 21)), "the later line wins");
        assert_eq!(t.get(2, 1), None);
    }

    #[test]
    fn vocab_index_lookup_finds_present_and_rejects_absent() {
        let arena = b"alpha_beta_gamma_longer_token_text";
        let spans = [(0, 5), (6, 10), (11, 16), (17, 34)];
        let idx = VocabIndex::build(arena, &spans).unwrap();
        assert_eq!(idx.lookup(arena, &spans, b"alpha"), Some(0));
        assert_eq!(idx.lookup(arena, &spans, b"beta"), Some(1));
        assert_eq!(idx.lookup(arena, &spans, b"gamma"), Some(2));
        assert_eq!(idx.lookup(arena, &spans, b"longer_token_text"), Some(3));
        assert_eq!(idx.lookup(arena, &spans, b"missing"), None);
        assert_eq!(idx.lookup(arena, &spans, b""), None);
    }

    #[test]
    fn vocab_index_skips_sparse_none_spans_and_reports_duplicate_ids() {
        let arena = b"foo_bar_foo";
        // Sparse spans with NONE gaps at ids 0 and 2.
        let spans = [(NONE, NONE), (0, 3), (NONE, NONE), (4, 7)];
        let idx = VocabIndex::build(arena, &spans).unwrap();
        assert_eq!(idx.slots.iter().filter(|&&s| s != 0).count(), 2);
        assert_eq!(idx.lookup(arena, &spans, b"foo"), Some(1));
        assert_eq!(idx.lookup(arena, &spans, b"bar"), Some(3));
        assert_eq!(idx.lookup(arena, &spans, b"baz"), None);

        // Duplicate entry at id 4 colliding with id 1 across NONE gaps.
        let dup_spans = [(NONE, NONE), (0, 3), (NONE, NONE), (4, 7), (8, 11)];
        assert_eq!(
            VocabIndex::build(arena, &dup_spans).err(),
            Some(DuplicateVocabEntry {
                first_id: 1,
                second_id: 4,
            })
        );
    }

    #[test]
    fn merge_symbols_respects_rank_and_leftmost_tie_breaking() {
        let mut merges = MergeTable::with_capacity(8);
        // (1, 1) -> 10 at rank 0 (leftmost wins on equal rank for [1, 1, 1])
        merges.insert(1, 1, 0, 10);
        // (10, 1) -> 20 at rank 2
        merges.insert(10, 1, 2, 20);
        // (1, 2) -> 30 at rank 1 (higher priority than (10, 1))
        merges.insert(1, 2, 1, 30);

        let mut scratch = Scratch::default();
        let mut out = Vec::new();

        // Empty symbols -> no output.
        merge_symbols(&merges, &mut scratch, &mut out);
        assert!(out.is_empty());

        // [1, 1, 1, 2]:
        // - rank 0: merge positions (0, 1) -> [10, 1, 2] (leftmost wins over (1, 2))
        // - rank 1: merge (1, 2) -> [10, 30]
        // - no merge for (10, 30)
        for (i, &c) in [1u32, 1, 1, 2].iter().enumerate() {
            scratch.symbols.push(Symbol {
                c,
                prev: i as i32 - 1,
                next: -1,
                len: 1,
            });
        }
        merge_symbols(&merges, &mut scratch, &mut out);
        assert_eq!(out, [10, 30]);
    }
}
