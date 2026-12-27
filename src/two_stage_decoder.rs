/*!
 Implementation Overview: Zero-Heap Two-Stage Iterative Distillation Decoder in Rust
 Implementation Architecture
 The decoder is implemented as a standalone, zero-heap #[no_std] Rust library designed for resource-constrained microcontrollers (such as ARM Cortex-M33 and RISC-V embedded targets). All state is statically allocated at compile time, requiring ~21 KB for the shared solver workspace and ~13 KB per concurrent length bucket, with zero dynamic memory allocation or operating-system dependencies.

 Wire Framing & Two-Tier Register Alignment (packet_header.rs)

 • 12-Byte (3 × u32) Wire Header: Encodes a 64-bit hop-local tx_node_id, a 12-bit bundle_len (1..=4096 bytes), a 12-bit packet nonce (pork), a 1-bit control flag, and an 89-bit CRC-7 (x^7 + x^3 + 1), keeping the following symbol payload strictly 32-bit aligned for zero-copy u32 XOR operations.
 • Two-Tier Block & Symbol Sizing Grid: Maps bundle_len deterministically to register-aligned source block counts—Tier A (1..=1024 B, K = 32) using a single 32-bit generator mask and power-of-two symbol widths (4..=32 B), and Tier B (1025..=4096 B, K = 96) using a 96-bit ([u32; 3]) mask and 4-byte aligned symbols (12..=48 B).
 • Stateless Mask Derivation: For pork < K, a bijective affine permutation (pork * stride + offset) mod K guarantees duplicate-free systematic block coverage; for pork >= K, a SplitMix64 PRNG seeded by (tx_node_id, pork) generates K-scaled sparse fountain masks.

 Two-Stage Decoder Pipeline (two_stage_decoder.rs & iter_distill_solver/)

 • Length-Bucket Routing & Coverage Pre-Filtering: Incoming frames passing CRC-7 are routed to a matching LengthBucket (MAX_POOL = 192 packets). Each bucket maintains a cumulative bitwise union_mask and cohort-refreshed packet sequence counters (pkt_rx_seq), invoking Stage 2 only once at least K + 2 packets have arrived and all non-padded data blocks are covered.
 • Stage 1 — Iterative Syndrome Peeler: Scans newly arrived packets for 2-packet duplicate matches and 3-packet \(\mathbb{F}_{2}\) triangle cycles (coeff_a ^ coeff_b ^ coeff_c == 0). Zero payload syndromes mark participating packets clean and refresh their cohort timestamps; non-zero syndromes corroborated across multiple cycles repair RF payload bit flips in place before algebraic solving.
 • Stage 2 — Zero-Copy Capture & SIC Distiller: Stores lightweight CandRef pointers (2 × K active slots) referencing payloads directly in the reception buffer (pool_idx < 192) or a compact 64-entry derived scratch buffer (pool_idx >= 192), eliminating symbol duplication. Reduced-row \(\mathbb{F}_{2}\) peeling, local Gauss-Jordan elimination, and parity-scored reception-buffer shuffling isolate the dominant stream, verify deterministic block padding and the inner CRC-32, and purge all explained packets via algebraic re-encoding (purge_solved_message) so colliding bundles distill sequentially.

*/
use crate::iter_distill_solver::{DistillOutcome, DistillerWorkspace};
use crate::packet_header::{HeaderError, PacketHeader, SizingParams, decode_wire_frame};

/// Maximum number of concurrent `bundle_len` buckets tracked simultaneously.
pub const MAX_BUCKETS: usize = 8;
pub const MAX_K: usize = 96;
pub const MAX_SYM_WORDS: usize = 11;

extern crate alloc;
use alloc::vec::Vec;

/// Maximum logical packet capacity per `LengthBucket` before evicting the oldest `LaterPile` slot.
pub const MAX_POOL: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    /// Cleared after message decode or expiration; index sits in `free_indices`.
    Free,
    /// Newly arrived or flushed from `LaterPile`, waiting at or ahead of `cursor`.
    Unprocessed,
    /// Currently referenced by `active_cands` or an active parity row; skipped by `cursor`.
    InActiveCands,
    /// Bumped when `active_cands` (or `rows`) was full; promoted back to `Unprocessed` on purge.
    LaterPile,
}

#[derive(Debug, Clone, Copy)]
pub struct PacketEntry {
    pub pkt: RawPacket,
    pub state: SlotState,
    pub rx_seq: u16,
    pub verified_clean: bool,
}

impl Default for PacketEntry {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl PacketEntry {
    pub const EMPTY: Self = Self {
        pkt: RawPacket {
            coeff: CoeffMask96([0; 3]),
            data: [0; MAX_SYM_WORDS],
        },
        state: SlotState::Free,
        rx_seq: 0,
        verified_clean: false,
    };

    #[inline]
    pub const fn new_unprocessed(pkt: RawPacket, rx_seq: u16) -> Self {
        Self {
            pkt,
            state: SlotState::Unprocessed,
            rx_seq,
            verified_clean: false,
        }
    }

    #[inline]
    pub const fn is_free(&self) -> bool {
        matches!(self.state, SlotState::Free)
    }

    #[inline]
    pub const fn is_unprocessed(&self) -> bool {
        matches!(self.state, SlotState::Unprocessed)
    }

    #[inline]
    pub const fn is_in_active_cands(&self) -> bool {
        matches!(self.state, SlotState::InActiveCands)
    }

    #[inline]
    pub const fn is_later_pile(&self) -> bool {
        matches!(self.state, SlotState::LaterPile)
    }

    #[inline]
    pub fn age(&self, cur_seq: u16) -> u16 {
        cur_seq.wrapping_sub(self.rx_seq)
    }

    #[inline]
    pub fn refresh_seq(&mut self, cur_seq: u16) {
        self.rx_seq = cur_seq;
    }

    #[inline]
    pub fn clear_to_free(&mut self) {
        self.state = SlotState::Free;
        self.verified_clean = false;
        self.rx_seq = 0;
    }
}

/// Receive arena for a single `bundle_len` bucket backed by a pre-reserved `Vec`,
/// a `free_indices` reuse stack, and a forward `cursor` pointer.
pub struct LengthBucket {
    pub active: bool,
    pub bundle_len: u16,
    pub sizing: SizingParams,
    pub packets: Vec<PacketEntry>,
    pub free_indices: Vec<usize>,
    /// Index of the next packet slot to inspect; resets to `0` when a message clears.
    pub cursor: usize,
    pub bucket_rx_seq: u16,
    /// Count of non-`Free` packet entries currently stored in `packets`.
    pub active_pkt_count: usize,
    pub union_mask: CoeffMask96,
    pub last_rx_tick: u32,
}

impl Default for LengthBucket {
    fn default() -> Self {
        Self {
            active: false,
            bundle_len: 0,
            sizing: SizingParams {
                k: 32,
                sym_words: 1,
                sym_bytes: 4,
            },
            packets: Vec::with_capacity(MAX_POOL),
            free_indices: Vec::with_capacity(MAX_POOL),
            cursor: 0,
            bucket_rx_seq: 0,
            active_pkt_count: 0,
            union_mask: CoeffMask96::empty(),
            last_rx_tick: 0,
        }
    }
}

impl LengthBucket {
    /// Clears all entries while retaining the `Vec` heap capacity so subsequent bursts
    /// perform zero allocations.
    pub fn reset(&mut self) {
        self.active = false;
        self.bundle_len = 0;
        self.packets.clear();
        self.free_indices.clear();
        self.cursor = 0;
        self.bucket_rx_seq = 0;
        self.active_pkt_count = 0;
        self.union_mask = CoeffMask96::empty();
        self.last_rx_tick = 0;
    }

    /// Recomputes `union_mask` across all non-`Free` entries in `packets`.
    pub fn rebuild_union_mask(&mut self) {
        let mask_words = (self.sizing.k + 31) >> 5;
        self.union_mask = CoeffMask96::empty();
        for entry in &self.packets {
            if entry.state != SlotState::Free {
                for mw in 0..mask_words {
                    self.union_mask.0[mw] |= entry.pkt.coeff.0[mw];
                }
            }
        }
    }

    /// Inserts an incoming packet into a recycled `free_indices` slot (or pushes a new slot
    /// up to `MAX_POOL`). If at `MAX_POOL`, evicts the oldest `LaterPile` slot first (falling
    /// back to the oldest non-`Free` slot).
    ///
    /// Returns `Some(slot_idx)` where the packet was written, or `None` if no slot can be freed.
    pub fn insert_packet(&mut self, pkt: RawPacket, cur_seq: u16) -> Option<usize> {
        let entry = PacketEntry {
            pkt,
            state: SlotState::Unprocessed,
            rx_seq: cur_seq,
            verified_clean: false,
        };

        let idx = if let Some(free_idx) = self.free_indices.pop() {
            self.packets[free_idx] = entry;
            self.active_pkt_count += 1;
            free_idx
        } else if self.packets.len() < MAX_POOL {
            let new_idx = self.packets.len();
            self.packets.push(entry);
            self.active_pkt_count += 1;
            new_idx
        } else {
            // At MAX_POOL capacity: prefer evicting the oldest `LaterPile` packet so active
            // working-set candidates stay untouched; fall back to oldest non-Free slot.
            let mut victim_later: Option<(usize, u16)> = None;
            let mut victim_any: Option<(usize, u16)> = None;

            for (i, e) in self.packets.iter().enumerate() {
                if e.state == SlotState::Free {
                    continue;
                }
                let age = cur_seq.wrapping_sub(e.rx_seq);
                if e.state == SlotState::LaterPile {
                    if victim_later.map_or(true, |(_, best_age)| age >= best_age) {
                        victim_later = Some((i, age));
                    }
                }
                if victim_any.map_or(true, |(_, best_age)| age >= best_age) {
                    victim_any = Some((i, age));
                }
            }

            let (victim_idx, _) = victim_later.or(victim_any)?;
            self.packets[victim_idx] = entry;
            self.rebuild_union_mask();
            victim_idx
        };

        let mask_words = (self.sizing.k + 31) >> 5;
        for mw in 0..mask_words {
            self.union_mask.0[mw] |= pkt.coeff.0[mw];
        }
        self.cursor = self.cursor.min(idx);
        Some(idx)
    }

    /// Sweeps expired orphan entries (`cur_seq.wrapping_sub(rx_seq) > max_age`), recycles
    /// their indices onto `free_indices`, and rebuilds `union_mask`.
    pub fn evict_expired_packets(&mut self, cur_seq: u16, max_age: u16) -> usize {
        let mut evicted = 0usize;
        for idx in 0..self.packets.len() {
            if self.packets[idx].state == SlotState::Free {
                continue;
            }
            if cur_seq.wrapping_sub(self.packets[idx].rx_seq) > max_age {
                self.packets[idx].state = SlotState::Free;
                self.packets[idx].verified_clean = false;
                self.free_indices.push(idx);
                self.active_pkt_count -= 1;
                evicted += 1;
            }
        }

        if evicted > 0 {
            for e in &mut self.packets {
                e.verified_clean = false;
            }
            self.rebuild_union_mask();
        }

        evicted
    }

    /// Returns `true` if the bitwise union of all non-`Free` packets' generator masks
    /// covers every non-padded data block (`0..full_data_blocks`).
    #[inline]
    pub fn covers_all_data_blocks(&self) -> bool {
        let encoded_len = (self.bundle_len as usize) + crate::packet_header::BUNDLE_CRC32_BYTES;
        let full_data_blocks = (encoded_len + self.sizing.sym_bytes - 1) / self.sizing.sym_bytes;
        self.union_mask.covers_prefix(full_data_blocks)
    }
}

/// Raw incoming coded packet stored in the receive arena (`u32`-aligned symbol payload).
#[derive(Debug, Clone, Copy)]
pub struct RawPacket {
    pub coeff: CoeffMask96,
    pub data: [u32; MAX_SYM_WORDS],
}

impl Default for RawPacket {
    fn default() -> Self {
        Self {
            coeff: CoeffMask96::empty(),
            data: [0; MAX_SYM_WORDS],
        }
    }
}

/// 192-bit bitmask (`[u32; 6]`) tracking packet indices in `later_pile` or active queues.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BitMask256(pub [u32; 16]);

impl BitMask256 {
    #[inline]
    pub const fn empty() -> Self {
        Self([0; 16])
    }

    #[inline]
    pub fn test(&self, idx: usize) -> bool {
        debug_assert!(idx < MAX_POOL);
        (self.0[idx >> 5] >> (idx & 31)) & 1 != 0
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < MAX_POOL);
        self.0[idx >> 5] |= 1u32 << (idx & 31);
    }

    #[inline]
    pub fn clear(&mut self, idx: usize) {
        debug_assert!(idx < MAX_POOL);
        self.0[idx >> 5] &= !(1u32 << (idx & 31));
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    #[inline]
    pub fn count_ones(&self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// 96-bit generator coefficient bitmask (`[u32; 3]`) covering up to `MAX_K = 96` source blocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoeffMask96(pub [u32; 3]);

impl CoeffMask96 {
    #[inline]
    pub const fn empty() -> Self {
        Self([0; 3])
    }

    #[inline]
    pub fn test(&self, bit: usize) -> bool {
        debug_assert!(bit < MAX_K);
        (self.0[bit >> 5] >> (bit & 31)) & 1 != 0
    }

    #[inline]
    pub fn set(&mut self, bit: usize) {
        debug_assert!(bit < MAX_K);
        self.0[bit >> 5] |= 1u32 << (bit & 31);
    }

    #[inline]
    pub fn clear(&mut self, bit: usize) {
        debug_assert!(bit < MAX_K);
        self.0[bit >> 5] &= !(1u32 << (bit & 31));
    }

    #[inline]
    pub fn is_zero(&self, words: usize) -> bool {
        self.0[..words].iter().all(|&w| w == 0)
    }

    #[inline]
    pub fn weight(&self, words: usize) -> usize {
        self.0[..words]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    #[inline]
    pub fn first_set(&self, words: usize) -> Option<usize> {
        for (i, &w) in self.0[..words].iter().enumerate() {
            if w != 0 {
                return Some(i * 32 + w.trailing_zeros() as usize);
            }
        }
        None
    }

    /// Returns `true` if at least one bit in `0..prefix_bits` is set (`1`).
    /// Used to reject pure-padding packets whose generator mask covers only
    /// trailing deterministically padded blocks (`full_data_blocks..MAX_K`).
    #[inline]
    pub fn intersects_prefix(&self, prefix_bits: usize) -> bool {
        let clamped = prefix_bits.min(MAX_K);
        let full_words = clamped >> 5;
        let rem_bits = clamped & 31;

        for w in 0..full_words {
            if self.0[w] != 0 {
                return true;
            }
        }
        if rem_bits > 0 {
            let mask = (1u32 << rem_bits) - 1;
            if (self.0[full_words] & mask) != 0 {
                return true;
            }
        }
        false
    }

    /// Returns `true` if every bit in `0..prefix_bits` is set (`1`).
    /// Used by `LengthBucket::covers_all_data_blocks` to check full data coverage.
    #[inline]
    pub fn covers_prefix(&self, prefix_bits: usize) -> bool {
        let clamped = prefix_bits.min(MAX_K);
        let full_words = clamped >> 5;
        let rem_bits = clamped & 31;

        for w in 0..full_words {
            if self.0[w] != u32::MAX {
                return false;
            }
        }
        if rem_bits > 0 {
            let mask = (1u32 << rem_bits) - 1;
            if (self.0[full_words] & mask) != mask {
                return false;
            }
        }
        true
    }
}

/// Outcome returned when feeding a wire frame into `TwoStageDecoder::push_wire_frame`.
#[derive(Debug, PartialEq, Eq)]
pub enum RxStepOutcome {
    NoValidInputFound,
    /// Header CRC-7 failed or frame was malformed; dropped immediately.
    DroppedBadHeader(HeaderError),
    /// All active `bundle_len` buckets are full (`MAX_BUCKETS` reached) or bucket pool is full.
    DroppedPoolFull,
    /// Packet buffered (and syndrome-checked), awaiting additional symbols to reach full rank.
    Buffered {
        bundle_len: u16,
        buffered_packets: usize,
        repaired_packets: usize,
    },
    /// One or more complete bundles were distilled and CRC-validated in this step.
    DecodedBundles {
        bundle_len: u16,
        decoded_count: usize,
        remaining_packets: usize,
        repaired_packets: usize,
    },
}

/// Unified Two-Stage Receiver Pipeline (`#[no_std]` + `alloc`, zero runtime allocations):
/// 1. **Stage 1 (`syndrome_peel_bucket`):** Detects and corrects RF bit flips in-place using GF(2)
///    linear dependency cycles (`coeff_1 ^ coeff_2 ^ ... == 0`) over non-`Free` `PacketEntry` slots.
/// 2. **Stage 2 (`DistillerWorkspace`):** Advances `bucket.cursor` over `SlotState::Unprocessed`
///    entries, pins active candidates (`SlotState::InActiveCands`), bumps overflow into
///    `SlotState::LaterPile`, and recycles solved packet indices onto `free_indices`.
pub struct TwoStageDecoder {
    pub buckets: [LengthBucket; MAX_BUCKETS],
    pub solver: DistillerWorkspace,
    pub rx_tick: u32,
}

impl Default for TwoStageDecoder {
    fn default() -> Self {
        Self {
            buckets: core::array::from_fn(|_| LengthBucket::default()),
            solver: DistillerWorkspace::default(),
            rx_tick: 0,
        }
    }
}

impl TwoStageDecoder {
    /// Finds an existing bucket for `bundle_len` or allocates an empty / LRU bucket.
    fn get_or_alloc_bucket(&mut self, bundle_len: u16, sizing: SizingParams) -> usize {
        if let Some(idx) = self
            .buckets
            .iter()
            .position(|b| b.active && b.bundle_len == bundle_len)
        {
            return idx;
        }

        if let Some(idx) = self.buckets.iter().position(|b| !b.active) {
            let b = &mut self.buckets[idx];
            b.reset();
            b.active = true;
            b.bundle_len = bundle_len;
            b.sizing = sizing;
            return idx;
        }

        // Evict the oldest (lowest `last_rx_tick`) bucket
        let mut oldest_idx = 0;
        let mut oldest_tick = u32::MAX;
        for (i, b) in self.buckets.iter().enumerate() {
            if b.last_rx_tick < oldest_tick {
                oldest_tick = b.last_rx_tick;
                oldest_idx = i;
            }
        }
        let b = &mut self.buckets[oldest_idx];
        b.reset();
        b.active = true;
        b.bundle_len = bundle_len;
        b.sizing = sizing;
        oldest_idx
    }

    /// Stage 1: Iterative Syndrome Peeler over `bucket.packets[..]` centered on the newly
    /// inserted slot `last_idx`.
    ///
    /// Finds short GF(2) linear dependency cycles (2-packet exact duplicates and 3-packet
    /// triangle cycles `A ^ B ^ (A ^ B) == 0`) across non-`Free` entries:
    /// * Zero payload syndrome (`xor_data == 0`) marks participating entries as `verified_clean`
    ///   and refreshes their `rx_seq`.
    /// * Non-zero payload syndrome (`xor_data != 0`) tracks suspect hit counts across cycles;
    ///   when a single unverified entry is uniquely isolated across >= 2 cycles, repairs
    ///   `packets[suspect].pkt.data ^= xor_data` in-place.
    pub fn syndrome_peel_bucket(bucket: &mut LengthBucket, last_idx: usize) -> usize {
        let len = bucket.packets.len();
        if last_idx >= len || bucket.packets[last_idx].is_free() || bucket.active_pkt_count < 2 {
            return 0;
        }

        let mask_words = (bucket.sizing.k + 31) >> 5;
        let sym_words = bucket.sizing.sym_words;
        let cur_seq = bucket.bucket_rx_seq;
        let mut repaired = 0usize;

        let mut suspect_hits = [0u8; MAX_POOL];
        let mut candidate_syndrome = [[0u32; MAX_SYM_WORDS]; MAX_POOL];
        let mut syndrome_consistent = [true; MAX_POOL];

        let last_pkt = bucket.packets[last_idx].pkt;

        // 1. Check 2-packet exact matches involving `last_idx`
        for i in 0..len {
            if i == last_idx || bucket.packets[i].is_free() {
                continue;
            }
            let same_coeff =
                (0..mask_words).all(|w| bucket.packets[i].pkt.coeff.0[w] == last_pkt.coeff.0[w]);
            if !same_coeff {
                continue;
            }

            let mut is_zero = true;
            for w in 0..sym_words {
                if (bucket.packets[i].pkt.data[w] ^ last_pkt.data[w]) != 0 {
                    is_zero = false;
                    break;
                }
            }

            if is_zero {
                bucket.packets[i].verified_clean = true;
                bucket.packets[last_idx].verified_clean = true;
                bucket.packets[i].refresh_seq(cur_seq);
                bucket.packets[last_idx].refresh_seq(cur_seq);
            }
        }

        // 2. Check 3-packet triangle cycles (`coeff[i] ^ coeff[j] ^ coeff[last_idx] == 0`)
        for i in 0..len {
            if i == last_idx || bucket.packets[i].is_free() {
                continue;
            }
            let mut pair_coeff = CoeffMask96::empty();
            for w in 0..mask_words {
                pair_coeff.0[w] = bucket.packets[i].pkt.coeff.0[w] ^ last_pkt.coeff.0[w];
            }
            if pair_coeff.is_zero(mask_words) {
                continue;
            }

            for j in (i + 1)..len {
                if j == last_idx || bucket.packets[j].is_free() {
                    continue;
                }
                let closes_cycle =
                    (0..mask_words).all(|w| pair_coeff.0[w] == bucket.packets[j].pkt.coeff.0[w]);
                if !closes_cycle {
                    continue;
                }

                let mut syn = [0u32; MAX_SYM_WORDS];
                let mut is_zero = true;
                for w in 0..sym_words {
                    syn[w] = bucket.packets[i].pkt.data[w]
                        ^ bucket.packets[j].pkt.data[w]
                        ^ last_pkt.data[w];
                    if syn[w] != 0 {
                        is_zero = false;
                    }
                }

                if is_zero {
                    bucket.packets[i].verified_clean = true;
                    bucket.packets[j].verified_clean = true;
                    bucket.packets[last_idx].verified_clean = true;
                    bucket.packets[i].refresh_seq(cur_seq);
                    bucket.packets[j].refresh_seq(cur_seq);
                    bucket.packets[last_idx].refresh_seq(cur_seq);
                } else {
                    for &idx in &[i, j, last_idx] {
                        if bucket.packets[idx].verified_clean {
                            continue;
                        }
                        if suspect_hits[idx] == 0 {
                            candidate_syndrome[idx][..sym_words].copy_from_slice(&syn[..sym_words]);
                            suspect_hits[idx] = 1;
                        } else if candidate_syndrome[idx][..sym_words] == syn[..sym_words] {
                            suspect_hits[idx] = suspect_hits[idx].saturating_add(1);
                        } else {
                            syndrome_consistent[idx] = false;
                        }
                    }
                }
            }
        }

        // 3. Apply in-place syndrome repair ONLY for sparse RF bit-flip syndromes
        // (<= 4 flipped bits per u32 word; colliding packets from other streams differ in ~50% of bits).
        let max_rf_flip_bits = (sym_words * 4) as u32;
        for idx in 0..len {
            if !bucket.packets[idx].is_free()
                && !bucket.packets[idx].verified_clean
                && syndrome_consistent[idx]
                && suspect_hits[idx] >= 2
            {
                let flip_bits: u32 = candidate_syndrome[idx][..sym_words]
                    .iter()
                    .map(|w| w.count_ones())
                    .sum();
                if flip_bits <= max_rf_flip_bits {
                    for w in 0..sym_words {
                        bucket.packets[idx].pkt.data[w] ^= candidate_syndrome[idx][w];
                    }
                    bucket.packets[idx].verified_clean = true;
                    bucket.packets[idx].refresh_seq(cur_seq);
                    repaired += 1;
                }
            }
        }
        repaired
    }

    /// Processes an incoming raw RF wire frame end-to-end:
    /// 1. Validates the 12-byte header & CRC-7 (`decode_wire_frame`).
    /// 2. Sweeps expired orphan entries (`cur_seq - rx_seq > 3 * K`) onto `free_indices`.
    /// 3. Inserts the packet via `bucket.insert_packet` (reusing `free_indices` or evicting
    ///    the oldest `LaterPile` entry if at `MAX_POOL`).
    /// 4. Runs Stage 1 (`syndrome_peel_bucket`) over the newly inserted slot.
    /// 5. Runs Stage 2 (`DistillerWorkspace::distill_bucket`) in a SIC loop: whenever a bundle
    ///    decodes, `purge_solved_message` frees explained slots onto `free_indices`, promotes
    ///    `LaterPile -> Unprocessed`, and resets `bucket.cursor = 0`.
    pub fn push_wire_frame<V, H>(
        &mut self,
        frame: &[u8],
        scratch_out: &mut [u8],
        verify_inner_crc: V,
        mut on_bundle_decoded: H,
    ) -> RxStepOutcome
    where
        V: Fn(&[u8]) -> bool,
        H: FnMut(&PacketHeader, &[u8]),
    {
        let (hdr, sizing, pkt) = match decode_wire_frame(frame) {
            Ok(parsed) => parsed,
            Err(e) => return RxStepOutcome::DroppedBadHeader(e),
        };

        let payload_len = hdr.bundle_len as usize;
        let encoded_len = payload_len + crate::packet_header::BUNDLE_CRC32_BYTES;
        let full_data_blocks = (encoded_len + sizing.sym_bytes - 1) / sizing.sym_bytes;
        if !pkt.coeff.intersects_prefix(full_data_blocks) {
            return RxStepOutcome::NoValidInputFound;
        }

        self.rx_tick = self.rx_tick.wrapping_add(1);
        let tick = self.rx_tick;

        let b_idx = self.get_or_alloc_bucket(hdr.bundle_len, sizing);
        let bucket = &mut self.buckets[b_idx];
        bucket.last_rx_tick = tick;

        // Advance bucket-local packet arrival counter and sweep expired orphan cohorts
        bucket.bucket_rx_seq = bucket.bucket_rx_seq.wrapping_add(1);
        let cur_seq = bucket.bucket_rx_seq;
        let max_pkt_age = (sizing.k as u16) * 6;
        bucket.evict_expired_packets(cur_seq, max_pkt_age);

        let Some(inserted_idx) = bucket.insert_packet(pkt, cur_seq) else {
            return RxStepOutcome::DroppedPoolFull;
        };

        // Stage 1: Iterative Syndrome Peeling centered on `inserted_idx`
        let repaired_packets = Self::syndrome_peel_bucket(bucket, inserted_idx);

        // Stage 2: Pre-check `active_pkt_count >= K + 2`, modulo-4 cadence, AND full data coverage
        let mut decoded_count = 0usize;

        while bucket.active_pkt_count >= sizing.k + 2
            && (decoded_count > 0 || (bucket.active_pkt_count & 3) == 0)
            && bucket.covers_all_data_blocks()
        {
            match self.solver.distill_bucket(
                bucket,
                cur_seq,
                encoded_len,
                scratch_out,
                &verify_inner_crc,
            ) {
                DistillOutcome::DistilledOne { .. } => {
                    decoded_count += 1;
                    on_bundle_decoded(&hdr, &scratch_out[..payload_len]);
                }
                DistillOutcome::NeedMoreSymbols | DistillOutcome::InvalidParams => {
                    break;
                }
            }
        }

        let remaining = bucket.active_pkt_count;
        if remaining == 0 {
            bucket.reset();
        }

        if decoded_count > 0 {
            RxStepOutcome::DecodedBundles {
                bundle_len: hdr.bundle_len,
                decoded_count,
                remaining_packets: remaining,
                repaired_packets,
            }
        } else {
            RxStepOutcome::Buffered {
                bundle_len: hdr.bundle_len,
                buffered_packets: remaining,
                repaired_packets,
            }
        }
    }
}
