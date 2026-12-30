/*!
 Implementation Overview: Zero-Heap Two-Stage Iterative Distillation Decoder in Rust
 Implementation Architecture
 The decoder is implemented as a standalone, zero-heap #[no_std] Rust library designed for resource-constrained microcontrollers (such as ARM Cortex-M33 and RISC-V embedded targets). All state is statically allocated at compile time, requiring ~21 KB for the shared solver workspace and ~13 KB per concurrent length bucket, with zero dynamic memory allocation or operating-system dependencies.

 Wire Framing & Two-Tier Register Alignment (packet_header.rs)

 • 12-Byte (3 × u32) Wire Header: Encodes a 64-bit hop-local tx_node_id, a 12-bit bundle_len (1..=4096 bytes), a 12-bit packet nonce (pork), a 1-bit control flag, and an 89-bit CRC-7 (x^7 + x^3 + 1), keeping the following symbol payload strictly 32-bit aligned for zero-copy u32 XOR operations.
 • Two-Tier Block & Symbol Sizing Grid: Maps bundle_len deterministically to register-aligned source block counts—Tier A (1..=1024 B, K = 32) using a single 32-bit generator mask and power-of-two symbol widths (4..=32 B), and Tier B (1025..=4096 B, K = 90) using a 96-bit ([u32; 3]) mask and 4-byte aligned symbols (12..=48 B).
 • Stateless Mask Derivation: For pork < K, a bijective affine permutation (pork * stride + offset) mod K guarantees duplicate-free systematic block coverage; for pork >= K, a SplitMix64 PRNG seeded by (tx_node_id, pork) generates K-scaled sparse fountain masks.

 Two-Stage Decoder Pipeline (two_stage_decoder.rs & iter_distill_solver/)

 • Length-Bucket Routing & Coverage Pre-Filtering: Incoming frames passing CRC-7 are routed to a matching LengthBucket (MAX_POOL = 192 packets). Each bucket maintains a cumulative bitwise union_mask and cohort-refreshed packet sequence counters (pkt_rx_seq), invoking Stage 2 only once at least K + 2 packets have arrived and all non-padded data blocks are covered.
 • Stage 1 — Iterative Syndrome Peeler: Scans newly arrived packets for 2-packet duplicate matches and 3-packet \(\mathbb{F}_{2}\) triangle cycles (coeff_a ^ coeff_b ^ coeff_c == 0). Zero payload syndromes mark participating packets clean and refresh their cohort timestamps; non-zero syndromes corroborated across multiple cycles repair RF payload bit flips in place before algebraic solving.
 • Stage 2 — Zero-Copy Capture & SIC Distiller: Stores lightweight CandRef pointers (2 × K active slots) referencing payloads directly in the reception buffer (pool_idx < 192) or a compact 64-entry derived scratch buffer (pool_idx >= 192), eliminating symbol duplication. Reduced-row \(\mathbb{F}_{2}\) peeling, local Gauss-Jordan elimination, and parity-scored reception-buffer shuffling isolate the dominant stream, verify deterministic block padding and the inner CRC-32, and purge all explained packets via algebraic re-encoding (purge_solved_message) so colliding bundles distill sequentially.

*/
use crate::iter_distill_solver::{DistillOutcome, DistillerWorkspace};

use crate::packet_header::{HeaderError, PacketHeader, SizingParams, decode_wire_frame};
pub const MAX_K: usize = 96;
pub const MAX_SYM_WORDS: usize = 11;
pub const MAX_POOL: usize = 128;
/// Maximum number of concurrent `bundle_len` buckets tracked simultaneously.
pub const MAX_BUCKETS: usize = 8;

/// Raw incoming coded packet stored in the receive arena (`u32`-aligned symbol payload).
#[derive(Clone, Copy)]
pub struct RawPacket {
    pub tx_node_id: u64,
    pub stream_id: u32,
    pub coeff: CoeffMask96,
    pub data: [u32; MAX_SYM_WORDS],
}

impl Default for RawPacket {
    fn default() -> Self {
        Self {
            tx_node_id: 0,
            stream_id: 0,
            coeff: CoeffMask96::empty(),
            data: [0; MAX_SYM_WORDS],
        }
    }
}
const POOL_WORDS: usize = MAX_POOL.div_ceil(32);
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolMask(pub [u32; POOL_WORDS]);

impl PoolMask {
    #[inline]
    pub const fn empty() -> Self {
        Self([0; MAX_POOL / 32])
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

/// 96-bit generator coefficient bitmask (`[u32; 3]`) covering up to `MAX_K = 90` source blocks.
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

/// Fixed-size receive pool for a single `bundle_len` bucket (`~13 KB` per bucket).
pub struct LengthBucket {
    pub active: bool,
    pub bundle_len: u16,
    pub sizing: SizingParams,
    pub packets: [RawPacket; MAX_POOL],
    /// Bucket-local arrival sequence number per packet (`bucket_rx_seq`).
    /// Refreshed whenever a packet participates in an active parity chain or candidate.
    pub pkt_rx_seq: [u16; MAX_POOL],
    pub bucket_rx_seq: u16,
    pub pkt_count: usize,
    pub union_mask: CoeffMask96,
    pub verified_clean: PoolMask,
    pub last_rx_tick: u32,
}

impl Default for LengthBucket {
    fn default() -> Self {
        Self {
            union_mask: CoeffMask96::empty(),
            active: false,
            bundle_len: 0,
            sizing: SizingParams {
                k: 32,
                sym_words: 1,
                sym_bytes: 4,
            },
            packets: [RawPacket::default(); MAX_POOL],
            pkt_rx_seq: [0; MAX_POOL],
            bucket_rx_seq: 0,
            pkt_count: 0,
            verified_clean: PoolMask::empty(),
            last_rx_tick: 0,
        }
    }
}

impl LengthBucket {
    pub fn reset(&mut self) {
        self.union_mask = CoeffMask96::empty();
        self.active = false;
        self.bundle_len = 0;
        self.pkt_rx_seq = [0; MAX_POOL];
        self.bucket_rx_seq = 0;
        self.pkt_count = 0;
        self.verified_clean = PoolMask::empty();
        self.last_rx_tick = 0;
    }

    /// Sweeps orphan packets whose cohort sequence age exceeds `max_age`
    /// (`cur_seq.wrapping_sub(pkt_rx_seq[i]) > max_age`) and rebuilds `union_mask`.
    pub fn evict_expired_packets(&mut self, cur_seq: u16, max_age: u16) -> usize {
        let mut i = 0;
        let mut evicted = 0;
        while i < self.pkt_count {
            if cur_seq.wrapping_sub(self.pkt_rx_seq[i]) > max_age {
                self.pkt_count -= 1;
                self.packets[i] = self.packets[self.pkt_count];
                self.pkt_rx_seq[i] = self.pkt_rx_seq[self.pkt_count];
                evicted += 1;
            } else {
                i += 1;
            }
        }

        if evicted > 0 {
            self.verified_clean = PoolMask::empty();
            let mask_words = (self.sizing.k + 31) >> 5;
            self.union_mask = CoeffMask96::empty();
            for idx in 0..self.pkt_count {
                for mw in 0..mask_words {
                    self.union_mask.0[mw] |= self.packets[idx].coeff.0[mw];
                }
            }
        }

        evicted
    }
}

impl LengthBucket {
    /// Returns `true` if the bitwise union of all buffered packets' generator masks
    /// covers every non-padded data block (`0..full_data_blocks`).
    /// Trailing 100%-padded blocks (`full_data_blocks..sizing.k`) are deterministically
    /// known and do not require incoming packet coverage.
    #[inline]
    pub fn covers_all_data_blocks(&self, full_data_blocks: usize) -> bool {
        self.union_mask.covers_prefix(full_data_blocks)
    }
}

/// Unified Two-Stage Receiver Pipeline (`#[no_std]`, zero heap):
/// 1. **Stage 1 (`syndrome_peel`):** Detects and corrects RF bit flips in-place using GF(2)
///    linear dependency cycles (`coeff_1 ^ coeff_2 ^ ... == 0`) before solving.
/// 2. **Stage 2 (`DistillerWorkspace`):** Separates colliding bundles of identical `bundle_len`
///    via Capture + Successive Interference Cancellation (SIC).
const RECENT_DECODED_CAP: usize = 8;

/// Maximum valid frame arrivals (`rx_tick - last_rx_tick`) before a bucket holding only
/// `<= 2` stray packets is treated as false-positive CRC-7 RF noise and reclaimed.
pub const STALE_BUCKET_TICKS: u32 = 256;

pub struct TwoStageDecoder {
    pub buckets: [LengthBucket; MAX_BUCKETS],
    pub solver: DistillerWorkspace,
    pub rx_tick: u32,
    recent_decoded: [(u16, u32); RECENT_DECODED_CAP],
    recent_cursor: usize,
}

impl Default for TwoStageDecoder {
    fn default() -> Self {
        Self {
            buckets: core::array::from_fn(|_| LengthBucket::default()),
            solver: DistillerWorkspace::default(),
            rx_tick: 0,
            recent_decoded: [(0, 0); RECENT_DECODED_CAP],
            recent_cursor: 0,
        }
    }
}

impl TwoStageDecoder {
    /// Proactively reclaims any active bucket holding only `<= 2` stray noise packets whose
    /// idle age (`rx_tick.wrapping_sub(b.last_rx_tick)`) exceeds `STALE_BUCKET_TICKS`.
    pub fn sweep_stale_buckets(&mut self) -> usize {
        let now = self.rx_tick;
        let mut reclaimed = 0usize;
        for b in &mut self.buckets {
            if b.active && b.pkt_count <= 2 && now.wrapping_sub(b.last_rx_tick) > STALE_BUCKET_TICKS
            {
                b.reset();
                reclaimed += 1;
            }
        }
        reclaimed
    }

    /// Finds an existing bucket for `bundle_len`, allocates a free/stale noise bucket,
    /// or falls back to evicting the overall LRU bucket.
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

        // Priority eviction: reclaim the oldest bucket holding only `<= 2` stale noise packets
        // before evicting an active multi-packet stream (`pkt_count >= 3`).
        let now = self.rx_tick;
        let mut stale_noise_idx = None;
        let mut max_stale_age = STALE_BUCKET_TICKS;
        for (i, b) in self.buckets.iter().enumerate() {
            let age = now.wrapping_sub(b.last_rx_tick);
            if b.pkt_count <= 2 && age > max_stale_age {
                max_stale_age = age;
                stale_noise_idx = Some(i);
            }
        }
        if let Some(idx) = stale_noise_idx {
            let b = &mut self.buckets[idx];
            b.reset();
            b.active = true;
            b.bundle_len = bundle_len;
            b.sizing = sizing;
            return idx;
        }

        // Fallback: evict the overall oldest (largest `now.wrapping_sub(last_rx_tick)`) bucket
        let mut oldest_idx = 0;
        let mut max_age = 0u32;
        for (i, b) in self.buckets.iter().enumerate() {
            let age = now.wrapping_sub(b.last_rx_tick);
            if age >= max_age {
                max_age = age;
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

    /// Stage 1: Generalized `N`-Cycle GF(2) Syndrome Peeler over `bucket.packets[..bucket.pkt_count]`.
    ///
    /// 1. Fast short-cycle pass (`2`-packet duplicates & `3`-packet triangles involving `last`).
    /// 2. Full `N`-cycle GF(2) nullspace pass (`2..=K+1` packet cycles): reduces `bucket.packets`
    ///    into an echelon basis while tracking packet membership in `PoolMask`. Whenever a row's
    ///    coefficient mask reduces to `0`, its `PoolMask` member set is an exact GF(2) `N`-cycle.
    ///
    /// Zero-syndrome cycles mark members `verified_clean` and refresh cohort timestamps; non-zero
    /// syndromes corroborated across `>= 2` cycles repair RF payload bit-flips in-place.
    pub fn syndrome_peel_bucket(bucket: &mut LengthBucket) -> usize {
        let n = bucket.pkt_count;
        if n < 2 {
            return 0;
        }

        let mask_words = (bucket.sizing.k + 31) >> 5;
        let sym_words = bucket.sizing.sym_words;
        let last = n - 1;
        let cur_seq = bucket.bucket_rx_seq;
        let mut repaired = 0usize;

        let mut verified_clean = bucket.verified_clean;
        let mut suspect_hits = [0u8; MAX_POOL];
        let mut candidate_syndrome = [[0u32; MAX_SYM_WORDS]; MAX_POOL];
        let mut syndrome_consistent = [true; MAX_POOL];

        let mut record_cycle =
            |members: &PoolMask, syn: &[u32; MAX_SYM_WORDS], is_zero: bool, same_sender: bool| {
                if is_zero {
                    // Cross-repeater zero syndromes verify both repeaters sent identical symbols
                    for mw in 0..(MAX_POOL / 32) {
                        let mut bits = members.0[mw];
                        while bits != 0 {
                            let idx = (mw << 5) + (bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                            if idx < n {
                                verified_clean.set(idx);
                                bucket.pkt_rx_seq[idx] = cur_seq;
                            }
                        }
                    }
                } else if same_sender {
                    // Non-zero syndromes are only RF bit-flips within the same `tx_node_id`;
                    // across different senders, non-zero syndromes indicate colliding bundles.
                    for mw in 0..(MAX_POOL / 32) {
                        let mut bits = members.0[mw];
                        while bits != 0 {
                            let idx = (mw << 5) + (bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                            if idx >= n || verified_clean.test(idx) {
                                continue;
                            }
                            if suspect_hits[idx] == 0 {
                                candidate_syndrome[idx][..sym_words]
                                    .copy_from_slice(&syn[..sym_words]);
                                suspect_hits[idx] = 1;
                            } else if candidate_syndrome[idx][..sym_words] == syn[..sym_words] {
                                suspect_hits[idx] = suspect_hits[idx].saturating_add(1);
                            } else {
                                syndrome_consistent[idx] = false;
                            }
                        }
                    }
                }
            };

        // Pass 1: Fast 2-packet and 3-packet short cycles involving `last`
        // (allows cross-repeater bookends/chains to verify each other; weights same-sender higher)
        let last_sender = bucket.packets[last].tx_node_id;
        for i in 0..last {
            let mut pair_coeff = CoeffMask96::empty();
            for w in 0..mask_words {
                pair_coeff.0[w] = bucket.packets[i].coeff.0[w] ^ bucket.packets[last].coeff.0[w];
            }

            if pair_coeff.is_zero(mask_words) {
                let mut syn = [0u32; MAX_SYM_WORDS];
                let mut is_zero = true;
                for w in 0..sym_words {
                    syn[w] = bucket.packets[i].data[w] ^ bucket.packets[last].data[w];
                    if syn[w] != 0 {
                        is_zero = false;
                    }
                }
                let same_sender = last_sender != 0 && bucket.packets[i].tx_node_id == last_sender;
                if !is_zero && same_sender {
                    // Duplicate `(tx_node_id, coeff)` with different payloads indicates a repeater
                    // multiplexing multiple colliding bundles; bypass Stage 1 bit-flip mutation.
                    return 0;
                }

                let mut m = PoolMask::empty();
                m.set(i);
                m.set(last);
                record_cycle(&m, &syn, is_zero, same_sender);

                continue;
            }

            for j in (i + 1)..last {
                if (0..mask_words).any(|w| pair_coeff.0[w] != bucket.packets[j].coeff.0[w]) {
                    continue;
                }
                let mut syn = [0u32; MAX_SYM_WORDS];
                let mut is_zero = true;
                for w in 0..sym_words {
                    syn[w] = bucket.packets[i].data[w]
                        ^ bucket.packets[j].data[w]
                        ^ bucket.packets[last].data[w];
                    if syn[w] != 0 {
                        is_zero = false;
                    }
                }
                let mut m = PoolMask::empty();
                m.set(i);
                m.set(j);
                m.set(last);
                let same_sender = last_sender != 0
                    && bucket.packets[i].tx_node_id == last_sender
                    && bucket.packets[j].tx_node_id == last_sender;
                record_cycle(&m, &syn, is_zero, same_sender);
            }
        }

        // Pass 2: General `N`-cycle GF(2) nullspace search (`4..=K+1` packet cycles)
        let mut basis_coeff = [CoeffMask96::empty(); MAX_K];
        let mut basis_data = [[0u32; MAX_SYM_WORDS]; MAX_K];
        let mut basis_members = [PoolMask::empty(); MAX_K];
        let mut has_pivot = [false; MAX_K];

        for p_idx in 0..n {
            let mut rc = bucket.packets[p_idx].coeff;
            let mut rd = bucket.packets[p_idx].data;
            let mut members = PoolMask::empty();
            members.set(p_idx);

            while let Some(lead) = rc.first_set(mask_words) {
                if lead >= MAX_K {
                    break;
                }
                if has_pivot[lead] {
                    for w in 0..mask_words {
                        rc.0[w] ^= basis_coeff[lead].0[w];
                    }
                    for w in 0..sym_words {
                        rd[w] ^= basis_data[lead][w];
                    }
                    for mw in 0..(MAX_POOL / 32) {
                        members.0[mw] ^= basis_members[lead].0[mw];
                    }
                } else {
                    basis_coeff[lead] = rc;
                    basis_data[lead] = rd;
                    basis_members[lead] = members;
                    has_pivot[lead] = true;
                    break;
                }
            }

            if rc.is_zero(mask_words) && members.count_ones() >= 2 {
                let is_zero = rd[..sym_words].iter().all(|&w| w == 0);
                let mut same_sender = true;
                let mut first_sender = 0u64;
                for mw in 0..(MAX_POOL / 32) {
                    let mut bits = members.0[mw];
                    while bits != 0 {
                        let idx = (mw << 5) + (bits.trailing_zeros() as usize);
                        bits &= bits - 1;
                        let sid = bucket.packets[idx].tx_node_id;
                        if sid == 0 {
                            same_sender = false;
                            break;
                        }
                        if first_sender == 0 {
                            first_sender = sid;
                        } else if sid != first_sender {
                            same_sender = false;
                            break;
                        }
                    }
                    if !same_sender {
                        break;
                    }
                }
                record_cycle(&members, &rd, is_zero, same_sender);
            }
        }

        drop(record_cycle);
        bucket.verified_clean = verified_clean;

        // 3. Apply in-place syndrome repair ONLY when a single packet is uniquely isolated
        //    as the strict maximum across corroborated non-zero cycles (`max_hits >= 2` and
        //    no other unverified packet shares `max_hits`), preventing false repairs on
        //    clean packets that shared a pivot row with the corrupted packet.
        let mut max_hits = 0u8;
        let mut best_idx = 0usize;
        let mut tie_count = 0usize;

        for idx in 0..n {
            if !bucket.verified_clean.test(idx)
                && syndrome_consistent[idx]
                && suspect_hits[idx] >= 2
            {
                if suspect_hits[idx] > max_hits {
                    max_hits = suspect_hits[idx];
                    best_idx = idx;
                    tie_count = 1;
                } else if suspect_hits[idx] == max_hits {
                    tie_count += 1;
                }
            }
        }

        if tie_count == 1 {
            for w in 0..sym_words {
                bucket.packets[best_idx].data[w] ^= candidate_syndrome[best_idx][w];
            }
            bucket.verified_clean.set(best_idx);
            bucket.pkt_rx_seq[best_idx] = cur_seq;
            repaired += 1;
        }

        repaired
    }

    /// Processes an incoming raw RF wire frame end-to-end:
    /// 1. Validates the 12-byte header & CRC-7 (`decode_wire_frame`).
    /// 2. Sweeps expired orphan packets (`cur_seq - pkt_rx_seq[i] > 3 * K`) from the target bucket.
    /// 3. Appends the packet to its `bundle_len` bucket and updates `union_mask`.
    /// 4. Runs Stage 1 (`syndrome_peel_bucket`) to correct any RF bit flips in-place and refresh cohort sequences.
    /// 5. Runs Stage 2 (`DistillerWorkspace::distill_step`) in a SIC loop to extract
    ///    and CRC-validate all solvable bundles, invoking `on_bundle_decoded` for each.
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
            return RxStepOutcome::Buffered {
                bundle_len: hdr.bundle_len,
                buffered_packets: 0,
                repaired_packets: 0,
            };
        }

        self.rx_tick = self.rx_tick.wrapping_add(1);
        let tick = self.rx_tick;
        self.sweep_stale_buckets();

        let b_idx = self.get_or_alloc_bucket(hdr.bundle_len, sizing);
        let bucket = &mut self.buckets[b_idx];
        bucket.last_rx_tick = tick;

        // Advance bucket-local packet arrival counter and sweep expired orphan cohorts
        bucket.bucket_rx_seq = bucket.bucket_rx_seq.wrapping_add(1);
        let cur_seq = bucket.bucket_rx_seq;
        let max_pkt_age = (full_data_blocks as u16) * 3;
        bucket.evict_expired_packets(cur_seq, max_pkt_age);

        if bucket.pkt_count >= MAX_POOL {
            return RxStepOutcome::DroppedPoolFull;
        }

        let mask_words = (sizing.k + 31) >> 5;
        for mw in 0..mask_words {
            bucket.union_mask.0[mw] |= pkt.coeff.0[mw];
        }
        bucket.packets[bucket.pkt_count] = pkt;
        bucket.pkt_rx_seq[bucket.pkt_count] = cur_seq;
        bucket.pkt_count += 1;

        // Stage 1: Iterative Syndrome Peeling (RF bit-flip correction & cycle cohort refresh)
        let repaired_packets = Self::syndrome_peel_bucket(bucket);
        if repaired_packets > 0 {
            self.solver.reset();
        }
        // Stage 2: Pre-check `pkt_count >= full_data_blocks + 2`, modulo-4 arrival cadence
        // (on initial entry), AND full bitmask union coverage before running Capture + SIC.
        let mut decoded_count = 0usize;

        if (bucket.pkt_count & 3) == 0 {
            while bucket.pkt_count >= full_data_blocks + 2
                && bucket.covers_all_data_blocks(full_data_blocks)
            {
                match self.solver.distill_step(
                    &mut bucket.packets,
                    &mut bucket.pkt_rx_seq,
                    cur_seq,
                    pkt.tx_node_id,
                    bucket.pkt_count,
                    sizing.k,
                    sizing.sym_words,
                    encoded_len,
                    scratch_out,
                    &verify_inner_crc,
                ) {
                    DistillOutcome::DistilledOne { new_len, .. } => {
                        bucket.pkt_count = new_len;
                        bucket.verified_clean = PoolMask::empty();

                        bucket.union_mask = CoeffMask96::empty();
                        for i in 0..new_len {
                            for mw in 0..mask_words {
                                bucket.union_mask.0[mw] |= bucket.packets[i].coeff.0[mw];
                            }
                        }

                        let msg_crc =
                            crate::packet_header::compute_bundle_crc32(&scratch_out[..payload_len]);
                        let sig = (hdr.bundle_len, msg_crc);
                        if !self.recent_decoded.contains(&sig) {
                            self.recent_decoded[self.recent_cursor] = sig;
                            self.recent_cursor = (self.recent_cursor + 1) % RECENT_DECODED_CAP;
                            decoded_count += 1;
                            on_bundle_decoded(&hdr, &scratch_out[..payload_len]);
                        }
                    }
                    DistillOutcome::NeedMoreSymbols | DistillOutcome::InvalidParams => {
                        break;
                    }
                }
            }
        }
        let remaining = bucket.pkt_count;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packet_header::{WIRE_HEADER_BYTES, encode_wire_frame, verify_bundle_crc32};
    #[test]
    fn test_cohort_aging_evicts_orphan_burst_under_continuous_traffic() {
        let mut rx = TwoStageDecoder::default();
        let bundle_len = 64; // Tier A: K = 32 -> max_pkt_age = 3 * 32 = 96 arrivals
        let mut wire = [0u8; 32];
        let mut scratch = [0u8; 128];

        let fill_raw = |seed: u8, buf: &mut [u8]| {
            for i in 0..bundle_len {
                buf[i] = seed
                    .wrapping_mul(37)
                    .wrapping_add((i as u8).wrapping_mul(13))
                    ^ ((i >> 2) as u8);
            }
        };

        // 1. Inject 10 packets from a dead/abandoned burst (`dead_node`) that never finishes.
        //    For bundle_len = 64 (encoded_len = 68 -> 17 data blocks out of 32), 3 of these 10
        //    systematic packets cover only trailing padding blocks (17..31) and are filtered out,
        //    leaving 7 active orphan packets in the bucket.
        let mut dead_msg = [0u8; 128];
        fill_raw(0xEE, &mut dead_msg);
        let dead_node = 0xDEAD_0000_0000_0001u64;

        for pork in 0..10u16 {
            let (len, _) =
                encode_wire_frame(dead_node, 42, pork, 0, &dead_msg, bundle_len, &mut wire)
                    .unwrap();
            let res =
                rx.push_wire_frame(&wire[..len], &mut scratch, verify_bundle_crc32, |_, _| {
                    panic!("Dead partial burst must not decode");
                });
            assert!(matches!(res, RxStepOutcome::Buffered { .. }));
        }

        let b_idx = rx
            .buckets
            .iter()
            .position(|b| b.active && b.bundle_len as usize == bundle_len)
            .expect("Expected active bucket for bundle_len = 64");
        assert_eq!(rx.buckets[b_idx].pkt_count, 10);

        // 2. Stream 5 sequential valid bundles (~24 buffered packets each -> 120 > 96 max_pkt_age)
        //    through the exact same bundle_len = 64 bucket so last_rx_tick stays fresh.
        let mut expected_msgs = [[0u8; 128]; 5];
        for msg_idx in 0..5usize {
            fill_raw(0x10 + (msg_idx as u8), &mut expected_msgs[msg_idx]);
        }
        let mut recovered = [[0u8; 128]; 5];
        let mut decoded_bundles = 0usize;
        for msg_idx in 0..5usize {
            let live_node = 0x1111_0000_0000_0000u64 + (msg_idx as u64);
            for pork in 0..64u16 {
                let (len, _) = encode_wire_frame(
                    live_node,
                    42,
                    pork,
                    0,
                    &expected_msgs[msg_idx],
                    bundle_len,
                    &mut wire,
                )
                .unwrap();
                let res = rx.push_wire_frame(
                    &wire[..len],
                    &mut scratch,
                    verify_bundle_crc32,
                    |_, data| {
                        if decoded_bundles < 5 {
                            recovered[decoded_bundles][..data.len()].copy_from_slice(data);
                        }
                        decoded_bundles += 1;
                    },
                );
                if matches!(res, RxStepOutcome::DecodedBundles { .. }) {
                    break;
                }
            }
        }
        assert_eq!(
            decoded_bundles, 5,
            "All 5 valid bundles must decode cleanly"
        );
        for m in 0..5 {
            let found =
                (0..5).any(|r| recovered[r][..bundle_len] == expected_msgs[m][..bundle_len]);
            assert!(found, "Valid bundle {m} was not recovered");
        }

        // 3. After >96 subsequent packets have arrived in the bucket, all 7 dead orphan
        //    packets must have been evicted and the bucket reset to inactive (`pkt_count == 0`).
        assert_eq!(
            rx.buckets[b_idx].pkt_count, 0,
            "All stranded orphan packets must be evicted once cohort age exceeds 3 * K"
        );
        assert!(
            !rx.buckets[b_idx].active,
            "Bucket must reset to inactive once all valid bundles decode and orphans expire"
        );
    }

    #[test]
    fn test_stage1_rf_bitflip_repair_and_stage2_decode() {
        let mut rx = TwoStageDecoder::default();
        let bundle_len = 64; // Tier A: K = 32, sym_bytes = 4 (1 word), encoded_len = 68 B (17 data blocks)
        let mut msg = [0u8; 128];
        for i in 0..bundle_len {
            msg[i] = 0x47u8
                .wrapping_mul(37)
                .wrapping_add((i as u8).wrapping_mul(13))
                ^ ((i >> 2) as u8);
        }

        let node_id = 0x1122_3344_5566_7788u64;
        let mut wire = [0u8; 32];
        let mut scratch = [0u8; 128];
        let mut recovered = [0u8; 128];
        let mut got_msg = false;

        // Send all 32 systematic packets, but corrupt `pork = 5` with an RF payload bit-flip.
        // Note: `pork = 5` maps to block `(5 * stride + offset) % 32`. Ensure we corrupt a
        // packet whose block index is within the 17 active data blocks (`0..17`).
        let mut corrupted_pork = None;
        for pork in 18..(32u16 + 18) {
            let (len, _) =
                encode_wire_frame(node_id, 42, pork, 0, &msg, bundle_len, &mut wire).unwrap();
            let (_, _, pkt) = crate::packet_header::decode_wire_frame(&wire[..len]).unwrap();
            if pork >= 1 && corrupted_pork.is_none() && pkt.coeff.intersects_prefix(17) {
                wire[WIRE_HEADER_BYTES + 1] ^= 0xA5; // inject multi-bit RF flip inside payload byte 1
                corrupted_pork = Some(pork);
            }
            let _ = rx.push_wire_frame(
                &wire[..len],
                &mut scratch,
                verify_bundle_crc32,
                |_, data| {
                    recovered[..data.len()].copy_from_slice(data);
                    got_msg = true;
                },
            );
        }
        assert!(corrupted_pork.is_some());

        // Send coded parity packets (`pork = 32..96`) so enough non-padding packets arrive
        // to close >= 2 GF(2) triangle cycles over the corrupted block and trigger Stage 1 repair.
        for pork in 32..96u16 {
            let (len, _) =
                encode_wire_frame(node_id, 42, pork, 0, &msg, bundle_len, &mut wire).unwrap();
            let res = rx.push_wire_frame(
                &wire[..len],
                &mut scratch,
                verify_bundle_crc32,
                |_, data| {
                    recovered[..data.len()].copy_from_slice(data);
                    got_msg = true;
                },
            );
            if matches!(res, RxStepOutcome::DecodedBundles { .. }) {
                break;
            }
        }

        assert!(
            got_msg,
            "Two-stage decoder must repair RF bit-flip and decode bundle"
        );
        assert_eq!(&recovered[..bundle_len], &msg[..bundle_len]);
    }
}
