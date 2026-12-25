mod iter_distill_solver;
use crate::packet_header::{HeaderError, PacketHeader, SizingParams, decode_wire_frame};
use iter_distill_solver::{DistillOutcome, DistillerWorkspace};

/// Maximum number of concurrent `bundle_len` buckets tracked simultaneously.
pub const MAX_BUCKETS: usize = 8;
pub const MAX_K: usize = 90;
pub const MAX_POOL: usize = 192; // 6 * 32 bits -> supports up to 192 mixed packets per length bucket
pub const MAX_SYM_WORDS: usize = 14; // 56 bytes max symbol payload (68B PHY - 12B u32-aligned header)

/// Raw incoming coded packet stored in the receive arena (`u32`-aligned symbol payload).
#[derive(Clone, Copy)]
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
pub struct BitMask192(pub [u32; 6]);

impl BitMask192 {
    #[inline]
    pub const fn empty() -> Self {
        Self([0; 6])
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
        for w in 0..words {
            if self.0[w] != 0 {
                return Some((w << 5) + self.0[w].trailing_zeros() as usize);
            }
        }
        None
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
    pub pkt_count: usize,
    /// Bitwise OR of all active packets' `coeff` masks in this bucket.
    /// If any data block `0..full_data_blocks` is 0 here, a full decode is impossible.
    pub union_mask: CoeffMask96,
    /// Bitmask of packets already verified clean (`syndrome == 0`) or repaired in Stage 1.
    pub verified_clean: BitMask192,
    /// Monotonic age tick for LRU bucket eviction if all `MAX_BUCKETS` slots are busy.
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
            pkt_count: 0,
            verified_clean: BitMask192::empty(),
            last_rx_tick: 0,
        }
    }
}

impl LengthBucket {
    /// Returns `true` if the bitwise union of all buffered packets' generator masks
    /// covers every non-padded data block (`0..full_data_blocks`).
    /// Trailing 100%-padded blocks (`full_data_blocks..sizing.k`) are deterministically
    /// known and do not require incoming packet coverage.
    #[inline]
    pub fn covers_all_data_blocks(&self) -> bool {
        let full_data_blocks =
            (self.bundle_len as usize + self.sizing.sym_bytes - 1) / self.sizing.sym_bytes;
        let full_words = full_data_blocks >> 5;
        let rem_bits = full_data_blocks & 31;

        for w in 0..full_words {
            if self.union_mask.0[w] != u32::MAX {
                return false;
            }
        }
        if rem_bits > 0 {
            let expected_mask = (1u32 << rem_bits) - 1;
            if (self.union_mask.0[full_words] & expected_mask) != expected_mask {
                return false;
            }
        }
        true
    }
    pub fn reset(&mut self) {
        self.union_mask = CoeffMask96::empty();
        self.active = false;
        self.bundle_len = 0;
        self.pkt_count = 0;
        self.verified_clean = BitMask192::empty();
        self.last_rx_tick = 0;
    }
}

/// Unified Two-Stage Receiver Pipeline (`#[no_std]`, zero heap):
/// 1. **Stage 1 (`syndrome_peel`):** Detects and corrects RF bit flips in-place using GF(2)
///    linear dependency cycles (`coeff_1 ^ coeff_2 ^ ... == 0`) before solving.
/// 2. **Stage 2 (`DistillerWorkspace`):** Separates colliding bundles of identical `bundle_len`
///    via Capture + Successive Interference Cancellation (SIC).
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

    /// Stage 1: Iterative Syndrome Peeler over `bucket.packets[..bucket.pkt_count]`.
    ///
    /// Finds short GF(2) linear dependency cycles (2-packet exact duplicates and 3-packet
    /// triangle cycles `A ^ B ^ (A ^ B) == 0`):
    /// * Zero payload syndrome (`xor_data == 0`) marks participating packets as `verified_clean`.
    /// * Non-zero payload syndrome (`xor_data != 0`) tracks suspect bitmasks across cycles;
    ///   when a single unverified packet is uniquely isolated as the intersection of two
    ///   corrupted cycles, repairs `packets[suspect].data ^= xor_data` in-place.
    ///
    /// Returns the number of packets repaired in this pass.
    pub fn syndrome_peel_bucket(bucket: &mut LengthBucket) -> usize {
        let n = bucket.pkt_count;
        if n < 2 {
            return 0;
        }

        let mask_words = (bucket.sizing.k + 31) >> 5;
        let sym_words = bucket.sizing.sym_words;
        let last = n - 1;
        let mut repaired = 0usize;

        let mut suspect_hits = [0u8; MAX_POOL];
        let mut candidate_syndrome = [[0u32; MAX_SYM_WORDS]; MAX_POOL];
        let mut syndrome_consistent = [true; MAX_POOL];

        // 1. Check 2-packet exact matches involving the newly arrived packet `last`
        for i in 0..last {
            let same_coeff = (0..mask_words)
                .all(|w| bucket.packets[i].coeff.0[w] == bucket.packets[last].coeff.0[w]);
            if !same_coeff {
                continue;
            }

            let mut syn = [0u32; MAX_SYM_WORDS];
            let mut is_zero = true;
            for w in 0..sym_words {
                syn[w] = bucket.packets[i].data[w] ^ bucket.packets[last].data[w];
                if syn[w] != 0 {
                    is_zero = false;
                }
            }

            if is_zero {
                bucket.verified_clean.set(i);
                bucket.verified_clean.set(last);
            } else {
                for &idx in &[i, last] {
                    if bucket.verified_clean.test(idx) {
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

        // 2. Check 3-packet triangle cycles (`coeff[i] ^ coeff[j] ^ coeff[last] == 0`)
        for i in 0..last {
            let mut pair_coeff = CoeffMask96::empty();
            for w in 0..mask_words {
                pair_coeff.0[w] = bucket.packets[i].coeff.0[w] ^ bucket.packets[last].coeff.0[w];
            }
            if pair_coeff.is_zero(mask_words) {
                continue;
            }

            for j in (i + 1)..last {
                let closes_cycle =
                    (0..mask_words).all(|w| pair_coeff.0[w] == bucket.packets[j].coeff.0[w]);
                if !closes_cycle {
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

                if is_zero {
                    bucket.verified_clean.set(i);
                    bucket.verified_clean.set(j);
                    bucket.verified_clean.set(last);
                } else {
                    for &idx in &[i, j, last] {
                        if bucket.verified_clean.test(idx) {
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

        // 3. Apply in-place syndrome repair to any unverified packet corroborated by >= 2 cycles
        for idx in 0..n {
            if !bucket.verified_clean.test(idx)
                && syndrome_consistent[idx]
                && suspect_hits[idx] >= 2
            {
                for w in 0..sym_words {
                    bucket.packets[idx].data[w] ^= candidate_syndrome[idx][w];
                }
                bucket.verified_clean.set(idx);
                repaired += 1;
            }
        }

        repaired
    }

    /// Processes an incoming raw RF wire frame end-to-end:
    /// 1. Validates the 12-byte header & CRC-7 (`decode_wire_frame`).
    /// 2. Appends the packet to its `bundle_len` bucket.
    /// 3. Runs Stage 1 (`syndrome_peel_bucket`) to correct any RF bit flips in-place.
    /// 4. Runs Stage 2 (`DistillerWorkspace::distill_step`) in a SIC loop to extract
    ///    and CRC-validate all solvable bundles, invoking `on_bundle_decoded(&[u8])` for each.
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

        self.rx_tick = self.rx_tick.wrapping_add(1);
        let tick = self.rx_tick;

        let b_idx = self.get_or_alloc_bucket(hdr.bundle_len, sizing);
        let bucket = &mut self.buckets[b_idx];
        bucket.last_rx_tick = tick;

        if bucket.pkt_count >= MAX_POOL {
            return RxStepOutcome::DroppedPoolFull;
        }
        let mask_words = (sizing.k + 31) >> 5;
        for mw in 0..mask_words {
            bucket.union_mask.0[mw] |= pkt.coeff.0[mw];
        }
        bucket.packets[bucket.pkt_count] = pkt;
        bucket.pkt_count += 1;

        // Stage 1: Iterative Syndrome Peeling (RF bit-flip correction)
        let repaired_packets = Self::syndrome_peel_bucket(bucket);

        // Stage 2: Pre-check `pkt_count >= K + 2` AND full bitmask union coverage
        // before running Capture + SIC distillation.
        let mut decoded_count = 0usize;
        let bundle_len = hdr.bundle_len as usize;

        while bucket.pkt_count >= sizing.k + 2
            && (bucket.pkt_count & 3) == 0
            && bucket.covers_all_data_blocks()
        {
            match self.solver.distill_step(
                &mut bucket.packets,
                bucket.pkt_count,
                sizing.k,
                sizing.sym_words,
                bundle_len,
                scratch_out,
                &verify_inner_crc,
            ) {
                DistillOutcome::DistilledOne {
                    new_len,
                    bytes_written,
                } => {
                    bucket.pkt_count = new_len;
                    bucket.verified_clean = BitMask192::empty();

                    // Recompute `union_mask` over the remaining unpurged packets
                    // before the `while` condition checks whether another bundle can solve!
                    bucket.union_mask = CoeffMask96::empty();
                    for i in 0..new_len {
                        for mw in 0..mask_words {
                            bucket.union_mask.0[mw] |= bucket.packets[i].coeff.0[mw];
                        }
                    }

                    decoded_count += 1;
                    on_bundle_decoded(&hdr, &scratch_out[..bytes_written]);
                }
                DistillOutcome::NeedMoreSymbols | DistillOutcome::InvalidParams => {
                    break;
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
    use crate::packet_header::{WIRE_HEADER_BYTES, encode_wire_frame};

    fn test_crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= byte as u32;
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn make_bundle(seed: u8, total_len: usize, buf: &mut [u8]) {
        let body_len = total_len - 4;
        for i in 0..body_len {
            buf[i] = seed
                .wrapping_mul(37)
                .wrapping_add((i as u8).wrapping_mul(13))
                ^ ((i >> 2) as u8);
        }
        let crc = test_crc32(&buf[..body_len]).to_le_bytes();
        buf[body_len..total_len].copy_from_slice(&crc);
    }

    fn verify_crc(data: &[u8]) -> bool {
        if data.len() < 4 {
            return false;
        }
        let body_len = data.len() - 4;
        let expected = u32::from_le_bytes(data[body_len..].try_into().unwrap());
        test_crc32(&data[..body_len]) == expected
    }

    #[test]
    fn test_stage1_rf_bitflip_repair_and_stage2_decode() {
        let mut rx = TwoStageDecoder::default();
        let bundle_len = 64; // Tier A: K = 32, sym_bytes = 4 (1 word), wire frame = 16 B
        let mut msg = [0u8; 128];
        make_bundle(0x47, bundle_len, &mut msg);

        let node_id = 0x1122_3344_5566_7788u64;
        let mut wire = [0u8; 32];
        let mut scratch = [0u8; 128];
        let mut recovered = [0u8; 128];
        let mut got_msg = false;

        // Send all 32 systematic packets, but corrupt `pork = 5` with an RF payload bit-flip
        for pork in 0..32u16 {
            let (len, _) =
                encode_wire_frame(node_id, pork, 0, &msg, bundle_len, &mut wire).unwrap();
            if pork == 5 {
                wire[WIRE_HEADER_BYTES + 1] ^= 0xA5; // inject multi-bit RF flip inside payload byte 1
            }
            let _ = rx.push_wire_frame(&wire[..len], &mut scratch, verify_crc, |_, data| {
                recovered[..data.len()].copy_from_slice(data);
                got_msg = true;
            });
        }

        // Send coded parity packets (`pork = 32..48`) that close GF(2) cycles
        // over the corrupted `pork = 5` block so Stage 1 repairs it in-place
        for pork in 32..48u16 {
            let (len, _) =
                encode_wire_frame(node_id, pork, 0, &msg, bundle_len, &mut wire).unwrap();
            let res = rx.push_wire_frame(&wire[..len], &mut scratch, verify_crc, |_, data| {
                recovered[..data.len()].copy_from_slice(data);
                got_msg = true;
            });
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
