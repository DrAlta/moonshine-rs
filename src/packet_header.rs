use crate::two_stage_decoder::{CoeffMask96, MAX_K, MAX_SYM_WORDS, RawPacket};

/// Fixed 16-byte (`4 × u32`) wire header size so the symbol payload immediately following
/// is guaranteed 32-bit aligned for zero-copy `u32` XOR operations.
pub const WIRE_HEADER_BYTES: usize = 16;
pub const WIRE_HEADER_WORDS: usize = 4;

/// Maximum bundle length encodable in the 12-bit `bundle_len` field (`1..=4096`).
/// Encoded on the wire as `bundle_len - 1` (`0..=4095`).
pub const MAX_BUNDLE_LEN: usize = 4096;

/// 12-bit `source_block_mask_pork` nonce mask (`0..=4095`).
pub const PORK_MASK: u16 = 0x0FFF;

/// 7-bit header CRC mask (`0..=127`).
pub const CRC7_MASK: u8 = 0x7F;

/// Wire-decoded 12-byte (`3 × u32`) packet header.
///
/// ### Bit Layout (Little-Endian `u32` Words)
/// * **Word 0 (`u32`)**: `tx_node_id` low 32 bits (`bits 31..0`)
/// * **Word 1 (`u32`)**: `tx_node_id` high 32 bits (`bits 63..32`)
/// * **Word 2 (`u32`)**: `stream_id`
///   * Bits `11..0`  (12 bits): `bundle_len - 1` (`0..=4095` -> represents `1..=4096` bytes)
///   * Bits `23..12` (12 bits): `source_block_mask_pork` (`0..=4095` nonce)
///   * Bits `30..24` (7 bits):  `header_crc7` (CRC-7 over all 89 header bits)
///   * Bit  `31`     (1 bit):   `flags` (reserved / control bit, `0` for standard fountain data)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketHeader {
    pub tx_node_id: u64,
    pub stream_id: u32,
    pub bundle_len: u16,
    pub pork: u16,
    pub flags: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderError {
    BufferTooShort,
    PayloadTooShort,
    InvalidBundleLen,
    InvalidPork,
    InvalidFlags,
    CrcMismatch { expected: u8, actual: u8 },
    ExceedsMaxK { k: usize },
}

/// Tier A (`1..=1024` bytes): `K = 32` source blocks (single `u32` register mask).
pub const TIER_A_K: usize = 32;
pub const TIER_A_MAX_LEN: usize = 1024;

/// Tier B (`1025..=4096` bytes): `K = 96` source blocks (`[u32; 3]` 96-bit register mask).
pub const TIER_B_K: usize = 96;

/// Sizing parameters derived deterministically from `bundle_len` (`1..=4096`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizingParams {
    pub k: usize,
    pub sym_words: usize,
    pub sym_bytes: usize,
}

/// Number of mandatory trailing inner CRC-32 bytes appended past `bundle_len` (`1..=4096`).
/// Total encoded byte span across the fountain blocks is `encoded_len = bundle_len + 4` (`5..=4100`).
pub const BUNDLE_CRC32_BYTES: usize = 4;

/// Computes the IEEE 802.3 CRC-32 over `payload[..payload_len]`.
#[inline]
pub fn compute_bundle_crc32(payload: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in payload {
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

/// Validates an assembled `encoded_buf` of length `payload_len + 4` where the trailing
/// 4 bytes hold the little-endian CRC-32 of `encoded_buf[..payload_len]`.
#[inline]
pub fn verify_bundle_crc32(encoded_buf: &[u8]) -> bool {
    if encoded_buf.len() <= BUNDLE_CRC32_BYTES {
        return false;
    }
    let payload_len = encoded_buf.len() - BUNDLE_CRC32_BYTES;
    let expected = u32::from_le_bytes([
        encoded_buf[payload_len],
        encoded_buf[payload_len + 1],
        encoded_buf[payload_len + 2],
        encoded_buf[payload_len + 3],
    ]);
    compute_bundle_crc32(&encoded_buf[..payload_len]) == expected
}

/// Derives `(K, sym_words, sym_bytes)` directly from `bundle_len` (`1..=4096` usable
/// application bytes), accounting for the mandatory 4-byte trailing CRC-32 (`encoded_len = bundle_len + 4`, `5..=4100` B):
#[inline]
pub const fn derive_sizing(bundle_len: usize) -> Option<SizingParams> {
    if bundle_len == 0 || bundle_len > MAX_BUNDLE_LEN {
        return None;
    }

    let encoded_len = bundle_len + BUNDLE_CRC32_BYTES;
    let tier_a_data_blocks = TIER_A_K - 1; // 31 (`block 31` is always deterministic anchor padding)

    // Tier A: uniform 4-byte (`1 u32` word) steps from 4 B (`120 B` payload) up to 44 B (`1,360 B` payload, `1,364 B` encoded)
    if encoded_len <= tier_a_data_blocks * 44 {
        let min_bytes = (encoded_len + tier_a_data_blocks - 1) / tier_a_data_blocks;
        let sym_words = (min_bytes + 3) >> 2;
        Some(SizingParams {
            k: TIER_A_K,
            sym_words,
            sym_bytes: sym_words * 4,
        })
    } else {
        // Tier B: uniform 4-byte steps from 20 B (`1,896 B` payload) up to 44 B (`4,092 B` max payload, `4,100 B` encoded -> `ceil(4100 / 95) = 44 B`)
        let tier_b_data_blocks = TIER_B_K - 1; // 95 (`block 95` is always deterministic anchor padding)
        let min_bytes = (encoded_len + tier_b_data_blocks - 1) / tier_b_data_blocks;
        let sym_words = (min_bytes + 3) >> 2;
        Some(SizingParams {
            k: TIER_B_K,
            sym_words,
            sym_bytes: sym_words * 4,
        })
    }
}

#[inline]
pub fn compute_header_crc7(
    tx_node_id: u64,
    stream_id: u32,
    len_minus_1: u16,
    pork: u16,
    flags: u8,
) -> u8 {
    let w0 = (tx_node_id & 0xFFFF_FFFF) as u32;
    let w1 = (tx_node_id >> 32) as u32;
    let w2 = stream_id;
    let w3 = ((len_minus_1 as u32) & 0x0FFF)
        | (((pork as u32) & 0x0FFF) << 12)
        | (((flags as u32) & 0x01) << 31);

    let mut buf = [0u8; 16];
    buf[0..4].copy_from_slice(&w0.to_le_bytes());
    buf[4..8].copy_from_slice(&w1.to_le_bytes());
    buf[8..12].copy_from_slice(&w2.to_le_bytes());
    buf[12..16].copy_from_slice(&w3.to_le_bytes());

    let mut crc: u8 = 0;
    for &byte in &buf {
        crc ^= byte;
        for _ in 0..8 {
            if (crc & 0x80) != 0 {
                crc = (crc << 1) ^ 0x12; // 0x09 << 1 (MSB-aligned CRC-7 polynomial)
            } else {
                crc <<= 1;
            }
        }
    }
    (crc >> 1) & CRC7_MASK
}

impl PacketHeader {
    /// Serializes this header into 4 `u32` words (`16` bytes total) with computed `header_crc7`.
    pub fn encode_words(&self) -> Result<[u32; WIRE_HEADER_WORDS], HeaderError> {
        if self.bundle_len == 0 || (self.bundle_len as usize) > MAX_BUNDLE_LEN {
            return Err(HeaderError::InvalidBundleLen);
        }
        if self.pork > PORK_MASK {
            return Err(HeaderError::InvalidPork);
        }
        if self.flags > 1 {
            return Err(HeaderError::InvalidFlags);
        }

        let len_minus_1 = self.bundle_len - 1;
        let crc7 = compute_header_crc7(
            self.tx_node_id,
            self.stream_id,
            len_minus_1,
            self.pork,
            self.flags,
        );

        let w0 = (self.tx_node_id & 0xFFFF_FFFF) as u32;
        let w1 = (self.tx_node_id >> 32) as u32;
        let w2 = self.stream_id;
        let w3 = (len_minus_1 as u32)
            | ((self.pork as u32) << 12)
            | ((crc7 as u32) << 24)
            | ((self.flags as u32) << 31);

        Ok([w0, w1, w2, w3])
    }

    /// Serializes this header into a byte slice (`buf.len() >= 16`).
    pub fn encode_bytes(&self, buf: &mut [u8]) -> Result<(), HeaderError> {
        if buf.len() < WIRE_HEADER_BYTES {
            return Err(HeaderError::BufferTooShort);
        }
        let words = self.encode_words()?;
        buf[0..4].copy_from_slice(&words[0].to_le_bytes());
        buf[4..8].copy_from_slice(&words[1].to_le_bytes());
        buf[8..12].copy_from_slice(&words[2].to_le_bytes());
        buf[12..16].copy_from_slice(&words[3].to_le_bytes());
        Ok(())
    }

    /// Parses and validates a 16-byte wire header (`4 × u32`), checking `header_crc7`.
    pub fn decode_words(words: [u32; WIRE_HEADER_WORDS]) -> Result<Self, HeaderError> {
        let tx_node_id = (words[0] as u64) | ((words[1] as u64) << 32);
        let stream_id = words[2];
        let w3 = words[3];

        let len_minus_1 = (w3 & 0x0FFF) as u16;
        let pork = ((w3 >> 12) & 0x0FFF) as u16;
        let rx_crc7 = ((w3 >> 24) & 0x7F) as u8;
        let flags = ((w3 >> 31) & 0x01) as u8;

        let expected_crc7 = compute_header_crc7(tx_node_id, stream_id, len_minus_1, pork, flags);
        if rx_crc7 != expected_crc7 {
            return Err(HeaderError::CrcMismatch {
                expected: expected_crc7,
                actual: rx_crc7,
            });
        }

        Ok(Self {
            tx_node_id,
            stream_id,
            bundle_len: len_minus_1 + 1,
            pork,
            flags,
        })
    }

    /// Parses and validates a 16-byte header from a raw byte buffer (`buf.len() >= 16`).
    pub fn decode_bytes(buf: &[u8]) -> Result<Self, HeaderError> {
        if buf.len() < WIRE_HEADER_BYTES {
            return Err(HeaderError::BufferTooShort);
        }
        let w0 = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let w1 = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let w2 = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let w3 = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        Self::decode_words([w0, w1, w2, w3])
    }

    pub fn generator_mask(&self) -> Result<(SizingParams, CoeffMask96), HeaderError> {
        let sizing =
            derive_sizing(self.bundle_len as usize).ok_or(HeaderError::InvalidBundleLen)?;
        let encoded_len = (self.bundle_len as usize) + BUNDLE_CRC32_BYTES;
        let full_data_blocks = (encoded_len + sizing.sym_bytes - 1) / sizing.sym_bytes;
        Ok((
            sizing,
            derive_generator_mask(
                self.tx_node_id,
                self.stream_id,
                self.pork,
                sizing.k,
                full_data_blocks,
            ),
        ))
    }
}
/// Fast SplitMix64 step used to expand `(tx_node_id, pork)` into uniform 64-bit random words.
#[inline]
const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
/// Port of the original coprime-strided `gen_pork` sequence that uses `(tx_node_id, stream_id)`
/// as a salt to bijectively mix the degree-2 Hamiltonian chain
/// (`full_data_blocks + 2..=2 * full_data_blocks + 1`) and degree-3 sliding-window Hamiltonian chain
/// (`2 * full_data_blocks + 2..=3 * full_data_blocks + 1`) together without singletons or `pork == 0`.
#[inline]
pub fn gen_short_pork_seg(tx_node_id: u64, stream_id: u32, t: u16, full_data_blocks: usize) -> u16 {
    if full_data_blocks <= 1 {
        return 1;
    }

    let deg2_base = full_data_blocks + 2;
    let span = (2 * full_data_blocks).min((PORK_MASK as usize).saturating_sub(deg2_base) + 1);
    if span <= 1 {
        return deg2_base as u16;
    }

    let ti = t as usize;
    if ti >= span {
        let overflow = (deg2_base + span + (ti - span)) & (PORK_MASK as usize);
        return overflow.max(1) as u16;
    }

    // Salt the affine permutation with `(tx_node_id, stream_id)` so each `(repeater, stream)` pair
    // mixes degree-2 and degree-3 chain packets in a distinct, duplicate-free order over `0..span`.
    let mut seed = tx_node_id ^ (stream_id as u64).rotate_left(17) ^ 0x9E37_79B9_7F4A_7C15;
    let mut tx_stride = ((splitmix64(&mut seed) as usize) % span).max(1);
    while gcd(tx_stride, span) != 1 {
        tx_stride = (tx_stride % span) + 1;
    }
    let tx_offset = (splitmix64(&mut seed) as usize) % span;

    // Split `idx` across the two chains with a per-chain coprime sub-stride so even adjacent
    // steps jump across both chains and non-contiguous block neighborhoods.
    let raw_idx = ti.wrapping_mul(tx_stride).wrapping_add(tx_offset) % span;
    if raw_idx < full_data_blocks {
        let mut s2 = seed ^ 0xA5A5_5A5A_1234_5678;
        let mut stride2 = ((splitmix64(&mut s2) as usize) % full_data_blocks).max(1);
        while gcd(stride2, full_data_blocks) != 1 {
            stride2 = (stride2 % full_data_blocks) + 1;
        }
        let off2 = (splitmix64(&mut s2) as usize) % full_data_blocks;
        let chain2_idx = raw_idx.wrapping_mul(stride2).wrapping_add(off2) % full_data_blocks;
        (deg2_base + chain2_idx) as u16
    } else {
        let sub = raw_idx - full_data_blocks;
        let mut s3 = seed ^ 0x5A5A_A5A5_8765_4321;
        let mut stride3 = ((splitmix64(&mut s3) as usize) % full_data_blocks).max(1);
        while gcd(stride3, full_data_blocks) != 1 {
            stride3 = (stride3 % full_data_blocks) + 1;
        }
        let off3 = (splitmix64(&mut s3) as usize) % full_data_blocks;
        let chain3_idx = sub.wrapping_mul(stride3).wrapping_add(off3) % full_data_blocks;
        (deg2_base + full_data_blocks + chain3_idx) as u16
    }
}

/// Generates a node- and stream-specific `pork` sequence that selects either **even** or **odd**
/// anchored source block singletons (`2..=full_data_blocks + 1`) and mixes them into the start
/// of the sequence alongside the coprime-strided degree-2 (`full_data_blocks + 2..=2 * full_data_blocks + 1`)
/// and degree-3 (`2 * full_data_blocks + 2..=3 * full_data_blocks + 1`) Hamiltonian chains.
#[inline]
pub fn gen_long_pork_seq(tx_node_id: u64, stream_id: u32, t: u16, full_data_blocks: usize) -> u16 {
    if full_data_blocks <= 1 {
        return 1;
    }

    let mut seed = tx_node_id ^ (stream_id as u64).rotate_left(17) ^ 0x9E37_79B9_7F4A_7C15;
    let parity = (splitmix64(&mut seed) as usize) & 1; // 0 = even blocks, 1 = odd blocks
    let singleton_count = (full_data_blocks + 1 - parity) / 2;
    let lane0_count = singleton_count + 1; // includes `pork == 1` (`{crc_block, anchor_bit}`)

    let deg2_base = full_data_blocks + 2;
    let deg3_base = 2 * full_data_blocks + 2;
    let front_span = lane0_count + 2 * full_data_blocks;
    let ti = t as usize;

    if ti >= front_span {
        let overflow = (deg3_base + full_data_blocks + (ti - front_span)) & (PORK_MASK as usize);
        return overflow.max(1) as u16;
    }

    // Bijective coprime-strided permutation over `0..span` (deterministic per `s_seed`)
    let strided_idx = |step: usize, span: usize, s_seed: u64| -> usize {
        if span <= 1 {
            return 0;
        }
        let mut st = s_seed;
        let mut stride = ((splitmix64(&mut st) as usize) % span).max(1);
        while gcd(stride, span) != 1 {
            stride = (stride % span) + 1;
        }
        let offset = (splitmix64(&mut st) as usize) % span;
        step.wrapping_mul(stride).wrapping_add(offset) % span
    };

    // Rotate 1 : 1 : 1 across (`pork == 1` + even/odd singletons, degree-2 chain, degree-3 chain)
    // so every burst includes the explicit CRC hub seed alongside O(1) peel seeds and chain edges.
    let round = ti / 3;
    let lane = ti % 3;
    let seed_s = seed ^ 0x1111_2222_3333_4444;
    let seed_d2 = seed ^ 0x5555_6666_7777_8888;
    let seed_d3 = seed ^ 0x9999_AAAA_BBBB_CCCC;

    if lane == 0 && round < lane0_count {
        let s_idx = strided_idx(round, lane0_count, seed_s);
        if s_idx == 0 {
            return 1;
        }
        let block_id = parity + (s_idx - 1) * 2;
        return ((2 + block_id) & (PORK_MASK as usize)) as u16;
    }
    if lane == 1 && round < full_data_blocks {
        let idx = strided_idx(round, full_data_blocks, seed_d2);
        return ((deg2_base + idx) & (PORK_MASK as usize)) as u16;
    }
    if lane == 2 && round < full_data_blocks {
        let idx = strided_idx(round, full_data_blocks, seed_d3);
        return ((deg3_base + idx) & (PORK_MASK as usize)) as u16;
    }

    // Drain remaining un-emitted packets from the top of `deg2` and `deg3` (`full_data_blocks - 1`
    // counting downward) so they never collide with upcoming `round` steps counting upward.
    let emitted_s = (round + usize::from(lane > 0)).min(lane0_count);
    let emitted_d2 = (round + usize::from(lane > 1)).min(full_data_blocks);
    let emitted_d3 = round.min(full_data_blocks);
    let rem_idx = ti - (emitted_s + emitted_d2 + emitted_d3);
    let rem_d2 = full_data_blocks - emitted_d2;
    if rem_idx < rem_d2 {
        let rev_step = full_data_blocks - 1 - rem_idx;
        let idx = strided_idx(rev_step, full_data_blocks, seed_d2);
        ((deg2_base + idx) & (PORK_MASK as usize)) as u16
    } else {
        let rev_step = full_data_blocks - 1 - (rem_idx - rem_d2);
        let idx = strided_idx(rev_step, full_data_blocks, seed_d3);
        ((deg3_base + idx) & (PORK_MASK as usize)) as u16
    }
}

pub fn derive_generator_mask(
    tx_node_id: u64,
    stream_id: u32,
    pork: u16,
    k: usize,
    full_data_blocks: usize,
) -> CoeffMask96 {
    debug_assert!((2..=MAX_K).contains(&k));
    debug_assert!((1..k).contains(&full_data_blocks));
    debug_assert!(pork <= PORK_MASK);

    let salted_id = tx_node_id ^ (stream_id as u64).rotate_left(17);
    let mut mask = CoeffMask96::empty();
    let p = (pork & PORK_MASK) as usize;
    let anchor_bit = k - 1;
    let crc_block = full_data_blocks - 1;

    // Phase 0 (`p == 0`): Global parity check across all `0..full_data_blocks` + anchor
    if p == 0 {
        for b in 0..full_data_blocks {
            mask.set(b);
        }
        mask.set(anchor_bit);
        return mask;
    }

    // Phase 1a (`p == 1`): Anchored CRC-32 hub seed (`{crc_block, anchor_bit}`)
    if p == 1 {
        mask.set(crc_block);
        mask.set(anchor_bit);
        return mask;
    }

    // Phase 1b (`2 <= p <= full_data_blocks + 1`): Anchored systematic singletons `{b, anchor_bit}`
    let singleton_end = full_data_blocks + 1;
    if p <= singleton_end {
        let block_id = p - 2;
        mask.set(block_id);
        mask.set(anchor_bit);
        return mask;
    }

    // Phase 2 (`full_data_blocks + 2 <= p <= 2 * full_data_blocks + 1`):
    // Primary degree-2 Hamiltonian cycle over `0..=crc_block`
    let deg2_end = full_data_blocks.saturating_mul(2) + 1;
    if p <= deg2_end && crc_block > 0 {
        let step = p - singleton_end; // `1..=full_data_blocks`
        let mut perm_seed = salted_id ^ 0xA5A5_5A5A_1234_5678;
        let mut node_stride = ((splitmix64(&mut perm_seed) as usize) % crc_block).max(1);
        while gcd(node_stride, crc_block) != 1 {
            node_stride = (node_stride % crc_block) + 1;
        }
        let node_offset = (splitmix64(&mut perm_seed) as usize) % crc_block;

        let curr_block = if step == full_data_blocks {
            crc_block
        } else {
            (step - 1)
                .wrapping_mul(node_stride)
                .wrapping_add(node_offset)
                % crc_block
        };
        let prev_block = if step == 1 {
            crc_block
        } else {
            (step - 2)
                .wrapping_mul(node_stride)
                .wrapping_add(node_offset)
                % crc_block
        };

        mask.set(prev_block);
        mask.set(curr_block);
        mask.set(anchor_bit);
        return mask;
    }

    // Phase 3 (`2 * full_data_blocks + 2 <= p <= 3 * full_data_blocks + 1`):
    // One full lap (`lap = 0`) of the degree-3 sliding-window Hamiltonian chain over `0..full_data_blocks`.
    let deg3_end = full_data_blocks.saturating_mul(3) + 1;
    if p <= deg3_end && crc_block >= 2 {
        let rem = p - deg2_end - 1; // `0..=full_data_blocks - 1`
        let mut perm_seed = salted_id ^ 0x5A5A_A5A5_8765_4321;
        let mut stride_2 = ((splitmix64(&mut perm_seed) as usize) % crc_block).max(1);
        while gcd(stride_2, crc_block) != 1 {
            stride_2 = (stride_2 % crc_block) + 1;
        }
        let offset_2 = (splitmix64(&mut perm_seed) as usize) % crc_block;

        let perm_at = |idx: usize| -> usize {
            if idx == 0 {
                crc_block
            } else {
                (idx - 1).wrapping_mul(stride_2).wrapping_add(offset_2) % crc_block
            }
        };

        let i1 = if rem + 1 == full_data_blocks { 0 } else { rem + 1 };
        let i2 = if i1 + 1 == full_data_blocks { 0 } else { i1 + 1 };
        let b0 = perm_at(rem);
        let b1 = perm_at(i1);
        let b2 = perm_at(i2);

        mask.set(b0);
        mask.set(b1);
        mask.set(b2);
        mask.set(anchor_bit);
        return mask;
    }

    // Phase 4 (`p >= 3 * full_data_blocks + 2`): Infinite alternating degree-2 and degree-3
    // multi-lap Hamiltonian chains (`lap >= 1` so `lap = 0` is never duplicated).
    let tail_idx = p - deg3_end - 1; // `0..` unbounded
    let (lap, rem) = if tail_idx < full_data_blocks {
        (1usize, tail_idx)
    } else {
        let l = tail_idx / full_data_blocks;
        (l + 1, tail_idx - l * full_data_blocks)
    };

    if (tail_idx & 1) == 0 && crc_block > 0 {
        let local_step = rem + 1; // `1..=full_data_blocks`
        let mut perm_seed =
            salted_id ^ (lap as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x3C6E_F372_FE94_F82A;
        let mut stride = ((splitmix64(&mut perm_seed) as usize) % crc_block).max(1);
        while gcd(stride, crc_block) != 1 {
            stride = (stride % crc_block) + 1;
        }
        let offset = (splitmix64(&mut perm_seed) as usize) % crc_block;

        let curr_block = if local_step == full_data_blocks {
            crc_block
        } else {
            (local_step - 1)
                .wrapping_mul(stride)
                .wrapping_add(offset)
                % crc_block
        };
        let prev_block = if local_step == 1 {
            crc_block
        } else {
            (local_step - 2)
                .wrapping_mul(stride)
                .wrapping_add(offset)
                % crc_block
        };

        mask.set(prev_block);
        mask.set(curr_block);
        mask.set(anchor_bit);
        return mask;
    }

    if crc_block >= 2 {
        let mut perm_seed =
            salted_id ^ (lap as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0x5A5A_A5A5_8765_4321;
        let mut stride_2 = ((splitmix64(&mut perm_seed) as usize) % crc_block).max(1);
        while gcd(stride_2, crc_block) != 1 {
            stride_2 = (stride_2 % crc_block) + 1;
        }
        let offset_2 = (splitmix64(&mut perm_seed) as usize) % crc_block;

        let perm_at = |idx: usize| -> usize {
            if idx == 0 {
                crc_block
            } else {
                (idx - 1).wrapping_mul(stride_2).wrapping_add(offset_2) % crc_block
            }
        };

        let i1 = if rem + 1 == full_data_blocks { 0 } else { rem + 1 };
        let i2 = if i1 + 1 == full_data_blocks { 0 } else { i1 + 1 };
        let b0 = perm_at(rem);
        let b1 = perm_at(i1);
        let b2 = perm_at(i2);

        mask.set(b0);
        mask.set(b1);
        mask.set(b2);
        mask.set(anchor_bit);
        return mask;
    }

    // Fallback for tiny bundles (`full_data_blocks <= 2` where `crc_block < 2`)
    for b in 0..full_data_blocks {
        mask.set(b);
    }
    mask.set(anchor_bit);
    mask
}

#[inline]
const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

/// Encodes a complete on-the-wire fountain packet (`12-byte header + sym_bytes payload`)
/// into `frame_out` from `payload[..bundle_len]` (`1..=4096` usable application bytes),
/// appending the mandatory 4-byte little-endian CRC-32 across `bundle_len..bundle_len + 4`
/// and applying `block_id as u8` deterministic virtual padding for bytes past `bundle_len + 4`.
///
/// Returns `(total_frame_bytes, SizingParams)` on success.
pub fn encode_wire_frame(
    tx_node_id: u64,
    stream_id: u32,
    pork: u16,
    flags: u8,
    payload: &[u8],
    bundle_len: usize,
    frame_out: &mut [u8],
) -> Result<(usize, SizingParams), HeaderError> {
    if payload.len() < bundle_len {
        return Err(HeaderError::PayloadTooShort);
    }
    let sizing = derive_sizing(bundle_len).ok_or(HeaderError::InvalidBundleLen)?;
    let total_bytes = WIRE_HEADER_BYTES + sizing.sym_bytes;
    if frame_out.len() < total_bytes {
        return Err(HeaderError::BufferTooShort);
    }

    let hdr = PacketHeader {
        tx_node_id,
        stream_id,
        bundle_len: bundle_len as u16,
        pork,
        flags,
    };
    hdr.encode_bytes(&mut frame_out[..WIRE_HEADER_BYTES])?;

    let crc_bytes = compute_bundle_crc32(&payload[..bundle_len]).to_le_bytes();
    let encoded_len = bundle_len + BUNDLE_CRC32_BYTES;
    let full_data_blocks = (encoded_len + sizing.sym_bytes - 1) / sizing.sym_bytes;

    let coeff = derive_generator_mask(tx_node_id, stream_id, pork, sizing.k, full_data_blocks);
    let mut payload_words = [0u32; MAX_SYM_WORDS];

    for block_id in 0..sizing.k {
        if !coeff.test(block_id) {
            continue;
        }
        let pad_byte = block_id as u8;

        for w in 0..sizing.sym_words {
            let mut bytes = [pad_byte; 4];
            for sub in 0..4 {
                let offset = block_id * sizing.sym_bytes + w * 4 + sub;
                if offset < bundle_len {
                    bytes[sub] = payload[offset];
                } else if offset < encoded_len {
                    bytes[sub] = crc_bytes[offset - bundle_len];
                }
            }
            payload_words[w] ^= u32::from_le_bytes(bytes);
        }
    }

    for w in 0..sizing.sym_words {
        let start = WIRE_HEADER_BYTES + w * 4;
        frame_out[start..start + 4].copy_from_slice(&payload_words[w].to_le_bytes());
    }

    Ok((total_bytes, sizing))
}

/// Validates and decodes an incoming on-the-wire packet (`12-byte header + sym_bytes payload`):
/// 1. Verifies `header_crc7` and parses `(tx_node_id, bundle_len, pork, flags)`.
/// 2. Derives `SizingParams` (`K`, `sym_words`, `sym_bytes`) from `bundle_len`.
/// 3. Reconstructs `CoeffMask96` from `(tx_node_id, pork, K)` and loads the `u32`-aligned
///    symbol payload into a `RawPacket` ready for `DistillerWorkspace`.
pub fn decode_wire_frame(
    frame: &[u8],
) -> Result<(PacketHeader, SizingParams, RawPacket), HeaderError> {
    let hdr = PacketHeader::decode_bytes(frame)?;
    let (sizing, coeff) = hdr.generator_mask()?;

    let total_bytes = WIRE_HEADER_BYTES + sizing.sym_bytes;
    if frame.len() < total_bytes {
        return Err(HeaderError::BufferTooShort);
    }

    let mut pkt = RawPacket {
        tx_node_id: hdr.tx_node_id,
        stream_id: hdr.stream_id,
        coeff,
        data: [0u32; MAX_SYM_WORDS],
    };

    for w in 0..sizing.sym_words {
        let start = WIRE_HEADER_BYTES + w * 4;
        pkt.data[w] = u32::from_le_bytes([
            frame[start],
            frame[start + 1],
            frame[start + 2],
            frame[start + 3],
        ]);
    }

    Ok((hdr, sizing, pkt))
}
#[cfg(test)]
mod codec_tests {
    use super::*;
    use crate::two_stage_decoder::{RxStepOutcome, TwoStageDecoder};

    fn make_raw_payload(seed: u8, bundle_len: usize, buf: &mut [u8]) {
        for i in 0..bundle_len {
            buf[i] = seed
                .wrapping_mul(37)
                .wrapping_add((i as u8).wrapping_mul(13))
                ^ ((i >> 2) as u8);
        }
    }

    #[test]
    fn test_end_to_end_tier_a_two_way_wire_collision() {
        // Tier A: bundle_len = 480 B -> K = 32, sym_bytes = 16 (4 words), wire frame = 28 B
        let bundle_len = 480;
        let mut msg_a = [0u8; 512];
        let mut msg_b = [0u8; 512];
        make_raw_payload(0x21, bundle_len, &mut msg_a);
        make_raw_payload(0x84, bundle_len, &mut msg_b);

        let node_a = 0xAA00_0000_0000_0001u64;
        let node_b = 0xBB00_0000_0000_0002u64;

        let mut rx = TwoStageDecoder::default();
        let mut wire_buf = [0u8; 64];
        let mut scratch = [0u8; 512];
        let mut recovered = [[0u8; 512]; 2];
        let mut decoded_total = 0;

        for pork in 0..70u16 {
            let (len_a, _) =
                encode_wire_frame(node_a, 42, pork, 0, &msg_a, bundle_len, &mut wire_buf).unwrap();
            let _ = rx.push_wire_frame(
                &wire_buf[..len_a],
                &mut scratch,
                verify_bundle_crc32,
                |_, data| {
                    if decoded_total < 2 {
                        recovered[decoded_total][..data.len()].copy_from_slice(data);
                    }
                    decoded_total += 1;
                },
            );

            if pork < 57 {
                let (len_b, _) =
                    encode_wire_frame(node_b, 42, pork, 0, &msg_b, bundle_len, &mut wire_buf)
                        .unwrap();
                let _ = rx.push_wire_frame(
                    &wire_buf[..len_b],
                    &mut scratch,
                    verify_bundle_crc32,
                    |_, data| {
                        if decoded_total < 2 {
                            recovered[decoded_total][..data.len()].copy_from_slice(data);
                        }
                        decoded_total += 1;
                    },
                );
            }
        }

        assert_eq!(
            decoded_total, 2,
            "Both colliding Tier A bundles must decode"
        );
        let got_a = recovered[0][..bundle_len] == msg_a[..bundle_len]
            || recovered[1][..bundle_len] == msg_a[..bundle_len];
        let got_b = recovered[0][..bundle_len] == msg_b[..bundle_len]
            || recovered[1][..bundle_len] == msg_b[..bundle_len];
        assert!(
            got_a && got_b,
            "Recovered payloads must match msg_a and msg_b"
        );
    }

    #[test]
    fn test_end_to_end_tier_b_wire_bundle() {
        // Tier B: bundle_len = 2000 B -> K = 96, sym_bytes = 24 (6 words), wire frame = 36 B
        let bundle_len = 2000;
        let mut msg = [0u8; 2304];
        make_raw_payload(0x5A, bundle_len, &mut msg);

        let node_id = 0xCC00_1234_5678_9ABCu64;
        let mut rx = TwoStageDecoder::default();
        let mut wire_buf = [0u8; 64];
        let mut scratch = [0u8; 2304];
        let mut recovered = [0u8; 2304];
        let mut decoded = false;

        let sizing = derive_sizing(bundle_len).unwrap();
        let encoded_len = bundle_len + BUNDLE_CRC32_BYTES;
        let full_data_blocks = (encoded_len + sizing.sym_bytes - 1) / sizing.sym_bytes;
        let stream_id = 42u32;

        for t in 0..175u16 {
            if t > 0 && t < 90 && t % 7 == 0 {
                continue;
            }
            let pork = if t == 0 {
                0
            } else {
                gen_long_pork_seq(node_id, stream_id, t - 1, full_data_blocks)
            };

            let (frame_len, _) =
                encode_wire_frame(node_id, stream_id, pork, 0, &msg, bundle_len, &mut wire_buf)
                    .unwrap();

            let res = rx.push_wire_frame(
                &wire_buf[..frame_len],
                &mut scratch,
                verify_bundle_crc32,
                |_, data| {
                    recovered[..data.len()].copy_from_slice(data);
                    decoded = true;
                },
            );

            if matches!(res, RxStepOutcome::DecodedBundles { .. }) {
                break;
            }
        }

        assert!(
            decoded,
            "Tier B wire bundle must decode via TwoStageDecoder"
        );
        assert_eq!(&recovered[..bundle_len], &msg[..bundle_len]);
    }
    #[test]
    fn test_multi_repeater_combining_with_bookends() {
        // Tier A: bundle_len = 480 B -> K = 32, full_data_blocks = 31, sym_bytes = 16
        // Neither Repeater A nor Repeater B sends enough packets to solve on its own,
        // so the decoder must combine strided `gen_pork` packets across different
        // `tx_node_id`s + `pork == 0` bookends.
        let bundle_len = 480;
        let sizing = derive_sizing(bundle_len).unwrap();
        let encoded_len = bundle_len + BUNDLE_CRC32_BYTES;
        let full_data_blocks = (encoded_len + sizing.sym_bytes - 1) / sizing.sym_bytes;
        assert_eq!(full_data_blocks, 31);

        let mut msg = [0u8; 512];
        make_raw_payload(0x6D, bundle_len, &mut msg);

        let repeater_a = 0x1111_AAAA_0000_0001u64;
        let repeater_b = 0x2222_BBBB_0000_0002u64;

        let mut rx = TwoStageDecoder::default();
        let mut wire_buf = [0u8; 64];
        let mut scratch = [0u8; 512];
        let mut recovered = [0u8; 512];
        let mut decoded_count = 0usize;
        let mut remaining_after_decode = usize::MAX;

        let stream_id = 0x1234_5678u32;
        let mut push_pkt =
            |node_id: u64, pork: u16, decoded_cnt: &mut usize, rem_out: &mut usize| {
                let (len, _) =
                    encode_wire_frame(node_id, stream_id, pork, 0, &msg, bundle_len, &mut wire_buf)
                        .unwrap();
                let res = rx.push_wire_frame(
                    &wire_buf[..len],
                    &mut scratch,
                    verify_bundle_crc32,
                    |_, data| {
                        recovered[..data.len()].copy_from_slice(data);
                        *decoded_cnt += 1;
                    },
                );
                if let RxStepOutcome::DecodedBundles {
                    remaining_packets, ..
                } = res
                {
                    *rem_out = remaining_packets;
                }
            };

        // 1. Repeater A transmits opening bookend (`pork == 0`) + 19 strided packets (`t = 0..19`) = 20 pkts
        push_pkt(
            repeater_a,
            0,
            &mut decoded_count,
            &mut remaining_after_decode,
        );
        for t in 0..23u16 {
            let pork = gen_long_pork_seq(repeater_a, stream_id, t, full_data_blocks);
            push_pkt(
                repeater_a,
                pork,
                &mut decoded_count,
                &mut remaining_after_decode,
            );
        }
        assert_eq!(
            decoded_count, 0,
            "Repeater A alone (24 < 31 blocks) must not decode"
        );

        // 2. Repeater B transmits 23 strided packets (`t = 0..23`) + closing bookend (`pork == 0`) = 24 pkts
        //    Total received across both repeaters = 48 packets (`48 & 3 == 0`)
        for t in 0..23u16 {
            let pork = gen_long_pork_seq(repeater_b, stream_id, t, full_data_blocks);
            push_pkt(
                repeater_b,
                pork,
                &mut decoded_count,
                &mut remaining_after_decode,
            );
        }
        push_pkt(
            repeater_b,
            0,
            &mut decoded_count,
            &mut remaining_after_decode,
        );

        assert_eq!(
            decoded_count, 1,
            "Combining Repeater A + Repeater B `gen_pork` streams + bookends must decode"
        );
        assert_eq!(
            remaining_after_decode, 0,
            "All packets from both repeaters must be purged once solved"
        );
        assert_eq!(&recovered[..bundle_len], &msg[..bundle_len]);
    }

    #[test]
    fn test_multi_repeater_combining_with_bookends_2() {
        // Tier A: bundle_len = 480 B -> K = 32, full_data_blocks = 31, sym_bytes = 16
        // Neither Repeater A nor Repeater B sends enough packets to solve on its own,
        // so the decoder must combine packets across different `tx_node_id`s + `pork == 0` bookends.
        let bundle_len = 480;
        let mut msg = [0u8; 512];
        make_raw_payload(0x6D, bundle_len, &mut msg);

        let repeater_a = 0x1111_AAAA_0000_0001u64;
        let repeater_b = 0x2222_BBBB_0000_0002u64;

        let mut rx = TwoStageDecoder::default();
        let mut wire_buf = [0u8; 64];
        let mut scratch = [0u8; 512];
        let mut recovered = [0u8; 512];
        let mut decoded_count = 0usize;
        let mut remaining_after_decode = usize::MAX;

        let mut push_pkt =
            |node_id: u64, pork: u16, decoded_cnt: &mut usize, rem_out: &mut usize| {
                let (len, _) =
                    encode_wire_frame(node_id, 42, pork, 0, &msg, bundle_len, &mut wire_buf)
                        .unwrap();
                let res = rx.push_wire_frame(
                    &wire_buf[..len],
                    &mut scratch,
                    verify_bundle_crc32,
                    |_, data| {
                        recovered[..data.len()].copy_from_slice(data);
                        *decoded_cnt += 1;
                    },
                );
                if let RxStepOutcome::DecodedBundles {
                    remaining_packets, ..
                } = res
                {
                    *rem_out = remaining_packets;
                }
            };

        // 1. Repeater A transmits opening bookend (`pork == 0`) + first half of chain (`32..=47`) = 17 pkts
        push_pkt(
            repeater_a,
            0,
            &mut decoded_count,
            &mut remaining_after_decode,
        );
        for pork in 32..=47u16 {
            push_pkt(
                repeater_a,
                pork,
                &mut decoded_count,
                &mut remaining_after_decode,
            );
        }
        assert_eq!(
            decoded_count, 0,
            "Repeater A alone (17 < 31 blocks) must not decode"
        );

        // 2. Repeater B transmits complementary second half (`48..95`) + closing bookend (`pork == 0`)
        for pork in 48..95u16 {
            push_pkt(
                repeater_b,
                pork,
                &mut decoded_count,
                &mut remaining_after_decode,
            );
        }
        push_pkt(
            repeater_b,
            0,
            &mut decoded_count,
            &mut remaining_after_decode,
        );

        assert_eq!(
            decoded_count, 1,
            "Combining Repeater A + Repeater B + bookends must decode the shared bundle"
        );
        assert_eq!(
            remaining_after_decode, 0,
            "All packets from both repeaters must be purged once solved"
        );
        assert_eq!(&recovered[..bundle_len], &msg[..bundle_len]);
    }

    #[test]
    fn test_four_transmitters_cooperative_combining_no_bookends() {
        // Tier A: bundle_len = 480 B -> K = 32, full_data_blocks = 31, sym_bytes = 16.
        // Four separate transmitters each relay only 10 strided packets (`t = 0..10`, no `pork == 0`
        // bookends). No individual transmitter reaches full rank (10 < 31), so the decoder must
        // combine equations across all 4 `tx_node_id`s via the mixed-pool solver and purge all 40.
        let bundle_len = 480;
        let sizing = derive_sizing(bundle_len).unwrap();
        let encoded_len = bundle_len + BUNDLE_CRC32_BYTES;
        let full_data_blocks = (encoded_len + sizing.sym_bytes - 1) / sizing.sym_bytes;
        assert_eq!(full_data_blocks, 31);

        let mut msg = [0u8; 512];
        make_raw_payload(0x93, bundle_len, &mut msg);

        let transmitters = [
            0x0101_0000_0000_0001u64,
            0x0202_0000_0000_0002u64,
            0x0303_0000_0000_0003u64,
            0x0404_0000_0000_0004u64,
        ];

        let mut rx = TwoStageDecoder::default();
        let mut wire_buf = [0u8; 64];
        let mut scratch = [0u8; 512];
        let mut recovered = [0u8; 512];
        let mut decoded_count = 0usize;
        let mut remaining_after_decode = usize::MAX;

        let stream_id = 0xABCD_0001u32;
        // Interleave 14 packets per transmitter (`4 * 14 = 56` total packets)
        for t in 0..15u16 {
            for &tx_id in &transmitters {
                let pork = gen_long_pork_seq(tx_id, stream_id, t, full_data_blocks);
                let (len, _) =
                    encode_wire_frame(tx_id, stream_id, pork, 0, &msg, bundle_len, &mut wire_buf)
                        .unwrap();
                let res = rx.push_wire_frame(
                    &wire_buf[..len],
                    &mut scratch,
                    verify_bundle_crc32,
                    |_, data| {
                        recovered[..data.len()].copy_from_slice(data);
                        decoded_count += 1;
                    },
                );
                if let RxStepOutcome::DecodedBundles {
                    remaining_packets, ..
                } = res
                {
                    remaining_after_decode = remaining_packets;
                }
            }
        }

        assert_eq!(
            decoded_count, 1,
            "Combining 14 packets each from 4 transmitters must decode the shared bundle"
        );
        assert_eq!(
            remaining_after_decode, 0,
            "All 56 packets across all 4 transmitters must be purged once solved"
        );
        assert_eq!(&recovered[..bundle_len], &msg[..bundle_len]);
    }

    #[test]
    fn test_recovery_without_pork_zero_and_one() {
        // Tier A: bundle_len = 480 B -> K = 32, full_data_blocks = 31, sym_bytes = 16.
        // Skips `pork == 0` (global parity bookend) and `pork == 1` (CRC hub seed),
        // starting at `pork == 2` so every packet has effective degree >= 2 after stripping
        // `anchor_bit`. Verifies that `IncrementalGeBasis` solves full rank without a degree-1 seed.
        let bundle_len = 480;
        let sizing = derive_sizing(bundle_len).unwrap();
        let encoded_len = bundle_len + BUNDLE_CRC32_BYTES;
        let full_data_blocks = (encoded_len + sizing.sym_bytes - 1) / sizing.sym_bytes;
        assert_eq!(full_data_blocks, 31);

        let mut msg = [0u8; 512];
        make_raw_payload(0x7E, bundle_len, &mut msg);

        let tx_id = 0x9999_BBBB_4321_8765u64;
        let mut rx = TwoStageDecoder::default();
        let mut wire_buf = [0u8; 64];
        let mut scratch = [0u8; 512];
        let mut recovered = [0u8; 512];
        let mut decoded_count = 0usize;
        let mut remaining_after_decode = usize::MAX;

        // Skip `pork == 0` bookend and `pork == 1..=32` anchored singletons; start at Phase 2
        // degree-2 Hamiltonian chain (`pork = 33..=68`, 36 packets, zero singletons, zero bookends)
        let chain_start = (full_data_blocks as u16) + 2;
        for pork in chain_start..(chain_start + 36) {
            let (len, _) =
                encode_wire_frame(tx_id, 42, pork, 0, &msg, bundle_len, &mut wire_buf).unwrap();
            let res = rx.push_wire_frame(
                &wire_buf[..len],
                &mut scratch,
                verify_bundle_crc32,
                |_, data| {
                    recovered[..data.len()].copy_from_slice(data);
                    decoded_count += 1;
                },
            );
            if let RxStepOutcome::DecodedBundles {
                remaining_packets, ..
            } = res
            {
                remaining_after_decode = remaining_packets;
                break;
            }
        }

        assert_eq!(
            decoded_count, 1,
            "Bundle must decode via incremental GE even when pork=0 and pork=1 are lost"
        );
        assert_eq!(
            remaining_after_decode, 0,
            "All packets must be purged once solved"
        );
        assert_eq!(&recovered[..bundle_len], &msg[..bundle_len]);
    }

    #[test]
    fn test_two_colliding_bundles_same_repeater_tx_node_id() {
        // Tier A: bundle_len = 480 B -> K = 32, full_data_blocks = 31, sym_bytes = 16.
        // A single repeater (`repeater_id`) forwards two distinct 480 B bundles interleaved
        // under the exact same `tx_node_id`. Because `cohort_pkts` exceeds `full_data_blocks + 4`,
        // `IncrementalGeBasis` triggers `ge_aborted` and falls back to mixed-pool Capture + SIC
        // to separate and decode both bundles cleanly.
        let bundle_len = 480;
        let sizing = derive_sizing(bundle_len).unwrap();
        let encoded_len = bundle_len + BUNDLE_CRC32_BYTES;
        let full_data_blocks = (encoded_len + sizing.sym_bytes - 1) / sizing.sym_bytes;
        assert_eq!(full_data_blocks, 31);

        let mut msg_a = [0u8; 512];
        let mut msg_b = [0u8; 512];
        make_raw_payload(0x3C, bundle_len, &mut msg_a);
        make_raw_payload(0xD2, bundle_len, &mut msg_b);

        let repeater_id = 0x7777_8888_9999_AAAAu64;
        let mut rx = TwoStageDecoder::default();
        let mut wire_buf = [0u8; 64];
        let mut scratch = [0u8; 512];
        let mut recovered = [[0u8; 512]; 2];
        let mut decoded_total = 0usize;
        let mut remaining_after_last = usize::MAX;

        // Interleave 48 packets per bundle (`pork = 1..=48`: 32 anchored singletons + 16 chain links)
        // under the exact same `repeater_id` (`96` packets total <= `MAX_POOL = 128`, `96 & 3 == 0`).
        for step in 0..48u16 {
            let pork = step + 1;
            let (len_a, _) =
                encode_wire_frame(repeater_id, 42, pork, 0, &msg_a, bundle_len, &mut wire_buf)
                    .unwrap();
            let res_a = rx.push_wire_frame(
                &wire_buf[..len_a],
                &mut scratch,
                verify_bundle_crc32,
                |_, data| {
                    if decoded_total < 2 {
                        recovered[decoded_total][..data.len()].copy_from_slice(data);
                    }
                    decoded_total += 1;
                },
            );
            if let RxStepOutcome::DecodedBundles {
                remaining_packets, ..
            } = res_a
            {
                remaining_after_last = remaining_packets;
            }

            let (len_b, _) =
                encode_wire_frame(repeater_id, 42, pork, 0, &msg_b, bundle_len, &mut wire_buf)
                    .unwrap();
            let res_b = rx.push_wire_frame(
                &wire_buf[..len_b],
                &mut scratch,
                verify_bundle_crc32,
                |_, data| {
                    if decoded_total < 2 {
                        recovered[decoded_total][..data.len()].copy_from_slice(data);
                    }
                    decoded_total += 1;
                },
            );
            if let RxStepOutcome::DecodedBundles {
                remaining_packets, ..
            } = res_b
            {
                remaining_after_last = remaining_packets;
            }
        }

        assert_eq!(
            decoded_total, 2,
            "Both colliding bundles forwarded under the same repeater tx_node_id must decode"
        );
        assert_eq!(
            remaining_after_last, 0,
            "All 80 packets from both colliding bundles must be purged once solved"
        );
        let got_a = recovered[0][..bundle_len] == msg_a[..bundle_len]
            || recovered[1][..bundle_len] == msg_a[..bundle_len];
        let got_b = recovered[0][..bundle_len] == msg_b[..bundle_len]
            || recovered[1][..bundle_len] == msg_b[..bundle_len];
        assert!(
            got_a && got_b,
            "Recovered payloads must match both msg_a and msg_b"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_header_roundtrip_and_crc7_bitflip_detection() {
        let hdr = PacketHeader {
            tx_node_id: 0x0123_4567_89AB_CDEF,
            stream_id: 0x1357_9BDF,
            bundle_len: 4096, // boundary max value
            pork: 0x0ABC,
            flags: 0,
        };

        let mut wire = [0u8; WIRE_HEADER_BYTES];
        hdr.encode_bytes(&mut wire).unwrap();

        let decoded = PacketHeader::decode_bytes(&wire).unwrap();
        assert_eq!(decoded, hdr);

        // Flip every single bit across all 96 wire header bits and verify CRC-7 catches all 96
        for byte_idx in 0..WIRE_HEADER_BYTES {
            for bit_idx in 0..8 {
                let mut corrupted = wire;
                corrupted[byte_idx] ^= 1u8 << bit_idx;
                let res = PacketHeader::decode_bytes(&corrupted);
                assert!(
                    matches!(res, Err(HeaderError::CrcMismatch { .. })),
                    "Bit flip at byte {byte_idx} bit {bit_idx} was not caught by CRC-7"
                );
            }
        }
    }

    #[test]
    fn test_anchored_hamiltonian_and_fountain_masks() {
        let node_a = 0xDEAD_BEEF_CAFE_BABEu64;
        let node_b = 0x1111_2222_3333_4444u64;
        let k = 12;
        let full_data_blocks = 10; // crc_block = 9, anchor_bit = 11
        let mask_words = (k + 31) >> 5;

        // Phase 0 (`pork == 0`): global parity check across `0..full_data_blocks` + anchor
        let m_global = derive_generator_mask(node_a, 42, 0, k, full_data_blocks);
        assert_eq!(m_global.weight(mask_words), full_data_blocks + 1);
        assert!(m_global.test(k - 1));

        // Phase 1a (`pork == 1`): anchored CRC hub seed `{crc_block, anchor_bit}`
        let m1 = derive_generator_mask(node_a, 42, 1, k, full_data_blocks);
        assert_eq!(m1.weight(mask_words), 2);
        assert!(m1.test(full_data_blocks - 1));
        assert!(m1.test(k - 1));

        // Phase 1b (`2 <= pork <= full_data_blocks + 1`): anchored systematic singletons `{b, anchor_bit}`
        for b in 0..full_data_blocks {
            let m = derive_generator_mask(node_a, 42, (2 + b) as u16, k, full_data_blocks);
            assert_eq!(m.weight(mask_words), 2);
            assert!(m.test(b));
            assert!(m.test(k - 1));
        }

        // Phase 2 (`full_data_blocks + 2 <= pork <= 2 * full_data_blocks + 1`):
        // degree-2 Hamiltonian cycle over `0..=crc_block`
        let mut visited = [false; 9];
        let deg2_start = (full_data_blocks as u16) + 2;
        let deg2_end = (full_data_blocks as u16) * 2 + 1;
        for pork in deg2_start..=deg2_end {
            let m = derive_generator_mask(node_a, 42, pork, k, full_data_blocks);
            assert_eq!(m.weight(mask_words), 3);
            assert!(m.test(k - 1), "Anchor bit must be set on Phase 2 packet");
            for b in 0..9 {
                if m.test(b) {
                    visited[b] = true;
                }
            }
        }
        assert!(
            visited.iter().all(|&x| x),
            "Degree-2 Hamiltonian chain must cover every pure data block"
        );

        // Phase 3 (`2 * full_data_blocks + 2 <= pork <= 3 * full_data_blocks + 1`):
        // full lap (`lap = 0`) of the degree-3 sliding-window Hamiltonian chain (`weight == 4`)
        let deg3_start = deg2_end + 1;
        let deg3_end = (full_data_blocks as u16) * 3 + 1;
        for pork in deg3_start..=deg3_end {
            let m = derive_generator_mask(node_a, 42, pork, k, full_data_blocks);
            assert_eq!(m.weight(mask_words), 4);
            assert!(m.test(k - 1), "Anchor bit must be set on Phase 3 packet");
        }

        // Phase 4 (`pork >= 3 * full_data_blocks + 2`): infinite alternating degree-2 (`weight == 3`)
        // and degree-3 (`weight == 4`) multi-lap Hamiltonian chains differing across nodes
        let tail_start = deg3_end + 1;
        let mut diff_count = 0usize;
        for i in 0..40u16 {
            let pork = tail_start + i;
            let ma = derive_generator_mask(node_a, 42, pork, k, full_data_blocks);
            let mb = derive_generator_mask(node_b, 42, pork, k, full_data_blocks);
            let expected_weight = if (i & 1) == 0 { 3 } else { 4 };
            assert_eq!(ma.weight(mask_words), expected_weight);
            assert!(ma.test(k - 1), "Anchor bit must be set on Phase 4 packet");
            if ma != mb {
                diff_count += 1;
            }
        }
        assert!(diff_count >= 30, "diff_count: {}", diff_count);
    }

    #[test]
    fn test_two_tier_sizing_grid() {
        // Tier A: K = 32, uniform 4-byte symbol steps over `encoded_len = bundle_len + 4 <= 31 * 44`
        assert_eq!(
            derive_sizing(1),
            Some(SizingParams {
                k: 32,
                sym_words: 1,
                sym_bytes: 4
            }) // 1 + 4 = 5 B <= 124 B
        );
        assert_eq!(
            derive_sizing(120),
            Some(SizingParams {
                k: 32,
                sym_words: 1,
                sym_bytes: 4
            }) // 120 + 4 = 124 B = 31 * 4
        );
        assert_eq!(
            derive_sizing(121),
            Some(SizingParams {
                k: 32,
                sym_words: 2,
                sym_bytes: 8
            }) // 121 + 4 = 125 B -> 8 B
        );
        assert_eq!(
            derive_sizing(368),
            Some(SizingParams {
                k: 32,
                sym_words: 3,
                sym_bytes: 12
            }) // 368 + 4 = 372 B = 31 * 12
        );
        assert_eq!(
            derive_sizing(492),
            Some(SizingParams {
                k: 32,
                sym_words: 4,
                sym_bytes: 16
            }) // 492 + 4 = 496 B = 31 * 16
        );
        assert_eq!(
            derive_sizing(616),
            Some(SizingParams {
                k: 32,
                sym_words: 5,
                sym_bytes: 20
            }) // 616 + 4 = 620 B = 31 * 20
        );
        assert_eq!(
            derive_sizing(988),
            Some(SizingParams {
                k: 32,
                sym_words: 8,
                sym_bytes: 32
            }) // 988 + 4 = 992 B = 31 * 32
        );
        assert_eq!(
            derive_sizing(1360),
            Some(SizingParams {
                k: 32,
                sym_words: 11,
                sym_bytes: 44
            }) // 1360 + 4 = 1364 B = 31 * 44 (max Tier A)
        );

        // Tier B: K = 96, uniform 4-byte symbol steps over `encoded_len = bundle_len + 4`
        assert_eq!(
            derive_sizing(1361),
            Some(SizingParams {
                k: 96,
                sym_words: 4,
                sym_bytes: 16
            }) // (1361 + 4 = 1365 B) -> ceil(1365 / 95) = 15 -> 16 B
        );
        assert_eq!(
            derive_sizing(1516),
            Some(SizingParams {
                k: 96,
                sym_words: 4,
                sym_bytes: 16
            }) // (1516 + 4 = 1520 B = 95 * 16)
        );
        assert_eq!(
            derive_sizing(1517),
            Some(SizingParams {
                k: 96,
                sym_words: 5,
                sym_bytes: 20
            }) // (1517 + 4 = 1521 B) -> 20 B
        );
        assert_eq!(
            derive_sizing(4096),
            Some(SizingParams {
                k: 96,
                sym_words: 11,
                sym_bytes: 44
            }) // (4096 + 4 = 4100 B) -> ceil(4100 / 95) = 44 B (11 words)
        );

        assert_eq!(derive_sizing(0), None);
        assert_eq!(derive_sizing(4097), None);
    }
}
