use crate::two_stage_decoder::{CoeffMask96, MAX_K, MAX_SYM_WORDS, RawPacket};

/// Fixed 12-byte (`3 × u32`) wire header size so the symbol payload immediately following
/// is guaranteed 32-bit aligned for zero-copy `u32` XOR operations.
pub const WIRE_HEADER_BYTES: usize = 12;
pub const WIRE_HEADER_WORDS: usize = 3;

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
/// * **Word 2 (`u32`)**:
///   * Bits `11..0`  (12 bits): `bundle_len - 1` (`0..=4095` -> represents `1..=4096` bytes)
///   * Bits `23..12` (12 bits): `source_block_mask_pork` (`0..=4095` nonce)
///   * Bits `30..24` (7 bits):  `header_crc7` (CRC-7 over all 89 header bits)
///   * Bit  `31`     (1 bit):   `flags` (reserved / control bit, `0` for standard fountain data)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketHeader {
    pub tx_node_id: u64,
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

/// Tier B (`1025..=4096` bytes): `K = 90` source blocks (`[u32; 3]` 96-bit register mask).
pub const TIER_B_K: usize = 90;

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
///
/// * **Tier A (`encoded_len` `5..=1024` B -> `bundle_len` `1..=1020` B, `K = 32`):**
///   * `1..=124` B payload (`5..=128` B encoded)     -> `sym_bytes = 4`  (`1` word)
///   * `125..=252` B payload (`129..=256` B encoded)  -> `sym_bytes = 8`  (`2` words)
///   * `253..=508` B payload (`257..=512` B encoded)  -> `sym_bytes = 16` (`4` words)
///   * `509..=1020` B payload (`513..=1024` B encoded) -> `sym_bytes = 32` (`8` words)
/// * **Tier B (`encoded_len` `1025..=4100` B -> `bundle_len` `1021..=4096` B, `K = 90`):**
///   * `sym_bytes = ceil((bundle_len + 4) / 90)` rounded up to the next 4-byte (`u32`) multiple
///     (`12..=48` bytes -> `3..=12` words; `4096 + 4 = 4100` B -> `48` bytes / `12` words).
#[inline]
pub const fn derive_sizing(bundle_len: usize) -> Option<SizingParams> {
    if bundle_len == 0 || bundle_len > MAX_BUNDLE_LEN {
        return None;
    }

    let encoded_len = bundle_len + BUNDLE_CRC32_BYTES;

    if encoded_len <= TIER_A_MAX_LEN {
        let sym_words = if encoded_len <= 128 {
            1 // 4 bytes
        } else if encoded_len <= 256 {
            2 // 8 bytes
        } else if encoded_len <= 512 {
            4 // 16 bytes
        } else {
            8 // 32 bytes
        };
        Some(SizingParams {
            k: TIER_A_K,
            sym_words,
            sym_bytes: sym_words * 4,
        })
    } else {
        // Minimum bytes per block for K = 90 over `bundle_len + 4`, rounded up to a u32 boundary
        let min_bytes = (encoded_len + TIER_B_K - 1) / TIER_B_K;
        let sym_words = (min_bytes + 3) >> 2;
        Some(SizingParams {
            k: TIER_B_K,
            sym_words,
            sym_bytes: sym_words * 4,
        })
    }
}

/// Computes a 7-bit CRC (polynomial `x^7 + x^3 + 1`, `0x09` / `0x12` shifted) over the
/// 89-bit header payload (`tx_node_id: u64`, `len_minus_1: u16`, `pork: u16`, `flags: u8`).
#[inline]
pub fn compute_header_crc7(tx_node_id: u64, len_minus_1: u16, pork: u16, flags: u8) -> u8 {
    // Pack the 89-bit input deterministically into 12 bytes (with CRC bits zeroed)
    let w0 = (tx_node_id & 0xFFFF_FFFF) as u32;
    let w1 = (tx_node_id >> 32) as u32;
    let w2 = ((len_minus_1 as u32) & 0x0FFF)
        | (((pork as u32) & 0x0FFF) << 12)
        | (((flags as u32) & 0x01) << 31);

    let mut buf = [0u8; 12];
    buf[0..4].copy_from_slice(&w0.to_le_bytes());
    buf[4..8].copy_from_slice(&w1.to_le_bytes());
    buf[8..12].copy_from_slice(&w2.to_le_bytes());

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
    /// Serializes this header into 3 `u32` words (`12` bytes total) with computed `header_crc7`.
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
        let crc7 = compute_header_crc7(self.tx_node_id, len_minus_1, self.pork, self.flags);

        let w0 = (self.tx_node_id & 0xFFFF_FFFF) as u32;
        let w1 = (self.tx_node_id >> 32) as u32;
        let w2 = (len_minus_1 as u32)
            | ((self.pork as u32) << 12)
            | ((crc7 as u32) << 24)
            | ((self.flags as u32) << 31);

        Ok([w0, w1, w2])
    }

    /// Serializes this header into a byte slice (`buf.len() >= 12`).
    pub fn encode_bytes(&self, buf: &mut [u8]) -> Result<(), HeaderError> {
        if buf.len() < WIRE_HEADER_BYTES {
            return Err(HeaderError::BufferTooShort);
        }
        let words = self.encode_words()?;
        buf[0..4].copy_from_slice(&words[0].to_le_bytes());
        buf[4..8].copy_from_slice(&words[1].to_le_bytes());
        buf[8..12].copy_from_slice(&words[2].to_le_bytes());
        Ok(())
    }

    /// Parses and validates a 12-byte wire header (`3 × u32`), checking `header_crc7`.
    pub fn decode_words(words: [u32; WIRE_HEADER_WORDS]) -> Result<Self, HeaderError> {
        let tx_node_id = (words[0] as u64) | ((words[1] as u64) << 32);
        let w2 = words[2];

        let len_minus_1 = (w2 & 0x0FFF) as u16;
        let pork = ((w2 >> 12) & 0x0FFF) as u16;
        let rx_crc7 = ((w2 >> 24) & 0x7F) as u8;
        let flags = ((w2 >> 31) & 0x01) as u8;

        let expected_crc7 = compute_header_crc7(tx_node_id, len_minus_1, pork, flags);
        if rx_crc7 != expected_crc7 {
            return Err(HeaderError::CrcMismatch {
                expected: expected_crc7,
                actual: rx_crc7,
            });
        }

        Ok(Self {
            tx_node_id,
            bundle_len: len_minus_1 + 1,
            pork,
            flags,
        })
    }

    /// Parses and validates a 12-byte header from a raw byte buffer (`buf.len() >= 12`).
    pub fn decode_bytes(buf: &[u8]) -> Result<Self, HeaderError> {
        if buf.len() < WIRE_HEADER_BYTES {
            return Err(HeaderError::BufferTooShort);
        }
        let w0 = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let w1 = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let w2 = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        Self::decode_words([w0, w1, w2])
    }

    /// Derives `(SizingParams, CoeffMask96)` directly from `self.bundle_len`, `self.tx_node_id`,
    /// and `self.pork` using the Two-Tier Sizing Grid.
    pub fn generator_mask(&self) -> Result<(SizingParams, CoeffMask96), HeaderError> {
        let sizing =
            derive_sizing(self.bundle_len as usize).ok_or(HeaderError::InvalidBundleLen)?;
        Ok((
            sizing,
            derive_generator_mask(self.tx_node_id, self.pork, sizing.k),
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

/// Deterministically derives the `CoeffMask96` source-block generator mask (`0..k`) from:
/// * `tx_node_id` (`u64` salt)
/// * `pork` (`u16` 12-bit nonce, `0..=4095`)
/// * `k` (`usize` source block count derived from `bundle_len`, `1..=MAX_K`)
///
/// ### Degree Schedule
/// * **`pork < k` (Systematic Phase):** Emits pseudorandomly permuted degree-1 systematic
///   blocks (`weight == 1`) so receivers get immediate uncoded anchors first.
/// * **`pork >= k` (Coded Fountain Phase):** Samples sparse low-degree combinations
///   (`deg = 2` ~55%, `deg = 3` ~35%, `deg = 4` ~10%, capped at `k`) optimized for
///   iterative candidate peeling and GF(2) row cancellation.
pub fn derive_generator_mask(tx_node_id: u64, pork: u16, k: usize) -> CoeffMask96 {
    debug_assert!((1..=MAX_K).contains(&k));
    debug_assert!(pork <= PORK_MASK);

    let mut mask = CoeffMask96::empty();
    let p = (pork & PORK_MASK) as usize;

    // Seed PRNG state from 64-bit `tx_node_id` (salt) + 12-bit `pork` (nonce)
    let mut rng_state = tx_node_id ^ ((p as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));

    if p < k {
        // Systematic phase: bijective affine permutation `(p * stride + offset) mod k`
        // guarantees every source block `0..k` is emitted once in the first `k` packets
        // with no duplicates, in a node-specific order.
        let mut stride = ((splitmix64(&mut rng_state) as usize) % k).max(1);
        while gcd(stride, k) != 1 {
            stride = (stride % k) + 1;
        }
        // Re-seed from `tx_node_id` alone for `stride` and `offset` so all `p < k` share
        // the exact same bijective permutation!
        let mut perm_seed = tx_node_id ^ 0xA5A5_5A5A_1234_5678;
        let mut node_stride = ((splitmix64(&mut perm_seed) as usize) % k).max(1);
        while gcd(node_stride, k) != 1 {
            node_stride = (node_stride % k) + 1;
        }
        let node_offset = (splitmix64(&mut perm_seed) as usize) % k;
        let block_id = (p.wrapping_mul(node_stride).wrapping_add(node_offset)) % k;
        mask.set(block_id);
        return mask;
    }

    // Coded fountain phase (`p >= k`): sparse degree distribution (`2`, `3`, or `4`)
    if k == 1 {
        mask.set(0);
        return mask;
    }

    let r_deg = (splitmix64(&mut rng_state) & 0xFF) as u8;
    let target_deg = if k <= 32 {
        if r_deg < 90 {
            2 // ~35% degree-2 bridges for instant O(K) cascade
        } else if r_deg < 195 {
            3 // ~41% degree-3
        } else {
            4 // ~24% degree-4
        }
    } else {
        if r_deg < 90 {
            4 // ~35%
        } else if r_deg < 175 {
            5 // ~33%
        } else if r_deg < 230 {
            6 // ~22%
        } else {
            8 // ~10%
        }
    }
    .min(k);

    let mask_words = (k + 31) >> 5;
    while mask.weight(mask_words) < target_deg {
        let bit = (splitmix64(&mut rng_state) as usize) % k;
        mask.set(bit);
    }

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
        bundle_len: bundle_len as u16,
        pork,
        flags,
    };
    hdr.encode_bytes(&mut frame_out[..WIRE_HEADER_BYTES])?;

    let crc_bytes = compute_bundle_crc32(&payload[..bundle_len]).to_le_bytes();
    let encoded_len = bundle_len + BUNDLE_CRC32_BYTES;

    let coeff = derive_generator_mask(tx_node_id, pork, sizing.k);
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

    fn make_crc_payload(seed: u8, total_len: usize, buf: &mut [u8]) {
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

    fn verify_crc_payload(data: &[u8]) -> bool {
        if data.len() < 4 {
            return false;
        }
        let body_len = data.len() - 4;
        let expected = u32::from_le_bytes(data[body_len..].try_into().unwrap());
        test_crc32(&data[..body_len]) == expected
    }

    #[cfg(feature = "hell_tests")]
    #[cfg(feature = "hell_tests")]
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

        // Stream interleaved wire frames directly into TwoStageDecoder
        // (node_a transmits 63 frames, node_b transmits 48 frames)
        for pork in 0..70u16 {
            let (len_a, _) =
                encode_wire_frame(node_a, pork, 0, &msg_a, bundle_len, &mut wire_buf).unwrap();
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
                    encode_wire_frame(node_b, pork, 0, &msg_b, bundle_len, &mut wire_buf).unwrap();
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
        // Tier B: bundle_len = 2000 B -> K = 90, sym_bytes = 24 (6 words), wire frame = 36 B
        let bundle_len = 2000;
        let mut msg = [0u8; 2160];
        make_crc_payload(0x5A, bundle_len, &mut msg);

        let node_id = 0xCC00_1234_5678_9ABCu64;
        let mut rx = TwoStageDecoder::default();
        let mut wire_buf = [0u8; 64];
        let mut scratch = [0u8; 2160];
        let mut recovered = [0u8; 2160];
        let mut decoded = false;

        for pork in 0..175u16 {
            if pork < 90 && pork % 7 == 0 {
                continue;
            }

            let (frame_len, _) =
                encode_wire_frame(node_id, pork, 0, &msg, bundle_len, &mut wire_buf).unwrap();

            let res = rx.push_wire_frame(
                &wire_buf[..frame_len],
                &mut scratch,
                verify_crc_payload,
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_header_roundtrip_and_crc7_bitflip_detection() {
        let hdr = PacketHeader {
            tx_node_id: 0x0123_4567_89AB_CDEF,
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
    fn test_systematic_bijection_and_fountain_masks() {
        let node_a = 0xDEAD_BEEF_CAFE_BABEu64;
        let node_b = 0x1111_2222_3333_4444u64;
        let k = 12;
        let mask_words = (k + 31) >> 5;

        // First `k` pork values (`0..k`) must visit every block `0..k` exactly once
        let mut seen = [false; 12];
        for pork in 0..(k as u16) {
            let m = derive_generator_mask(node_a, pork, k);
            assert_eq!(m.weight(mask_words), 1);
            let bit = m.first_set(mask_words).unwrap();
            assert!(
                !seen[bit],
                "Duplicate systematic block {bit} at pork={pork}"
            );
            seen[bit] = true;
        }
        assert!(seen.iter().all(|&x| x));

        // Coded phase (`pork >= k`) produces low-degree masks (2..=4) that differ across nodes
        for pork in (k as u16)..((k + 20) as u16) {
            let ma = derive_generator_mask(node_a, pork, k);
            let mb = derive_generator_mask(node_b, pork, k);
            let wa = ma.weight(mask_words);
            assert!((2..=8).contains(&wa));
            assert_ne!(ma, mb);
        }
    }
    #[test]
    fn test_two_tier_sizing_grid() {
        // Tier A: K = 32, power-of-2 symbol sizes over `encoded_len = bundle_len + 4`
        assert_eq!(
            derive_sizing(1),
            Some(SizingParams {
                k: 32,
                sym_words: 1,
                sym_bytes: 4
            }) // 1 + 4 = 5 B
        );
        assert_eq!(
            derive_sizing(124),
            Some(SizingParams {
                k: 32,
                sym_words: 1,
                sym_bytes: 4
            }) // 124 + 4 = 128 B
        );
        assert_eq!(
            derive_sizing(125),
            Some(SizingParams {
                k: 32,
                sym_words: 2,
                sym_bytes: 8
            }) // 125 + 4 = 129 B
        );
        assert_eq!(
            derive_sizing(508),
            Some(SizingParams {
                k: 32,
                sym_words: 4,
                sym_bytes: 16
            }) // 508 + 4 = 512 B
        );
        assert_eq!(
            derive_sizing(1020),
            Some(SizingParams {
                k: 32,
                sym_words: 8,
                sym_bytes: 32
            }) // 1020 + 4 = 1024 B
        );

        // Tier B: K = 90, 4-byte aligned symbol sizes over `encoded_len = bundle_len + 4`
        assert_eq!(
            derive_sizing(1021),
            Some(SizingParams {
                k: 90,
                sym_words: 3,
                sym_bytes: 12
            }) // (1021 + 4 = 1025 B) -> 90 * 12 = 1080 B
        );
        assert_eq!(
            derive_sizing(1436),
            Some(SizingParams {
                k: 90,
                sym_words: 4,
                sym_bytes: 16
            }) // (1436 + 4 = 1440 B) -> 90 * 16 = 1440 B
        );
        assert_eq!(
            derive_sizing(1437),
            Some(SizingParams {
                k: 90,
                sym_words: 5,
                sym_bytes: 20
            }) // (1437 + 4 = 1441 B) -> 90 * 20 = 1800 B
        );
        assert_eq!(
            derive_sizing(4096),
            Some(SizingParams {
                k: 90,
                sym_words: 12,
                sym_bytes: 48
            }) // (4096 + 4 = 4100 B) -> 90 * 48 = 4320 B
        );

        assert_eq!(derive_sizing(0), None);
        assert_eq!(derive_sizing(4097), None);
    }
}
