use super::*;

/// Simple deterministic CRC-32 (IEEE 802.3 polynomial) for inner bundle validation.
fn crc32(data: &[u8]) -> u32 {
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

/// Builds a test payload of `total_len` bytes where the last 4 bytes are the little-endian
/// CRC-32 of the preceding bytes.
fn make_bundle(seed: u8, total_len: usize, buf: &mut [u8]) {
    assert!(total_len >= 4);
    let body_len = total_len - 4;
    for i in 0..body_len {
        buf[i] = seed
            .wrapping_mul(31)
            .wrapping_add((i as u8).wrapping_mul(17))
            ^ ((i >> 3) as u8);
    }
    let checksum = crc32(&buf[..body_len]).to_le_bytes();
    buf[body_len..total_len].copy_from_slice(&checksum);
}

fn verify_bundle_crc(data: &[u8]) -> bool {
    if data.len() < 4 {
        return false;
    }
    let body_len = data.len() - 4;
    let expected = u32::from_le_bytes(data[body_len..].try_into().unwrap());
    crc32(&data[..body_len]) == expected
}

/// Encodes a single `RawPacket` from `bundle[..bundle_len]` using `coeff` and `block_id`
/// padding bytes for bytes beyond `bundle_len`.
fn encode_packet(
    bundle: &[u8],
    bundle_len: usize,
    k: usize,
    sym_words: usize,
    coeff: CoeffMask96,
) -> RawPacket {
    let sym_bytes = sym_words * 4;
    let mut pkt = RawPacket {
        coeff,
        data: [0u32; MAX_SYM_WORDS],
    };

    for block_id in 0..k {
        if !coeff.test(block_id) {
            continue;
        }
        let pad_byte = block_id as u8;

        for w in 0..sym_words {
            let mut bytes = [pad_byte; 4];
            for sub in 0..4 {
                let offset = block_id * sym_bytes + w * 4 + sub;
                if offset < bundle_len {
                    bytes[sub] = bundle[offset];
                }
            }
            pkt.data[w] ^= u32::from_le_bytes(bytes);
        }
    }
    pkt
}

/// Generates a deterministic pseudorandom stream of degree-1, degree-2, and degree-3
/// fountain symbols (mirroring the `tx_node_id + pork` PRNG encoder) sufficient to solve `k`.
fn generate_stream(
    bundle: &[u8],
    bundle_len: usize,
    k: usize,
    sym_words: usize,
    salt: usize,
    out: &mut [RawPacket],
) -> usize {
    let mut count = 0;
    let mut rng = (salt as u32).wrapping_add(1).wrapping_mul(0x9E37_79B9);
    let mut next_u32 = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };

    // 1. Seed ~K/2 pseudorandom degree-1 systematic symbols from PRNG
    for _ in 0..((k + 1) / 2) {
        let block_id = (next_u32() as usize) % k;
        let mut c = CoeffMask96::empty();
        c.set(block_id);
        out[count] = encode_packet(bundle, bundle_len, k, sym_words, c);
        count += 1;
    }

    // 2. Degree-2 ring symbols linking adjacent blocks (`b ^ ((b + 1) % k)`)
    for i in 0..k {
        let mut c = CoeffMask96::empty();
        c.set(i);
        c.set((i + 1) % k);
        out[count] = encode_packet(bundle, bundle_len, k, sym_words, c);
        count += 1;
    }

    // 3. Pseudorandom degree-2 and degree-3 fountain parity symbols (~K extra equations)
    for _ in 0..k {
        let mut c = CoeffMask96::empty();
        let deg = 2 + (next_u32() as usize % 2); // degree 2 or 3
        while c.weight((k + 31) >> 5) < deg {
            let bit = (next_u32() as usize) % k;
            c.set(bit);
        }
        out[count] = encode_packet(bundle, bundle_len, k, sym_words, c);
        count += 1;
    }

    count
}

#[test]
fn test_cand_ref_progress_and_stall_age() {
    let mut cref = CandRef::EMPTY;
    assert!(!cref.is_valid());

    cref = CandRef {
        pool_idx: 4,
        support: 1,
        is_derived: true,
        last_seq: 10,
    };
    assert!(cref.is_valid());
    assert_eq!(cref.stall_age(25), 15);

    cref.record_progress(30, false);
    assert_eq!(cref.support, 2);
    assert!(!cref.is_derived);
    assert_eq!(cref.stall_age(42), 12);
}

#[test]
fn test_single_bundle_with_virtual_padding() {
    let mut ws = DistillerWorkspace::default();
    let k = 8;
    let sym_words = 4; // 16 bytes per symbol -> 128B capacity, using 70B (trailing blocks padded)
    let bundle_len = 70;

    let mut msg = [0u8; 128];
    make_bundle(0x42, bundle_len, &mut msg);

    let mut pool = [RawPacket::default(); MAX_POOL];
    let pkt_count = generate_stream(&msg, bundle_len, k, sym_words, 0, &mut pool);

    let mut out_buf = [0u8; 128];
    let res = ws.distill_step(
        &mut pool,
        &mut [0u16; MAX_POOL],
        0,
        pkt_count,
        k,
        sym_words,
        bundle_len,
        &mut out_buf,
        verify_bundle_crc,
    );

    assert_eq!(
        res,
        DistillOutcome::DistilledOne {
            new_len: 0,
            bytes_written: bundle_len
        }
    );
    assert_eq!(&out_buf[..bundle_len], &msg[..bundle_len]);
}

#[test]
fn test_two_colliding_bundles_interleaved() {
    let mut ws = DistillerWorkspace::default();
    let k = 8;
    let sym_words = 4; // 16-byte symbols
    let bundle_len = 120;

    let mut msg_a = [0u8; 128];
    let mut msg_b = [0u8; 128];
    make_bundle(0x11, bundle_len, &mut msg_a);
    make_bundle(0x99, bundle_len, &mut msg_b);

    let mut stream_a = [RawPacket::default(); 64];
    let mut stream_b = [RawPacket::default(); 64];
    let len_a = generate_stream(&msg_a, bundle_len, k, sym_words, 0, &mut stream_a);
    let len_b = generate_stream(&msg_b, bundle_len, k, sym_words, 1, &mut stream_b);

    // Interleave packets from A and B into one shared `bundle_len` pool
    let mut pool = [RawPacket::default(); MAX_POOL];
    let mut pool_len = 0;
    let max_len = len_a.max(len_b);
    for i in 0..max_len {
        if i < len_a {
            pool[pool_len] = stream_a[i];
            pool_len += 1;
        }
        if i < len_b {
            pool[pool_len] = stream_b[i];
            pool_len += 1;
        }
    }

    let mut recovered = [[0u8; 128]; 2];
    for slot in 0..2 {
        match ws.distill_step(
            &mut pool,
            &mut [0u16; MAX_POOL],
            0,
            pool_len,
            k,
            sym_words,
            bundle_len,
            &mut recovered[slot],
            verify_bundle_crc,
        ) {
            DistillOutcome::DistilledOne {
                new_len,
                bytes_written,
            } => {
                assert_eq!(bytes_written, bundle_len);
                pool_len = new_len;
            }
            other => panic!("Expected DistilledOne on iteration {slot}, got {other:?}"),
        }
    }

    assert_eq!(pool_len, 0, "All packets from both messages must be purged");

    let got_a = recovered[0][..bundle_len] == msg_a[..bundle_len]
        || recovered[1][..bundle_len] == msg_a[..bundle_len];
    let got_b = recovered[0][..bundle_len] == msg_b[..bundle_len]
        || recovered[1][..bundle_len] == msg_b[..bundle_len];
    assert!(got_a && got_b, "Both colliding bundles must be recovered");
}
/*
#[test]
fn test_four_way_collision_via_later_pile() {
    use crate::packet_header::{decode_wire_frame, derive_sizing, encode_wire_frame};

    let mut ws = DistillerWorkspace::default();
    // Tier A: bundle_len = 120 B -> K = 32, sym_bytes = 4 (1 word), wire frame = 16 B
    let bundle_len = 120;
    let sizing = derive_sizing(bundle_len).unwrap();
    assert_eq!(sizing.k, 32);
    assert_eq!(sizing.sym_words, 1);

    let seeds = [0x11u8, 0x22, 0x33, 0x44];
    let node_ids = [
        0x1000_0000_0000_0001u64,
        0x2000_0000_0000_0002u64,
        0x3000_0000_0000_0003u64,
        0x4000_0000_0000_0004u64,
    ];
    let mut msgs = [[0u8; 128]; 4];
    for idx in 0..4 {
        make_bundle(seeds[idx], bundle_len, &mut msgs[idx]);
    }

    // Interleave 44 authentic wire frames per sender (32 systematic + 12 fountain coded = 176 pkts)
    let mut pool = [RawPacket::default(); MAX_POOL];
    let mut pool_len = 0;
    let mut wire_buf = [0u8; 64];

    for pork in 0..44u16 {
        for m in 0..4 {
            let (frame_len, _) = encode_wire_frame(
                node_ids[m],
                pork,
                0,
                &msgs[m],
                bundle_len,
                &mut wire_buf,
            )
            .unwrap();
            let (_, _, pkt) = decode_wire_frame(&wire_buf[..frame_len]).unwrap();
            pool[pool_len] = pkt;
            pool_len += 1;
        }
    }

    let mut recovered = [[0u8; 128]; 4];
    let mut solved_count = 0;

    while pool_len > 0 && solved_count < 4 {
        match ws.distill_step(
            &mut pool,
            pool_len,
            sizing.k,
            sizing.sym_words,
            bundle_len,
            &mut recovered[solved_count],
            verify_bundle_crc,
        ) {
            DistillOutcome::DistilledOne { new_len, .. } => {
                pool_len = new_len;
                solved_count += 1;
            }
            other => panic!("Stalled at solved_count={solved_count}: {other:?}"),
        }
    }

    assert_eq!(solved_count, 4);
    assert_eq!(pool_len, 0);

    for m in 0..4 {
        let found = (0..4).any(|r| recovered[r][..bundle_len] == msgs[m][..bundle_len]);
        assert!(found, "Message {m} was not recovered from 4-way wire collision");
    }
}
*/
#[test]
fn test_stranded_partial_burst_eviction() {
    let mut ws = DistillerWorkspace::default();
    let k = 6;
    let sym_words = 4;
    let bundle_len = 90;

    let mut dead_msg_1 = [0u8; 96];
    let mut dead_msg_2 = [0u8; 96];
    let mut live_msg = [0u8; 96];
    make_bundle(0xAA, bundle_len, &mut dead_msg_1);
    make_bundle(0xBB, bundle_len, &mut dead_msg_2);
    make_bundle(0x55, bundle_len, &mut live_msg);

    let mut pool = [RawPacket::default(); MAX_POOL];
    let mut pool_len = 0;

    // Pre-clog block 0's two candidate slots with single packets from two dead bursts
    let mut c0 = CoeffMask96::empty();
    c0.set(0);
    pool[pool_len] = encode_packet(&dead_msg_1, bundle_len, k, sym_words, c0);
    pool_len += 1;
    pool[pool_len] = encode_packet(&dead_msg_2, bundle_len, k, sym_words, c0);
    pool_len += 1;

    // Now append a complete stream for `live_msg` (which will spill into `later_pile` on block 0
    // until stall eviction clears one of the dead candidates)
    let mut live_stream = [RawPacket::default(); 32];
    let live_len = generate_stream(&live_msg, bundle_len, k, sym_words, 0, &mut live_stream);
    for i in 0..live_len {
        pool[pool_len] = live_stream[i];
        pool_len += 1;
    }

    let mut out_buf = [0u8; 96];
    let res = ws.distill_step(
        &mut pool,
        &mut [0u16; MAX_POOL],
        0,
        pool_len,
        k,
        sym_words,
        bundle_len,
        &mut out_buf,
        verify_bundle_crc,
    );

    match res {
        DistillOutcome::DistilledOne { new_len, .. } => {
            assert_eq!(&out_buf[..bundle_len], &live_msg[..bundle_len]);
            // Only the 2 dead packets should remain in the pool
            assert_eq!(new_len, 2);
        }
        other => panic!("Expected stall eviction to recover live_msg, got {other:?}"),
    }
}

#[test]
fn test_colliding_bundles_with_shared_blocks() {
    let mut ws = DistillerWorkspace::default();
    let k = 6;
    let sym_words = 4; // 16 bytes/block
    let bundle_len = 90;

    let mut msg_a = [0u8; 96];
    let mut msg_b = [0u8; 96];
    make_bundle(0x31, bundle_len, &mut msg_a);
    make_bundle(0x72, bundle_len, &mut msg_b);

    // Force Block 0 (bytes 0..16) to be identical between `msg_a` and `msg_b`,
    // then recompute each message's inner CRC-32
    msg_b[..16].copy_from_slice(&msg_a[..16]);
    let crc_a = crc32(&msg_a[..(bundle_len - 4)]).to_le_bytes();
    let crc_b = crc32(&msg_b[..(bundle_len - 4)]).to_le_bytes();
    msg_a[(bundle_len - 4)..bundle_len].copy_from_slice(&crc_a);
    msg_b[(bundle_len - 4)..bundle_len].copy_from_slice(&crc_b);

    let mut stream_a = [RawPacket::default(); 32];
    let mut stream_b = [RawPacket::default(); 32];
    let len_a = generate_stream(&msg_a, bundle_len, k, sym_words, 0, &mut stream_a);
    let len_b = generate_stream(&msg_b, bundle_len, k, sym_words, 1, &mut stream_b);

    let mut pool = [RawPacket::default(); MAX_POOL];
    let mut pool_len = 0;
    for i in 0..len_a.max(len_b) {
        if i < len_a {
            pool[pool_len] = stream_a[i];
            pool_len += 1;
        }
        if i < len_b {
            pool[pool_len] = stream_b[i];
            pool_len += 1;
        }
    }

    let mut recovered = [[0u8; 96]; 2];
    for slot in 0..2 {
        match ws.distill_step(
            &mut pool,
            &mut [0u16; MAX_POOL],
            0,
            pool_len,
            k,
            sym_words,
            bundle_len,
            &mut recovered[slot],
            verify_bundle_crc,
        ) {
            DistillOutcome::DistilledOne { new_len, .. } => {
                pool_len = new_len;
            }
            other => panic!("Failed on shared-block collision step {slot}: {other:?}"),
        }
    }

    assert_eq!(pool_len, 0);
    let got_a = recovered[0][..bundle_len] == msg_a[..bundle_len]
        || recovered[1][..bundle_len] == msg_a[..bundle_len];
    let got_b = recovered[0][..bundle_len] == msg_b[..bundle_len]
        || recovered[1][..bundle_len] == msg_b[..bundle_len];
    assert!(got_a && got_b);
}

#[test]
fn test_incomplete_pool_returns_need_more_symbols() {
    let mut ws = DistillerWorkspace::default();
    let k = 8;
    let sym_words = 4;
    let bundle_len = 120;

    let mut msg = [0u8; 128];
    make_bundle(0xCC, bundle_len, &mut msg);

    // Provide only 3 degree-1 packets out of K = 8
    let mut pool = [RawPacket::default(); MAX_POOL];
    for i in 0..3 {
        let mut c = CoeffMask96::empty();
        c.set(i);
        pool[i] = encode_packet(&msg, bundle_len, k, sym_words, c);
    }

    let mut out_buf = [0u8; 128];
    let res = ws.distill_step(
        &mut pool,
        &mut [0u16; MAX_POOL],
        0,
        3,
        k,
        sym_words,
        bundle_len,
        &mut out_buf,
        verify_bundle_crc,
    );

    assert_eq!(res, DistillOutcome::NeedMoreSymbols);
}
