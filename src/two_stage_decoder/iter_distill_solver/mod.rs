use crate::two_stage_decoder::{BitMask192, MAX_K, MAX_POOL, MAX_SYM_WORDS, RawPacket};

/// Maximum candidate slots per source block (`BoundedTable K W 2`).
pub const MAX_CANDS: usize = 2;

/// Maximum stall-eviction flushes (`flush_preserves_conservation`) per `distill_step`.
const MAX_STALL_FLUSHES: usize = 16;

/// Outcome of a single `DistillerWorkspace::distill_step` call.
#[derive(Debug, PartialEq, Eq)]
pub enum DistillOutcome {
    /// Distilled and CRC-validated one complete message (`bytes_written == bundle_len`),
    /// and purged all packets belonging to that message from `packets[..new_len]`.
    DistilledOne {
        new_len: usize,
        bytes_written: usize,
    },
    /// Pool does not yet contain enough linearly independent symbols to complete a message.
    NeedMoreSymbols,
    /// Invalid parameters (`k == 0`, `k > MAX_K`, `sym_words == 0`, etc.).
    InvalidParams,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InsertResult {
    AlreadyPresent,
    Inserted,
    SlotFull,
    InvalidPadding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeelOutcome {
    /// Packet is completely absorbed into `table` (e.g. degree-1 singleton or already explained).
    Consumed,
    /// Packet produced new candidate(s) in `table`, AND remains in `later_pile` to preserve
    /// `QueueConservesPool` if `table` is cleared on a stall flush.
    ProgressedAndRetain,
    /// Packet could not insert due to `SlotFull`; moved to `later_pile` (`defer_preserves_conservation`).
    Deferred,
    /// Packet has `>= 2` unknown blocks; stays in `now_pile` for subsequent waves.
    Unresolved,
}

#[inline]
fn xor_words_in_place(dst: &mut [u32; MAX_SYM_WORDS], src: &[u32; MAX_SYM_WORDS], sym_words: usize) {
    for w in 0..sym_words {
        dst[w] ^= src[w];
    }
}

#[inline]
fn words_eq(a: &[u32; MAX_SYM_WORDS], b: &[u32; MAX_SYM_WORDS], sym_words: usize) -> bool {
    a[..sym_words] == b[..sym_words]
}

/// Checks whether candidate block `block_id` satisfies deterministic padding (`block_id as u8`)
/// for every byte offset past `bundle_len` (`encoded_len`).
#[inline]
fn block_matches_padding(
    cand: &[u32; MAX_SYM_WORDS],
    block_id: usize,
    sym_words: usize,
    bundle_len: usize,
) -> bool {
    let sym_bytes = sym_words * 4;
    let block_start = block_id * sym_bytes;
    let block_end = block_start + sym_bytes;

    if block_end <= bundle_len {
        return true;
    }

    let expected_pad = block_id as u8;
    let expected_word = u32::from_le_bytes([expected_pad; 4]);

    for w in 0..sym_words {
        let word_start = block_start + w * 4;
        if word_start >= bundle_len {
            if cand[w] != expected_word {
                return false;
            }
        } else if word_start + 4 > bundle_len {
            let bytes = cand[w].to_le_bytes();
            for (sub, &b) in bytes.iter().enumerate() {
                if word_start + sub >= bundle_len && b != expected_pad {
                    return false;
                }
            }
        }
    }
    true
}

/// Bounded-slot candidate table (`2 × MAX_K` slots).
/// Mirrors `BoundedTable K W 2` in Lean.
struct BoundedTable {
    slots: [[[u32; MAX_SYM_WORDS]; MAX_CANDS]; MAX_K],
    counts: [u8; MAX_K],
}

impl BoundedTable {
    const fn new() -> Self {
        Self {
            slots: [[[0u32; MAX_SYM_WORDS]; MAX_CANDS]; MAX_K],
            counts: [0u8; MAX_K],
        }
    }

    fn clear_and_seed(&mut self, k: usize, sym_words: usize, full_data_blocks: usize) {
        for b in 0..k {
            self.counts[b] = 0;
        }
        // Pre-seed trailing 100%-padded blocks (`full_data_blocks..k`) as immutable anchors
        for b in full_data_blocks..k {
            let pad_word = u32::from_le_bytes([b as u8; 4]);
            for w in 0..sym_words {
                self.slots[b][0][w] = pad_word;
            }
            self.counts[b] = 1;
        }
    }

    fn insert(
        &mut self,
        b: usize,
        cand: &[u32; MAX_SYM_WORDS],
        sym_words: usize,
        bundle_len: usize,
    ) -> InsertResult {
        if !block_matches_padding(cand, b, sym_words, bundle_len) {
            return InsertResult::InvalidPadding;
        }
        let cnt = self.counts[b] as usize;
        for s in 0..cnt {
            if words_eq(&self.slots[b][s], cand, sym_words) {
                return InsertResult::AlreadyPresent;
            }
        }
        if cnt < MAX_CANDS {
            self.slots[b][cnt] = *cand;
            self.counts[b] = (cnt + 1) as u8;
            InsertResult::Inserted
        } else {
            InsertResult::SlotFull
        }
    }

    #[inline]
    fn is_complete(&self, k: usize) -> bool {
        self.counts[..k].iter().all(|&c| c > 0)
    }
}

/// Zero-heap `#[no_std]` Bounded-Slot Iterative Distilling Solver implementing
/// the verified Lean 4 `DistillingSolver` + `IterativeDistillation` algorithm.
pub struct DistillerWorkspace {
    table: BoundedTable,
}

impl Default for DistillerWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl DistillerWorkspace {
    pub const fn new() -> Self {
        Self {
            table: BoundedTable::new(),
        }
    }

    pub fn reset(&mut self) {
        self.table.counts = [0u8; MAX_K];
    }

    /// Runs one Bounded-Slot Capture + SIC distillation step over `packets[..pkt_count]`.
    #[allow(clippy::too_many_arguments)]
    pub fn distill_step<F>(
        &mut self,
        packets: &mut [RawPacket; MAX_POOL],
        pkt_rx_seq: &mut [u16; MAX_POOL],
        cur_seq: u16,
        pkt_count: usize,
        k: usize,
        sym_words: usize,
        bundle_len: usize,
        out_buf: &mut [u8],
        verify_inner_crc: F,
    ) -> DistillOutcome
    where
        F: Fn(&[u8]) -> bool,
    {
        if k == 0
            || k > MAX_K
            || sym_words == 0
            || sym_words > MAX_SYM_WORDS
            || pkt_count == 0
            || pkt_count > MAX_POOL
        {
            return DistillOutcome::InvalidParams;
        }

        let sym_bytes = sym_words * 4;
        if bundle_len == 0 || bundle_len > k * sym_bytes || out_buf.len() < bundle_len {
            return DistillOutcome::InvalidParams;
        }

        let mask_words = (k + 31) >> 5;
        let full_data_blocks = (bundle_len + sym_bytes - 1) / sym_bytes;

        self.table.clear_and_seed(k, sym_words, full_data_blocks);

        // `now_pile` starts with all active packets `0..pkt_count` (`QueueConservesPool`)
        let mut now_pile = BitMask192::empty();
        for i in 0..pkt_count {
            now_pile.set(i);
        }
        let mut later_pile = BitMask192::empty();

        for _flush in 0..=MAX_STALL_FLUSHES {
            // Run peeling waves on `now_pile` until fixpoint (`!progress`)
            loop {
                let mut progress = false;

                for pkt_idx in 0..pkt_count {
                    if !now_pile.test(pkt_idx) {
                        continue;
                    }

                    match self.try_peel_packet(
                        &packets[pkt_idx],
                        k,
                        mask_words,
                        sym_words,
                        full_data_blocks,
                        bundle_len,
                    ) {
                        PeelOutcome::Consumed => {
                            now_pile.clear(pkt_idx);
                            progress = true;
                        }
                        PeelOutcome::ProgressedAndRetain => {
                            now_pile.clear(pkt_idx);
                            later_pile.set(pkt_idx);
                            progress = true;
                        }
                        PeelOutcome::Deferred => {
                            // `defer_preserves_conservation`: move to `later_pile` on `SlotFull`
                            now_pile.clear(pkt_idx);
                            later_pile.set(pkt_idx);
                        }
                        PeelOutcome::Unresolved => {
                            // Stays in `now_pile` for subsequent peeling waves
                        }
                    }
                }

                if self.table.is_complete(k)
                    && self.assemble_and_validate(
                        packets,
                        pkt_count,
                        k,
                        mask_words,
                        sym_words,
                        full_data_blocks,
                        bundle_len,
                        out_buf,
                        &verify_inner_crc,
                    )
                {
                    let new_len = Self::purge_solved_message(
                        packets,
                        pkt_rx_seq,
                        pkt_count,
                        k,
                        sym_words,
                        &out_buf[..bundle_len],
                    );
                    return DistillOutcome::DistilledOne {
                        new_len,
                        bytes_written: bundle_len,
                    };
                }

                if !progress {
                    break;
                }
            }

            if later_pile.is_empty() {
                break;
            }

            // `flush_preserves_conservation`: evict stalled `BoundedTable` candidates,
            // re-seed padding anchors, and merge `later_pile` + remaining `now_pile`.
            self.table.clear_and_seed(k, sym_words, full_data_blocks);
            for w in 0..6 {
                now_pile.0[w] |= later_pile.0[w];
            }
            later_pile = BitMask192::empty();
        }

        // Refresh cohort arrival timestamps for packets whose blocks currently sit in `table`
        for pkt_idx in 0..pkt_count {
            let mut touches_active = false;
            for mw in 0..mask_words {
                let mut bits = packets[pkt_idx].coeff.0[mw];
                while bits != 0 {
                    let b = (mw << 5) + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    if b < full_data_blocks && self.table.counts[b] > 0 {
                        touches_active = true;
                        break;
                    }
                }
                if touches_active {
                    break;
                }
            }
            if touches_active {
                pkt_rx_seq[pkt_idx] = cur_seq;
            }
        }

        DistillOutcome::NeedMoreSymbols
    }

    /// Peels a single unknown block from `pkt` (`peel_step_sound`), or checks colliding
    /// candidates when all active blocks in `pkt` already have `>= 1` candidate.
    fn try_peel_packet(
        &mut self,
        pkt: &RawPacket,
        k: usize,
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
        bundle_len: usize,
    ) -> PeelOutcome {
        let mut active = [0usize; MAX_K];
        let mut active_len = 0usize;

        for mw in 0..mask_words {
            let mut bits = pkt.coeff.0[mw];
            while bits != 0 {
                let b = (mw << 5) + (bits.trailing_zeros() as usize);
                bits &= bits - 1;
                if b < k {
                    active[active_len] = b;
                    active_len += 1;
                }
            }
        }

        if active_len == 0 {
            return PeelOutcome::Consumed;
        }

        // Degree-1 singleton packet
        if active_len == 1 {
            let target = active[0];
            return match self.table.insert(target, &pkt.data, sym_words, bundle_len) {
                InsertResult::Inserted | InsertResult::AlreadyPresent | InsertResult::InvalidPadding => {
                    PeelOutcome::Consumed
                }
                InsertResult::SlotFull => PeelOutcome::Deferred,
            };
        }

        let mut empty_count = 0usize;
        let mut single_empty_target = 0usize;
        for &b in &active[..active_len] {
            if self.table.counts[b] == 0 {
                empty_count += 1;
                single_empty_target = b;
            }
        }

        if empty_count > 1 {
            return PeelOutcome::Unresolved;
        }

        // Cap combinatorial expansion (`2^(active_len - 1) <= 32`) on high-degree packets
        if active_len > 6 {
            return PeelOutcome::Unresolved;
        }

        if empty_count == 0 && self.packet_explained_by_table(pkt, &active[..active_len], sym_words) {
            return PeelOutcome::Consumed;
        }

        let mut targets = [0usize; MAX_K];
        let num_targets = if empty_count == 1 {
            targets[0] = single_empty_target;
            1
        } else {
            targets[..active_len].copy_from_slice(&active[..active_len]);
            active_len
        };

        let mut any_inserted = false;
        let mut saw_slot_full = false;

        for &target in &targets[..num_targets] {
            // Deterministic padding blocks (`full_data_blocks..k`) are fixed anchors
            if target >= full_data_blocks {
                continue;
            }

            let mut known = [0usize; 6];
            let mut known_len = 0usize;
            for &b in &active[..active_len] {
                if b != target {
                    known[known_len] = b;
                    known_len += 1;
                }
            }

            let num_combos = 1usize << known_len;
            for combo in 0..num_combos {
                let mut candidate = pkt.data;
                for (bit_pos, &block_idx) in known[..known_len].iter().enumerate() {
                    let slot_choice = (combo >> bit_pos) & 1;
                    let cnt = self.table.counts[block_idx] as usize;
                    let slot_idx = slot_choice.min(cnt - 1);
                    xor_words_in_place(&mut candidate, &self.table.slots[block_idx][slot_idx], sym_words);
                }

                match self.table.insert(target, &candidate, sym_words, bundle_len) {
                    InsertResult::Inserted => any_inserted = true,
                    InsertResult::SlotFull => saw_slot_full = true,
                    InsertResult::AlreadyPresent | InsertResult::InvalidPadding => {}
                }
            }
        }

        if any_inserted {
            PeelOutcome::ProgressedAndRetain
        } else if saw_slot_full {
            PeelOutcome::Deferred
        } else {
            PeelOutcome::Unresolved
        }
    }

    fn packet_explained_by_table(
        &self,
        pkt: &RawPacket,
        active: &[usize],
        sym_words: usize,
    ) -> bool {
        let num_combos = 1usize << active.len();
        for combo in 0..num_combos {
            let mut acc = [0u32; MAX_SYM_WORDS];
            for (bit_pos, &block_idx) in active.iter().enumerate() {
                let slot_choice = (combo >> bit_pos) & 1;
                let cnt = self.table.counts[block_idx] as usize;
                let slot_idx = slot_choice.min(cnt - 1);
                xor_words_in_place(&mut acc, &self.table.slots[block_idx][slot_idx], sym_words);
            }
            if words_eq(&acc, &pkt.data, sym_words) {
                return true;
            }
        }
        false
    }

    /// Hub-ordered constraint-propagation DFS (`assemble_and_validate`):
    /// Orders blocks by parity-equation degree, seeds the highest-degree hub block,
    /// propagates unit equations (`unassigned_count == 1`), and validates via `verify_inner_crc`.
    #[allow(clippy::too_many_arguments)]
    fn assemble_and_validate<F>(
        &self,
        packets: &[RawPacket; MAX_POOL],
        pkt_count: usize,
        k: usize,
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
        bundle_len: usize,
        out_buf: &mut [u8],
        verify_inner_crc: &F,
    ) -> bool
    where
        F: Fn(&[u8]) -> bool,
    {
        let mut block_deg = [0u16; MAX_K];
        for p_idx in 0..pkt_count {
            if packets[p_idx].coeff.weight(mask_words) < 2 {
                continue;
            }
            for mw in 0..mask_words {
                let mut bits = packets[p_idx].coeff.0[mw];
                while bits != 0 {
                    let b = (mw << 5) + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    if b < full_data_blocks {
                        block_deg[b] = block_deg[b].saturating_add(1);
                    }
                }
            }
        }

        let mut order = [0usize; MAX_K];
        for i in 0..full_data_blocks {
            order[i] = i;
        }
        for i in 1..full_data_blocks {
            let key = order[i];
            let key_deg = block_deg[key];
            let mut j = i;
            while j > 0 && block_deg[order[j - 1]] < key_deg {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = key;
        }

        let hub_block = if full_data_blocks > 0 { order[0] } else { 0 };
        let hub_cnt = self.table.counts[hub_block] as usize;

        for seed_slot in 0..hub_cnt {
            let mut assigned = [None::<u8>; MAX_K];
            assigned[hub_block] = Some(seed_slot as u8);
            for b in full_data_blocks..k {
                assigned[b] = Some(0);
            }

            if self.branch_unassigned(
                packets,
                pkt_count,
                &mut assigned,
                &order,
                full_data_blocks,
                k,
                mask_words,
                sym_words,
                bundle_len,
                out_buf,
                &mut 0usize,
                verify_inner_crc,
            ) {
                return true;
            }
        }

        false
    }

    #[allow(clippy::too_many_arguments)]
    fn branch_unassigned<F>(
        &self,
        packets: &[RawPacket; MAX_POOL],
        pkt_count: usize,
        assigned: &mut [Option<u8>; MAX_K],
        order: &[usize; MAX_K],
        full_data_blocks: usize,
        k: usize,
        mask_words: usize,
        sym_words: usize,
        bundle_len: usize,
        out_buf: &mut [u8],
        nodes: &mut usize,
        verify_inner_crc: &F,
    ) -> bool
    where
        F: Fn(&[u8]) -> bool,
    {
        const MAX_BRANCH_NODES: usize = 128;
        if *nodes >= MAX_BRANCH_NODES {
            return false;
        }
        *nodes += 1;

        // Unit propagation over multi-block packets in `packets[..pkt_count]`
        let mut changed = true;
        while changed {
            changed = false;
            for p_idx in 0..pkt_count {
                if packets[p_idx].coeff.weight(mask_words) < 2 {
                    continue;
                }
                let mut unassigned_b = None;
                let mut unassigned_count = 0usize;
                let mut expected = packets[p_idx].data;

                for mw in 0..mask_words {
                    let mut bits = packets[p_idx].coeff.0[mw];
                    while bits != 0 {
                        let b = (mw << 5) + (bits.trailing_zeros() as usize);
                        bits &= bits - 1;
                        if b >= k {
                            continue;
                        }
                        if let Some(s) = assigned[b] {
                            xor_words_in_place(
                                &mut expected,
                                &self.table.slots[b][s as usize],
                                sym_words,
                            );
                        } else {
                            unassigned_b = Some(b);
                            unassigned_count += 1;
                        }
                    }
                }

                if unassigned_count == 1 {
                    let target = unassigned_b.unwrap();
                    let cnt = self.table.counts[target] as usize;
                    for s in 0..cnt {
                        if words_eq(&self.table.slots[target][s], &expected, sym_words) {
                            assigned[target] = Some(s as u8);
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }

        let next_unassigned = order[..full_data_blocks]
            .iter()
            .copied()
            .find(|&b| assigned[b].is_none());

        if let Some(b) = next_unassigned {
            let cnt = self.table.counts[b] as usize;
            for slot in 0..cnt {
                let saved = *assigned;
                assigned[b] = Some(slot as u8);
                if self.branch_unassigned(
                    packets,
                    pkt_count,
                    assigned,
                    order,
                    full_data_blocks,
                    k,
                    mask_words,
                    sym_words,
                    bundle_len,
                    out_buf,
                    nodes,
                    verify_inner_crc,
                ) {
                    return true;
                }
                *assigned = saved;
            }
            return false;
        }

        // Unpack candidate message, verify deterministic padding, and run inner CRC-32 check
        let sym_bytes = sym_words * 4;
        for b in 0..k {
            let slot = assigned[b].unwrap() as usize;
            let c_data = &self.table.slots[b][slot];
            let expected_pad_byte = b as u8;

            for w in 0..sym_words {
                let bytes = c_data[w].to_le_bytes();
                for (sub, &byte) in bytes.iter().enumerate() {
                    let global_offset = b * sym_bytes + w * 4 + sub;
                    if global_offset < bundle_len {
                        out_buf[global_offset] = byte;
                    } else if byte != expected_pad_byte {
                        return false;
                    }
                }
            }
        }

        verify_inner_crc(&out_buf[..bundle_len])
    }

    /// Successive Interference Cancellation (SIC) Re-Encode Purge (`purgeMessage`).
    /// Mirrors `purge_removes_all_of_M` and `purge_preserves_supply`.
    pub fn purge_solved_message(
        packets: &mut [RawPacket; MAX_POOL],
        pkt_rx_seq: &mut [u16; MAX_POOL],
        pkt_count: usize,
        k: usize,
        sym_words: usize,
        solved_msg: &[u8],
    ) -> usize {
        let mask_words = (k + 31) >> 5;
        let sym_bytes = sym_words * 4;
        let bundle_len = solved_msg.len();

        let mut i = 0;
        let mut len = pkt_count;
        while i < len {
            let mut expected = [0u32; MAX_SYM_WORDS];

            for block_id in 0..k {
                if !packets[i].coeff.test(block_id) {
                    continue;
                }
                let pad_byte = block_id as u8;

                for w in 0..sym_words {
                    let mut bytes = [pad_byte; 4];
                    for sub in 0..4 {
                        let offset = block_id * sym_bytes + w * 4 + sub;
                        if offset < bundle_len {
                            bytes[sub] = solved_msg[offset];
                        }
                    }
                    expected[w] ^= u32::from_le_bytes(bytes);
                }
            }

            let is_explained = !packets[i].coeff.is_zero(mask_words)
                && packets[i].data[..sym_words] == expected[..sym_words];

            if is_explained {
                len -= 1;
                packets[i] = packets[len];
                pkt_rx_seq[i] = pkt_rx_seq[len];
            } else {
                i += 1;
            }
        }

        len
    }
}

#[cfg(test)]
mod tests;
