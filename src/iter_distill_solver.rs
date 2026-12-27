use crate::two_stage_decoder::{
    CoeffMask96, LengthBucket, MAX_K, MAX_SYM_WORDS, PacketEntry, SlotState,
};

/// Maximum active candidate references per block (`[slot 0, slot 1]`).
/// Additional colliding candidates remain safely inside `packets[..pkt_count]` and
/// shuffle into active slots on stall.
pub const MAX_CANDS: usize = 2;

/// Maximum derived / virtual-padding symbols stored in `derived_buf`.
/// Indices `0..MAX_POOL` (`0..192`) reference `packets` directly;
/// indices `192..256` reference `derived_buf[idx - 192]`.
pub const MAX_DERIVED_SLOTS: usize = 192;

/// Maximum active GF(2) parity rows tracked per distillation pass.
const MAX_ACTIVE_ROWS: usize = 320; // Holds parity rows for two full K=96 streams (~110 each)

/// Stall threshold (in incoming packets) before a low-support candidate is shuffled out.
const STALL_AGE_LIMIT: u16 = 24;

/// Maximum stall-eviction / buffer-shuffle passes per `distill_step`.
const MAX_STALL_FLUSHES: usize = 3;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandRef {
    pub pool_idx: u16,
    pub support: u8,
    pub is_derived: bool,
    pub last_seq: u16,
}

impl Default for CandRef {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl CandRef {
    pub const EMPTY: Self = Self {
        pool_idx: u16::MAX,
        support: 0,
        is_derived: false,
        last_seq: 0,
    };

    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.support > 0
    }

    #[inline]
    pub fn record_progress(&mut self, rx_seq: u16, derived: bool) {
        if self.support < 7 {
            self.support += 1;
        }
        if !derived {
            self.is_derived = false;
        }
        self.last_seq = rx_seq;
    }

    #[inline]
    pub fn stall_age(&self, current_seq: u16) -> u16 {
        current_seq.wrapping_sub(self.last_seq)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct MatrixRow {
    pub coeff: CoeffMask96,
    pub data: [u32; MAX_SYM_WORDS],
    pub src_pkt: u16,
    pub active: bool,
}

impl Default for MatrixRow {
    fn default() -> Self {
        Self {
            coeff: CoeffMask96::empty(),
            data: [0; MAX_SYM_WORDS],
            src_pkt: u16::MAX,
            active: false,
        }
    }
}

pub(crate) enum InsertResult {
    Accepted,
    SlotFull,
}

/// Zero-heap Capture + Successive Interference Cancellation (SIC) workspace backed
/// directly by the caller's reception buffer `packets[..pkt_count]`.
pub struct DistillerWorkspace {
    /// Active 2-slot candidate references per block (`720` bytes total).
    pub(crate) active_cands: [[CandRef; MAX_CANDS]; MAX_K],
    /// Compact scratch buffer for multi-degree peeled symbols and trailing virtual padding.
    pub(crate) derived_buf: [[u32; MAX_SYM_WORDS]; MAX_DERIVED_SLOTS],
    pub(crate) derived_count: usize,
    pub(crate) rows: [MatrixRow; MAX_ACTIVE_ROWS],
    pub(crate) row_count: usize,
    pub(crate) rx_seq: u16,
}

impl Default for DistillerWorkspace {
    fn default() -> Self {
        Self {
            active_cands: [[CandRef::EMPTY; MAX_CANDS]; MAX_K],
            derived_buf: [[0; MAX_SYM_WORDS]; MAX_DERIVED_SLOTS],
            derived_count: 0,
            rows: [MatrixRow::default(); MAX_ACTIVE_ROWS],
            row_count: 0,
            rx_seq: 0,
        }
    }
}

impl DistillerWorkspace {
    pub fn reset(&mut self) {
        self.active_cands = [[CandRef::EMPTY; MAX_CANDS]; MAX_K];
        self.derived_count = 0;
        self.row_count = 0;
        self.rx_seq = 0;
    }

    #[inline]
    pub(crate) fn resolve_cand<'a>(
        &'a self,
        cand: CandRef,
        entries: &'a [PacketEntry],
    ) -> &'a [u32; MAX_SYM_WORDS] {
        let idx = cand.pool_idx as usize;
        if !cand.is_derived {
            &entries[idx].pkt.data
        } else {
            &self.derived_buf[idx]
        }
    }

    #[inline]
    pub(crate) fn alloc_derived(&mut self, data: &[u32], sym_words: usize) -> Option<u16> {
        for i in 0..self.derived_count {
            if self.derived_buf[i][..sym_words] == data[..sym_words] {
                return Some(i as u16);
            }
        }
        if self.derived_count >= MAX_DERIVED_SLOTS {
            return None;
        }
        let slot = self.derived_count;
        self.derived_buf[slot][..sym_words].copy_from_slice(&data[..sym_words]);
        self.derived_count += 1;
        Some(slot as u16)
    }

    pub(crate) fn insert_or_reinforce_ref(
        &mut self,
        block_id: usize,
        pool_idx: u16,
        entries: &[PacketEntry],
        sym_words: usize,
        full_data_blocks: usize,
        is_derived: bool,
    ) -> InsertResult {
        let val = if !is_derived {
            &entries[pool_idx as usize].pkt.data[..sym_words]
        } else {
            &self.derived_buf[pool_idx as usize][..sym_words]
        };

        // 1. Reinforce if an active slot already holds an identical payload
        for s in 0..MAX_CANDS {
            let existing = self.active_cands[block_id][s];
            if existing.is_valid() && self.resolve_cand(existing, entries)[..sym_words] == *val {
                if block_id < full_data_blocks {
                    if !is_derived {
                        self.active_cands[block_id][s].pool_idx = pool_idx;
                    }
                    self.active_cands[block_id][s].record_progress(self.rx_seq, is_derived);
                }
                return InsertResult::Accepted;
            }
        }

        // 2. Insert into a vacant active slot
        for s in 0..MAX_CANDS {
            if !self.active_cands[block_id][s].is_valid() {
                self.active_cands[block_id][s] = CandRef {
                    pool_idx,
                    support: 1,
                    is_derived,
                    last_seq: self.rx_seq,
                };
                return InsertResult::Accepted;
            }
        }

        // 3. Solid (`!is_derived`) systematic symbol replaces a derived guess when full
        if !is_derived && block_id < full_data_blocks {
            if let Some(evict_s) =
                (0..MAX_CANDS).find(|&s| self.active_cands[block_id][s].is_derived)
            {
                self.active_cands[block_id][evict_s] = CandRef {
                    pool_idx,
                    support: 1,
                    is_derived: false,
                    last_seq: self.rx_seq,
                };
                return InsertResult::Accepted;
            }
        }

        InsertResult::SlotFull
    }

    /// Runs Capture + SIC distillation directly over `bucket` (`Vec<PacketEntry>` + `cursor`).
    pub fn distill_bucket<F>(
        &mut self,
        bucket: &mut LengthBucket,
        cur_seq: u16,
        encoded_len: usize,
        out_buf: &mut [u8],
        verify_inner_crc: F,
    ) -> DistillOutcome
    where
        F: Fn(&[u8]) -> bool,
    {
        let k = bucket.sizing.k;
        let sym_words = bucket.sizing.sym_words;
        let sym_bytes = sym_words * 4;

        if k == 0
            || k > MAX_K
            || sym_words == 0
            || sym_words > MAX_SYM_WORDS
            || bucket.active_pkt_count == 0
            || encoded_len == 0
            || encoded_len > k * sym_bytes
            || out_buf.len() < encoded_len
        {
            return DistillOutcome::InvalidParams;
        }

        self.reset();

        let mask_words = (k + 31) >> 5;
        let full_data_blocks = (encoded_len + sym_bytes - 1) / sym_bytes;

        // 1. Pre-seed deterministic 100%-padded trailing blocks (`full_data_blocks..k`)
        for block_id in full_data_blocks..k {
            let pad_byte = block_id as u8;
            let pad_word = u32::from_le_bytes([pad_byte; 4]);
            let mut pad_sym = [0u32; MAX_SYM_WORDS];
            for w in 0..sym_words {
                pad_sym[w] = pad_word;
            }
            if let Some(p_idx) = self.alloc_derived(&pad_sym, sym_words) {
                self.active_cands[block_id][0] = CandRef {
                    pool_idx: p_idx,
                    support: 7,
                    is_derived: true,
                    last_seq: 0,
                };
            }
        }

        // Start scanning from `0` on fresh solve (or `bucket.cursor` if continuing)
        bucket.cursor = 0;
        for entry in &mut bucket.packets {
            if !entry.is_free() {
                entry.state = SlotState::Unprocessed;
            }
        }

        let mut stall_flushes = 0usize;

        loop {
            let mut deferred_count = 0usize;
            let total_slots = bucket.packets.len();

            while bucket.cursor < total_slots {
                let pkt_idx = bucket.cursor;
                bucket.cursor += 1;

                // Skip `Free` slots and slots already pinned in `InActiveCands`
                if !bucket.packets[pkt_idx].is_unprocessed() {
                    continue;
                }

                self.rx_seq = if self.rx_seq == u16::MAX {
                    1
                } else {
                    self.rx_seq + 1
                };

                let weight = bucket.packets[pkt_idx].pkt.coeff.weight(mask_words);
                if weight == 0 {
                    bucket.packets[pkt_idx].state = SlotState::LaterPile;
                    continue;
                } else if weight == 1 {
                    let block_id = bucket.packets[pkt_idx]
                        .pkt
                        .coeff
                        .first_set(mask_words)
                        .unwrap();
                    if block_id >= k {
                        bucket.packets[pkt_idx].state = SlotState::LaterPile;
                        continue;
                    }

                    match self.insert_or_reinforce_ref(
                        block_id,
                        pkt_idx as u16,
                        &bucket.packets,
                        sym_words,
                        full_data_blocks,
                        false,
                    ) {
                        InsertResult::Accepted => {
                            bucket.packets[pkt_idx].state = SlotState::InActiveCands;
                        }
                        InsertResult::SlotFull => {
                            bucket.packets[pkt_idx].state = SlotState::LaterPile;
                            deferred_count += 1;

                            // Batch-defer remaining `Unprocessed` packets ahead of `cursor` that also
                            // carry a conflicting third candidate on `block_id` so the dominant stream
                            // isn't fragmented across passes.
                            for ahead in bucket.cursor..total_slots {
                                if !bucket.packets[ahead].is_unprocessed() {
                                    continue;
                                }
                                let a_coeff = bucket.packets[ahead].pkt.coeff;
                                if a_coeff.weight(mask_words) == 1 && a_coeff.test(block_id) {
                                    let matches_active = (0..MAX_CANDS).any(|s| {
                                        let c = self.active_cands[block_id][s];
                                        c.is_valid()
                                            && self.resolve_cand(c, &bucket.packets)[..sym_words]
                                                == bucket.packets[ahead].pkt.data[..sym_words]
                                    });
                                    if !matches_active {
                                        bucket.packets[ahead].state = SlotState::LaterPile;
                                        deferred_count += 1;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Multi-degree parity packet -> register equation row referencing `pkt_idx`
                    let pkt_coeff = bucket.packets[pkt_idx].pkt.coeff;
                    let pkt_data = bucket.packets[pkt_idx].pkt.data;

                    let dup = (0..self.row_count).any(|r| {
                        self.rows[r].active
                            && self.rows[r].coeff.0[..mask_words] == pkt_coeff.0[..mask_words]
                            && self.rows[r].data[..sym_words] == pkt_data[..sym_words]
                    });

                    if dup {
                        bucket.packets[pkt_idx].state = SlotState::InActiveCands;
                    } else {
                        let target_slot = if self.row_count < self.rows.len() {
                            let idx = self.row_count;
                            self.row_count += 1;
                            Some(idx)
                        } else {
                            (0..self.row_count).find(|&r| !self.rows[r].active)
                        };

                        if let Some(idx) = target_slot {
                            self.rows[idx].coeff = pkt_coeff;
                            self.rows[idx].data[..sym_words]
                                .copy_from_slice(&pkt_data[..sym_words]);
                            self.rows[idx].src_pkt = pkt_idx as u16;
                            self.rows[idx].active = true;
                            bucket.packets[pkt_idx].state = SlotState::InActiveCands;
                        } else {
                            bucket.packets[pkt_idx].state = SlotState::LaterPile;
                            deferred_count += 1;
                        }
                    }
                }
            }

            // Propagate peeling & reduced-row GF(2) elimination ONCE after ingesting batch
            self.propagate_peeling(
                &mut bucket.packets,
                mask_words,
                sym_words,
                full_data_blocks,
                false,
                &mut deferred_count,
            );

            // Run DFS assembly & CRC validation once per pass after `cursor` finishes scanning
            if self.all_blocks_have_candidate(k)
                && self.assemble_and_validate(
                    &bucket.packets,
                    k,
                    mask_words,
                    sym_words,
                    encoded_len,
                    out_buf,
                    &verify_inner_crc,
                )
            {
                Self::purge_solved_message(bucket, &out_buf[..encoded_len]);
                return DistillOutcome::DistilledOne {
                    new_len: bucket.active_pkt_count,
                    bytes_written: encoded_len,
                };
            }

            if deferred_count == 0 || stall_flushes >= MAX_STALL_FLUSHES {
                break;
            }

            if !self.evict_and_shuffle_candidates(
                bucket,
                full_data_blocks,
                mask_words,
                sym_words,
                stall_flushes,
            ) {
                break;
            }

            self.propagate_peeling(
                &mut bucket.packets,
                mask_words,
                sym_words,
                full_data_blocks,
                false,
                &mut deferred_count,
            );

            if self.all_blocks_have_candidate(k)
                && self.assemble_and_validate(
                    &bucket.packets,
                    k,
                    mask_words,
                    sym_words,
                    encoded_len,
                    out_buf,
                    &verify_inner_crc,
                )
            {
                Self::purge_solved_message(bucket, &out_buf[..encoded_len]);
                return DistillOutcome::DistilledOne {
                    new_len: bucket.active_pkt_count,
                    bytes_written: encoded_len,
                };
            }

            // Promote `LaterPile` entries back to `Unprocessed` and restart `cursor = 0`
            // (skipping `Free` and `InActiveCands` entries automatically!)
            for entry in &mut bucket.packets {
                if entry.is_later_pile() {
                    entry.state = SlotState::Unprocessed;
                }
            }
            bucket.cursor = 0;
            stall_flushes += 1;
        }

        // Refresh cohort sequence on active candidates & rows so live bursts never expire
        for b in 0..full_data_blocks {
            for s in 0..MAX_CANDS {
                let cref = self.active_cands[b][s];
                if cref.is_valid() && !cref.is_derived {
                    let idx = cref.pool_idx as usize;
                    if idx < bucket.packets.len() && !bucket.packets[idx].is_free() {
                        bucket.packets[idx].refresh_seq(cur_seq);
                    }
                }
            }
        }
        for r_idx in 0..self.row_count {
            let row = &self.rows[r_idx];
            if !row.active {
                continue;
            }
            let touches_active = (0..full_data_blocks).any(|b| {
                row.coeff.test(b)
                    && (self.active_cands[b][0].is_valid() || self.active_cands[b][1].is_valid())
            });
            let idx = row.src_pkt as usize;
            if touches_active && idx < bucket.packets.len() && !bucket.packets[idx].is_free() {
                bucket.packets[idx].refresh_seq(cur_seq);
            }
        }

        DistillOutcome::NeedMoreSymbols
    }

    /// Successive Interference Cancellation (SIC) Re-Encode Purge:
    /// 1. Marks all packet slots explained by `solved_msg` as `SlotState::Free` and pushes
    ///    their indices onto `bucket.free_indices`.
    /// 2. Promotes any `SlotState::LaterPile` slots back to `SlotState::Unprocessed`.
    /// 3. Rebuilds `bucket.union_mask` and resets `bucket.cursor = 0` so the next pass
    ///    immediately ingests the surviving/deferred stream.
    pub fn purge_solved_message(bucket: &mut LengthBucket, solved_msg: &[u8]) -> usize {
        let k = bucket.sizing.k;
        let sym_words = bucket.sizing.sym_words;
        let mask_words = (k + 31) >> 5;
        let sym_bytes = sym_words * 4;
        let bundle_len = solved_msg.len();

        for idx in 0..bucket.packets.len() {
            if bucket.packets[idx].is_free() {
                continue;
            }

            let mut expected = [0u32; MAX_SYM_WORDS];
            for block_id in 0..k {
                if !bucket.packets[idx].pkt.coeff.test(block_id) {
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

            let is_explained = !bucket.packets[idx].pkt.coeff.is_zero(mask_words)
                && bucket.packets[idx].pkt.data[..sym_words] == expected[..sym_words];

            if is_explained {
                bucket.packets[idx].clear_to_free();
                bucket.free_indices.push(idx);
                bucket.active_pkt_count -= 1;
            } else {
                // Reset surviving entries (`LaterPile` or `InActiveCands`) back to `Unprocessed`
                // so the restarted `cursor = 0` sweeps all remaining packets cleanly.
                bucket.packets[idx].state = SlotState::Unprocessed;
                bucket.packets[idx].verified_clean = false;
            }
        }

        bucket.cursor = 0;
        bucket.rebuild_union_mask();
        bucket.active_pkt_count
    }
}

impl DistillerWorkspace {
    /// Strictly monotonic N-degree fountain peeler and reduced-row GF(2) canceller
    /// operating zero-copy over `entries[..]` and `self.active_cands`.
    pub fn propagate_peeling(
        &mut self,
        entries: &mut [PacketEntry],
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
        allow_single_row_peel: bool,
        deferred_count: &mut usize,
    ) {
        let mut progress = true;
        while progress {
            progress = false;

            let cur_rows = self.row_count;
            let mut rem_coeff = [CoeffMask96::empty(); MAX_ACTIVE_ROWS];
            let mut rem_data = [[0u32; MAX_SYM_WORDS]; MAX_ACTIVE_ROWS];
            let mut rem_weight = [0usize; MAX_ACTIVE_ROWS];

            // Step 1: Substitute uncollided confirmed candidates into temporary `rem_coeff`
            for r_idx in 0..cur_rows {
                if !self.rows[r_idx].active {
                    continue;
                }
                let mut rc = self.rows[r_idx].coeff;
                let mut rd = self.rows[r_idx].data;

                for mw in 0..mask_words {
                    let mut word_bits = rc.0[mw];
                    while word_bits != 0 {
                        let tz = word_bits.trailing_zeros() as usize;
                        word_bits &= word_bits - 1;
                        let b = (mw << 5) + tz;
                        if b >= MAX_K {
                            continue;
                        }
                        let c0 = self.active_cands[b][0];
                        let c1 = self.active_cands[b][1];
                        if c0.is_valid() && !c1.is_valid() && (!c0.is_derived || c0.support >= 2) {
                            let c0_data = self.resolve_cand(c0, entries);
                            rc.clear(b);
                            for w in 0..sym_words {
                                rd[w] ^= c0_data[w];
                            }
                        }
                    }
                }

                let w = rc.weight(mask_words);
                rem_coeff[r_idx] = rc;
                rem_data[r_idx] = rd;
                rem_weight[r_idx] = w;

                if w == 1 {
                    let target = rc.first_set(mask_words).unwrap();
                    let already = (0..MAX_CANDS).any(|ts| {
                        let cand = self.active_cands[target][ts];
                        cand.is_valid()
                            && self.resolve_cand(cand, entries)[..sym_words] == rd[..sym_words]
                    });
                    if already {
                        let _ = self.insert_or_reinforce_derived(
                            target,
                            &rd[..sym_words],
                            entries,
                            sym_words,
                            full_data_blocks,
                        );
                    } else if !self.active_cands[target][0].is_valid()
                        || !self.active_cands[target][1].is_valid()
                    {
                        if matches!(
                            self.insert_or_reinforce_derived(
                                target,
                                &rd[..sym_words],
                                entries,
                                sym_words,
                                full_data_blocks,
                            ),
                            InsertResult::Accepted
                        ) {
                            progress = true;
                        }
                    } else {
                        let pkt_i = self.rows[r_idx].src_pkt as usize;
                        if pkt_i < entries.len()
                            && !entries[pkt_i].is_free()
                            && !entries[pkt_i].is_later_pile()
                        {
                            entries[pkt_i].state = SlotState::LaterPile;
                            *deferred_count += 1;
                        }
                    }
                }
            }

            if progress {
                continue;
            }

            // Build bitmask of blocks that currently have 2 distinct candidates (`collided_mask`).
            // Any parity row touching `0` collided blocks lies purely in the uncollided subspace
            // and can be safely reduced via pairwise cancellation and GF(2) Gauss-Jordan elimination!
            let mut collided_mask = CoeffMask96::empty();
            for b in 0..full_data_blocks {
                if self.active_cands[b][0].is_valid() && self.active_cands[b][1].is_valid() {
                    collided_mask.set(b);
                }
            }

            let is_clean_row = |coeff: &CoeffMask96| -> bool {
                (0..mask_words).all(|mw| (coeff.0[mw] & collided_mask.0[mw]) == 0)
            };

            // Step 1.5: Pairwise single-bit difference cancellation over uncollided rows
            'pairwise: for i in 0..cur_rows {
                let wi = rem_weight[i];
                if wi < 2 || !is_clean_row(&rem_coeff[i]) {
                    continue;
                }
                for j in (i + 1)..cur_rows {
                    let wj = rem_weight[j];
                    if wj < 2 || wi.abs_diff(wj) != 1 || !is_clean_row(&rem_coeff[j]) {
                        continue;
                    }

                    let mut diff = CoeffMask96::empty();
                    for mw in 0..mask_words {
                        diff.0[mw] = rem_coeff[i].0[mw] ^ rem_coeff[j].0[mw];
                    }
                    if diff.weight(mask_words) != 1 {
                        continue;
                    }

                    let target = diff.first_set(mask_words).unwrap();
                    let mut derived = [0u32; MAX_SYM_WORDS];
                    for w in 0..sym_words {
                        derived[w] = rem_data[i][w] ^ rem_data[j][w];
                    }

                    let already = (0..MAX_CANDS).any(|s| {
                        let cand = self.active_cands[target][s];
                        cand.is_valid()
                            && self.resolve_cand(cand, entries)[..sym_words] == derived[..sym_words]
                    });
                    if already {
                        let _ = self.insert_or_reinforce_derived(
                            target,
                            &derived[..sym_words],
                            entries,
                            sym_words,
                            full_data_blocks,
                        );
                    } else if !self.active_cands[target][0].is_valid()
                        || !self.active_cands[target][1].is_valid()
                    {
                        if matches!(
                            self.insert_or_reinforce_derived(
                                target,
                                &derived[..sym_words],
                                entries,
                                sym_words,
                                full_data_blocks,
                            ),
                            InsertResult::Accepted
                        ) {
                            progress = true;
                            break 'pairwise;
                        }
                    }
                }
            }

            if progress {
                continue;
            }

            // Step 2: GF(2) Gauss-Jordan Elimination strictly over uncollided rows (`is_clean_row`)
            let mut pivot_row_for_col = [None::<usize>; MAX_K];
            for r in 0..cur_rows {
                if rem_weight[r] == 0 || !is_clean_row(&rem_coeff[r]) {
                    continue;
                }
                while let Some(lead) = rem_coeff[r].first_set(mask_words) {
                    if let Some(p_row) = pivot_row_for_col[lead] {
                        for mw in 0..mask_words {
                            rem_coeff[r].0[mw] ^= rem_coeff[p_row].0[mw];
                        }
                        for w in 0..sym_words {
                            rem_data[r][w] ^= rem_data[p_row][w];
                        }
                    } else {
                        pivot_row_for_col[lead] = Some(r);
                        break;
                    }
                }
            }

            for col in (0..full_data_blocks).rev() {
                let Some(p_row) = pivot_row_for_col[col] else {
                    continue;
                };
                for above_col in 0..col {
                    if let Some(above_r) = pivot_row_for_col[above_col] {
                        if rem_coeff[above_r].test(col) {
                            for mw in 0..mask_words {
                                rem_coeff[above_r].0[mw] ^= rem_coeff[p_row].0[mw];
                            }
                            for w in 0..sym_words {
                                rem_data[above_r][w] ^= rem_data[p_row][w];
                            }
                        }
                    }
                }

                if rem_coeff[p_row].weight(mask_words) == 1 {
                    let target = col;
                    let derived = rem_data[p_row];
                    let already = (0..MAX_CANDS).any(|s| {
                        let cand = self.active_cands[target][s];
                        cand.is_valid()
                            && self.resolve_cand(cand, entries)[..sym_words] == derived[..sym_words]
                    });
                    if already {
                        let _ = self.insert_or_reinforce_derived(
                            target,
                            &derived[..sym_words],
                            entries,
                            sym_words,
                            full_data_blocks,
                        );
                    } else if !self.active_cands[target][0].is_valid()
                        || !self.active_cands[target][1].is_valid()
                    {
                        if matches!(
                            self.insert_or_reinforce_derived(
                                target,
                                &derived[..sym_words],
                                entries,
                                sym_words,
                                full_data_blocks,
                            ),
                            InsertResult::Accepted
                        ) {
                            progress = true;
                        }
                    }
                }
            }

            if progress {
                continue;
            }

            // Step 3: Multi-candidate peeling using residual `rem_coeff[r_idx].weight <= 4`
            // (so any deg = 5..=12 packet peels automatically once its known blocks cancel out!)
            for r_idx in 0..cur_rows {
                if !self.rows[r_idx].active {
                    continue;
                }
                let deg = rem_coeff[r_idx].weight(mask_words);
                if !(2..=4).contains(&deg) {
                    continue;
                }

                let mut bits = [0usize; 4];
                let mut n_bits = 0usize;
                let mut scan = rem_coeff[r_idx];
                while let Some(b) = scan.first_set(mask_words) {
                    bits[n_bits] = b;
                    n_bits += 1;
                    scan.clear(b);
                }

                for omit_idx in 0..n_bits {
                    let target = bits[omit_idx];
                    let mut all_others_present = true;
                    for (idx, &b) in bits[..n_bits].iter().enumerate() {
                        if idx != omit_idx
                            && !self.active_cands[b][0].is_valid()
                            && !self.active_cands[b][1].is_valid()
                        {
                            all_others_present = false;
                            break;
                        }
                    }
                    if !all_others_present {
                        continue;
                    }

                    let target_empty = !self.active_cands[target][0].is_valid()
                        && !self.active_cands[target][1].is_valid();
                    let combo_count = 1usize << (n_bits - 1);

                    for combo in 0..combo_count {
                        let mut derived = rem_data[r_idx];
                        let mut valid_combo = true;
                        let mut bit_pos = 0usize;

                        for (idx, &b) in bits[..n_bits].iter().enumerate() {
                            if idx == omit_idx {
                                continue;
                            }
                            let slot = (combo >> bit_pos) & 1;
                            bit_pos += 1;

                            let cand = self.active_cands[b][slot];
                            if !cand.is_valid() {
                                valid_combo = false;
                                break;
                            }
                            if n_bits >= 3 && !target_empty && cand.is_derived && cand.support == 0
                            {
                                valid_combo = false;
                                break;
                            }

                            let c_data = self.resolve_cand(cand, entries);
                            for w in 0..sym_words {
                                derived[w] ^= c_data[w];
                            }
                        }

                        if !valid_combo {
                            continue;
                        }

                        let existed = (0..MAX_CANDS).any(|ts| {
                            let cand = self.active_cands[target][ts];
                            cand.is_valid()
                                && self.resolve_cand(cand, entries)[..sym_words]
                                    == derived[..sym_words]
                        });

                        if existed {
                            let _ = self.insert_or_reinforce_derived(
                                target,
                                &derived[..sym_words],
                                entries,
                                sym_words,
                                full_data_blocks,
                            );
                        } else if !self.active_cands[target][0].is_valid()
                            || !self.active_cands[target][1].is_valid()
                        {
                            // Count how many combinations on this row actually have valid candidates;
                            // if only 1 combination is valid (uncollided row), `derived` is 100% pure!
                            let valid_combos = (0..combo_count)
                                .filter(|&c| {
                                    let mut bp = 0usize;
                                    bits[..n_bits].iter().enumerate().all(|(i, &ob)| {
                                        if i == omit_idx {
                                            true
                                        } else {
                                            let sl = (c >> bp) & 1;
                                            bp += 1;
                                            self.active_cands[ob][sl].is_valid()
                                        }
                                    })
                                })
                                .count();

                            let can_insert = if target_empty && n_bits >= 4 && valid_combos > 1 {
                                false
                            } else if !target_empty
                                && valid_combos > 1
                                && (n_bits == 2 || n_bits == 3)
                            {
                                (0..cur_rows).any(|other_r| {
                                    if other_r == r_idx || !self.rows[other_r].active {
                                        return false;
                                    }
                                    let mut o_coeff = self.rows[other_r].coeff;
                                    if !o_coeff.test(target) {
                                        return false;
                                    }
                                    o_coeff.clear(target);
                                    let mut o_data = self.rows[other_r].data;
                                    for w in 0..sym_words {
                                        o_data[w] ^= derived[w];
                                    }
                                    // Strip deterministically known padding blocks (`full_data_blocks..MAX_K`)
                                    for pad_b in full_data_blocks..MAX_K {
                                        if o_coeff.test(pad_b) {
                                            o_coeff.clear(pad_b);
                                            let pad_word = u32::from_le_bytes([pad_b as u8; 4]);
                                            for w in 0..sym_words {
                                                o_data[w] ^= pad_word;
                                            }
                                        }
                                    }
                                    let rem_w = o_coeff.weight(mask_words);
                                    if rem_w == 1 {
                                        let nb = o_coeff.first_set(mask_words).unwrap();
                                        (0..MAX_CANDS).any(|ns| {
                                            let nc = self.active_cands[nb][ns];
                                            nc.is_valid()
                                                && self.resolve_cand(nc, entries)[..sym_words]
                                                    == o_data[..sym_words]
                                        })
                                    } else if rem_w == 2 {
                                        let nb1 = o_coeff.first_set(mask_words).unwrap();
                                        let mut tmp = o_coeff;
                                        tmp.clear(nb1);
                                        let nb2 = tmp.first_set(mask_words).unwrap();
                                        (0..MAX_CANDS).any(|ns1| {
                                            let nc1 = self.active_cands[nb1][ns1];
                                            nc1.is_valid()
                                                && (0..MAX_CANDS).any(|ns2| {
                                                    let nc2 = self.active_cands[nb2][ns2];
                                                    nc2.is_valid()
                                                        && (0..sym_words).all(|w| {
                                                            (self.resolve_cand(nc1, entries)[w]
                                                                ^ self.resolve_cand(nc2, entries)
                                                                    [w])
                                                                == o_data[w]
                                                        })
                                                })
                                        })
                                    } else {
                                        false
                                    }
                                })
                            } else {
                                true
                            };

                            if can_insert
                                && matches!(
                                    self.insert_or_reinforce_derived(
                                        target,
                                        &derived[..sym_words],
                                        entries,
                                        sym_words,
                                        full_data_blocks,
                                    ),
                                    InsertResult::Accepted
                                )
                            {
                                progress = true;
                            }
                        } else {
                            let pkt_i = self.rows[r_idx].src_pkt as usize;
                            if pkt_i < entries.len()
                                && !entries[pkt_i].is_free()
                                && !entries[pkt_i].is_later_pile()
                            {
                                entries[pkt_i].state = SlotState::LaterPile;
                                *deferred_count += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    /// Evicts stalled/weak candidate references (moving their backing packet slots back
    /// to `SlotState::LaterPile`) and shuffles waiting `deg == 1` entries from `bucket.packets`
    /// into the vacated active slots (promoting them to `SlotState::InActiveCands`).
    fn evict_and_shuffle_candidates(
        &mut self,
        bucket: &mut LengthBucket,
        full_data_blocks: usize,
        mask_words: usize,
        sym_words: usize,
        stall_flushes: usize,
    ) -> bool {
        let mut chain_lens = [[0usize; MAX_CANDS]; MAX_K];
        let mut min_chain = usize::MAX;
        let mut max_chain = 0usize;
        let total_entries = bucket.packets.len();

        for b in 0..full_data_blocks {
            let c0_ref = self.active_cands[b][0];
            let c1_ref = self.active_cands[b][1];
            if !c0_ref.is_valid() || !c1_ref.is_valid() {
                continue;
            }
            let has_replacement = (0..total_entries).any(|p_idx| {
                let e = &bucket.packets[p_idx];
                !e.is_free()
                    && !e.is_in_active_cands()
                    && e.pkt.coeff.weight(mask_words) == 1
                    && e.pkt.coeff.test(b)
            });
            if !has_replacement {
                continue;
            }
            if !self.active_cands[b][0].is_valid() || !self.active_cands[b][1].is_valid() {
                continue;
            }
            for slot in 0..MAX_CANDS {
                let len = self.candidate_chain_len(
                    &bucket.packets,
                    b,
                    slot,
                    full_data_blocks,
                    mask_words,
                    sym_words,
                );
                chain_lens[b][slot] = len;
                min_chain = min_chain.min(len);
                max_chain = max_chain.max(len);
            }
        }

        let tie_breaker_slot = stall_flushes & 1;
        let mut evicted_any = false;

        // Helper closure to evict a single candidate slot and bump its backing packet to `LaterPile`
        let evict_slot = |active_cands: &mut [[CandRef; MAX_CANDS]; MAX_K],
                          entries: &mut [PacketEntry],
                          b: usize,
                          slot: usize| {
            let old = active_cands[b][slot];
            if old.is_valid() && !old.is_derived {
                let p_idx = old.pool_idx as usize;
                if p_idx < entries.len() && entries[p_idx].is_in_active_cands() {
                    entries[p_idx].state = SlotState::LaterPile;
                }
            }
            active_cands[b][slot] = CandRef::EMPTY;
        };

        for b in 0..full_data_blocks {
            let c0_ref = self.active_cands[b][0];
            let c1_ref = self.active_cands[b][1];
            if !c0_ref.is_valid() || !c1_ref.is_valid() {
                continue;
            }
            let has_replacement = (0..total_entries).any(|p_idx| {
                let e = &bucket.packets[p_idx];
                !e.is_free()
                    && !e.is_in_active_cands()
                    && e.pkt.coeff.weight(mask_words) == 1
                    && e.pkt.coeff.test(b)
            });
            if !has_replacement {
                continue;
            }
        if !c0_ref.is_valid() || !c1_ref.is_valid() {
                continue;
            }
            let d0 = !c0_ref.is_derived as u8;
            let d1 = !c1_ref.is_derived as u8;
            let c0 = chain_lens[b][0];
            let c1 = chain_lens[b][1];
            let sup0 = c0_ref.support;
            let sup1 = c1_ref.support;
            let age0 = c0_ref.stall_age(self.rx_seq);
            let age1 = c1_ref.stall_age(self.rx_seq);

            let victim_slot = if (d0, c0, sup0, age0) < (d1, c1, sup1, age1) {
                0
            } else if (d1, c1, sup1, age1) < (d0, c0, sup0, age0) {
                1
            } else {
                tie_breaker_slot
            };

            let v_chain = chain_lens[b][victim_slot];
            let v_sup = self.active_cands[b][victim_slot].support;
            let v_age = self.active_cands[b][victim_slot].stall_age(self.rx_seq);

            if (min_chain < max_chain && v_chain == min_chain)
                || v_sup <= 1
                || v_age >= STALL_AGE_LIMIT
            {
                evict_slot(&mut self.active_cands, &mut bucket.packets, b, victim_slot);
                evicted_any = true;
            }
        }

        if !evicted_any {
            for b in 0..full_data_blocks {
                let c0_ref = self.active_cands[b][0];
                let c1_ref = self.active_cands[b][1];
                if !c0_ref.is_valid() || !c1_ref.is_valid() {
                    continue;
                }
                let has_replacement = (0..total_entries).any(|p_idx| {
                    let e = &bucket.packets[p_idx];
                    !e.is_free()
                        && !e.is_in_active_cands()
                        && e.pkt.coeff.weight(mask_words) == 1
                        && e.pkt.coeff.test(b)
                });
                if !has_replacement {
                    continue;
                }
                let age0 = c0_ref.stall_age(self.rx_seq);
                let age1 = c1_ref.stall_age(self.rx_seq);
                let vs = if c0_ref.is_derived != c1_ref.is_derived {
                    if c0_ref.is_derived { 0 } else { 1 }
                } else if age0 != age1 {
                    if age0 < age1 { 0 } else { 1 }
                } else {
                    tie_breaker_slot
                };
                evict_slot(&mut self.active_cands, &mut bucket.packets, b, vs);
                evicted_any = true;
            }
        }

        if evicted_any {
            for b in 0..full_data_blocks {
                let s0_solid =
                    self.active_cands[b][0].is_valid() && !self.active_cands[b][0].is_derived;
                let s1_solid =
                    self.active_cands[b][1].is_valid() && !self.active_cands[b][1].is_derived;
                if s0_solid || s1_solid {
                    for slot in 0..MAX_CANDS {
                        if self.active_cands[b][slot].is_valid()
                            && self.active_cands[b][slot].is_derived
                            && self.active_cands[b][slot].stall_age(self.rx_seq) > 0
                        {
                            self.active_cands[b][slot] = CandRef::EMPTY;
                        }
                    }
                }
            }

            // Reception-Buffer Shuffle: scan `bucket.packets` for waiting `deg == 1` entries
            // (`!is_free() && !is_in_active_cands()`) on block `b` and promote the best match
            // into `SlotState::InActiveCands`.
            for b in 0..full_data_blocks {
                let has_vacant =
                    !self.active_cands[b][0].is_valid() || !self.active_cands[b][1].is_valid();
                if !has_vacant {
                    continue;
                }

                let mut best_pkt: Option<usize> = None;
                let mut best_score: i32 = -1;

                for p_idx in 0..total_entries {
                    let entry = &bucket.packets[p_idx];
                    if entry.is_free()
                        || entry.is_in_active_cands()
                        || entry.pkt.coeff.weight(mask_words) != 1
                        || !entry.pkt.coeff.test(b)
                    {
                        continue;
                    }

                    let already_active = (0..MAX_CANDS).any(|s| {
                        let c = self.active_cands[b][s];
                        c.is_valid()
                            && self.resolve_cand(c, &bucket.packets)[..sym_words]
                                == entry.pkt.data[..sym_words]
                    });
                    if already_active {
                        continue;
                    }

                    let mut score = 0i32;
                    for r_idx in 0..self.row_count {
                        let row = &self.rows[r_idx];
                        if !row.active || !row.coeff.test(b) {
                            continue;
                        }
                        let deg = row.coeff.weight(mask_words);
                        if deg == 2 {
                            let b1 = row.coeff.first_set(mask_words).unwrap();
                            let mut tmp = row.coeff;
                            tmp.clear(b1);
                            let b2 = tmp.first_set(mask_words).unwrap();
                            let nb = if b1 == b { b2 } else { b1 };
                            if nb < full_data_blocks {
                                for ns in 0..MAX_CANDS {
                                    let nc = self.active_cands[nb][ns];
                                    if nc.is_valid() {
                                        let n_data = self.resolve_cand(nc, &bucket.packets);
                                        if (0..sym_words)
                                            .all(|w| (entry.pkt.data[w] ^ n_data[w]) == row.data[w])
                                        {
                                            score += 2;
                                            break;
                                        }
                                    }
                                }
                            }
                        } else if deg == 3 {
                            let mut others = [0usize; 2];
                            let mut oc = 0usize;
                            let mut scan = row.coeff;
                            while let Some(ob) = scan.first_set(mask_words) {
                                if ob != b && oc < 2 {
                                    others[oc] = ob;
                                    oc += 1;
                                }
                                scan.clear(ob);
                            }
                            if oc == 2 {
                                'combo_loop: for s0 in 0..MAX_CANDS {
                                    let c0 = self.active_cands[others[0]][s0];
                                    if !c0.is_valid() {
                                        continue;
                                    }
                                    for s1 in 0..MAX_CANDS {
                                        let c1 = self.active_cands[others[1]][s1];
                                        if !c1.is_valid() {
                                            continue;
                                        }
                                        let d0 = self.resolve_cand(c0, &bucket.packets);
                                        let d1 = self.resolve_cand(c1, &bucket.packets);
                                        if (0..sym_words).all(|w| {
                                            (entry.pkt.data[w] ^ d0[w] ^ d1[w]) == row.data[w]
                                        }) {
                                            score += 1;
                                            break 'combo_loop;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (score > 0 || stall_flushes >= 2) && score > best_score {
                        best_score = score;
                        best_pkt = Some(p_idx);
                    }
                }

                if let Some(chosen_pkt) = best_pkt {
                    if matches!(
                        self.insert_or_reinforce_ref(
                            b,
                            chosen_pkt as u16,
                            &bucket.packets,
                            sym_words,
                            full_data_blocks,
                            false,
                        ),
                        InsertResult::Accepted
                    ) {
                        bucket.packets[chosen_pkt].state = SlotState::InActiveCands;
                    }
                }
            }

            // Reclaim `self.rows` capacity from parity rows whose participating blocks
            // currently have zero active candidates, bumping their source packets to `LaterPile`.
            let mut write_r = 0usize;
            for read_r in 0..self.row_count {
                let row = self.rows[read_r];
                if !row.active {
                    continue;
                }
                let has_any_cand = (0..full_data_blocks).any(|b| {
                    row.coeff.test(b)
                        && (self.active_cands[b][0].is_valid()
                            || self.active_cands[b][1].is_valid())
                });
                if has_any_cand {
                    self.rows[write_r] = row;
                    write_r += 1;
                } else {
                    let p_idx = row.src_pkt as usize;
                    if p_idx < bucket.packets.len() && bucket.packets[p_idx].is_in_active_cands() {
                        bucket.packets[p_idx].state = SlotState::LaterPile;
                    }
                }
            }
            self.row_count = write_r;
        }

        evicted_any
    }
}

impl DistillerWorkspace {
    /// Inserts or reinforces a newly computed symbol slice `data[..sym_words]` by
    /// allocating a `derived_buf` entry only when needed.
    pub(crate) fn insert_or_reinforce_derived(
        &mut self,
        block_id: usize,
        data: &[u32],
        entries: &[PacketEntry],
        sym_words: usize,
        full_data_blocks: usize,
    ) -> InsertResult {
        for s in 0..MAX_CANDS {
            let existing = self.active_cands[block_id][s];
            if existing.is_valid()
                && self.resolve_cand(existing, entries)[..sym_words] == data[..sym_words]
            {
                if block_id < full_data_blocks {
                    self.active_cands[block_id][s].record_progress(self.rx_seq, true);
                }
                return InsertResult::Accepted;
            }
        }

        if self.active_cands[block_id][0].is_valid() && self.active_cands[block_id][1].is_valid() {
            return InsertResult::SlotFull;
        }

        let Some(pool_idx) = self.alloc_derived(data, sym_words) else {
            return InsertResult::SlotFull;
        };

        self.insert_or_reinforce_ref(
            block_id,
            pool_idx,
            entries,
            sym_words,
            full_data_blocks,
            true,
        )
    }

    #[inline]
    fn all_blocks_have_candidate(&self, k: usize) -> bool {
        (0..k).all(|b| self.active_cands[b][0].is_valid() || self.active_cands[b][1].is_valid())
    }

    /// Measures how many connected blocks belong to the same parity chain as `(start_b, start_slot)`.
    fn candidate_chain_len(
        &self,
        entries: &[PacketEntry],
        start_b: usize,
        start_slot: usize,
        full_data_blocks: usize,
        mask_words: usize,
        sym_words: usize,
    ) -> usize {
        let mut visited = CoeffMask96::empty();
        let mut assigned_slot = [u8::MAX; MAX_K];
        let mut queue = [0u8; MAX_K];
        let mut head = 0usize;
        let mut tail = 0usize;

        visited.set(start_b);
        assigned_slot[start_b] = start_slot as u8;
        queue[tail] = start_b as u8;
        tail += 1;

        while head < tail {
            let b = queue[head] as usize;
            head += 1;
            let b_slot = assigned_slot[b] as usize;
            let b_data = self.resolve_cand(self.active_cands[b][b_slot], entries);

            for r_idx in 0..self.row_count {
                let row = &self.rows[r_idx];
                if !row.active || !row.coeff.test(b) || row.coeff.weight(mask_words) != 2 {
                    continue;
                }
                let b1 = row.coeff.first_set(mask_words).unwrap();
                let mut tmp = row.coeff;
                tmp.clear(b1);
                let b2 = tmp.first_set(mask_words).unwrap();
                let nb = if b1 == b { b2 } else { b1 };
                if nb >= full_data_blocks || visited.test(nb) {
                    continue;
                }

                for ns in 0..MAX_CANDS {
                    let nc = self.active_cands[nb][ns];
                    if !nc.is_valid() {
                        continue;
                    }
                    let n_data = self.resolve_cand(nc, entries);
                    let matches = (0..sym_words).all(|w| (b_data[w] ^ n_data[w]) == row.data[w]);
                    if matches {
                        visited.set(nb);
                        assigned_slot[nb] = ns as u8;
                        queue[tail] = nb as u8;
                        tail += 1;
                        break;
                    }
                }
            }
        }

        tail
    }

    #[inline]
    fn find_eq_root(parent: &[u8; MAX_K], flip: &[u8; MAX_K], mut b: usize) -> (usize, u8) {
        let mut acc_flip = 0u8;
        while parent[b] as usize != b {
            acc_flip ^= flip[b];
            b = parent[b] as usize;
        }
        (b, acc_flip)
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_and_validate<F>(
        &self,
        entries: &[PacketEntry],
        k: usize,
        mask_words: usize,
        sym_words: usize,
        bundle_len: usize,
        out_buf: &mut [u8],
        verify_inner_crc: &F,
    ) -> bool
    where
        F: Fn(&[u8]) -> bool,
    {
        let sym_bytes = sym_words * 4;
        let full_data_blocks = (bundle_len + sym_bytes - 1) / sym_bytes;

        let mut eq_parent = [0u8; MAX_K];
        let mut eq_flip = [0u8; MAX_K];
        for i in 0..MAX_K {
            eq_parent[i] = i as u8;
        }

        let mut block_deg = [0u16; MAX_K];
        for r_idx in 0..self.row_count {
            let row = &self.rows[r_idx];
            if !row.active {
                continue;
            }
            for mw in 0..mask_words {
                let mut bits = row.coeff.0[mw];
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let b = (mw << 5) + tz;
                    if b < full_data_blocks {
                        block_deg[b] = block_deg[b].saturating_add(1);
                    }
                }
            }

            let mut data_coeff = row.coeff;
            for pad_b in full_data_blocks..k {
                data_coeff.clear(pad_b);
            }

            if data_coeff.weight(mask_words) != 2 {
                continue;
            }
            let b1 = data_coeff.first_set(mask_words).unwrap();
            let mut tmp = data_coeff;
            tmp.clear(b1);
            let b2 = tmp.first_set(mask_words).unwrap();
            if b1 >= full_data_blocks || b2 >= full_data_blocks {
                continue;
            }

            let mut valid_mask = 0u8;
            for s1 in 0..MAX_CANDS {
                let c1 = self.active_cands[b1][s1];
                if !c1.is_valid() {
                    continue;
                }
                let d1 = self.resolve_cand(c1, entries);
                for s2 in 0..MAX_CANDS {
                    let c2 = self.active_cands[b2][s2];
                    if !c2.is_valid() {
                        continue;
                    }
                    let d2 = self.resolve_cand(c2, entries);
                    let mut target_data = row.data;
                    for pad_b in full_data_blocks..k {
                        if row.coeff.test(pad_b) {
                            let pad_word = u32::from_le_bytes([pad_b as u8; 4]);
                            for w in 0..sym_words {
                                target_data[w] ^= pad_word;
                            }
                        }
                    }
                    if (0..sym_words).all(|w| (d1[w] ^ d2[w]) == target_data[w]) {
                        valid_mask |= 1u8 << (s1 * 2 + s2);
                    }
                }
            }

            let rel_flip = if valid_mask != 0 && (valid_mask & 0b0110) == 0 {
                Some(0u8)
            } else if valid_mask != 0 && (valid_mask & 0b1001) == 0 {
                Some(1u8)
            } else {
                None
            };

            if let Some(rf) = rel_flip {
                let shared_s0 = (self.active_cands[b1][0].support >= 2
                    && self.active_cands[b1][1].is_derived
                    && self.active_cands[b1][0].support >= self.active_cands[b1][1].support)
                    || (self.active_cands[b2][0].support >= 2
                        && self.active_cands[b2][1].is_derived
                        && self.active_cands[b2][0].support >= self.active_cands[b2][1].support);
                if !(rf == 1 && shared_s0) {
                    let (r1, f1) = Self::find_eq_root(&eq_parent, &eq_flip, b1);
                    let (r2, f2) = Self::find_eq_root(&eq_parent, &eq_flip, b2);
                    if r1 != r2 {
                        eq_parent[r2] = r1 as u8;
                        eq_flip[r2] = f1 ^ f2 ^ rf;
                    }
                }
            }
        }

        // 1b. Iteratively extend equivalence forest across degree-3 and degree-4 data rows:
        // Whenever `m - 1` blocks of an `m`-block parity row (`m in 3..=4`) already share
        // an `eq_parent` root `r`, their relative slots for `root = 0` and `root = 1` uniquely
        // determine the remaining block's slot and merge it into `r`!
        for _pass in 0..8 {
            let mut merged_any = false;
            for r_idx in 0..self.row_count {
                let row = &self.rows[r_idx];
                if !row.active {
                    continue;
                }
                let mut data_coeff = row.coeff;
                for pad_b in full_data_blocks..k {
                    data_coeff.clear(pad_b);
                }
                let w_data = data_coeff.weight(mask_words);
                if w_data != 3 && w_data != 4 {
                    continue;
                }

                let mut bits = [0usize; 4];
                let mut n_b = 0usize;
                let mut scan = data_coeff;
                while let Some(b) = scan.first_set(mask_words) {
                    bits[n_b] = b;
                    n_b += 1;
                    scan.clear(b);
                }
                if n_b != w_data || bits[n_b - 1] >= full_data_blocks {
                    continue;
                }

                let mut target_data = row.data;
                for pad_b in full_data_blocks..k {
                    if row.coeff.test(pad_b) {
                        let pad_word = u32::from_le_bytes([pad_b as u8; 4]);
                        for w in 0..sym_words {
                            target_data[w] ^= pad_word;
                        }
                    }
                }

                // Check if `n_b - 1` blocks share the same equivalence root `common_root`,
                // while the remaining block `rem_b` belongs to a different root `r_rem`.
                for omit in 0..n_b {
                    let rem_b = bits[omit];
                    let (r_rem, f_rem) = Self::find_eq_root(&eq_parent, &eq_flip, rem_b);

                    let mut common_root = None;
                    let mut all_same_root = true;
                    for (idx, &ob) in bits[..n_b].iter().enumerate() {
                        if idx == omit {
                            continue;
                        }
                        let (r_ob, _) = Self::find_eq_root(&eq_parent, &eq_flip, ob);
                        if r_ob == r_rem {
                            all_same_root = false;
                            break;
                        }
                        if let Some(cr) = common_root {
                            if r_ob != cr {
                                all_same_root = false;
                                break;
                            }
                        } else {
                            common_root = Some(r_ob);
                        }
                    }

                    let Some(cr) = common_root else {
                        continue;
                    };
                    if !all_same_root {
                        continue;
                    }

                    let mut s_for_root = [None::<u8>; 2];
                    for root_val in 0..2u8 {
                        let mut acc = target_data;
                        let mut valid_known = true;
                        for (idx, &ob) in bits[..n_b].iter().enumerate() {
                            if idx == omit {
                                continue;
                            }
                            let (_, f_ob) = Self::find_eq_root(&eq_parent, &eq_flip, ob);
                            let s_ob = (root_val ^ f_ob) as usize;
                            if s_ob >= MAX_CANDS || !self.active_cands[ob][s_ob].is_valid() {
                                valid_known = false;
                                break;
                            }
                            let d_ob = self.resolve_cand(self.active_cands[ob][s_ob], entries);
                            for w in 0..sym_words {
                                acc[w] ^= d_ob[w];
                            }
                        }
                        if !valid_known {
                            continue;
                        }

                        let mut found = None;
                        let mut count = 0usize;
                        for s_rem in 0..MAX_CANDS {
                            let c_rem = self.active_cands[rem_b][s_rem];
                            if !c_rem.is_valid() {
                                continue;
                            }
                            let d_rem = self.resolve_cand(c_rem, entries);
                            if d_rem[..sym_words] == acc[..sym_words] {
                                found = Some(s_rem as u8);
                                count += 1;
                            }
                        }
                        if count == 1 {
                            s_for_root[root_val as usize] = found;
                        }
                    }

                    let rel_flip = match (s_for_root[0], s_for_root[1]) {
                        (Some(a), Some(b)) if a == (b ^ 1) => Some(a),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b ^ 1),
                        _ => None,
                    };

                    if let Some(rf) = rel_flip {
                        eq_parent[r_rem] = cr as u8;
                        eq_flip[r_rem] = f_rem ^ rf;
                        merged_any = true;
                        break;
                    }
                }
            }
            if !merged_any {
                break;
            }
        }

        let mut comp_size = [0u16; MAX_K];
        for b in 0..full_data_blocks {
            let (root, _) = Self::find_eq_root(&eq_parent, &eq_flip, b);
            comp_size[root] = comp_size[root].saturating_add(1);
        }

        let mut order = [0usize; MAX_K];
        for i in 0..full_data_blocks {
            order[i] = i;
        }
        for i in 1..full_data_blocks {
            let key = order[i];
            let (r_key, _) = Self::find_eq_root(&eq_parent, &eq_flip, key);
            let key_score = (comp_size[r_key], block_deg[key]);
            let mut j = i;
            while j > 0 {
                let prev = order[j - 1];
                let (r_prev, _) = Self::find_eq_root(&eq_parent, &eq_flip, prev);
                if (comp_size[r_prev], block_deg[prev]) >= key_score {
                    break;
                }
                order[j] = prev;
                j -= 1;
            }
            order[j] = key;
        }

        let hub_block = order[..full_data_blocks]
            .iter()
            .copied()
            .find(|&b| self.active_cands[b][0].is_valid() && self.active_cands[b][1].is_valid())
            .unwrap_or(if full_data_blocks > 0 { order[0] } else { 0 });

        for seed_slot in 0..MAX_CANDS {
            if !self.active_cands[hub_block][seed_slot].is_valid() {
                continue;
            }

            let mut assigned = [None::<u8>; MAX_K];
            assigned[hub_block] = Some(seed_slot as u8);

            for b in full_data_blocks..k {
                assigned[b] = Some(0);
            }

            if self.branch_unassigned(
                entries,
                &mut assigned,
                &order,
                &eq_parent,
                &eq_flip,
                full_data_blocks,
                k,
                mask_words,
                sym_words,
                bundle_len,
                out_buf,
                0,
                0,
                &mut 0usize,
                verify_inner_crc,
            ) {
                return true;
            }
        }

        false
    }
    /// Resolves block `b`'s symbol payload from `assigned[b]`:
    /// - `0` or `1`: reads directly from `self.active_cands[b][slot]`.
    /// - `>= 2`: derives `b` on the fly from `self.rows[slot - 2]` using the other assigned blocks.
    #[inline]
    fn resolve_assigned_sym(
        &self,
        entries: &[PacketEntry],
        assigned: &[Option<u8>; MAX_K],
        b: usize,
        slot: u8,
        k: usize,
        mask_words: usize,
        sym_words: usize,
    ) -> [u32; MAX_SYM_WORDS] {
        self.resolve_assigned_sym_inner(entries, assigned, b, slot, k, mask_words, sym_words, 0)
    }

    fn resolve_assigned_sym_inner(
        &self,
        entries: &[PacketEntry],
        assigned: &[Option<u8>; MAX_K],
        b: usize,
        slot: u8,
        k: usize,
        mask_words: usize,
        sym_words: usize,
        rec_depth: usize,
    ) -> [u32; MAX_SYM_WORDS] {
        let s = slot as usize;
        if s < MAX_CANDS {
            return *self.resolve_cand(self.active_cands[b][s], entries);
        }
        if rec_depth >= 6 {
            return [0u32; MAX_SYM_WORDS];
        }

        let r_idx = s - MAX_CANDS;
        let row = &self.rows[r_idx];
        let mut sym = row.data;

        for mw in 0..mask_words {
            let mut bits = row.coeff.0[mw];
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let ob = (mw << 5) + tz;
                if ob == b || ob >= k {
                    continue;
                }
                if let Some(os) = assigned[ob] {
                    let o_data = self.resolve_assigned_sym_inner(
                        entries,
                        assigned,
                        ob,
                        os,
                        k,
                        mask_words,
                        sym_words,
                        rec_depth + 1,
                    );
                    for w in 0..sym_words {
                        sym[w] ^= o_data[w];
                    }
                }
            }
        }
        sym
    }

    #[allow(clippy::too_many_arguments)]
    fn branch_unassigned<F>(
        &self,
        entries: &[PacketEntry],
        assigned: &mut [Option<u8>; MAX_K],
        order: &[usize; MAX_K],
        eq_parent: &[u8; MAX_K],
        eq_flip: &[u8; MAX_K],
        full_data_blocks: usize,
        k: usize,
        mask_words: usize,
        sym_words: usize,
        bundle_len: usize,
        out_buf: &mut [u8],
        depth: usize,
        bad_guesses: usize,
        nodes: &mut usize,
        verify_inner_crc: &F,
    ) -> bool
    where
        F: Fn(&[u8]) -> bool,
    {
        const MAX_BRANCH_NODES: usize = 1500;
        const MAX_BAD_GUESSES: usize = 20;
        if depth >= MAX_K || bad_guesses >= MAX_BAD_GUESSES || *nodes >= MAX_BRANCH_NODES {
            return false;
        }
        *nodes += 1;

        let mut changed = true;
        while changed {
            changed = false;

            for b in 0..full_data_blocks {
                let Some(b_slot) = assigned[b] else {
                    continue;
                };
                if b_slot as usize >= MAX_CANDS {
                    continue;
                }
                let (root, f_b) = Self::find_eq_root(eq_parent, eq_flip, b);
                let root_slot = b_slot ^ f_b;

                for peer in 0..full_data_blocks {
                    if assigned[peer].is_some() {
                        continue;
                    }
                    let (p_root, f_p) = Self::find_eq_root(eq_parent, eq_flip, peer);
                    if p_root == root {
                        let target_slot = (root_slot ^ f_p) as usize;
                        if target_slot < MAX_CANDS
                            && self.active_cands[peer][target_slot].is_valid()
                        {
                            assigned[peer] = Some(target_slot as u8);
                            changed = true;
                        }
                        // If `target_slot == 1` is vacant (`!is_valid()`), leave `assigned[peer]`
                        // unassigned so `best_b` can derive it on the fly from `self.rows`!
                    }
                }
            }

            let mut active_eval_rows = 0usize;
            let mut satisfied_rows = 0usize;

            for r_idx in 0..self.row_count {
                let row = &self.rows[r_idx];
                if !row.active {
                    continue;
                }
                let mut unassigned_b = None;
                let mut unassigned_count = 0usize;
                let mut expected = row.data;

                for mw in 0..mask_words {
                    let mut bits = row.coeff.0[mw];
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let b = (mw << 5) + tz;
                        if b >= k {
                            continue;
                        }
                        if let Some(s) = assigned[b] {
                            let c_data = self.resolve_assigned_sym(
                                entries, assigned, b, s, k, mask_words, sym_words,
                            );
                            for w in 0..sym_words {
                                expected[w] ^= c_data[w];
                            }
                        } else {
                            unassigned_b = Some(b);
                            unassigned_count += 1;
                        }
                    }
                }

                if unassigned_count == 0 {
                    active_eval_rows += 1;
                    if expected[..sym_words].iter().all(|&w| w == 0) {
                        satisfied_rows += 1;
                    }
                } else if unassigned_count == 1 {
                    active_eval_rows += 1;
                    let target = unassigned_b.unwrap();
                    for s in 0..MAX_CANDS {
                        let cand = self.active_cands[target][s];
                        if cand.is_valid()
                            && self.resolve_cand(cand, entries)[..sym_words]
                                == expected[..sym_words]
                        {
                            assigned[target] = Some(s as u8);
                            satisfied_rows += 1;
                            changed = true;
                            break;
                        }
                    }
                }
            }

            if active_eval_rows >= 16 && satisfied_rows == 0 {
                return false;
            }
        }

        let mut best_b = None;
        let mut best_key = (0i32, usize::MAX, usize::MAX);

        for (rank, &b) in order[..full_data_blocks].iter().enumerate() {
            if assigned[b].is_some() {
                continue;
            }
            let valid_slots = (0..MAX_CANDS)
                .filter(|&s| self.active_cands[b][s].is_valid())
                .count();
            if valid_slots == 0 {
                return false;
            }

            let mut coupling_score = 0i32;
            for r_idx in 0..self.row_count {
                let row = &self.rows[r_idx];
                if !row.active || !row.coeff.test(b) {
                    continue;
                }
                let mut unass = 0usize;
                let mut ass_in_row = 0usize;
                for mw in 0..mask_words {
                    let mut bits = row.coeff.0[mw];
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let ob = (mw << 5) + tz;
                        if ob < k {
                            if assigned[ob].is_none() {
                                unass += 1;
                            } else {
                                ass_in_row += 1;
                            }
                        }
                    }
                }
                if unass <= 4 && ass_in_row > 0 {
                    let tightness = (5 - unass as i32) * (5 - unass as i32);
                    coupling_score += tightness * (1 + ass_in_row as i32);
                }
            }

            // Expand tightly coupled frontier blocks FIRST (`-coupling_score`), deferring
            // uncoupled 1-slot blocks until their parity neighbors are already assigned!
            let key = (-coupling_score, valid_slots, rank);
            if key < best_key {
                best_key = key;
                best_b = Some(b);
            }
        }

        if let Some(b) = best_b {
            let mut cand_slots = [u8::MAX; 3];
            let mut cand_scores = [-1i32; 3];
            let mut n_cands = 0usize;

            for slot in 0..MAX_CANDS {
                let cand = self.active_cands[b][slot];
                if !cand.is_valid() {
                    continue;
                }
                let b_data = self.resolve_cand(cand, entries);
                let mut score = if !cand.is_derived { 2 } else { 0 } + (cand.support as i32);
                let mut newly_completed = 0usize;
                let mut newly_satisfied = 0usize;

                for r_idx in 0..self.row_count {
                    let row = &self.rows[r_idx];
                    if !row.active || !row.coeff.test(b) {
                        continue;
                    }
                    let mut unassigned_other = None;
                    let mut unass_other_count = 0usize;
                    let mut acc = *b_data;
                    for mw in 0..mask_words {
                        let mut bits = row.coeff.0[mw];
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let ob = (mw << 5) + tz;
                            if ob == b || ob >= k {
                                continue;
                            }
                            if let Some(os) = assigned[ob] {
                                let o_data = self.resolve_assigned_sym(
                                    entries, assigned, ob, os, k, mask_words, sym_words,
                                );
                                for w in 0..sym_words {
                                    acc[w] ^= o_data[w];
                                }
                            } else {
                                unassigned_other = Some(ob);
                                unass_other_count += 1;
                            }
                        }
                    }
                    if unass_other_count == 0 {
                        newly_completed += 1;
                        if acc[..sym_words] == row.data[..sym_words] {
                            newly_satisfied += 1;
                            score += 64;
                        }
                    } else if unass_other_count == 1 {
                        let ob = unassigned_other.unwrap();
                        let matches_next = (0..MAX_CANDS).any(|os| {
                            let oc = self.active_cands[ob][os];
                            oc.is_valid()
                                && (0..sym_words).all(|w| {
                                    (acc[w] ^ self.resolve_cand(oc, entries)[w]) == row.data[w]
                                })
                        });
                        if matches_next {
                            score += 16;
                        }
                    }
                }

                if newly_completed >= 2 && newly_satisfied >= 1 {
                    score = -1;
                }
                if score >= 0 {
                    cand_slots[n_cands] = slot as u8;
                    cand_scores[n_cands] = score;
                    n_cands += 1;
                }
            }

            if !self.active_cands[b][1].is_valid() && n_cands < 3 {
                for r_idx in 0..self.row_count {
                    if n_cands >= 3 || r_idx + MAX_CANDS >= u8::MAX as usize {
                        break;
                    }
                    let row = &self.rows[r_idx];
                    if !row.active || !row.coeff.test(b) {
                        continue;
                    }
                    let mut all_others_solid = true;
                    let mut derived_sym = row.data;
                    for mw in 0..mask_words {
                        let mut bits = row.coeff.0[mw];
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let ob = (mw << 5) + tz;
                            if ob == b || ob >= k {
                                continue;
                            }
                            match assigned[ob] {
                                Some(os) => {
                                    let o_data = self.resolve_assigned_sym(
                                        entries, assigned, ob, os, k, mask_words, sym_words,
                                    );
                                    for w in 0..sym_words {
                                        derived_sym[w] ^= o_data[w];
                                    }
                                }
                                None => {
                                    all_others_solid = false;
                                    break;
                                }
                            }
                        }
                        if !all_others_solid {
                            break;
                        }
                    }

                    if all_others_solid {
                        let existing_idx = (0..n_cands).find(|&i| {
                            let existing = self.resolve_assigned_sym(
                                entries,
                                assigned,
                                b,
                                cand_slots[i],
                                k,
                                mask_words,
                                sym_words,
                            );
                            existing[..sym_words] == derived_sym[..sym_words]
                        });
                        if let Some(ei) = existing_idx {
                            cand_scores[ei] += 128;
                        } else {
                            cand_slots[n_cands] = (MAX_CANDS + r_idx) as u8;
                            cand_scores[n_cands] = 32;
                            n_cands += 1;
                        }
                    }
                }
            }

            // Sort `cand_slots[..n_cands]` descending by `cand_scores`
            for i in 1..n_cands {
                let s = cand_slots[i];
                let sc = cand_scores[i];
                let mut j = i;
                while j > 0 && cand_scores[j - 1] < sc {
                    cand_slots[j] = cand_slots[j - 1];
                    cand_scores[j] = cand_scores[j - 1];
                    j -= 1;
                }
                cand_slots[j] = s;
                cand_scores[j] = sc;
            }

            for attempt_idx in 0..n_cands {
                let slot = cand_slots[attempt_idx];
                let next_bad = bad_guesses + usize::from(attempt_idx > 0);
                if next_bad >= MAX_BAD_GUESSES {
                    continue;
                }

                let saved = *assigned;
                assigned[b] = Some(slot);
                if self.branch_unassigned(
                    entries,
                    assigned,
                    order,
                    eq_parent,
                    eq_flip,
                    full_data_blocks,
                    k,
                    mask_words,
                    sym_words,
                    bundle_len,
                    out_buf,
                    depth + 1,
                    next_bad,
                    nodes,
                    verify_inner_crc,
                ) {
                    return true;
                }
                *assigned = saved;
            }
            return false;
        }

        let sym_bytes = sym_words * 4;
        for b in 0..k {
            let slot = assigned[b].unwrap();
            let c_data =
                self.resolve_assigned_sym(entries, assigned, b, slot, k, mask_words, sym_words);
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
}

#[cfg(test)]
mod tests {
    use crate::{packet_header::SizingParams, two_stage_decoder::RawPacket};

    use super::*;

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

        for _ in 0..((k + 1) / 2) {
            let block_id = (next_u32() as usize) % k;
            let mut c = CoeffMask96::empty();
            c.set(block_id);
            out[count] = encode_packet(bundle, bundle_len, k, sym_words, c);
            count += 1;
        }

        for i in 0..k {
            let mut c = CoeffMask96::empty();
            c.set(i);
            c.set((i + 1) % k);
            out[count] = encode_packet(bundle, bundle_len, k, sym_words, c);
            count += 1;
        }

        for _ in 0..k {
            let mut c = CoeffMask96::empty();
            let deg = 2 + (next_u32() as usize % 2);
            while c.weight((k + 31) >> 5) < deg {
                let bit = (next_u32() as usize) % k;
                c.set(bit);
            }
            out[count] = encode_packet(bundle, bundle_len, k, sym_words, c);
            count += 1;
        }

        count
    }

    fn make_bucket(k: usize, sym_words: usize, bundle_len: usize) -> LengthBucket {
        let mut b = LengthBucket::default();
        b.active = true;
        b.bundle_len = (bundle_len - 4) as u16;
        b.sizing = SizingParams {
            k,
            sym_words,
            sym_bytes: sym_words * 4,
        };
        b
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
        let sym_words = 4;
        let bundle_len = 70;

        let mut msg = [0u8; 128];
        make_bundle(0x42, bundle_len, &mut msg);

        let mut raw = [RawPacket::default(); 64];
        let pkt_count = generate_stream(&msg, bundle_len, k, sym_words, 0, &mut raw);
        let mut bucket = make_bucket(k, sym_words, bundle_len);
        for pkt in &raw[..pkt_count] {
            bucket.insert_packet(*pkt, 0);
        }

        let mut out_buf = [0u8; 128];
        let res = ws.distill_bucket(&mut bucket, 0, bundle_len, &mut out_buf, verify_bundle_crc);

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
        let sym_words = 4;
        let bundle_len = 120;

        let mut msg_a = [0u8; 128];
        let mut msg_b = [0u8; 128];
        make_bundle(0x11, bundle_len, &mut msg_a);
        make_bundle(0x99, bundle_len, &mut msg_b);

        let mut stream_a = [RawPacket::default(); 64];
        let mut stream_b = [RawPacket::default(); 64];
        let len_a = generate_stream(&msg_a, bundle_len, k, sym_words, 0, &mut stream_a);
        let len_b = generate_stream(&msg_b, bundle_len, k, sym_words, 1, &mut stream_b);

        let mut bucket = make_bucket(k, sym_words, bundle_len);
        for i in 0..len_a.max(len_b) {
            if i < len_a {
                bucket.insert_packet(stream_a[i], 0);
            }
            if i < len_b {
                bucket.insert_packet(stream_b[i], 0);
            }
        }

        let mut recovered = [[0u8; 128]; 2];
        for slot in 0..2 {
            match ws.distill_bucket(
                &mut bucket,
                0,
                bundle_len,
                &mut recovered[slot],
                verify_bundle_crc,
            ) {
                DistillOutcome::DistilledOne { bytes_written, .. } => {
                    assert_eq!(bytes_written, bundle_len);
                }
                other => panic!("Expected DistilledOne on iteration {slot}, got {other:?}"),
            }
        }

        assert_eq!(
            bucket.active_pkt_count, 0,
            "All packets from both messages must be purged"
        );

        let got_a = recovered[0][..bundle_len] == msg_a[..bundle_len]
            || recovered[1][..bundle_len] == msg_a[..bundle_len];
        let got_b = recovered[0][..bundle_len] == msg_b[..bundle_len]
            || recovered[1][..bundle_len] == msg_b[..bundle_len];
        assert!(got_a && got_b, "Both colliding bundles must be recovered");
    }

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

        let mut bucket = make_bucket(k, sym_words, bundle_len);

        let mut c0 = CoeffMask96::empty();
        c0.set(0);
        bucket.insert_packet(encode_packet(&dead_msg_1, bundle_len, k, sym_words, c0), 0);
        bucket.insert_packet(encode_packet(&dead_msg_2, bundle_len, k, sym_words, c0), 0);

        let mut live_stream = [RawPacket::default(); 32];
        let live_len = generate_stream(&live_msg, bundle_len, k, sym_words, 0, &mut live_stream);
        for pkt in &live_stream[..live_len] {
            bucket.insert_packet(*pkt, 0);
        }

        let mut out_buf = [0u8; 96];
        let res = ws.distill_bucket(&mut bucket, 0, bundle_len, &mut out_buf, verify_bundle_crc);

        match res {
            DistillOutcome::DistilledOne { new_len, .. } => {
                assert_eq!(&out_buf[..bundle_len], &live_msg[..bundle_len]);
                assert_eq!(new_len, 2);
            }
            other => panic!("Expected stall eviction to recover live_msg, got {other:?}"),
        }
    }

    #[test]
    fn test_colliding_bundles_with_shared_blocks() {
        let mut ws = DistillerWorkspace::default();
        let k = 6;
        let sym_words = 4;
        let bundle_len = 90;

        let mut msg_a = [0u8; 96];
        let mut msg_b = [0u8; 96];
        make_bundle(0x31, bundle_len, &mut msg_a);
        make_bundle(0x72, bundle_len, &mut msg_b);

        msg_b[..16].copy_from_slice(&msg_a[..16]);
        let crc_a = crc32(&msg_a[..(bundle_len - 4)]).to_le_bytes();
        let crc_b = crc32(&msg_b[..(bundle_len - 4)]).to_le_bytes();
        msg_a[(bundle_len - 4)..bundle_len].copy_from_slice(&crc_a);
        msg_b[(bundle_len - 4)..bundle_len].copy_from_slice(&crc_b);

        let mut stream_a = [RawPacket::default(); 32];
        let mut stream_b = [RawPacket::default(); 32];
        let len_a = generate_stream(&msg_a, bundle_len, k, sym_words, 0, &mut stream_a);
        let len_b = generate_stream(&msg_b, bundle_len, k, sym_words, 1, &mut stream_b);

        let mut bucket = make_bucket(k, sym_words, bundle_len);
        for i in 0..len_a.max(len_b) {
            if i < len_a {
                bucket.insert_packet(stream_a[i], 0);
            }
            if i < len_b {
                bucket.insert_packet(stream_b[i], 0);
            }
        }

        let mut recovered = [[0u8; 96]; 2];
        for slot in 0..2 {
            match ws.distill_bucket(
                &mut bucket,
                0,
                bundle_len,
                &mut recovered[slot],
                verify_bundle_crc,
            ) {
                DistillOutcome::DistilledOne { .. } => {}
                other => panic!("Failed on shared-block collision step {slot}: {other:?}"),
            }
        }

        assert_eq!(bucket.active_pkt_count, 0);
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

        let mut bucket = make_bucket(k, sym_words, bundle_len);
        for i in 0..3 {
            let mut c = CoeffMask96::empty();
            c.set(i);
            bucket.insert_packet(encode_packet(&msg, bundle_len, k, sym_words, c), 0);
        }

        let mut out_buf = [0u8; 128];
        let res = ws.distill_bucket(&mut bucket, 0, bundle_len, &mut out_buf, verify_bundle_crc);

        assert_eq!(res, DistillOutcome::NeedMoreSymbols);
    }
}
