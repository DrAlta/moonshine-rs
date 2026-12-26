use crate::two_stage_decoder::{
    BitMask256, CoeffMask96, MAX_K, MAX_POOL, MAX_SYM_WORDS, RawPacket,
};

/// Maximum active candidate references per block (`[slot 0, slot 1]`).
/// Additional colliding candidates remain safely inside `packets[..pkt_count]` and
/// shuffle into active slots on stall.
pub const MAX_CANDS: usize = 2;

/// Maximum derived / virtual-padding symbols stored in `derived_buf`.
/// Indices `0..MAX_POOL` (`0..192`) reference `packets` directly;
/// indices `192..256` reference `derived_buf[idx - 192]`.
pub const MAX_DERIVED_SLOTS: usize = 64;

/// Maximum active GF(2) parity rows tracked per distillation pass.
const MAX_ACTIVE_ROWS: usize = 224; // Holds parity rows for two full K=96 streams (~110 each)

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

/// Zero-copy candidate reference pointing directly into the reception buffer `packets[..pkt_count]`
/// (`pool_idx < 192`) or the derived/padding scratch buffer `derived_buf` (`pool_idx >= 192`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CandRef {
    pub pool_idx: u8,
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
        pool_idx: u8::MAX,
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
    pub src_pkt: u8,
    pub active: bool,
}

impl Default for MatrixRow {
    fn default() -> Self {
        Self {
            coeff: CoeffMask96::empty(),
            data: [0; MAX_SYM_WORDS],
            src_pkt: 0,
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
        packets: &'a [RawPacket],
    ) -> &'a [u32; MAX_SYM_WORDS] {
        let idx = cand.pool_idx as usize;
        if !cand.is_derived {
            &packets[idx].data
        } else {
            &self.derived_buf[idx]
        }
    }

    #[inline]
    pub(crate) fn alloc_derived(&mut self, data: &[u32], sym_words: usize) -> Option<u8> {
        for i in 0..self.derived_count {
            if self.derived_buf[i][..sym_words] == data[..sym_words] {
                return Some(i as u8);
            }
        }
        if self.derived_count >= MAX_DERIVED_SLOTS {
            return None;
        }
        let slot = self.derived_count;
        self.derived_buf[slot][..sym_words].copy_from_slice(&data[..sym_words]);
        self.derived_count += 1;
        Some(slot as u8)
    }
    /// Inserts or reinforces a candidate for `block_id` using an existing `pool_idx`
    /// (`< 192` in `packets` or `>= 192` in `derived_buf`).
    pub(crate) fn insert_or_reinforce_ref(
        &mut self,
        block_id: usize,
        pool_idx: u8,
        packets: &[RawPacket],
        sym_words: usize,
        full_data_blocks: usize,
        is_derived: bool,
    ) -> InsertResult {
        let val = if !is_derived {
            &packets[pool_idx as usize].data[..sym_words]
        } else {
            &self.derived_buf[pool_idx as usize][..sym_words]
        };

        // 1. Check if either active slot already holds an identical payload
        for s in 0..MAX_CANDS {
            let existing = self.active_cands[block_id][s];
            if existing.is_valid() && self.resolve_cand(existing, packets)[..sym_words] == *val {
                if block_id < full_data_blocks {
                    // Prefer pointing directly into `packets` (`pool_idx < 192`) if solid
                    if !is_derived {
                        self.active_cands[block_id][s].pool_idx = pool_idx;
                    }
                    self.active_cands[block_id][s].record_progress(self.rx_seq, is_derived);
                }
                return InsertResult::Accepted;
            }
        }

        // 2. Insert into a vacant active slot (`!is_valid()`)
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

    /// Inserts or reinforces a newly computed symbol slice `data[..sym_words]` by
    /// allocating a `derived_buf` entry only when needed.
    pub(crate) fn insert_or_reinforce_derived(
        &mut self,
        block_id: usize,
        data: &[u32],
        packets: &[RawPacket],
        sym_words: usize,
        full_data_blocks: usize,
    ) -> InsertResult {
        // Fast check: does an active slot already hold `data`?
        for s in 0..MAX_CANDS {
            let existing = self.active_cands[block_id][s];
            if existing.is_valid()
                && self.resolve_cand(existing, packets)[..sym_words] == data[..sym_words]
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
            packets,
            sym_words,
            full_data_blocks,
            true,
        )
    }

    /// Runs one Capture + SIC distillation step over `packets[..pkt_count]`.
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

        self.reset();

        let mask_words = (k + 31) >> 5;
        let full_data_blocks = (bundle_len + sym_bytes - 1) / sym_bytes;

        // 1. Pre-seed deterministic 100%-padded trailing blocks (`full_data_blocks..k`)
        //    with max support (7) so they are never evicted.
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

        // Active queue (`now_pile`) and deferred queue (`later_pile`) over `0..pkt_count`
        let mut now_pile = BitMask256::empty();
        for i in 0..pkt_count {
            now_pile.set(i);
        }
        let mut stall_flushes = 0usize;

        while !now_pile.is_empty() {
            let mut next_later_pile = BitMask256::empty();
            let mut deferred_count = 0usize;

            for pkt_idx in 0..pkt_count {
                if !now_pile.test(pkt_idx) {
                    continue;
                }

                if self.rx_seq == u16::MAX {
                    self.rx_seq = 1;
                } else {
                    self.rx_seq += 1;
                };

                let weight = packets[pkt_idx].coeff.weight(mask_words);

                if weight == 0 {
                    continue;
                } else if weight == 1 {
                    let block_id = packets[pkt_idx].coeff.first_set(mask_words).unwrap();
                    if block_id >= k {
                        continue;
                    }
                    // Zero-copy insertion: `pool_idx = pkt_idx as u8` points directly
                    // into `packets[pkt_idx]`!
                    match self.insert_or_reinforce_ref(
                        block_id,
                        pkt_idx as u8,
                        packets,
                        sym_words,
                        full_data_blocks,
                        false,
                    ) {
                        InsertResult::Accepted => {}
                        InsertResult::SlotFull => {
                            if !next_later_pile.test(pkt_idx) {
                                next_later_pile.set(pkt_idx);
                                deferred_count += 1;
                            }
                        }
                    }
                } else {
                    // Multi-degree parity packet -> register equation row referencing `pkt_idx`
                    let dup = (0..self.row_count).any(|r| {
                        self.rows[r].active
                            && self.rows[r].coeff.0[..mask_words]
                                == packets[pkt_idx].coeff.0[..mask_words]
                            && self.rows[r].data[..sym_words] == packets[pkt_idx].data[..sym_words]
                    });
                    if !dup {
                        let target_slot = if self.row_count < self.rows.len() {
                            let idx = self.row_count;
                            self.row_count += 1;
                            Some(idx)
                        } else {
                            // Reuse any inactive row slot if `MAX_ACTIVE_ROWS` was reached
                            (0..self.row_count).find(|&r| !self.rows[r].active)
                        };

                        if let Some(idx) = target_slot {
                            self.rows[idx].coeff = packets[pkt_idx].coeff;
                            self.rows[idx].data[..sym_words]
                                .copy_from_slice(&packets[pkt_idx].data[..sym_words]);
                            self.rows[idx].src_pkt = pkt_idx as u8;
                            self.rows[idx].active = true;
                        } else if !next_later_pile.test(pkt_idx) {
                            next_later_pile.set(pkt_idx);
                            deferred_count += 1;
                        }
                    }
                }
                // Propagate peeling & reduced-row GF(2) elimination
                self.propagate_peeling(
                    packets,
                    mask_words,
                    sym_words,
                    full_data_blocks,
                    &mut next_later_pile,
                    &mut deferred_count,
                );
            } // <--- End of `for pkt_idx in 0..pkt_count` loop

            // Run DFS assembly & CRC validation ONCE per pass after all packets in
            // `now_pile` have been ingested and peeled (instead of 100x inside the loop).
            if self.all_blocks_have_candidate(k)
                && self.assemble_and_validate(
                    packets,
                    k,
                    mask_words,
                    sym_words,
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

            if deferred_count == 0 {
                break;
            }

            // Capture / Stall Eviction + Reception-Buffer Shuffling:
            if stall_flushes >= MAX_STALL_FLUSHES {
                return DistillOutcome::NeedMoreSymbols;
            }
            if !self.evict_and_shuffle_candidates(
                packets,
                pkt_count,
                full_data_blocks,
                mask_words,
                sym_words,
                stall_flushes,
            ) {
                return DistillOutcome::NeedMoreSymbols;
            }

            self.propagate_peeling(
                packets,
                mask_words,
                sym_words,
                full_data_blocks,
                &mut next_later_pile,
                &mut deferred_count,
            );

            if self.all_blocks_have_candidate(k)
                && self.assemble_and_validate(
                    packets,
                    k,
                    mask_words,
                    sym_words,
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

            stall_flushes += 1;
            now_pile = next_later_pile;
        }

        // Refresh cohort arrival sequence for packets actively participating in
        // candidate slots or active parity rows so live bursts never expire mid-decode.
        for b in 0..full_data_blocks {
            for s in 0..MAX_CANDS {
                let cref = self.active_cands[b][s];
                if cref.is_valid() && !cref.is_derived && (cref.pool_idx as usize) < pkt_count {
                    pkt_rx_seq[cref.pool_idx as usize] = cur_seq;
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
            if touches_active && (row.src_pkt as usize) < pkt_count {
                pkt_rx_seq[row.src_pkt as usize] = cur_seq;
            }
        }

        DistillOutcome::NeedMoreSymbols
    }

    #[inline]
    fn all_blocks_have_candidate(&self, k: usize) -> bool {
        (0..k).all(|b| self.active_cands[b][0].is_valid() || self.active_cands[b][1].is_valid())
    }

    /// Measures how many connected blocks belong to the same parity chain as `(start_b, start_slot)`.
    fn candidate_chain_len(
        &self,
        packets: &[RawPacket],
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
            let b_data = self.resolve_cand(self.active_cands[b][b_slot], packets);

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
                    let n_data = self.resolve_cand(nc, packets);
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

    /// Finds the root representative and cumulative slot-flip parity (`0` = same slot,
    /// `1` = opposite slot) for block `b` in the degree-2 signed equivalence forest.
    #[inline]
    fn find_eq_root(parent: &[u8; MAX_K], flip: &[u8; MAX_K], mut b: usize) -> (usize, u8) {
        let mut acc_flip = 0u8;
        while parent[b] as usize != b {
            acc_flip ^= flip[b];
            b = parent[b] as usize;
        }
        (b, acc_flip)
    }

    /// Assembles a complete candidate message by:
    /// 1. Building a signed equivalence forest (`eq_parent`, `eq_flip`) from all active
    ///    degree-2 parity rows so coupled blocks lock together as single binary variables.
    /// 2. Ordering blocks by parity-row connectivity (most connected hub blocks first).
    /// 3. Propagating component locks and unit-row constraints with bounded DFS branching.
    #[allow(clippy::too_many_arguments)]
    fn assemble_and_validate<F>(
        &self,
        packets: &[RawPacket],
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

        // 1. Build signed equivalence forest from active degree-2 rows (`b1 ^ b2 == row.data`)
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

            // Strip deterministically known trailing padding blocks (`full_data_blocks..k`)
            // so a degree-3 packet (`b1 ^ b2 ^ pad`) is recognized as a degree-2 bridge!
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

            // Check which slot pairs `(s1, s2)` satisfy `cand[b1][s1] ^ cand[b2][s2] == row.data`
            let mut valid_mask = 0u8; // bit (s1 * 2 + s2)
            for s1 in 0..MAX_CANDS {
                let c1 = self.active_cands[b1][s1];
                if !c1.is_valid() {
                    continue;
                }
                let d1 = self.resolve_cand(c1, packets);
                for s2 in 0..MAX_CANDS {
                    let c2 = self.active_cands[b2][s2];
                    if !c2.is_valid() {
                        continue;
                    }
                    let d2 = self.resolve_cand(c2, packets);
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

            // Determine if this row enforces a consistent relative slot parity (`s1 ^ s2 == rel_flip`):
            // - Only `(0,0)` and/or `(1,1)` match (`valid_mask & 0b0110 == 0` and `valid_mask != 0`) -> `rel_flip = 0`
            // - Only `(0,1)` and/or `(1,0)` match (`valid_mask & 0b1001 == 0` and `valid_mask != 0`) -> `rel_flip = 1`
            let rel_flip = if valid_mask != 0 && (valid_mask & 0b0110) == 0 {
                Some(0u8)
            } else if valid_mask != 0 && (valid_mask & 0b1001) == 0 {
                Some(1u8)
            } else {
                None
            };

            if let Some(rf) = rel_flip {
                let (r1, f1) = Self::find_eq_root(&eq_parent, &eq_flip, b1);
                let (r2, f2) = Self::find_eq_root(&eq_parent, &eq_flip, b2);
                if r1 != r2 {
                    eq_parent[r2] = r1 as u8;
                    eq_flip[r2] = f1 ^ f2 ^ rf;
                }
            }
        }
        // 1b. Extend equivalence forest across degree-3 data rows (`b1 ^ b2 ^ b3 ^ pad == row.data`):
        // Whenever two blocks `(b1, b2)` already belong to the same equivalence root `r`,
        // we know their exact relative slot values for `seed = 0` and `seed = 1`, which
        // uniquely determines `b3`'s slot and merges `b3` into `r`!
        for _pass in 0..3 {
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
                if data_coeff.weight(mask_words) != 3 {
                    continue;
                }

                let mut bits = [0usize; 3];
                let mut n_b = 0usize;
                let mut scan = data_coeff;
                while let Some(b) = scan.first_set(mask_words) {
                    bits[n_b] = b;
                    n_b += 1;
                    scan.clear(b);
                }
                if n_b != 3 || bits[2] >= full_data_blocks {
                    continue;
                }

                // Check if any pair among `(bits[0], bits[1], bits[2])` shares an `eq_parent` root
                let pairs = [(0, 1, 2), (0, 2, 1), (1, 2, 0)];
                for (i1, i2, i3) in pairs {
                    let b1 = bits[i1];
                    let b2 = bits[i2];
                    let b3 = bits[i3];
                    let (r1, f1) = Self::find_eq_root(&eq_parent, &eq_flip, b1);
                    let (r2, f2) = Self::find_eq_root(&eq_parent, &eq_flip, b2);
                    let (r3, f3) = Self::find_eq_root(&eq_parent, &eq_flip, b3);
                    if r1 != r2 || r1 == r3 {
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

                    // For root=0 (`s1 = f1, s2 = f2`) and root=1 (`s1 = 1^f1, s2 = 1^f2`),
                    // check if `b3` has a unique matching slot `s3`!
                    let mut s3_for_root0 = None;
                    let mut s3_for_root1 = None;

                    for root_val in 0..2u8 {
                        let s1 = (root_val ^ f1) as usize;
                        let s2 = (root_val ^ f2) as usize;
                        if s1 >= MAX_CANDS || s2 >= MAX_CANDS {
                            continue;
                        }
                        let c1 = self.active_cands[b1][s1];
                        let c2 = self.active_cands[b2][s2];
                        if !c1.is_valid() || !c2.is_valid() {
                            continue;
                        }
                        let d1 = self.resolve_cand(c1, packets);
                        let d2 = self.resolve_cand(c2, packets);

                        let mut found = None;
                        let mut count = 0usize;
                        for s3 in 0..MAX_CANDS {
                            let c3 = self.active_cands[b3][s3];
                            if !c3.is_valid() {
                                continue;
                            }
                            let d3 = self.resolve_cand(c3, packets);
                            if (0..sym_words).all(|w| (d1[w] ^ d2[w] ^ d3[w]) == target_data[w]) {
                                found = Some(s3 as u8);
                                count += 1;
                            }
                        }
                        if count == 1 {
                            if root_val == 0 {
                                s3_for_root0 = found;
                            } else {
                                s3_for_root1 = found;
                            }
                        }
                    }

                    let rel_flip = match (s3_for_root0, s3_for_root1) {
                        (Some(a), Some(b)) if (a ^ 0) == (b ^ 1) => Some(a),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b ^ 1),
                        _ => None,
                    };

                    if let Some(rf) = rel_flip {
                        eq_parent[r3] = r1 as u8;
                        eq_flip[r3] = f3 ^ rf;
                        merged_any = true;
                        break;
                    }
                }
            }
            if !merged_any {
                break;
            }
        }


        // Boost degree score by equivalence component size so the largest locked component
        // is always seeded first at the root of the search.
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

        let hub_block = if full_data_blocks > 0 { order[0] } else { 0 };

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
                packets,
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

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn branch_unassigned<F>(
        &self,
        packets: &[RawPacket],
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
        const MAX_BRANCH_NODES: usize = 768;
        const MAX_BAD_GUESSES: usize = 12;
        if depth >= MAX_K || bad_guesses >= MAX_BAD_GUESSES || *nodes >= MAX_BRANCH_NODES {
            return false;
        }
        *nodes += 1;

        let mut changed = true;
        while changed {
            changed = false;

            // Phase A: Propagate any assigned block across its entire degree-2 equivalence component
            for b in 0..full_data_blocks {
                let Some(b_slot) = assigned[b] else {
                    continue;
                };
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
                        } else {
                            return false;
                        }
                    }
                }
            }

            // Phase B: Unit-clause propagation + mixed-stream contradiction pruning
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
                            let c_data =
                                self.resolve_cand(self.active_cands[b][s as usize], packets);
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
                            && self.resolve_cand(cand, packets)[..sym_words]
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

            // A pure single stream satisfies ~50% of all `unassigned <= 1` rows;
            // a mixed-stream dead branch satisfies < 15% and backtracks immediately!
            if active_eval_rows >= 16 && satisfied_rows == 0 { return false; }

        }

        // Dynamic MRV selection: pick unassigned block with fewest valid slots
        // and tightest parity-row coupling (`unassigned <= 4`).
        let mut best_b = None;
        let mut best_key = (usize::MAX, 0i32, usize::MAX);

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

            let key = (valid_slots, -coupling_score, rank);
            if key < best_key {
                best_key = key;
                best_b = Some(b);
            }
        }

        if let Some(b) = best_b {
            let mut slot_scores = [0i32; MAX_CANDS];
            let mut newly_completed = [0usize; MAX_CANDS];
            let mut newly_satisfied = [0usize; MAX_CANDS];

            for slot in 0..MAX_CANDS {
                let cand = self.active_cands[b][slot];
                if !cand.is_valid() {
                    slot_scores[slot] = -1;
                    continue;
                }
                let b_data = self.resolve_cand(cand, packets);
                slot_scores[slot] = if !cand.is_derived { 2 } else { 0 } + (cand.support as i32);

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
                                let o_data =
                                    self.resolve_cand(self.active_cands[ob][os as usize], packets);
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
                        newly_completed[slot] += 1;
                        if acc[..sym_words] == row.data[..sym_words] {
                            newly_satisfied[slot] += 1;
                            slot_scores[slot] += 64;
                        }
                    } else if unass_other_count == 1 {
                        let ob = unassigned_other.unwrap();
                        let matches_next = (0..MAX_CANDS).any(|os| {
                            let oc = self.active_cands[ob][os];
                            oc.is_valid()
                                && (0..sym_words).all(|w| {
                                    (acc[w] ^ self.resolve_cand(oc, packets)[w]) == row.data[w]
                                })
                        });
                        if matches_next {
                            slot_scores[slot] += 16;
                        }
                    }
                }

                // Incremental conflict prune: if assigning `b = slot` completes >= 2 parity
                // equations and satisfies ZERO of them, this slot violates every completed row!
                if newly_completed[slot] >= 2 && newly_satisfied[slot] == 0 {
                    slot_scores[slot] = -1;
                }
            }

            let slot_order = if slot_scores[1] > slot_scores[0] {
                [1usize, 0]
            } else {
                [0usize, 1]
            };

            let is_tie = slot_scores[0] == slot_scores[1];
            for (attempt_idx, slot) in slot_order.into_iter().enumerate() {
                if slot_scores[slot] < 0 {
                    continue;
                }
                // Limited Discrepancy Search: charge 1 discrepancy only when backtracking
                // (`attempt_idx > 0`), allowing the primary heuristic descent to reach any leaf!
                let next_bad = bad_guesses + usize::from(attempt_idx > 0);
                if next_bad >= MAX_BAD_GUESSES {
                    continue;
                }

                let saved = *assigned;
                assigned[b] = Some(slot as u8);
                if self.branch_unassigned(
                    packets,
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
            let slot = assigned[b].unwrap() as usize;
            let c_data = self.resolve_cand(self.active_cands[b][slot], packets);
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
    /// Successive Interference Cancellation (SIC) Re-Encode Purge.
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

    /// Evicts stalled/weak candidate references and immediately shuffles any waiting
    /// `deg == 1` packet from the reception buffer `packets[..pkt_count]` into the
    /// vacated slot (rotating colliding senders smoothly through the 2 active slots).
    fn evict_and_shuffle_candidates(
        &mut self,
        packets: &[RawPacket],
        pkt_count: usize,
        full_data_blocks: usize,
        mask_words: usize,
        sym_words: usize,
        stall_flushes: usize,
    ) -> bool {
        let mut chain_lens = [[0usize; MAX_CANDS]; MAX_K];
        let mut min_chain = usize::MAX;
        let mut max_chain = 0usize;

        for b in 0..full_data_blocks {
            if !self.active_cands[b][0].is_valid() || !self.active_cands[b][1].is_valid() {
                continue;
            }
            for slot in 0..MAX_CANDS {
                let len = self.candidate_chain_len(
                    packets,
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

        for b in 0..full_data_blocks {
            let c0_ref = self.active_cands[b][0];
            let c1_ref = self.active_cands[b][1];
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
                self.active_cands[b][victim_slot] = CandRef::EMPTY;
                evicted_any = true;
            }
        }

        if !evicted_any {
            for b in 0..full_data_blocks {
                let c0_ref = self.active_cands[b][0];
                let c1_ref = self.active_cands[b][1];
                if c0_ref.is_valid() && c1_ref.is_valid() {
                    let age0 = c0_ref.stall_age(self.rx_seq);
                    let age1 = c1_ref.stall_age(self.rx_seq);
                    let vs = if c0_ref.is_derived != c1_ref.is_derived {
                        if c0_ref.is_derived { 0 } else { 1 }
                    } else if age0 != age1 {
                        if age0 < age1 { 0 } else { 1 }
                    } else {
                        tie_breaker_slot
                    };
                    self.active_cands[b][vs] = CandRef::EMPTY;
                    evicted_any = true;
                }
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

            // Reception-Buffer Shuffle: for each block `b` with a vacant slot, scan
            // `packets[..pkt_count]` for waiting `deg == 1` packets on `b` and pick the
            // one that satisfies the MOST active parity rows with existing active candidates!
            for b in 0..full_data_blocks {
                let has_vacant =
                    !self.active_cands[b][0].is_valid() || !self.active_cands[b][1].is_valid();
                if !has_vacant {
                    continue;
                }

                let mut best_pkt: Option<usize> = None;
                let mut best_score: i32 = -1;

                for p_idx in 0..pkt_count {
                    if packets[p_idx].coeff.weight(mask_words) != 1 || !packets[p_idx].coeff.test(b)
                    {
                        continue;
                    }

                    let already_active = (0..MAX_CANDS).any(|s| {
                        let c = self.active_cands[b][s];
                        c.is_valid()
                            && self.resolve_cand(c, packets)[..sym_words]
                                == packets[p_idx].data[..sym_words]
                    });
                    if already_active {
                        continue;
                    }

                    // Score how many active parity rows involving `b` lock onto `packets[p_idx]`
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
                                        let n_data = self.resolve_cand(nc, packets);
                                        if (0..sym_words).all(|w| {
                                            (packets[p_idx].data[w] ^ n_data[w]) == row.data[w]
                                        }) {
                                            score += 2;
                                            break;
                                        }
                                    }
                                }
                            }
                        } else if deg == 3 {
                            // Check if any combination of active candidates on the other 2 bits locks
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
                                        let d0 = self.resolve_cand(c0, packets);
                                        let d1 = self.resolve_cand(c1, packets);
                                        if (0..sym_words).all(|w| {
                                            (packets[p_idx].data[w] ^ d0[w] ^ d1[w]) == row.data[w]
                                        }) {
                                            score += 1;
                                            break 'combo_loop;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Prefer packets that lock onto existing parity rows (`score > 0`);
                    // only fall back to `score == 0` after the first 2 flush passes
                    if (score > 0 || stall_flushes >= 2) && score > best_score {
                        best_score = score;
                        best_pkt = Some(p_idx);
                    }
                }

                if let Some(chosen_pkt) = best_pkt {
                    let _ = self.insert_or_reinforce_ref(
                        b,
                        chosen_pkt as u8,
                        packets,
                        sym_words,
                        full_data_blocks,
                        false,
                    );
                }
            }

            // Reclaim `self.rows` capacity from parity rows whose participating blocks
            // currently have zero active candidates, preserving `QueueConservesPool`.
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
                }
            }
            self.row_count = write_r;
        }

        evicted_any
    }
}

impl DistillerWorkspace {
    /// Strictly monotonic N-degree fountain peeler and reduced-row GF(2) canceller
    /// operating zero-copy over `packets[..pkt_count]` and `self.active_cands`.
    pub fn propagate_peeling(
        &mut self,
        packets: &[RawPacket],
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
        later_pile: &mut BitMask256,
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
                            let c0_data = self.resolve_cand(c0, packets);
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
                            && self.resolve_cand(cand, packets)[..sym_words] == rd[..sym_words]
                    });
                    if already {
                        let _ = self.insert_or_reinforce_derived(
                            target,
                            &rd[..sym_words],
                            packets,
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
                                packets,
                                sym_words,
                                full_data_blocks,
                            ),
                            InsertResult::Accepted
                        ) {
                            progress = true;
                        }
                    } else {
                        let pkt_i = self.rows[r_idx].src_pkt as usize;
                        if !later_pile.test(pkt_i) {
                            later_pile.set(pkt_i);
                            *deferred_count += 1;
                        }
                    }
                }
            }

            if progress {
                continue;
            }
            let has_collisions = (0..full_data_blocks)
                .any(|b| self.active_cands[b][0].is_valid() && self.active_cands[b][1].is_valid());
            if !has_collisions {
            // Step 1.5: Fast pairwise weight-1 cancellation (`(rem_coeff[i] ^ rem_coeff[j]).weight == 1`)
            // Resolves coupled rows whose masks differ by a single block in O(1) XORs
            // before invoking full O(K^3) Gauss-Jordan elimination.
            'pairwise: for i in 0..cur_rows {
                let wi = rem_weight[i];
                if wi < 2 {
                    continue;
                }
                for j in (i + 1)..cur_rows {
                    let wj = rem_weight[j];
                    if wj < 2 || wi.abs_diff(wj) != 1 {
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
                            && self.resolve_cand(cand, packets)[..sym_words] == derived[..sym_words]
                    });
                    if already {
                        let _ = self.insert_or_reinforce_derived(
                            target,
                            &derived[..sym_words],
                            packets,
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
                                packets,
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

            // Step 2: Full GF(2) Gaussian Echelon Reduction ONLY when no two-stream collision
            // is active (XORing rows across two distinct messages produces hybrid garbage).
                let mut pivot_row_for_col = [None::<usize>; MAX_K];
                for r in 0..cur_rows {
                    if rem_weight[r] == 0 {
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
                                && self.resolve_cand(cand, packets)[..sym_words]
                                    == derived[..sym_words]
                        });
                        if already {
                            let _ = self.insert_or_reinforce_derived(
                                target,
                                &derived[..sym_words],
                                packets,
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
                                    packets,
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
            }

            // Step 3: Multi-candidate peeling for colliding rows (`deg = 2..=4`)
            for r_idx in 0..cur_rows {
                if !self.rows[r_idx].active {
                    continue;
                }
                let deg = self.rows[r_idx].coeff.weight(mask_words);
                if !(2..=4).contains(&deg) {
                    continue;
                }

                let mut bits = [0usize; 4];
                let mut n_bits = 0usize;
                let mut scan = self.rows[r_idx].coeff;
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
                        let mut derived = self.rows[r_idx].data;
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
                            if n_bits >= 3 && !target_empty && cand.is_derived && cand.support < 2 {
                                valid_combo = false;
                                break;
                            }

                            let c_data = self.resolve_cand(cand, packets);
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
                                && self.resolve_cand(cand, packets)[..sym_words]
                                    == derived[..sym_words]
                        });

                        if existed {
                            let _ = self.insert_or_reinforce_derived(
                                target,
                                &derived[..sym_words],
                                packets,
                                sym_words,
                                full_data_blocks,
                            );
                        } else if !self.active_cands[target][0].is_valid()
                            || !self.active_cands[target][1].is_valid()
                        {
                            let can_insert = if n_bits == 2 && !target_empty {
                                (0..cur_rows).any(|other_r| {
                                    other_r != r_idx
                                        && self.rows[other_r].active
                                        && self.rows[other_r].coeff.test(target)
                                        && self.rows[other_r].coeff.weight(mask_words) == 2
                                        && {
                                            let ob1 = self.rows[other_r]
                                                .coeff
                                                .first_set(mask_words)
                                                .unwrap();
                                            let mut otmp = self.rows[other_r].coeff;
                                            otmp.clear(ob1);
                                            let ob2 = otmp.first_set(mask_words).unwrap();
                                            let nb = if ob1 == target { ob2 } else { ob1 };
                                            (0..MAX_CANDS).any(|ns| {
                                                let ncand = self.active_cands[nb][ns];
                                                ncand.is_valid()
                                                    && (0..sym_words).all(|w| {
                                                        (derived[w]
                                                            ^ self.resolve_cand(ncand, packets)[w])
                                                            == self.rows[other_r].data[w]
                                                    })
                                            })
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
                                        packets,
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
                            if !later_pile.test(pkt_i) {
                                later_pile.set(pkt_i);
                                *deferred_count += 1;
                            }
                        }
                    }
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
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
}
