use crate::two_stage_decoder::{
    BitMask192, CoeffMask96, MAX_K, MAX_POOL, MAX_SYM_WORDS, RawPacket,
};

pub mod propagate_peeling;

/// Maximum active candidate references per block (`[slot 0, slot 1]`).
/// Additional colliding candidates remain safely inside `packets[..pkt_count]` and
/// shuffle into active slots on stall.
pub const MAX_CANDS: usize = 2;

/// Maximum derived / virtual-padding symbols stored in `derived_buf`.
/// Indices `0..MAX_POOL` (`0..192`) reference `packets` directly;
/// indices `192..256` reference `derived_buf[idx - 192]`.
pub const MAX_DERIVED_SLOTS: usize = 63;
const DERIVED_BASE: u8 = MAX_POOL as u8;

/// Maximum active GF(2) parity rows tracked per distillation pass.
const MAX_ACTIVE_ROWS: usize = 128;

/// Stall threshold (in incoming packets) before a low-support candidate is shuffled out.
const STALL_AGE_LIMIT: u16 = 24;

/// Maximum stall-eviction / buffer-shuffle passes per `distill_step`.
const MAX_STALL_FLUSHES: usize = 10;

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
        self.pool_idx != u8::MAX && self.support > 0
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

    /// Resolves a `CandRef` zero-copy to its `&[u32; MAX_SYM_WORDS]` symbol payload
    /// in either `packets` (`pool_idx < 192`) or `self.derived_buf` (`pool_idx >= 192`).
    #[inline]
    pub(crate) fn resolve_cand<'a>(
        &'a self,
        cand: CandRef,
        packets: &'a [RawPacket],
    ) -> &'a [u32; MAX_SYM_WORDS] {
        let idx = cand.pool_idx as usize;
        if idx < MAX_POOL {
            &packets[idx].data
        } else {
            &self.derived_buf[idx - MAX_POOL]
        }
    }

    /// Allocates a slot in `self.derived_buf` and returns its encoded `pool_idx` (`>= 192`),
    /// or `None` if `MAX_DERIVED_SLOTS` is full.
    #[inline]
    pub(crate) fn alloc_derived(&mut self, data: &[u32], sym_words: usize) -> Option<u8> {
        // Deduplicate against existing entries in `derived_buf` first
        for i in 0..self.derived_count {
            if self.derived_buf[i][..sym_words] == data[..sym_words] {
                return Some(DERIVED_BASE + i as u8);
            }
        }
        if self.derived_count >= MAX_DERIVED_SLOTS {
            return None;
        }
        let slot = self.derived_count;
        self.derived_buf[slot][..sym_words].copy_from_slice(&data[..sym_words]);
        self.derived_count += 1;
        Some(DERIVED_BASE + slot as u8)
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
        let val = if (pool_idx as usize) < MAX_POOL {
            &packets[pool_idx as usize].data[..sym_words]
        } else {
            &self.derived_buf[(pool_idx as usize) - MAX_POOL][..sym_words]
        };

        // 1. Check if either active slot already holds an identical payload
        for s in 0..MAX_CANDS {
            let existing = self.active_cands[block_id][s];
            if existing.is_valid() && self.resolve_cand(existing, packets)[..sym_words] == *val {
                if block_id < full_data_blocks {
                    // Prefer pointing directly into `packets` (`pool_idx < 192`) if solid
                    if !is_derived && (pool_idx as usize) < MAX_POOL {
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
        let mut now_pile = BitMask192::empty();
        for i in 0..pkt_count {
            now_pile.set(i);
        }
        let mut stall_flushes = 0usize;

        while !now_pile.is_empty() {
            let mut next_later_pile = BitMask192::empty();
            let mut deferred_count = 0usize;

            for pkt_idx in 0..pkt_count {
                if !now_pile.test(pkt_idx) {
                    continue;
                }

                self.rx_seq = self.rx_seq.wrapping_add(1);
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
                            && self.rows[r].data[..sym_words]
                                == packets[pkt_idx].data[..sym_words]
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
                if cref.is_valid() && (cref.pool_idx as usize) < pkt_count {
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

    /// Assembles a complete candidate message by ordering source blocks by parity-row
    /// overlap count (most connected hub blocks first), seeding from the highest-degree
    /// block, and propagating/branching slot assignments across all active parity rows.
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
        packets: &[RawPacket],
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
        const MAX_BRANCH_NODES: usize = 64;
        if *nodes >= MAX_BRANCH_NODES {
            return false;
        }
        *nodes += 1;

        let mut changed = true;
        while changed {
            changed = false;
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

                if unassigned_count == 1 {
                    let target = unassigned_b.unwrap();
                    for s in 0..MAX_CANDS {
                        let cand = self.active_cands[target][s];
                        if cand.is_valid()
                            && self.resolve_cand(cand, packets)[..sym_words]
                                == expected[..sym_words]
                        {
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
            let mut slot_scores = [0i32; MAX_CANDS];
            for slot in 0..MAX_CANDS {
                let cand = self.active_cands[b][slot];
                if !cand.is_valid() {
                    slot_scores[slot] = -1;
                    continue;
                }
                let b_data = self.resolve_cand(cand, packets);

                for r_idx in 0..self.row_count {
                    let row = &self.rows[r_idx];
                    if !row.active || !row.coeff.test(b) {
                        continue;
                    }
                    let mut all_others_assigned = true;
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
                                all_others_assigned = false;
                                break;
                            }
                        }
                        if !all_others_assigned {
                            break;
                        }
                    }
                    if all_others_assigned && acc[..sym_words] == row.data[..sym_words] {
                        slot_scores[slot] += 1;
                    }
                }
            }

            let slot_order = if slot_scores[1] > slot_scores[0] {
                [1usize, 0]
            } else {
                [0usize, 1]
            };

            for slot in slot_order {
                if slot_scores[slot] < 0 {
                    continue;
                }
                let saved = *assigned;
                assigned[b] = Some(slot as u8);
                if self.branch_unassigned(
                    packets,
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
                    if packets[p_idx].coeff.weight(mask_words) != 1
                        || !packets[p_idx].coeff.test(b)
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
                                            (packets[p_idx].data[w] ^ d0[w] ^ d1[w])
                                                == row.data[w]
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

#[cfg(test)]
mod tests;
