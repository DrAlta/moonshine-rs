use crate::two_stage_decoder::{CoeffMask96, MAX_K, MAX_POOL, MAX_SYM_WORDS, PoolMask, RawPacket};

/// Maximum candidate slots per source block (`BoundedTable K W 4`).
pub const MAX_CANDS: usize = 2;

/// Number of `u32` words in `PoolMask` (`MAX_POOL / 32 = 8`).
const POOL_MASK_WORDS: usize = MAX_POOL / 32;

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
fn xor_words_in_place(
    dst: &mut [u32; MAX_SYM_WORDS],
    src: &[u32; MAX_SYM_WORDS],
    sym_words: usize,
) {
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

/// Bounded-slot candidate table (`MAX_CANDS × MAX_K` slots) with per-slot reinforcement counts.
/// Mirrors `BoundedTable K W 4` in Lean.
struct BoundedTable {
    slots: [[[u32; MAX_SYM_WORDS]; MAX_CANDS]; MAX_K],
    support: [[u8; MAX_CANDS]; MAX_K],
    counts: [u8; MAX_K],
}

impl BoundedTable {
    const fn new() -> Self {
        Self {
            slots: [[[0u32; MAX_SYM_WORDS]; MAX_CANDS]; MAX_K],
            support: [[0u8; MAX_CANDS]; MAX_K],
            counts: [0u8; MAX_K],
        }
    }

    fn clear_and_seed(&mut self, k: usize, sym_words: usize, full_data_blocks: usize) {
        for b in 0..k {
            self.counts[b] = 0;
            self.support[b] = [0u8; MAX_CANDS];
        }
        // Pre-seed trailing 100%-padded blocks (`full_data_blocks..k`) as immutable anchors
        for b in full_data_blocks..k {
            let pad_word = u32::from_le_bytes([b as u8; 4]);
            for w in 0..sym_words {
                self.slots[b][0][w] = pad_word;
            }
            self.support[b][0] = 255;
            self.counts[b] = 1;
        }
    }

    /// Selectively evicts weak/stalled slots on stall flush while preserving high-support
    /// anchors, rotating which slot is evicted across `flush` passes so dead orphan bursts
    /// cannot permanently block live streams (`flush_preserves_conservation`).
    fn evict_stalled_slots(
        &mut self,
        _k: usize,
        _sym_words: usize,
        full_data_blocks: usize,
        flush: usize,
    ) {
        if flush % 4 == 3 {
            // Every 4th flush, clear uncorroborated slots (`support < 2`) while preserving
            // degree-1 / corroborated anchors (`support >= 2`) so `Consumed` singletons are
            // never lost across stall flushes (`flush_preserves_conservation`).
            for b in 0..full_data_blocks {
                let cnt = self.counts[b] as usize;
                let mut write = 0usize;
                for read in 0..cnt {
                    if self.support[b][read] >= 3 {
                        if write != read {
                            self.slots[b][write] = self.slots[b][read];
                            self.support[b][write] = self.support[b][read];
                        }
                        write += 1;
                    }
                }
                for rem in write..cnt {
                    self.support[b][rem] = 0;
                }
                self.counts[b] = write as u8;
            }
            return;
        }

        for b in 0..full_data_blocks {
            let cnt = self.counts[b] as usize;
            if cnt == 0 {
                continue;
            }
            if cnt == 1 {
                // Keep singletons reinforced >= 2; drop uncorroborated singletons on odd flushes
                if self.support[b][0] < 2 && (flush & 1) == 1 {
                    self.counts[b] = 0;
                    self.support[b][0] = 0;
                }
                continue;
            }

            // Pick the lowest-support slot (tie-broken by `flush % cnt`) to vacate
            let mut victim = flush % cnt;
            let mut min_sup = self.support[b][victim];
            for s in 0..cnt {
                if self.support[b][s] < min_sup {
                    min_sup = self.support[b][s];
                    victim = s;
                }
            }

            let last = cnt - 1;
            self.slots[b][victim] = self.slots[b][last];
            self.support[b][victim] = self.support[b][last];
            self.support[b][last] = 0;
            self.counts[b] = last as u8;
        }
    }

    /// Strips known deterministic padding blocks (`full_data_blocks..k`) from `(coeff, data)`
    /// so anchored packets (`anchor_bit = k - 1`) immediately reduce to their true data degree.
    #[inline]
    fn strip_known_padding(
        &self,
        coeff: &mut CoeffMask96,
        data: &mut [u32; MAX_SYM_WORDS],
        k: usize,
        full_data_blocks: usize,
        sym_words: usize,
    ) {
        for b in full_data_blocks..k {
            if coeff.test(b) {
                coeff.clear(b);
                xor_words_in_place(data, &self.slots[b][0], sym_words);
            }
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
                self.support[b][s] = self.support[b][s].saturating_add(1);
                return InsertResult::AlreadyPresent;
            }
        }
        if cnt < MAX_CANDS {
            self.slots[b][cnt] = *cand;
            self.support[b][cnt] = 1;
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

/// Persistent incremental GF(2) echelon pivot table (`~5.5 KB` static RAM) for cohort-isolated
/// Gaussian elimination. Each new row reduces against existing pivots in `O(K · W)`, redundant
/// rows (`rc.is_zero()`) are discarded immediately, and back-substitution runs only when
/// `rank == full_data_blocks`.
struct IncrementalGeBasis {
    cohort_id: u64,
    bundle_len: usize,
    rank: usize,
    inserted_mask: PoolMask,
    basis_coeff: [CoeffMask96; MAX_K],
    basis_data: [[u32; MAX_SYM_WORDS]; MAX_K],
    has_pivot: [bool; MAX_K],
}

impl IncrementalGeBasis {
    const fn new() -> Self {
        Self {
            cohort_id: 0,
            bundle_len: 0,
            rank: 0,
            inserted_mask: PoolMask::empty(),
            basis_coeff: [CoeffMask96::empty(); MAX_K],
            basis_data: [[0u32; MAX_SYM_WORDS]; MAX_K],
            has_pivot: [false; MAX_K],
        }
    }

    fn reset(&mut self, cohort_id: u64, bundle_len: usize) {
        self.cohort_id = cohort_id;
        self.bundle_len = bundle_len;
        self.rank = 0;
        self.inserted_mask = PoolMask::empty();
        self.has_pivot = [false; MAX_K];
    }

    /// Inserts a reduced row `(rc, rd)` into the echelon basis in `O(K · W)`.
    /// Discards linearly dependent rows immediately (`rc.is_zero()`).
    fn insert_row(
        &mut self,
        mut rc: CoeffMask96,
        mut rd: [u32; MAX_SYM_WORDS],
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
    ) -> bool {
        while let Some(lead) = rc.first_set(mask_words) {
            if lead >= full_data_blocks {
                break;
            }
            if self.has_pivot[lead] {
                for mw in 0..mask_words {
                    rc.0[mw] ^= self.basis_coeff[lead].0[mw];
                }
                let p_data = self.basis_data[lead];
                xor_words_in_place(&mut rd, &p_data, sym_words);
            } else {
                self.basis_coeff[lead] = rc;
                self.basis_data[lead] = rd;
                self.has_pivot[lead] = true;
                self.rank += 1;
                return true;
            }
        }
        false
    }

    /// Runs back-substitution once `rank == full_data_blocks` and writes all solved unit
    /// blocks into `table`.
    fn back_substitute_into_table(
        &mut self,
        table: &mut BoundedTable,
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
        bundle_len: usize,
    ) -> bool {
        if self.rank < full_data_blocks {
            return false;
        }
        let mut any_inserted = false;
        for col in (0..full_data_blocks).rev() {
            if !self.has_pivot[col] {
                continue;
            }
            let pivot_data = self.basis_data[col];
            for above_col in 0..col {
                if self.has_pivot[above_col] && self.basis_coeff[above_col].test(col) {
                    for mw in 0..mask_words {
                        self.basis_coeff[above_col].0[mw] ^= self.basis_coeff[col].0[mw];
                    }
                    xor_words_in_place(&mut self.basis_data[above_col], &pivot_data, sym_words);
                }
            }
            if self.basis_coeff[col].weight(mask_words) == 1
                && matches!(
                    table.insert(col, &pivot_data, sym_words, bundle_len),
                    InsertResult::Inserted
                )
            {
                any_inserted = true;
            }
        }
        any_inserted
    }
}

/// Compact side-cache (`~8.5 KB`) holding high-confidence block candidates (`support >= 2` or
/// unit GE pivots) harvested from partially solved `tx_node_id` cohorts, used to turn degree-4
/// anonymous (`tx_node_id == 0`) equations into degree-2 peelable equations in the mixed pass.
struct SoftAnchorCache {
    slots: [[[u32; MAX_SYM_WORDS]; MAX_CANDS]; MAX_K],
    counts: [u8; MAX_K],
}

impl SoftAnchorCache {
    const fn new() -> Self {
        Self {
            slots: [[[0u32; MAX_SYM_WORDS]; MAX_CANDS]; MAX_K],
            counts: [0u8; MAX_K],
        }
    }

    fn clear(&mut self, k: usize) {
        self.counts[..k].fill(0);
    }

    fn record(&mut self, b: usize, cand: &[u32; MAX_SYM_WORDS], sym_words: usize) {
        let cnt = self.counts[b] as usize;
        for s in 0..cnt {
            if words_eq(&self.slots[b][s], cand, sym_words) {
                return;
            }
        }
        if cnt < MAX_CANDS {
            self.slots[b][cnt] = *cand;
            self.counts[b] = (cnt + 1) as u8;
        }
    }

    fn apply_to_table(
        &self,
        table: &mut BoundedTable,
        full_data_blocks: usize,
        sym_words: usize,
        bundle_len: usize,
    ) {
        for b in 0..full_data_blocks {
            let cnt = self.counts[b] as usize;
            for s in 0..cnt {
                let _ = table.insert(b, &self.slots[b][s], sym_words, bundle_len);
            }
        }
    }
}

/// Zero-heap `#[no_std]` Bounded-Slot Iterative Distilling Solver implementing
/// the verified Lean 4 `DistillingSolver` + `IterativeDistillation` algorithm.
pub struct DistillerWorkspace {
    table: BoundedTable,
    ge_basis: IncrementalGeBasis,
    soft_anchors: SoftAnchorCache,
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
            ge_basis: IncrementalGeBasis::new(),
            soft_anchors: SoftAnchorCache::new(),
        }
    }

    pub fn reset(&mut self) {
        self.table.counts = [0u8; MAX_K];
        self.ge_basis.reset(0, 0);
        self.soft_anchors.clear(MAX_K);
    }

    /// Harvests corroborated (`support >= 2`) single-cohort block candidates from `self.table`
    /// into `self.soft_anchors` so anonymous (`tx_node_id == 0`) packets can peel against them.
    fn harvest_cohort_soft_anchors(&mut self, full_data_blocks: usize, sym_words: usize) {
        for b in 0..full_data_blocks {
            if self.table.counts[b] == 1 && self.table.support[b][0] >= 2 {
                let cand = self.table.slots[b][0];
                self.soft_anchors.record(b, &cand, sym_words);
            }
        }
    }

    /// Runs one Bounded-Slot Capture + SIC distillation step over `packets[..pkt_count]`.
    /// First attempts fast zero-cross-term distillation per distinct `tx_node_id` cohort
    /// (`distill_subset`), then falls back to mixed-pool Capture + SIC across all packets.
    #[allow(clippy::too_many_arguments)]
    pub fn distill_step<F>(
        &mut self,
        packets: &mut [RawPacket; MAX_POOL],
        pkt_rx_seq: &mut [u16; MAX_POOL],
        cur_seq: u16,
        active_sender: u64,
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

        let full_data_blocks = (bundle_len + sym_bytes - 1) / sym_bytes;

        self.soft_anchors.clear(k);

        let has_anonymous = (0..pkt_count).any(|i| packets[i].tx_node_id == 0);

        // Fast-path: isolate packets by `tx_node_id` so colliding senders never generate
        // cross-term candidates in `BoundedTable`. Only run partial cohorts (`>= 2` pkts)
        // when anonymous (`tx_node_id == 0`) packets are present to benefit from soft anchors.
        let mut seen_nodes = [0u64; 16];
        let mut seen_count = 0usize;
        for i in 0..pkt_count {
            let nid = packets[i].tx_node_id;
            if nid == 0 || seen_nodes[..seen_count].contains(&nid) {
                continue;
            }
            if seen_count < seen_nodes.len() {
                seen_nodes[seen_count] = nid;
                seen_count += 1;
            }

            let mut cohort_mask = PoolMask::empty();
            let mut cohort_pkts = 0usize;
            for j in i..pkt_count {
                if packets[j].tx_node_id == nid {
                    cohort_mask.set(j);
                    cohort_pkts += 1;
                }
            }

            let min_cohort_pkts = if has_anonymous { 2 } else { full_data_blocks };
            if cohort_pkts >= min_cohort_pkts {
                if let DistillOutcome::DistilledOne {
                    new_len,
                    bytes_written,
                } = self.distill_with_mask(
                    packets,
                    pkt_rx_seq,
                    cur_seq,
                    0,
                    pkt_count,
                    cohort_mask,
                    false,
                    false,
                    k,
                    sym_words,
                    bundle_len,
                    out_buf,
                    &verify_inner_crc,
                ) {
                    return DistillOutcome::DistilledOne {
                        new_len,
                        bytes_written,
                    };
                }

                if has_anonymous {
                    if cohort_pkts < full_data_blocks {
                        self.harvest_cohort_soft_anchors(full_data_blocks, sym_words);
                    }
                }
            }
        }

        // Fallback: full mixed-pool Capture + SIC across all packets `0..pkt_count`,
        // pre-seeded with high-confidence partial-cohort anchors so degree-4 anonymous
        // equations (`tx_node_id == 0`) immediately reduce to degree-2 peelable equations.
        let mut full_mask = PoolMask::empty();
        for i in 0..pkt_count {
            full_mask.set(i);
        }
        self.distill_with_mask(
            packets,
            pkt_rx_seq,
            cur_seq,
            active_sender,
            pkt_count,
            full_mask,
            true,
            true,
            k,
            sym_words,
            bundle_len,
            out_buf,
            &verify_inner_crc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn distill_with_mask<F>(
        &mut self,
        packets: &mut [RawPacket; MAX_POOL],
        pkt_rx_seq: &mut [u16; MAX_POOL],
        cur_seq: u16,
        active_sender: u64,
        pkt_count: usize,
        initial_mask: PoolMask,
        refresh_seq: bool,
        use_soft_anchors: bool,
        k: usize,
        sym_words: usize,
        bundle_len: usize,
        out_buf: &mut [u8],
        verify_inner_crc: &F,
    ) -> DistillOutcome
    where
        F: Fn(&[u8]) -> bool,
    {
        let sym_bytes = sym_words * 4;
        let mask_words = (k + 31) >> 5;
        let full_data_blocks = (bundle_len + sym_bytes - 1) / sym_bytes;

        self.table.clear_and_seed(k, sym_words, full_data_blocks);
        if use_soft_anchors {
            self.soft_anchors.apply_to_table(
                &mut self.table,
                full_data_blocks,
                sym_words,
                bundle_len,
            );
        }

        let mut now_pile = initial_mask;
        let mut later_pile = PoolMask::empty();
        let mut priority_pile = PoolMask::empty();
        let mut ge_aborted = false;

        for flush in 0..=MAX_STALL_FLUSHES {
            let start_offset = (flush.wrapping_mul(17).wrapping_add(flush)) % pkt_count;

            loop {
                let mut progress = false;

                // Pass A: Effective degree-1 singletons (after stripping known padding anchors)
                for pass in 0..2 {
                    for step in 0..pkt_count {
                        let pkt_idx = (start_offset + step) % pkt_count;
                        if !now_pile.test(pkt_idx) {
                            continue;
                        }
                        if (pass == 0) != priority_pile.test(pkt_idx) {
                            continue;
                        }

                        let mut eff_coeff = packets[pkt_idx].coeff;
                        let mut eff_data = packets[pkt_idx].data;
                        self.table.strip_known_padding(
                            &mut eff_coeff,
                            &mut eff_data,
                            k,
                            full_data_blocks,
                            sym_words,
                        );
                        if eff_coeff.weight(mask_words) > 1 {
                            continue;
                        }

                        match self.try_peel_reduced(
                            &eff_coeff,
                            &eff_data,
                            k,
                            mask_words,
                            sym_words,
                            full_data_blocks,
                            bundle_len,
                        ) {
                            PeelOutcome::Consumed => {
                                now_pile.clear(pkt_idx);
                                priority_pile.clear(pkt_idx);
                                progress = true;
                            }
                            PeelOutcome::Deferred => {
                                now_pile.clear(pkt_idx);
                                priority_pile.clear(pkt_idx);
                                later_pile.set(pkt_idx);
                            }
                            PeelOutcome::ProgressedAndRetain | PeelOutcome::Unresolved => {}
                        }
                    }
                }

                // Pass B: Effective multi-degree packets (`weight >= 2`)
                for pass in 0..2 {
                    for step in 0..pkt_count {
                        let pkt_idx = (start_offset + step) % pkt_count;
                        if !now_pile.test(pkt_idx) {
                            continue;
                        }
                        if (pass == 0) != priority_pile.test(pkt_idx) {
                            continue;
                        }

                        let mut eff_coeff = packets[pkt_idx].coeff;
                        let mut eff_data = packets[pkt_idx].data;
                        self.table.strip_known_padding(
                            &mut eff_coeff,
                            &mut eff_data,
                            k,
                            full_data_blocks,
                            sym_words,
                        );
                        if eff_coeff.weight(mask_words) < 2 {
                            continue;
                        }

                        match self.try_peel_reduced(
                            &eff_coeff,
                            &eff_data,
                            k,
                            mask_words,
                            sym_words,
                            full_data_blocks,
                            bundle_len,
                        ) {
                            PeelOutcome::Consumed => {
                                now_pile.clear(pkt_idx);
                                priority_pile.clear(pkt_idx);
                                progress = true;
                            }
                            PeelOutcome::ProgressedAndRetain => {
                                now_pile.clear(pkt_idx);
                                priority_pile.clear(pkt_idx);
                                later_pile.set(pkt_idx);
                                progress = true;
                            }
                            PeelOutcome::Deferred => {
                                now_pile.clear(pkt_idx);
                                priority_pile.clear(pkt_idx);
                                later_pile.set(pkt_idx);
                            }
                            PeelOutcome::Unresolved => {}
                        }
                    }
                }

                if self.table.is_complete(k)
                    && self.assemble_and_validate(
                        packets,
                        pkt_count,
                        &initial_mask,
                        k,
                        mask_words,
                        sym_words,
                        full_data_blocks,
                        bundle_len,
                        out_buf,
                        verify_inner_crc,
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
                    self.ge_basis.reset(0, 0);
                    return DistillOutcome::DistilledOne {
                        new_len,
                        bytes_written: bundle_len,
                    };
                }

                if !progress {
                    if self.gaussian_elimination_step(
                        packets,
                        pkt_count,
                        &initial_mask,
                        &mut ge_aborted,
                        k,
                        mask_words,
                        sym_words,
                        full_data_blocks,
                        bundle_len,
                    ) {
                        continue;
                    }
                    break;
                }
            }

            if later_pile.is_empty() {
                break;
            }

            self.table
                .evict_stalled_slots(k, sym_words, full_data_blocks, flush);
            priority_pile = later_pile;
            for w in 0..POOL_MASK_WORDS {
                now_pile.0[w] |= later_pile.0[w];
            }
            later_pile = PoolMask::empty();
        }

        if refresh_seq {
            for pkt_idx in 0..pkt_count {
                if !initial_mask.test(pkt_idx) || now_pile.test(pkt_idx) {
                    continue;
                }
                let nid = packets[pkt_idx].tx_node_id;
                if nid == 0 || nid == active_sender {
                    pkt_rx_seq[pkt_idx] = cur_seq;
                }
            }
        }

        DistillOutcome::NeedMoreSymbols
    }

    /// Peels a single unknown block from an anchor-stripped packet (`peel_step_sound`),
    /// or checks whether an all-populated multi-block packet is already explained by `table`.
    #[allow(clippy::too_many_arguments)]
    fn try_peel_reduced(
        &mut self,
        coeff: &CoeffMask96,
        data: &[u32; MAX_SYM_WORDS],
        k: usize,
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
        bundle_len: usize,
    ) -> PeelOutcome {
        let mut active = [0usize; MAX_K];
        let mut active_len = 0usize;

        for mw in 0..mask_words {
            let mut bits = coeff.0[mw];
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
            return match self.table.insert(target, data, sym_words, bundle_len) {
                InsertResult::Inserted
                | InsertResult::AlreadyPresent
                | InsertResult::InvalidPadding => PeelOutcome::Consumed,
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

        // Cap combinatorial expansion (`4^(active_len - 1) <= 64` for `active_len <= 4`)
        if active_len > 4 {
            return PeelOutcome::Unresolved;
        }

        if empty_count == 0 {
            if self.packet_explained_by_table(data, &active[..active_len], sym_words) {
                return PeelOutcome::Consumed;
            }

            if active_len > 3 {
                return PeelOutcome::Unresolved;
            }

            let mut any_inserted = false;
            let mut saw_slot_full = false;

            for &target in &active[..active_len] {
                if target >= full_data_blocks {
                    continue;
                }
                if self.table.counts[target] as usize >= MAX_CANDS {
                    saw_slot_full = true;
                    continue;
                }

                let mut known = [0usize; 2];
                let mut known_len = 0usize;
                for &b in &active[..active_len] {
                    if b != target {
                        known[known_len] = b;
                        known_len += 1;
                    }
                }

                let num_combos = 1usize << (known_len * 2);
                for mut combo in 0..num_combos {
                    let mut candidate = *data;
                    let mut valid_combo = true;
                    for &block_idx in &known[..known_len] {
                        let cnt = self.table.counts[block_idx] as usize;
                        let slot_idx = combo & 3;
                        combo >>= 2;
                        if slot_idx >= cnt {
                            valid_combo = false;
                            break;
                        }
                        xor_words_in_place(
                            &mut candidate,
                            &self.table.slots[block_idx][slot_idx],
                            sym_words,
                        );
                    }
                    if !valid_combo {
                        continue;
                    }

                    match self.table.insert(target, &candidate, sym_words, bundle_len) {
                        InsertResult::Inserted => any_inserted = true,
                        InsertResult::SlotFull => saw_slot_full = true,
                        InsertResult::AlreadyPresent | InsertResult::InvalidPadding => {}
                    }
                }
            }

            return if any_inserted {
                PeelOutcome::ProgressedAndRetain
            } else if saw_slot_full {
                PeelOutcome::Deferred
            } else {
                PeelOutcome::Unresolved
            };
        }

        // `empty_count == 1`: peel the single unknown block `target = single_empty_target`
        // across ALL populated candidate slots (`0..cnt`) of its known neighbors.
        let target = single_empty_target;
        if target >= full_data_blocks {
            return PeelOutcome::Consumed;
        }

        let mut known = [0usize; 3];
        let mut known_len = 0usize;
        for &b in &active[..active_len] {
            if b != target {
                known[known_len] = b;
                known_len += 1;
            }
        }

        let mut any_inserted = false;
        let mut saw_slot_full = false;

        let num_combos = 1usize << (known_len * 2);
        for mut combo in 0..num_combos {
            let mut candidate = *data;
            let mut valid_combo = true;
            for &block_idx in &known[..known_len] {
                let cnt = self.table.counts[block_idx] as usize;
                let slot_idx = combo & 3;
                combo >>= 2;
                if slot_idx >= cnt {
                    valid_combo = false;
                    break;
                }
                xor_words_in_place(
                    &mut candidate,
                    &self.table.slots[block_idx][slot_idx],
                    sym_words,
                );
            }
            if !valid_combo {
                continue;
            }

            match self.table.insert(target, &candidate, sym_words, bundle_len) {
                InsertResult::Inserted => any_inserted = true,
                InsertResult::SlotFull => saw_slot_full = true,
                InsertResult::AlreadyPresent | InsertResult::InvalidPadding => {}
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
        data: &[u32; MAX_SYM_WORDS],
        active: &[usize],
        sym_words: usize,
    ) -> bool {
        if active.len() > 4 {
            return false;
        }
        let num_combos = 1usize << (active.len() * 2);
        for mut combo in 0..num_combos {
            let mut acc = [0u32; MAX_SYM_WORDS];
            let mut valid_combo = true;
            for &block_idx in active {
                let cnt = self.table.counts[block_idx] as usize;
                let slot_idx = combo & 3;
                combo >>= 2;
                if slot_idx >= cnt {
                    valid_combo = false;
                    break;
                }
                xor_words_in_place(&mut acc, &self.table.slots[block_idx][slot_idx], sym_words);
            }
            if valid_combo && words_eq(&acc, data, sym_words) {
                return true;
            }
        }
        false
    }

    /// Incremental cohort GF(2) echelon reduction (`O(K · W)` per new packet, discarding
    /// redundant rows immediately and back-substituting only once `rank == full_data_blocks`),
    /// with pairwise + residual Gauss-Jordan fallback for anonymous mixed pools (`tx_node_id == 0`).
    #[allow(clippy::too_many_arguments)]
    fn gaussian_elimination_step(
        &mut self,
        packets: &[RawPacket; MAX_POOL],
        pkt_count: usize,
        active_mask: &PoolMask,
        ge_aborted: &mut bool,
        k: usize,
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
        bundle_len: usize,
    ) -> bool {
        if *ge_aborted {
            return false;
        }

        // Check whether `active_mask` isolates a single non-zero `tx_node_id` cohort
        let mut cohort_id = 0u64;
        let mut single_cohort = true;
        for p_idx in 0..pkt_count {
            if !active_mask.test(p_idx) {
                continue;
            }
            let nid = packets[p_idx].tx_node_id;
            if nid == 0 {
                single_cohort = false;
                break;
            }
            if cohort_id == 0 {
                cohort_id = nid;
            } else if nid != cohort_id {
                single_cohort = false;
                break;
            }
        }

        if single_cohort && cohort_id != 0 {
            if self.ge_basis.cohort_id != cohort_id || self.ge_basis.bundle_len != bundle_len {
                self.ge_basis.reset(cohort_id, bundle_len);
            }

            for p_idx in 0..pkt_count {
                if !active_mask.test(p_idx) || self.ge_basis.inserted_mask.test(p_idx) {
                    continue;
                }
                self.ge_basis.inserted_mask.set(p_idx);

                let mut rc = packets[p_idx].coeff;
                let mut rd = packets[p_idx].data;
                self.table
                    .strip_known_padding(&mut rc, &mut rd, k, full_data_blocks, sym_words);

                // Linearly dependent rows (`rc.is_zero()`) are discarded immediately in O(K · W)
                self.ge_basis
                    .insert_row(rc, rd, mask_words, sym_words, full_data_blocks);
            }

            // Back-substitution runs ONLY at the exact moment `rank == full_data_blocks`
            if self.ge_basis.rank == full_data_blocks {
                return self.ge_basis.back_substitute_into_table(
                    &mut self.table,
                    mask_words,
                    sym_words,
                    full_data_blocks,
                    bundle_len,
                );
            }
            if self.ge_basis.inserted_mask.count_ones() >= full_data_blocks + 4 {
                self.ge_basis.reset(0, 0);
                *ge_aborted = true;
            }
            return false;
        }

        // Anonymous / mixed-pool fallback: pairwise weight-1 cancellation + local residual GE
        const MAX_GE_ROWS: usize = 128;
        let mut rem_coeff = [CoeffMask96::empty(); MAX_GE_ROWS];
        let mut rem_data = [[0u32; MAX_SYM_WORDS]; MAX_GE_ROWS];
        let mut rem_weight = [0usize; MAX_GE_ROWS];
        let mut row_count = 0usize;

        for p_idx in 0..pkt_count {
            if !active_mask.test(p_idx) {
                continue;
            }
            if row_count >= MAX_GE_ROWS {
                break;
            }
            let mut rc = packets[p_idx].coeff;
            let mut rd = packets[p_idx].data;
            self.table
                .strip_known_padding(&mut rc, &mut rd, k, full_data_blocks, sym_words);

            for mw in 0..mask_words {
                let mut bits = rc.0[mw];
                while bits != 0 {
                    let b = (mw << 5) + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    if b < full_data_blocks && self.table.counts[b] == 1 {
                        rc.clear(b);
                        xor_words_in_place(&mut rd, &self.table.slots[b][0], sym_words);
                    }
                }
            }

            let w = rc.weight(mask_words);
            if w > 0 {
                rem_coeff[row_count] = rc;
                rem_data[row_count] = rd;
                rem_weight[row_count] = w;
                row_count += 1;
            }
        }

        // Fast-path (`Step 1.5`): pairwise weight-1 cancellation before O(K^3) Gauss-Jordan
        let mut any_inserted = false;
        for i in 0..row_count {
            let wi = rem_weight[i];
            if wi < 2 {
                continue;
            }
            for j in (i + 1)..row_count {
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
                if target >= full_data_blocks {
                    continue;
                }
                let mut derived = rem_data[i];
                xor_words_in_place(&mut derived, &rem_data[j], sym_words);
                if matches!(
                    self.table.insert(target, &derived, sym_words, bundle_len),
                    InsertResult::Inserted
                ) {
                    any_inserted = true;
                }
            }
        }
        if any_inserted {
            return true;
        }

        // Forward elimination
        let mut pivot_row_for_col = [None::<usize>; MAX_K];
        for r in 0..row_count {
            while let Some(lead) = rem_coeff[r].first_set(mask_words) {
                if lead >= full_data_blocks {
                    break;
                }
                if let Some(p_row) = pivot_row_for_col[lead] {
                    for mw in 0..mask_words {
                        rem_coeff[r].0[mw] ^= rem_coeff[p_row].0[mw];
                    }
                    let pivot_data = rem_data[p_row];
                    xor_words_in_place(&mut rem_data[r], &pivot_data, sym_words);
                } else {
                    pivot_row_for_col[lead] = Some(r);
                    break;
                }
            }
        }

        // Back-substitution & extraction of weight-1 solved blocks
        for col in (0..full_data_blocks).rev() {
            let Some(p_row) = pivot_row_for_col[col] else {
                continue;
            };
            let pivot_data = rem_data[p_row];
            for above_col in 0..col {
                if let Some(above_r) = pivot_row_for_col[above_col] {
                    if rem_coeff[above_r].test(col) {
                        for mw in 0..mask_words {
                            rem_coeff[above_r].0[mw] ^= rem_coeff[p_row].0[mw];
                        }
                        xor_words_in_place(&mut rem_data[above_r], &pivot_data, sym_words);
                    }
                }
            }

            if rem_coeff[p_row].weight(mask_words) == 1
                && matches!(
                    self.table.insert(col, &pivot_data, sym_words, bundle_len),
                    InsertResult::Inserted
                )
            {
                any_inserted = true;
            }
        }

        any_inserted
    }

    /// Hub-ordered constraint-propagation DFS (`assemble_and_validate`):
    /// Strips known padding anchors, orders blocks by parity-equation degree, seeds the
    /// highest-degree hub block, propagates unit equations (`unassigned_count == 1`), and
    /// validates via `verify_inner_crc`.
    #[allow(clippy::too_many_arguments)]
    fn assemble_and_validate<F>(
        &self,
        packets: &[RawPacket; MAX_POOL],
        pkt_count: usize,
        active_mask: &PoolMask,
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
        let mut active_pkt_count = 0usize;
        let mut cohort_nid = 0u64;
        let mut single_cohort = true;
        let mut global_parity_idx = None;

        for p_idx in 0..pkt_count {
            if !active_mask.test(p_idx) {
                continue;
            }
            active_pkt_count += 1;

            let nid = packets[p_idx].tx_node_id;
            if nid == 0 {
                single_cohort = false;
            } else if cohort_nid == 0 {
                cohort_nid = nid;
            } else if nid != cohort_nid {
                single_cohort = false;
            }

            if global_parity_idx.is_none()
                && full_data_blocks >= 2
                && packets[p_idx].coeff.covers_prefix(full_data_blocks)
            {
                global_parity_idx = Some(p_idx);
            }

            let mut eff_coeff = packets[p_idx].coeff;
            for b in full_data_blocks..k {
                eff_coeff.clear(b);
            }
            if eff_coeff.weight(mask_words) < 2 {
                continue;
            }
            for mw in 0..mask_words {
                let mut bits = eff_coeff.0[mw];
                while bits != 0 {
                    let b = (mw << 5) + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    if b < full_data_blocks {
                        block_deg[b] = block_deg[b].saturating_add(1);
                    }
                }
            }
        }
        if cohort_nid == 0 || active_pkt_count >= full_data_blocks + 4 {
            single_cohort = false;
        }
        if !single_cohort {
            global_parity_idx = None;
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
        let min_required_eqs = active_pkt_count.saturating_sub(full_data_blocks).min(2);

        for seed_slot in 0..hub_cnt {
            let mut assigned = [None::<u8>; MAX_K];
            assigned[hub_block] = Some(seed_slot as u8);
            for b in full_data_blocks..k {
                assigned[b] = Some(0);
            }

            let mut nodes = 0usize;
            if self.branch_unassigned(
                packets,
                pkt_count,
                active_mask,
                &mut assigned,
                &order,
                full_data_blocks,
                k,
                mask_words,
                sym_words,
                bundle_len,
                min_required_eqs,
                single_cohort,
                global_parity_idx,
                out_buf,
                &mut nodes,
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
        active_mask: &PoolMask,
        assigned: &mut [Option<u8>; MAX_K],
        order: &[usize; MAX_K],
        full_data_blocks: usize,
        k: usize,
        mask_words: usize,
        sym_words: usize,
        bundle_len: usize,
        min_required_eqs: usize,
        single_cohort: bool,
        global_parity_idx: Option<usize>,
        out_buf: &mut [u8],
        nodes: &mut usize,
        verify_inner_crc: &F,
    ) -> bool
    where
        F: Fn(&[u8]) -> bool,
    {
        const MAX_BRANCH_NODES: usize = 256;
        if *nodes >= MAX_BRANCH_NODES {
            return false;
        }
        *nodes += 1;

        // Unit propagation over multi-block packets in `active_mask`
        let mut changed = true;
        let mut satisfied_eqs = 0usize;
        while changed {
            changed = false;
            satisfied_eqs = 0;
            for p_idx in 0..pkt_count {
                if !active_mask.test(p_idx) {
                    continue;
                }
                let mut unassigned_b = None;

                let mut unassigned_count = 0usize;
                let mut expected = packets[p_idx].data;
                let mut data_terms = 0usize;

                for mw in 0..mask_words {
                    let mut bits = packets[p_idx].coeff.0[mw];
                    while bits != 0 {
                        let b = (mw << 5) + (bits.trailing_zeros() as usize);
                        bits &= bits - 1;
                        if b >= k {
                            continue;
                        }
                        if b < full_data_blocks {
                            data_terms += 1;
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

                if data_terms < 2 {
                    continue;
                }

                if unassigned_count == 0 {
                    if expected[..sym_words].iter().all(|&w| w == 0) {
                        satisfied_eqs += 1;
                    } else {
                        if single_cohort {
                            return false;
                        }
                    }
                } else if unassigned_count == 1 {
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

        let assigned_count = assigned[..full_data_blocks]
            .iter()
            .filter(|a| a.is_some())
            .count();
        if assigned_count >= 4 && satisfied_eqs == 0 {
            return false;
        }

        // Connected-component MRV: pick an unassigned block `b` from a multi-block packet with
        // minimal `u_cnt >= 1`, strongly preferring packets touching `>= 2` assigned data blocks.
        let mut best_block = None;
        let mut best_score = usize::MAX;

        for p_idx in 0..pkt_count {
            if !active_mask.test(p_idx) {
                continue;
            }
            let mut u_cnt = 0usize;
            let mut assigned_data_cnt = 0usize;
            let mut first_u = None;

            for mw in 0..mask_words {
                let mut bits = packets[p_idx].coeff.0[mw];
                while bits != 0 {
                    let b = (mw << 5) + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    if b >= full_data_blocks {
                        continue;
                    }
                    if assigned[b].is_none() {
                        u_cnt += 1;
                        if first_u.is_none() {
                            first_u = Some(b);
                        }
                    } else {
                        assigned_data_cnt += 1;
                    }
                }
            }

            if u_cnt >= 1 && (u_cnt + assigned_data_cnt) >= 2 {
                let penalty = if assigned_data_cnt >= 2 { 0 } else { 100 };
                let score = penalty + u_cnt;
                if score < best_score {
                    best_score = score;
                    best_block = first_u;
                    if score == 1 {
                        break;
                    }
                }
            }
        }

        let next_unassigned = best_block.or_else(|| {
            order[..full_data_blocks]
                .iter()
                .copied()
                .find(|&b| assigned[b].is_none())
        });

        if let Some(b) = next_unassigned {
            let cnt = self.table.counts[b] as usize;

            let mut slot_order = [0u8; MAX_CANDS];
            let mut slot_score = [0u16; MAX_CANDS];
            for s in 0..cnt {
                slot_order[s] = s as u8;
                let mut score = 0u16;
                for p_idx in 0..pkt_count {
                    if !active_mask.test(p_idx) || !packets[p_idx].coeff.test(b) {
                        continue;
                    }

                    if !packets[p_idx].coeff.test(b) {
                        continue;
                    }
                    let mut all_assigned = true;
                    let mut data_terms = 0usize;
                    let mut acc = packets[p_idx].data;
                    xor_words_in_place(&mut acc, &self.table.slots[b][s], sym_words);

                    for mw in 0..mask_words {
                        let mut bits = packets[p_idx].coeff.0[mw];
                        while bits != 0 {
                            let ob = (mw << 5) + (bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                            if ob >= k {
                                continue;
                            }
                            if ob < full_data_blocks {
                                data_terms += 1;
                            }
                            if ob == b {
                                continue;
                            }
                            if let Some(os) = assigned[ob] {
                                xor_words_in_place(
                                    &mut acc,
                                    &self.table.slots[ob][os as usize],
                                    sym_words,
                                );
                            } else {
                                all_assigned = false;
                                break;
                            }
                        }
                        if !all_assigned {
                            break;
                        }
                    }

                    if data_terms >= 2 && all_assigned && acc[..sym_words].iter().all(|&w| w == 0) {
                        score += 1;
                    }
                }
                slot_score[s] = score;
            }

            for i in 1..cnt {
                let ord_key = slot_order[i];
                let sc_key = slot_score[i];
                let mut j = i;
                while j > 0 && slot_score[j - 1] < sc_key {
                    slot_order[j] = slot_order[j - 1];
                    slot_score[j] = slot_score[j - 1];
                    j -= 1;
                }
                slot_order[j] = ord_key;
                slot_score[j] = sc_key;
            }

            for &slot in &slot_order[..cnt] {
                let saved = *assigned;
                assigned[b] = Some(slot);
                if self.branch_unassigned(
                    packets,
                    pkt_count,
                    active_mask,
                    assigned,
                    order,
                    full_data_blocks,
                    k,
                    mask_words,
                    sym_words,
                    bundle_len,
                    min_required_eqs,
                    single_cohort,
                    global_parity_idx,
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

        if satisfied_eqs < min_required_eqs {
            return false;
        }

        // Verify global parity bookend (`pork == 0`) if present in the pool before byte unpacking
        if let Some(gp_idx) = global_parity_idx {
            let mut gp_acc = packets[gp_idx].data;
            for mw in 0..mask_words {
                let mut bits = packets[gp_idx].coeff.0[mw];
                while bits != 0 {
                    let b = (mw << 5) + (bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                    if b < k {
                        let s = assigned[b].unwrap() as usize;
                        xor_words_in_place(&mut gp_acc, &self.table.slots[b][s], sym_words);
                    }
                }
            }
            if !gp_acc[..sym_words].iter().all(|&w| w == 0) {
                return false;
            }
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
mod tests {
    use super::*;
    use crate::two_stage_decoder::{CoeffMask96, MAX_POOL, MAX_SYM_WORDS, RawPacket};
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
            tx_node_id: 0,
            stream_id: 0,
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
    #[test]
    fn test_bounded_table_padding_and_saturation() {
        let mut table = BoundedTable::new();
        let k = 6;
        let sym_words = 4; // 16 bytes/block
        let bundle_len = 70; // 5 data blocks (`0..5`), block `5` is deterministic padding
        let full_data_blocks = 5;

        table.clear_and_seed(k, sym_words, full_data_blocks);
        assert_eq!(table.counts[5], 1);
        assert!(!table.is_complete(k));

        // Reject invalid trailing padding on partial data block 4 (bytes 64..70 data, 70..80 pad=0x04)
        let bad_block4 = [0xFFFF_FFFFu32; MAX_SYM_WORDS];
        assert_eq!(
            table.insert(4, &bad_block4, sym_words, bundle_len),
            InsertResult::InvalidPadding
        );

        // Accept valid trailing padding on block 4
        let mut good_block4 = [u32::from_le_bytes([4u8; 4]); MAX_SYM_WORDS];
        good_block4[0] = 0x1122_3344; // bytes 64..68 are data
        assert_eq!(
            table.insert(4, &good_block4, sym_words, bundle_len),
            InsertResult::Inserted
        );
        // Duplicate insert returns AlreadyPresent without consuming another slot
        assert_eq!(
            table.insert(4, &good_block4, sym_words, bundle_len),
            InsertResult::AlreadyPresent
        );
        assert_eq!(table.counts[4], 1);

        // Saturate block 0 up to MAX_CANDS = 4, then verify 5th distinct candidate returns SlotFull
        for c in 0..MAX_CANDS {
            let mut sym = [0u32; MAX_SYM_WORDS];
            sym[0] = (c as u32) + 100;
            assert_eq!(
                table.insert(0, &sym, sym_words, bundle_len),
                InsertResult::Inserted
            );
        }
        let mut overflow_sym = [0u32; MAX_SYM_WORDS];
        overflow_sym[0] = 999;
        assert_eq!(
            table.insert(0, &overflow_sym, sym_words, bundle_len),
            InsertResult::SlotFull
        );
    }

    #[test]
    fn test_four_way_collision_via_later_pile() {
        use crate::packet_header::{decode_wire_frame, derive_sizing, encode_wire_frame};

        let mut ws = DistillerWorkspace::default();
        // Tier A: bundle_len = 60 B -> K = 32, full_data_blocks = 16, sym_bytes = 4 (1 word), wire frame = 16 B
        let bundle_len = 60;
        let sizing = derive_sizing(bundle_len).unwrap();
        assert_eq!(sizing.k, 32);
        assert_eq!(sizing.sym_words, 1);

        let seeds = [0x13u8, 0x27, 0x59, 0xA4];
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

        let max_pork = (MAX_POOL / 4) as u16;

        let encoded_len = bundle_len + crate::packet_header::BUNDLE_CRC32_BYTES;
        let full_data_blocks = (encoded_len + sizing.sym_bytes - 1) / sizing.sym_bytes;

        for t in 0..max_pork {
            for m in 0..4 {
                let pork =
                    crate::packet_header::gen_long_pork_seq(node_ids[m], m as u32, t, full_data_blocks);
                let (frame_len, _) = encode_wire_frame(
                    node_ids[m],
                    m as u32,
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
                &mut [0u16; MAX_POOL],
                0,
                0,
                pool_len,
                sizing.k,
                sizing.sym_words,
                encoded_len,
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
            assert!(
                found,
                "Message {m} was not recovered from 4-way wire collision"
            );
        }
    }
}
