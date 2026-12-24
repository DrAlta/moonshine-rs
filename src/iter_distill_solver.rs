#[cfg(test)]
mod tests;

pub const MAX_K: usize = 90;
pub const MAX_POOL: usize = 192; // 6 * 32 bits -> supports up to 192 mixed packets per length bucket
pub const MAX_SYM_WORDS: usize = 14; // 56 bytes max symbol payload (68B PHY - 12B u32-aligned header)
pub const MAX_CANDS: usize = 2; // 2 candidate slots per block (packed into one u32 metadata word)
pub const STALL_AGE_LIMIT: u16 = 24; // Evict candidates with zero pairing progress over 24+ packets

/// 192-bit bitmask (`[u32; 6]`) tracking packet indices in `later_pile` or active queues.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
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
#[derive(Clone, Copy, Default, PartialEq, Eq)]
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

/// Packs two 16-bit candidate metadata entries (4-bit support + 12-bit progress_seq)
/// into a single `u32` for source block `k`.
///
/// * Bits `15..12` / `31..28`: Saturating genuine packet support (`0..15`, `0` = vacant slot)
/// * Bits `11..0`  / `27..16`: Wrapping 12-bit `rx_seq` when slot last made pairing progress
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct BlockCandMeta(pub u32);

impl BlockCandMeta {
    #[inline]
    pub fn support(&self, slot: usize) -> u8 {
        let shift = (slot & 1) * 16 + 12;
        ((self.0 >> shift) & 0x0F) as u8
    }

    #[inline]
    pub fn stall_age(&self, slot: usize, rx_seq: u16) -> u16 {
        let shift = (slot & 1) * 16;
        let last_seq = ((self.0 >> shift) & 0x0FFF) as u16;
        rx_seq.wrapping_sub(last_seq) & 0x0FFF
    }

    /// Increments saturating support (max 15) and updates the 12-bit progress timestamp.
    #[inline]
    pub fn record_progress(&mut self, slot: usize, rx_seq: u16) {
        let base = (slot & 1) * 16;
        let cur_sup = ((self.0 >> (base + 12)) & 0x0F) as u32;
        let new_sup = (cur_sup + 1).min(15);
        let seq12 = (rx_seq as u32) & 0x0FFF;

        self.0 &= !(0xFFFF << base);
        self.0 |= ((new_sup << 12) | seq12) << base;
    }

    /// Decrements support when purging a solved message's packets; vacates slot at 0.
    #[inline]
    pub fn dec_support(&mut self, slot: usize) {
        let base = (slot & 1) * 16;
        let cur_sup = ((self.0 >> (base + 12)) & 0x0F) as u32;
        if cur_sup <= 1 {
            self.0 &= !(0xFFFF << base);
        } else {
            self.0 = (self.0 & !(0x0F << (base + 12))) | ((cur_sup - 1) << (base + 12));
        }
    }

    #[inline]
    pub fn clear_slot(&mut self, slot: usize) {
        let base = (slot & 1) * 16;
        self.0 &= !(0xFFFF << base);
    }
}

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

#[derive(Clone, Copy)]
struct MatrixRow {
    coeff: CoeffMask96,
    data: [u32; MAX_SYM_WORDS],
    src_pkt: u16,
    active: bool,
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

/// Outcome returned by a single pass of `DistillerWorkspace::distill_step`.
#[derive(Debug, PartialEq, Eq)]
pub enum DistillOutcome {
    /// Distilled and validated one complete message (`bundle_len` bytes written to `out_buf`),
    /// purged all matching symbols from `packets`, and returned `new_len`.
    /// Caller should immediately invoke `distill_step` again to check for additional messages.
    DistilledOne {
        new_len: usize,
        bytes_written: usize,
    },
    /// All reachable symbols were processed without completing a valid bundle.
    /// Caller should yield and await new incoming symbols (or expire on bundle TTL).
    NeedMoreSymbols,
    /// Invalid solver parameters passed by caller.
    InvalidParams,
}

/// Bounded-memory (`#[no_std]`, zero heap) Iterative Candidate-Block Distilling Solver (~21 KB).
///
/// Separates multiple concurrent messages colliding within the same `bundle_len` bucket
/// by discovering up to `MAX_CANDS = 2` candidate values per source block, cross-linking them
/// via degree >= 2 parity equations, spilling excess collisions into `later_pile`, and
/// purging validated bundles via GF(2) re-encoding.
pub struct DistillerWorkspace {
    /// Candidate block values (`MAX_K * MAX_CANDS * 56 B = 10,080 B`).
    cands: [[[u32; MAX_SYM_WORDS]; MAX_CANDS]; MAX_K],
    /// Packed 4-bit support + 12-bit progress sequence per block (`90 * 4 B = 360 B`).
    meta: [BlockCandMeta; MAX_K],
    /// Working reduction rows for multi-degree parity constraints (`128 * 72 B = 9,216 B`).
    rows: [MatrixRow; 128],
    row_count: usize,
    /// Active candidate slot selection stack during DFS message assembly (`90 B`).
    dfs_choice: [u8; MAX_K],
    /// Monotonic 12-bit wrapping packet sequence counter for stall-age tracking.
    rx_seq: u16,
}

impl Default for DistillerWorkspace {
    fn default() -> Self {
        Self {
            cands: [[[0; MAX_SYM_WORDS]; MAX_CANDS]; MAX_K],
            meta: [BlockCandMeta::default(); MAX_K],
            rows: [MatrixRow::default(); 128],
            row_count: 0,
            dfs_choice: [0; MAX_K],
            rx_seq: 0,
        }
    }
}

impl DistillerWorkspace {
    /// Resets all candidate slots and working rows before starting a fresh bucket pass.
    pub fn reset(&mut self) {
        self.meta = [BlockCandMeta::default(); MAX_K];
        self.row_count = 0;
        self.rx_seq = 0;
    }

    /// Runs iterative candidate-block distillation over `packets[..pkt_count]`.
    ///
    /// * Streams symbols through a fixed 2-candidate-per-block table, shunting overflow symbols
    ///   into `later_pile` and tracking `processed_count` vs `deferred_count`.
    /// * Uses degree >= 2 symbols to link candidate blocks across edges and prune inconsistent
    ///   pairings, updating each candidate's `progress_seq` and `support` count.
    /// * If `later_pile` backs up without solving (`deferred_count > 0`), evicts the most stalled /
    ///   lowest-support candidate slot in-place and continues streaming immediately.
    /// * Once a candidate chain passes `block_id mod 16` check nibbles and `verify_inner_crc`,
    ///   re-encodes the message to purge all matching packets from `packets[..pkt_count]` and
    ///   decrements support counts on remaining candidates.
    ///
    /// Note: Mathematicians and computer scientists will point out that "dependent errors"
    /// are technically "non-independent errors" (overlapping support in GF(2)), not causal
    /// burst noise. As engineers, we prioritize practical issues of colloquialism over
    /// theoretical issues of formalism.
    pub fn distill_step<F>(
        &mut self,
        packets: &mut [RawPacket],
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
        let sym_bytes = sym_words * 4;
        if !(1..=MAX_K).contains(&k)
            || !(1..=MAX_SYM_WORDS).contains(&sym_words)
            || pkt_count > packets.len()
            || pkt_count > MAX_POOL
            || bundle_len > k * sym_bytes
            || out_buf.len() < bundle_len
        {
            return DistillOutcome::InvalidParams;
        }

        if pkt_count == 0 {
            return DistillOutcome::NeedMoreSymbols;
        }

        self.reset();

        let mask_words = (k + 31) >> 5;
        let full_data_blocks = (bundle_len + sym_bytes - 1) / sym_bytes;

        // 1. Pre-seed deterministic 100%-padded trailing blocks (`full_data_blocks..k`)
        //    with maximum support (15) so they are never evicted.
        for block_id in full_data_blocks..k {
            let nib = (block_id & 0x0F) as u8;
            let pad_byte = (nib << 4) | nib;
            let pad_word = u32::from_le_bytes([pad_byte; 4]);
            for w in 0..sym_words {
                self.cands[block_id][0][w] = pad_word;
            }
            for _ in 0..15 {
                self.meta[block_id].record_progress(0, 0);
            }
        }

        // Build initial active queue containing all packets `0..pkt_count`
        let mut active_queue = BitMask192::empty();
        for idx in 0..pkt_count {
            active_queue.set(idx);
        }

        let mut stall_flushes = 0usize;
        const MAX_STALL_FLUSHES: usize = 4;

        loop {
            let mut later_pile = BitMask192::empty();
            let mut processed_count = 0usize;
            let mut deferred_count = 0usize;

            // 2. Stream packets from `active_queue` into candidate table & constraint rows
            for pkt_idx in 0..pkt_count {
                if !active_queue.test(pkt_idx) {
                    continue;
                }
                self.rx_seq = self.rx_seq.wrapping_add(1);

                let pkt = packets[pkt_idx];
                let deg = pkt.coeff.weight(mask_words);

                if deg == 0 {
                    processed_count += 1;
                    continue;
                }

                if deg == 1 {
                    let block_id = pkt.coeff.first_set(mask_words).unwrap();
                    match self.insert_or_reinforce_cand(
                        block_id,
                        &pkt.data[..sym_words],
                        sym_words,
                        full_data_blocks,
                    ) {
                        InsertResult::Accepted => {
                            processed_count += 1;
                            self.propagate_peeling(k, mask_words, sym_words, full_data_blocks);
                        }
                        InsertResult::SlotFull => {
                            later_pile.set(pkt_idx);
                            deferred_count += 1;
                        }
                    }
                } else {
                    // Degree >= 2: attempt immediate peeling against existing candidates first
                    if !self.ingest_multi_degree(
                        pkt_idx as u16,
                        &pkt,
                        k,
                        mask_words,
                        sym_words,
                        full_data_blocks,
                    ) {
                        later_pile.set(pkt_idx);
                        deferred_count += 1;
                    } else {
                        processed_count += 1;
                        self.propagate_peeling(k, mask_words, sym_words, full_data_blocks);
                    }
                }
            }

            // 3. Attempt to distill a complete, CRC-valid message from current candidates
            if self.all_blocks_have_candidate(k)
                && self.dfs_assemble_and_validate(
                    0,
                    k,
                    mask_words,
                    sym_words,
                    bundle_len,
                    out_buf,
                    &verify_inner_crc,
                )
            {
                // Valid message distilled into `out_buf[..bundle_len]`!
                // Re-encode `out_buf` to purge all matching packets from `packets[..pkt_count]`
                // and subtract their support counts from remaining candidates.
                let new_len = self
                    .purge_solved_message(packets, pkt_count, k, sym_words, bundle_len, out_buf);
                return DistillOutcome::DistilledOne {
                    new_len,
                    bytes_written: bundle_len,
                };
            }

            // 4. Termination vs. Incremental Stall Eviction
            if deferred_count == 0 || processed_count == 0 {
                // Exhausted every packet without solving: yield until new RF packets arrive
                return DistillOutcome::NeedMoreSymbols;
            }

            if stall_flushes >= MAX_STALL_FLUSHES {
                return DistillOutcome::NeedMoreSymbols;
            }

            // Pass stalled with `deferred_count > 0`: evict the most stalled / lowest-support
            // candidate slot in-place and immediately continue streaming from `later_pile`.
            if !self.evict_stalled_candidate(full_data_blocks) {
                return DistillOutcome::NeedMoreSymbols;
            }

            stall_flushes += 1;
            active_queue = later_pile;
        }
    }

    /// Inserts a candidate value for `block_id`, reinforces an existing matching candidate,
    /// or signals `SlotFull` if both candidate slots are occupied by distinct values.
    fn insert_or_reinforce_cand(
        &mut self,
        block_id: usize,
        val: &[u32],
        sym_words: usize,
        full_data_blocks: usize,
    ) -> InsertResult {
        // Check if value already exists in slot 0 or slot 1
        for slot in 0..MAX_CANDS {
            if self.meta[block_id].support(slot) > 0
                && self.cands[block_id][slot][..sym_words] == *val
            {
                if block_id < full_data_blocks {
                    self.meta[block_id].record_progress(slot, self.rx_seq);
                }
                return InsertResult::Accepted;
            }
        }

        // Find a vacant slot (`support == 0`)
        for slot in 0..MAX_CANDS {
            if self.meta[block_id].support(slot) == 0 {
                self.cands[block_id][slot][..sym_words].copy_from_slice(val);
                self.meta[block_id].record_progress(slot, self.rx_seq);
                return InsertResult::Accepted;
            }
        }

        InsertResult::SlotFull
    }

    /// Ingests a degree >= 2 packet: peels uniquely determined blocks, records cross-block
    /// parity rows, and reinforces candidates that satisfy XOR equations.
    fn ingest_multi_degree(
        &mut self,
        src_pkt: u16,
        pkt: &RawPacket,
        k: usize,
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
    ) -> bool {
        let mut coeff = pkt.coeff;
        let mut data = [0u32; MAX_SYM_WORDS];
        data[..sym_words].copy_from_slice(&pkt.data[..sym_words]);

        // Peel any blocks that currently have a single unambiguous candidate (`support > 0`
        // in one slot and `0` in the other)
        for bit in 0..k {
            if coeff.test(bit) {
                let s0 = self.meta[bit].support(0) > 0;
                let s1 = self.meta[bit].support(1) > 0;
                if s0 ^ s1 {
                    let slot = if s0 { 0 } else { 1 };
                    for w in 0..sym_words {
                        data[w] ^= self.cands[bit][slot][w];
                    }
                    coeff.clear(bit);
                    if bit < full_data_blocks {
                        self.meta[bit].record_progress(slot, self.rx_seq);
                    }
                }
            }
        }

        let rem_deg = coeff.weight(mask_words);
        if rem_deg == 0 {
            // Fully reduced to zero residual: valid parity confirmation
            return true;
        }
        if rem_deg == 1 {
            let target_bit = coeff.first_set(mask_words).unwrap();
            return matches!(
                self.insert_or_reinforce_cand(
                    target_bit,
                    &data[..sym_words],
                    sym_words,
                    full_data_blocks,
                ),
                InsertResult::Accepted
            );
        }

        // Check if this reduced equation links two blocks that each have 2 candidates:
        // if `Cand(b1, s1) ^ Cand(b2, s2) == data`, record structural pairing progress!
        if rem_deg == 2 {
            let b1 = coeff.first_set(mask_words).unwrap();
            let mut tmp_coeff = coeff;
            tmp_coeff.clear(b1);
            let b2 = tmp_coeff.first_set(mask_words).unwrap();

            for s1 in 0..MAX_CANDS {
                if self.meta[b1].support(s1) == 0 {
                    continue;
                }
                for s2 in 0..MAX_CANDS {
                    if self.meta[b2].support(s2) == 0 {
                        continue;
                    }
                    let matches = (0..sym_words)
                        .all(|w| (self.cands[b1][s1][w] ^ self.cands[b2][s2][w]) == data[w]);
                    if matches {
                        if b1 < full_data_blocks {
                            self.meta[b1].record_progress(s1, self.rx_seq);
                        }
                        if b2 < full_data_blocks {
                            self.meta[b2].record_progress(s2, self.rx_seq);
                        }
                    }
                }
            }
        }

        // Store remaining multi-degree parity row in scratch table (if space available)
        if self.row_count < self.rows.len() {
            let r = &mut self.rows[self.row_count];
            r.coeff = coeff;
            r.data[..sym_words].copy_from_slice(&data[..sym_words]);
            r.src_pkt = src_pkt;
            r.active = true;
            self.row_count += 1;
        }
        true
    }

    /// Cascades newly discovered single-candidate blocks through buffered multi-degree rows.
    fn propagate_peeling(
        &mut self,
        k: usize,
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
    ) {
        let mut progress = true;
        while progress {
            progress = false;
            for r_idx in 0..self.row_count {
                if !self.rows[r_idx].active {
                    continue;
                }
                for bit in 0..k {
                    if self.rows[r_idx].coeff.test(bit) {
                        let s0 = self.meta[bit].support(0) > 0;
                        let s1 = self.meta[bit].support(1) > 0;
                        if s0 ^ s1 {
                            let slot = if s0 { 0 } else { 1 };
                            for w in 0..sym_words {
                                self.rows[r_idx].data[w] ^= self.cands[bit][slot][w];
                            }
                            self.rows[r_idx].coeff.clear(bit);
                            progress = true;
                        }
                    }
                }

                let rem_deg = self.rows[r_idx].coeff.weight(mask_words);
                if rem_deg == 0 {
                    self.rows[r_idx].active = false;
                } else if rem_deg == 1 {
                    let target_bit = self.rows[r_idx].coeff.first_set(mask_words).unwrap();
                    let mut val = [0u32; MAX_SYM_WORDS];
                    val[..sym_words].copy_from_slice(&self.rows[r_idx].data[..sym_words]);
                    if matches!(
                        self.insert_or_reinforce_cand(
                            target_bit,
                            &val[..sym_words],
                            sym_words,
                            full_data_blocks,
                        ),
                        InsertResult::Accepted
                    ) {
                        self.rows[r_idx].active = false;
                        progress = true;
                    }
                }
            }
        }
    }

    #[inline]
    fn all_blocks_have_candidate(&self, k: usize) -> bool {
        (0..k).all(|b| self.meta[b].support(0) > 0 || self.meta[b].support(1) > 0)
    }

    /// Depth-first candidate assembly pruned by active multi-degree parity constraints,
    /// followed by `block_id mod 16` check-nibble verification and inner CRC-32 validation.
    #[allow(clippy::too_many_arguments)]
    fn dfs_assemble_and_validate<F>(
        &mut self,
        depth: usize,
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
        if depth == k {
            return verify_inner_crc(&out_buf[..bundle_len]);
        }

        let sym_bytes = sym_words * 4;
        let expected_nib = (depth & 0x0F) as u8;
        let expected_pad_byte = (expected_nib << 4) | expected_nib;

        for slot in 0..MAX_CANDS {
            if self.meta[depth].support(slot) == 0 {
                continue;
            }

            // Copy candidate bytes into `out_buf` & verify trailing `block_id mod 16` nibbles early
            let mut pad_ok = true;
            for w in 0..sym_words {
                let bytes = self.cands[depth][slot][w].to_le_bytes();
                for (sub, &byte) in bytes.iter().enumerate() {
                    let global_offset = depth * sym_bytes + w * 4 + sub;
                    if global_offset < bundle_len {
                        out_buf[global_offset] = byte;
                    } else if byte != expected_pad_byte {
                        pad_ok = false;
                        break;
                    }
                }
                if !pad_ok {
                    break;
                }
            }
            if !pad_ok {
                continue;
            }

            self.dfs_choice[depth] = slot as u8;

            // Prune immediately against any active parity row whose highest bit is `depth`
            if !self.check_prefix_constraints(depth, mask_words, sym_words) {
                continue;
            }

            if self.dfs_assemble_and_validate(
                depth + 1,
                k,
                mask_words,
                sym_words,
                bundle_len,
                out_buf,
                verify_inner_crc,
            ) {
                return true;
            }
        }

        false
    }

    /// Verifies all active parity equations whose non-zero coefficients lie entirely in `0..=depth`.
    fn check_prefix_constraints(&self, depth: usize, mask_words: usize, sym_words: usize) -> bool {
        for r_idx in 0..self.row_count {
            let row = &self.rows[r_idx];
            if !row.active || !row.coeff.test(depth) {
                continue;
            }
            // Ensure no bit > depth is set in this row
            let has_higher =
                ((depth + 1)..(mask_words * 32)).any(|b| b < MAX_K && row.coeff.test(b));
            if has_higher {
                continue;
            }

            for w in 0..sym_words {
                let mut acc = 0u32;
                for b in 0..=depth {
                    if row.coeff.test(b) {
                        let slot = self.dfs_choice[b] as usize;
                        acc ^= self.cands[b][slot][w];
                    }
                }
                if acc != row.data[w] {
                    return false;
                }
            }
        }
        true
    }

    /// Re-encodes the validated message in `out_buf[..bundle_len]` against all buffered packets:
    /// purges every matching packet (`swap_remove`) and decrements support counts on matching
    /// candidate slots so remaining candidates reflect only genuine unconsumed packets.
    #[allow(clippy::too_many_arguments)]
    fn purge_solved_message(
        &mut self,
        packets: &mut [RawPacket],
        pkt_count: usize,
        k: usize,
        sym_words: usize,
        bundle_len: usize,
        out_buf: &[u8],
    ) -> usize {
        let sym_bytes = sym_words * 4;

        // Reconstruct padded source words for `0..k`
        let mut solved_blocks = [[0u32; MAX_SYM_WORDS]; MAX_K];
        for block_id in 0..k {
            let expected_nib = (block_id & 0x0F) as u8;
            let expected_pad_byte = (expected_nib << 4) | expected_nib;
            for w in 0..sym_words {
                let mut bytes = [expected_pad_byte; 4];
                for sub in 0..4 {
                    let global_offset = block_id * sym_bytes + w * 4 + sub;
                    if global_offset < bundle_len {
                        bytes[sub] = out_buf[global_offset];
                    }
                }
                solved_blocks[block_id][w] = u32::from_le_bytes(bytes);
            }
        }

        // Scan `packets[..len]`, purging any packet explained by `solved_blocks`
        let mut len = pkt_count;
        let mut idx = 0;
        while idx < len {
            let pkt = packets[idx];
            let mut matches_solved = true;

            for w in 0..sym_words {
                let mut expected_word = 0u32;
                for b in 0..k {
                    if pkt.coeff.test(b) {
                        expected_word ^= solved_blocks[b][w];
                    }
                }
                if expected_word != pkt.data[w] {
                    matches_solved = false;
                    break;
                }
            }

            if matches_solved {
                // Subtract this purged packet's support from any matching candidate slot
                for b in 0..k {
                    if pkt.coeff.test(b) {
                        for slot in 0..MAX_CANDS {
                            if self.meta[b].support(slot) > 0
                                && self.cands[b][slot][..sym_words] == solved_blocks[b][..sym_words]
                            {
                                self.meta[b].dec_support(slot);
                            }
                        }
                    }
                }

                len -= 1;
                packets[idx] = packets[len];
            } else {
                idx += 1;
            }
        }

        len
    }

    /// Evicts the most stalled / lowest-support candidate slot across `0..full_data_blocks`
    /// so deferred packets in `later_pile` can make progress.
    fn evict_stalled_candidate(&mut self, full_data_blocks: usize) -> bool {
        let mut best_victim: Option<(usize, usize, u16, u8)> = None; // (block, slot, stall_age, support)

        for b in 0..full_data_blocks {
            // Only evict from blocks whose candidate slots are full (both slots occupied)
            if self.meta[b].support(0) == 0 || self.meta[b].support(1) == 0 {
                continue;
            }
            for slot in 0..MAX_CANDS {
                let sup = self.meta[b].support(slot);
                let age = self.meta[b].stall_age(slot, self.rx_seq);
                // Prefer candidates exceeding `STALL_AGE_LIMIT`, ranked by highest stall age,
                // then lowest support count.
                let is_better = match best_victim {
                    None => true,
                    Some((_, _, best_age, best_sup)) => {
                        let cur_stalled = age >= STALL_AGE_LIMIT;
                        let best_stalled = best_age >= STALL_AGE_LIMIT;
                        (cur_stalled, age, u8::MAX - sup)
                            > (best_stalled, best_age, u8::MAX - best_sup)
                    }
                };
                if is_better {
                    best_victim = Some((b, slot, age, sup));
                }
            }
        }

        if let Some((victim_b, victim_slot, _, _)) = best_victim {
            self.meta[victim_b].clear_slot(victim_slot);
            // Drop any active multi-degree rows referencing `victim_b` so they don't mis-pair
            for r_idx in 0..self.row_count {
                if self.rows[r_idx].active && self.rows[r_idx].coeff.test(victim_b) {
                    self.rows[r_idx].active = false;
                }
            }
            true
        } else {
            false
        }
    }
}

enum InsertResult {
    Accepted,
    SlotFull,
}
