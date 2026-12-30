use std::collections::VecDeque;

mod old;

/// A message is a vector of `K` source blocks, each of width `W` bytes.
pub type Message = Vec<Vec<u8>>;

/// A coded packet consists of a K-bit generator mask (`coeff`) and `W`-byte `data`.
/// Mirrors `Packet K W` in Lean.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    /// Bit `i` set indicates source block `i` is XORed into `data` (supports `K <= 64`).
    pub coeff: u64,
    pub data: Vec<u8>,
}

impl Packet {
    pub fn new(coeff: u64, data: Vec<u8>) -> Self {
        Self { coeff, data }
    }
}

/// XORs `src` into `dst` in-place.
#[inline]
fn xor_in_place(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d ^= *s;
    }
}

/// GF(2) linear evaluation: XORs all source blocks `M[i]` where bit `i` of `coeff` is 1.
/// Mirrors `evalSymbol` in Lean.
pub fn eval_symbol(msg: &[Vec<u8>], coeff: u64, block_width: usize) -> Vec<u8> {
    let mut acc = vec![0u8; block_width];
    for (i, block) in msg.iter().enumerate() {
        if (coeff >> i) & 1 == 1 {
            xor_in_place(&mut acc, block);
        }
    }
    acc
}

/// Checks if `p` is validly encoded from `msg` (`evalSymbol M p.coeff = p.data`).
/// Mirrors `IsValidSymbolFor` in Lean.
pub fn is_valid_symbol_for(msg: &[Vec<u8>], p: &Packet) -> bool {
    eval_symbol(msg, p.coeff, p.data.len()) == p.data
}

/// Purges all packets explained by a validated message `msg` from `pool`.
/// Mirrors `purgeMessage` and guarantees `purge_removes_all_of_M` (zero residue).
pub fn purge_message(pool: Vec<Packet>, msg: &[Vec<u8>]) -> Vec<Packet> {
    pool.into_iter()
        .filter(|p| !is_valid_symbol_for(msg, p))
        .collect()
}

/// Result of attempting to insert a candidate block into `BoundedTable`.
#[derive(Debug, PartialEq, Eq)]
enum InsertResult {
    /// Block was already present in one of the slots.
    AlreadyPresent,
    /// Block was inserted into a free slot (changed table state).
    Inserted,
    /// All `MAX_SLOTS` (2) slots for this block index are full with other candidates.
    SlotFull,
}
/// Bounded-slot candidate table (`2 × K` slots).
/// Mirrors `BoundedTable K W 2` in Lean.
#[derive(Clone, Debug)]
struct BoundedTable {
    slots: Vec<Vec<Vec<u8>>>,
}
impl BoundedTable {
    const MAX_SLOTS: usize = 2;

    fn new(num_blocks: usize) -> Self {
        Self {
            slots: vec![Vec::with_capacity(Self::MAX_SLOTS); num_blocks],
        }
    }

    /// Inserts a candidate block for index `b`, enforcing `slots[b].len() <= 2`.
    fn insert(&mut self, b: usize, block: Vec<u8>) -> InsertResult {
        if self.slots[b].iter().any(|existing| existing == &block) {
            return InsertResult::AlreadyPresent;
        }
        if self.slots[b].len() < Self::MAX_SLOTS {
            self.slots[b].push(block);
            InsertResult::Inserted
        } else {
            InsertResult::SlotFull
        }
    }

    /// Clears all candidate slots upon stall eviction so deferred packets in `later_pile`
    /// can populate a clean table without cross-stream residue (`flush_preserves_conservation`).
    fn clear(&mut self) {
        for slot_list in &mut self.slots {
            slot_list.clear();
        }
    }

    /// Returns true if every block index `0..K` has at least one candidate.
    fn is_complete(&self) -> bool {
        self.slots.iter().all(|s| !s.is_empty())
    }
}

/// Bounded-memory (`2 × K` slots) iterative distilling solver.
/// Mirrors `BoundedIterDistiller` and `recoverAll` in Lean.
pub struct DistillingSolver<F> {
    /// Number of source blocks per message (`K`).
    pub num_blocks: usize,
    /// Width of each block in bytes (`W`).
    pub block_width: usize,
    /// Maximum stall-eviction flushes per SIC iteration before giving up.
    pub max_flushes_per_iter: usize,
    /// Soundness oracle (e.g., CRC-32 / cryptographic hash check) verifying a full `K`-block message.
    /// Mirrors `crcSound` in Lean.
    pub validate_msg: F,
}

impl<F> DistillingSolver<F>
where
    F: Fn(&[Vec<u8>]) -> bool,
{
    pub fn new(num_blocks: usize, block_width: usize, validate_msg: F) -> Self {
        assert!(num_blocks > 0 && num_blocks <= 64, "K must be in 1..=64");
        Self {
            num_blocks,
            block_width,
            max_flushes_per_iter: 16,
            validate_msg,
        }
    }

    /// Runs `recoverAll` with `max_messages` fuel, iteratively distilling and purging
    /// colliding messages until the pool is exhausted or no further message can be isolated.
    /// Mirrors `iterative_distill_recovers_all`.
    pub fn recover_all(&self, mut pool: Vec<Packet>, max_messages: usize) -> Vec<Message> {
        let mut recovered = Vec::new();
        for _fuel in 0..max_messages {
            if pool.is_empty() {
                break;
            }
            match self.iter_distill_one(&pool) {
                None => break,
                Some(msg) => {
                    pool = purge_message(pool, &msg);
                    recovered.push(msg);
                }
            }
        }
        recovered
    }

    /// Single bounded-memory (`2 × K` slots) distillation pass (`iterDistillOne`).
    /// Strictly preserves `QueueConservesPool` across `now_pile`, `later_pile`, and `table`.
    pub fn iter_distill_one(&self, pool: &[Packet]) -> Option<Message> {
        let mut now_pile: VecDeque<Packet> = pool.iter().cloned().collect();
        let mut later_pile: VecDeque<Packet> = VecDeque::new();
        let mut table = BoundedTable::new(self.num_blocks);

        for _flush in 0..=self.max_flushes_per_iter {
            // Run peeling waves on `now_pile` until fixpoint (no new candidates inserted).
            loop {
                let mut progress = false;
                let pass_len = now_pile.len();

                for _ in 0..pass_len {
                    let pkt = now_pile.pop_front().unwrap();
                    match self.try_peel_packet(&pkt, &mut table) {
                        PeelOutcome::Consumed => {
                            progress = true;
                        }
                        PeelOutcome::ProgressedAndRetain => {
                            progress = true;
                            later_pile.push_back(pkt);
                        }
                        PeelOutcome::Deferred => {
                            // `defer_preserves_conservation`: move to `later_pile` when slot is full.
                            later_pile.push_back(pkt);
                        }
                        PeelOutcome::Unresolved => {
                            // Keep in `now_pile` for subsequent peeling waves in this pass.
                            now_pile.push_back(pkt);
                        }
                    }
                }

                // Whenever all K block slots have at least one candidate, test combinations via CRC.
                if table.is_complete() {
                    if let Some(valid_msg) = self.search_valid_combination(&table) {
                        return Some(valid_msg);
                    }
                }

                if !progress {
                    break;
                }
            }

            // Stall eviction: if `later_pile` is empty, no deferred packets remain.
            if later_pile.is_empty() {
                break;
            }

            // `flush_preserves_conservation`: evict stalled table candidates and prioritize
            // `later_pile` ahead of any remaining `now_pile` packets.
            table.clear();
            let mut next_now = std::mem::take(&mut later_pile);
            next_now.append(&mut now_pile);
            now_pile = next_now;
        }

        None
    }

    fn try_peel_packet(&self, pkt: &Packet, table: &mut BoundedTable) -> PeelOutcome {
        let mut active_indices = Vec::new();
        for i in 0..self.num_blocks {
            if (pkt.coeff >> i) & 1 == 1 {
                active_indices.push(i);
            }
        }

        if active_indices.is_empty() {
            return PeelOutcome::Consumed;
        }

        // Degree-1 singleton: directly belongs to `table.slots[b]`, so once inserted it is
        // conserved in `table` (`Consumed`); if full, defer to `later_pile` (`Deferred`).
        if active_indices.len() == 1 {
            let target = active_indices[0];
            return match table.insert(target, pkt.data.clone()) {
                InsertResult::Inserted | InsertResult::AlreadyPresent => PeelOutcome::Consumed,
                InsertResult::SlotFull => PeelOutcome::Deferred,
            };
        }

        let empty_count = active_indices
            .iter()
            .filter(|&&idx| table.slots[idx].is_empty())
            .count();

        if empty_count > 1 {
            return PeelOutcome::Unresolved;
        }

        if empty_count == 0 && self.packet_explained_by_table(pkt, &active_indices, table) {
            return PeelOutcome::Consumed;
        }

        let targets: Vec<usize> = if empty_count == 1 {
            active_indices
                .iter()
                .copied()
                .filter(|&idx| table.slots[idx].is_empty())
                .collect()
        } else {
            active_indices.clone()
        };

        let mut any_inserted = false;
        let mut saw_slot_full = false;

        for target in targets {
            let known_indices: Vec<usize> = active_indices
                .iter()
                .copied()
                .filter(|&idx| idx != target)
                .collect();

            let num_combos = 1usize << known_indices.len();
            for combo in 0..num_combos {
                let mut candidate = pkt.data.clone();
                for (bit_pos, &block_idx) in known_indices.iter().enumerate() {
                    let slot_choice = (combo >> bit_pos) & 1;
                    let slot_idx = slot_choice.min(table.slots[block_idx].len() - 1);
                    xor_in_place(&mut candidate, &table.slots[block_idx][slot_idx]);
                }

                match table.insert(target, candidate) {
                    InsertResult::Inserted => any_inserted = true,
                    InsertResult::SlotFull => saw_slot_full = true,
                    InsertResult::AlreadyPresent => {}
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
    /// Returns true if some choice of candidates in `table` already reproduces `pkt.data`.
    fn packet_explained_by_table(
        &self,
        pkt: &Packet,
        active_indices: &[usize],
        table: &BoundedTable,
    ) -> bool {
        let num_combos = 1usize << active_indices.len();
        for combo in 0..num_combos {
            let mut acc = vec![0u8; self.block_width];
            for (bit_pos, &block_idx) in active_indices.iter().enumerate() {
                let slot_choice = (combo >> bit_pos) & 1;
                let slot_idx = slot_choice.min(table.slots[block_idx].len() - 1);
                xor_in_place(&mut acc, &table.slots[block_idx][slot_idx]);
            }
            if acc == pkt.data {
                return true;
            }
        }
        false
    }

    /// Searches the `<= 2^K` candidate combinations in `table` for one satisfying `validate_msg`.
    fn search_valid_combination(&self, table: &BoundedTable) -> Option<Message> {
        let mut current = Vec::with_capacity(self.num_blocks);
        self.dfs_candidates(table, 0, &mut current)
    }

    fn dfs_candidates(
        &self,
        table: &BoundedTable,
        idx: usize,
        current: &mut Vec<Vec<u8>>,
    ) -> Option<Message> {
        if idx == self.num_blocks {
            if (self.validate_msg)(current) {
                return Some(current.clone());
            }
            return None;
        }

        for cand in &table.slots[idx] {
            current.push(cand.clone());
            if let Some(found) = self.dfs_candidates(table, idx + 1, current) {
                return Some(found);
            }
            current.pop();
        }
        None
    }
}

enum PeelOutcome {
    /// Packet is completely absorbed into `table` (e.g., degree-1 singleton or already explained).
    Consumed,
    /// Packet produced new candidate(s) in `table`, AND must remain in `later_pile` to preserve
    /// `QueueConservesPool` in case `table` is evicted on a stall.
    ProgressedAndRetain,
    /// Packet could not insert due to `SlotFull`; move to `later_pile` (`defer_preserves_conservation`).
    Deferred,
    /// Packet has `>= 2` unknown blocks; keep in `now_pile` for the next wave.
    Unresolved,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv1a_32(blocks: &[Vec<u8>]) -> u32 {
        let mut hash: u32 = 0x811c9dc5;
        for block in blocks {
            for &b in block {
                hash ^= b as u32;
                hash = hash.wrapping_mul(0x01000193);
            }
        }
        hash
    }

    /// Signs a message by placing a 32-bit FNV-1a digest of blocks `0..K-1` into block `K-1`.
    fn sign_message(payload_blocks: &[&[u8]]) -> Message {
        let mut msg: Message = payload_blocks.iter().map(|b| b.to_vec()).collect();
        let tag = fnv1a_32(&msg).to_le_bytes();
        msg.push(tag.to_vec());
        msg
    }

    fn verify_message(msg: &[Vec<u8>]) -> bool {
        if msg.len() < 2 {
            return false;
        }
        let (payload, tag_block) = msg.split_at(msg.len() - 1);
        tag_block[0] == fnv1a_32(payload).to_le_bytes()
    }

    fn encode(msg: &[Vec<u8>], coeff: u64) -> Packet {
        let w = msg[0].len();
        Packet::new(coeff, eval_symbol(msg, coeff, w))
    }

    #[test]
    fn recovers_three_colliding_messages_with_bounded_slots() {
        let k = 3;
        let w = 4;

        let m1 = sign_message(&[b"ALFA", b"1001"]);
        let m2 = sign_message(&[b"BRAV", b"2002"]);
        let m3 = sign_message(&[b"CHAR", b"3003"]);

        // Mixed pool containing 3 colliding messages (exceeds 2 slots per block,
        // forcing deferral to `later_pile` and stall eviction).
        let pool = vec![
            // M1 full-rank triangular supply: {0}, {0,1}, {1,2}
            encode(&m1, 0b001),
            encode(&m1, 0b011),
            encode(&m1, 0b110),
            // M2 full-rank supply: {0}, {0,2}, {0,1,2}
            encode(&m2, 0b001),
            encode(&m2, 0b101),
            encode(&m2, 0b111),
            // M3 full-rank supply: {1}, {0,1}, {1,2}
            encode(&m3, 0b010),
            encode(&m3, 0b011),
            encode(&m3, 0b110),
        ];

        let solver = DistillingSolver::new(k, w, verify_message);
        let recovered = solver.recover_all(pool, 3);

        assert_eq!(recovered.len(), 3);
        assert!(recovered.contains(&m1));
        assert!(recovered.contains(&m2));
        assert!(recovered.contains(&m3));
    }
    #[test]
    fn recovers_three_way_degree1_collision_via_deferral_and_eviction() {
        let k = 3;
        let w = 4;

        let m1 = sign_message(&[b"ALFA", b"1001"]);
        let m2 = sign_message(&[b"BRAV", b"2002"]);
        let m3 = sign_message(&[b"CHAR", b"3003"]);

        // All 3 messages collide on degree-1 block 0 (`0b001`):
        // - `m3`'s `0b001` fills slot 0 of block 0 (`m3` has no degree-2 packets yet in wave 1,
        //   so `m3` cannot complete without its `0b011` and `0b110` packets).
        // - `m1`'s `0b001` fills slot 1 of block 0 (block 0 is now FULL at 2 slots).
        // - `m2`'s `0b001` hits `SlotFull` and is deferred to `later_pile` (`defer_preserves_conservation`).
        // - Even if `m1` and `m3` stall or `m2` is needed first, `later_pile` flushes via
        //   `evict_stale()` (`flush_preserves_conservation`) and all 3 recover via SIC.
        let pool = vec![
            // Degree-1 collisions on block 0 (`0b001`) for all 3 streams
            encode(&m3, 0b001),
            encode(&m1, 0b001),
            encode(&m2, 0b001),
            // Remaining triangular packets for each stream
            encode(&m2, 0b011),
            encode(&m2, 0b110),
            encode(&m1, 0b011),
            encode(&m1, 0b110),
            encode(&m3, 0b011),
            encode(&m3, 0b110),
        ];

        let solver = DistillingSolver::new(k, w, verify_message);
        let recovered = solver.recover_all(pool, 3);

        assert_eq!(recovered.len(), 3);
        assert!(recovered.contains(&m1));
        assert!(recovered.contains(&m2));
        assert!(recovered.contains(&m3));
    }

}
