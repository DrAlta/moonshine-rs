Moonshine

Moonshine is a stateless, fountain-coded broadcast and multi-repeater combining transport protocol engineered for uncoordinated, collision-prone wireless meshes (#[no_std], zero-heap, 32-bit word-aligned for Cortex-M33 and RISC-V targets).
By pairing deterministic virtual padding with a two-stage algebraic decoder—Stage 1 generalized GF(2) syndrome bit-flip repair and Stage 2 Capture + Successive Interference Cancellation (SIC)—Moonshine recovers colliding transmissions, repairs RF payload bit errors in place, and fuses partial bursts from multiple repeaters without handshakes, ACKs, or routing tables.

Key Features

• Stateless & Uncoordinated: Transmitters broadcast coded packets tagged only with a 12-bit packet nonce (pork) and a random 32-bit stream_id. Receivers derive the exact GF(2) generator mask locally without sending bitmasks over the air.
• Collision Resolution via Capture + SIC: Resolves overlapping broadcasts of the same length from multiple senders or repeaters by isolating cohorts (stream_id / tx_node_id), solving via bounded-slot peeling or incremental GF(2) echelon elimination, and algebraically stripping decoded packets from the shared pool.
• In-Place RF Bit-Flip Repair: Stage 1 detects N-packet nullspace cycles (coeff_1 ⊕ ... ⊕ coeff_n == 0) to mark clean frames and isolate/correct corrupted payload bits within a transmitter's cohort before algebraic solving.
• Multi-Repeater Cooperative Combining: Multiple repeaters relaying the same origin bundle (stream_id) automatically generate linearly independent equations via node-salted coprime strides, allowing receivers to fuse partial receptions across hops.
• Mathematically Verified Core: Backed by a standalone, sorry-free Lean 4 formalization proving candidate completeness, re-encode purge exactness, even-parity CRC collision immunity, bounded-table search complexity, and overdetermined parity false-decode bounds.

Wire Format (16-Byte Register-Aligned Header)

Every Moonshine frame begins with a fixed 16-byte (4 × u32) little-endian header so the symbol payload immediately following is 32-bit aligned for zero-copy u32 XOR operations:

Word	Bits	Field	Description
Word 0
	31..0	tx_node_id (low)	Hop-local transmitter/repeater identifier (low 32 bits)
Word 1
	31..0	tx_node_id (high)	Hop-local transmitter/repeater identifier (high 32 bits)
Word 2
	31..0	stream_id	Random 32-bit origin bundle tag preserved across repeaters
Word 3
	11..0	bundle_len - 1	Original payload length minus 1 (0..=4095 → 1..=4096 bytes)
Word 3
	23..12	pork	12-bit deterministic equation index / nonce (0..=4095)
Word 3
	30..24	header_crc7	CRC-7 (x^7 + x^3 + 1) over all 121 header bits
Word 3
	31	flags	Reserved control bit (0 for standard data frames)
Payload
	sym_bytes	symbol_data	GF(2) XOR combination of source blocks + anchor block

Wire Format (16-Byte Register-Aligned Header)Export to Sheets

Two-Tier Block Sizing & Deterministic Padding

Before encoding, a 4-byte inner CRC-32 is appended to the payload (encoded_len = bundle_len + 4). The bundle is mapped into one of two fixed block counts (K):
• Tier A (1..=1360 B payload): K = 32 blocks, symbol width 4..=44 bytes (4-byte aligned).
• Tier B (1361..=4096 B payload): K = 96 blocks, symbol width 16..=44 bytes (4-byte aligned).
Let \(N = \text{full\_data\_blocks} = \lceil \text{encoded\_len} / \text{sym\_bytes} \rceil\) (with crc_block = N - 1 and anchor_bit = K - 1). Any trailing blocks N..K are virtually padded with the deterministic byte pattern block_id as u8, turning anchor_bit into a known constant that every packet carries and every receiver immediately strips.

Generator Mask Phases (derive_generator_mask)

Given salted_id = tx_node_id ^ (stream_id as u64).rotate_left(17) and p = pork & 0x0FFF, every packet's generator mask is deterministically derived across five phases:
1. Phase 0 (p == 0) — Global Parity Bookend:
XORs all active data blocks 0..N plus anchor_bit. Provides an end-to-end linear parity check across the entire bundle.
2. Phase 1a (p == 1) — Explicit CRC-32 Hub Seed:
XORs {crc_block, anchor_bit}. After stripping anchor_bit, this yields an immediate degree-1 singleton M[crc_block].
3. Phase 1b (2 <= p <= N + 1) — Anchored Systematic Singletons:
XORs {p - 2, anchor_bit} for block b = p - 2 (0..N). Provides O(1) linear peeling seeds without invoking Gaussian elimination.
4. Phase 2 (N + 2 <= p <= 2N + 1) — Primary Degree-2 Hamiltonian Cycle:
Walks a node- and stream-salted coprime-strided Hamiltonian cycle {prev_block, curr_block, anchor_bit} across all 0..=crc_block.
5. Phase 3 (2N + 2 <= p <= 3N + 1) — Degree-3 Sliding-Window Cycle (lap = 0):
Walks an independent coprime-strided 3-block sliding window {b0, b1, b2, anchor_bit} across 0..N, breaking even-cycle nullspace dependencies (rank N - 1 → rank N).
6. Phase 4 (p >= 3N + 2) — Infinite Alternating Degree-2 / Degree-3 Multi-Lap Tail:
Alternates on every step ((tail_idx & 1) == 0 → degree-2 cycle, 1 → degree-3 window), re-salting the coprime stride and offset on every new lap (lap >= 1) so equations remain linearly independent indefinitely.

Broadcast Sequence Requirements for Guaranteed Decodability

To ensure receivers can reliably reconstruct a bundle of N = full_data_blocks active blocks (even under packet loss, collisions, and multi-hop relaying), a broadcast sequence must satisfy the following structural requirements:

1. Minimum Rank & Overdetermined Surplus (>= N + 2 Unique Packets)

• Full Column Coverage (union_mask): Every active data block 0..N must appear in at least one received packet's generator mask (covers_all_data_blocks(N)).
• Full GF(2) Linear Rank (rank == N): The received equations (after stripping anchor_bit) must span an N-dimensional GF(2) basis over 0..N.
• Overdetermined Pre-CRC Gate (>= N + 2 packets): Stage 2 distillation triggers once at least N + 2 packets arrive in a length bucket. Including at least R ≥ 1–2 redundant parity packets beyond rank N ensures overdetermined parity filtering rejects forged superpositions before inner CRC-32 verification.

2. Breaking the Even-Cycle Nullspace

• A closed degree-2 Hamiltonian cycle (Phase 2 alone) has GF(2) rank N - 1 because the XOR sum of all N edges equals zero.
• Therefore, a decodable broadcast must include at least one odd-weight equation over 0..N—such as pork == 1 ({crc_block, anchor_bit}), any Phase 1b singleton (2..=N + 1), or Phase 3/4 degree-3 sliding-window equations (2N + 2..).

3. Never Reuse pork Nonces Within the Same (tx_node_id, stream_id)

• Emitting two distinct packets with identical (tx_node_id, stream_id, pork) produces duplicate GF(2) rows (contributing zero new rank) and signals a multiplexed collision to Stage 1's cycle detector.
• Always step pork via a duplicate-free affine bijection (such as gen_long_pork_seg or gen_short_pork_seg) or monotonically across phases.

4. Recommended Transmitter Schedules


A. Origin Broadcaster Schedule (gen_long_pork_seg, Default 3-Try Budget = 3N Packets)

1. Generate a fresh random stream_id: u32 (stream_id != 0) per bundle so receivers isolate the bundle into a zero-cross-term cohort.
2. Optional Opening Bookend (t = 0): Transmit pork = 0 (global parity check) to enable instant cross-block validation.
3. Stream gen_long_pork_seg(tx_node_id, stream_id, t, N) for t = 0 .. 3 * N:
	• Interleaves pork == 1 plus even/odd anchored singletons (Lane 0), degree-2 Hamiltonian cycle links (Lane 1), and degree-3 sliding-window links (Lane 2) in a 1 : 1 : 1 ratio across the front ~2.5N window, followed by ~0.5N Phase 4 multi-lap equations.
	• Survives up to ~66% packet loss without feedback while enabling O(1) linear peeling on the receiver.

B. Cooperative Repeater Schedule (gen_short_pork_seg)

1. Preserve the origin's stream_id and bundle_len, substituting the repeater's own tx_node_id.
2. Stream gen_short_pork_seg(repeater_id, stream_id, t, N) for t = 0 .. 2 * N:
	• Bijectively mixes pure degree-2 and degree-3 Hamiltonian equations without singletons or pork == 0.
	• Every relayed frame covers 2–3 data blocks simultaneously, maximizing new linear rank per packet when receivers combine partial bursts across multiple repeaters.