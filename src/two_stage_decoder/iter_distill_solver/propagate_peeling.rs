use crate::two_stage_decoder::{
    BitMask192, CoeffMask96, MAX_K, MAX_SYM_WORDS, RawPacket,
    iter_distill_solver::{InsertResult, MAX_CANDS},
};

impl super::DistillerWorkspace {
    /// Strictly monotonic N-degree fountain peeler and reduced-row GF(2) canceller
    /// operating zero-copy over `packets[..pkt_count]` and `self.active_cands`.
    pub fn propagate_peeling(
        &mut self,
        packets: &[RawPacket],
        mask_words: usize,
        sym_words: usize,
        full_data_blocks: usize,
        later_pile: &mut BitMask192,
        deferred_count: &mut usize,
    ) {
        let mut progress = true;
        while progress {
            progress = false;

            let cur_rows = self.row_count;
            let mut rem_coeff = [CoeffMask96::empty(); 128];
            let mut rem_data = [[0u32; MAX_SYM_WORDS]; 128];
            let mut rem_weight = [0usize; 128];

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
                            let _ = self.insert_or_reinforce_derived(
                                target,
                                &rd[..sym_words],
                                packets,
                                sym_words,
                                full_data_blocks,
                            );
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
                            let _ = self.insert_or_reinforce_derived(
                                target,
                                &derived[..sym_words],
                                packets,
                                sym_words,
                                full_data_blocks,
                            );
                            progress = true;
                            break 'pairwise;
                        }
                    }
                }
            }

            if progress {
                continue;
            }


            // Step 2: Full GF(2) Gaussian Echelon Reduction on temporary `rem_coeff[0..cur_rows]`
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
                            let _ = self.insert_or_reinforce_derived(
                                target,
                                &derived[..sym_words],
                                packets,
                                sym_words,
                                full_data_blocks,
                            );
                            progress = true;
                        }
                    }
                }
            }

            if progress {
                continue;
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
