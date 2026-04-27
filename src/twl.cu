#include "twl.cuh"

__device__ BcpResult TwlPropagator::init()
{
    for (auto& s : m_threadView.watch_size) {
        s = 0;
    }

    for (std::size_t c = 0; c < m_formula.n_clauses; ++c) {
        std::size_t begin = m_formula.clause_offsets[c];
        std::size_t end = m_formula.clause_offsets[c + 1];
        std::size_t len = end - begin;

        if (len == 0) {
            return BcpResult::CONFLICT;
        }
        
        if (len == 1) {
            int L = m_formula.literals[begin];
            // Sentinel slots; this clause has no watcher entry, so they're never read.
            m_threadView.watched_pos[2 * c + 0] = 0;
            m_threadView.watched_pos[2 * c + 1] = 0;
            LitVal val = valueOf(L);
            if (val == LitVal::F) {
                return BcpResult::CONFLICT;
            }
            if (val == LitVal::U) {
                pushAssign(L);
            }
            continue;
        }

        int L0 = m_formula.literals[begin + 0];
        int L1 = m_formula.literals[begin + 1];
        
        m_threadView.watched_pos[2 * c + 0] = 0;
        m_threadView.watched_pos[2 * c + 1] = 1;
        
        watchAppend(lit_idx(L0), static_cast<int>(c), L1);
        watchAppend(lit_idx(L1), static_cast<int>(c), L0);
    }
    
    return BcpResult::OK;
}

__device__ BcpResult TwlPropagator::propagate()
{
    while (m_propHead < m_trailSize) {
        int L = m_threadView.trail[m_propHead];
        m_propHead += 1;
        // L is now true → ~L is now false. Walk bucket of ~L.
        std::size_t nb = lit_idx(L) ^ std::size_t{1};
        std::size_t base = m_threadView.watch_offset[nb];

        std::size_t i = 0;
        while (i < m_threadView.watch_size[nb]) {
            Watcher w = m_threadView.watch_data[base + i];

            // Blocker fast-path: blocker already true → clause sat, leave watch.
            if (valueOf(w.blocker_lit) == LitVal::T) {
                i += 1;
                continue;
            }

            std::size_t c = w.clause_idx;
            std::size_t p0 = m_threadView.watched_pos[2 * c + 0];
            std::size_t p1 = m_threadView.watched_pos[2 * c + 1];
            std::size_t begin = m_formula.clause_offsets[c];
            std::size_t end = m_formula.clause_offsets[c + 1];
            std::size_t len = end - begin;

            int L0 = m_formula.literals[begin + p0];
            int L1 = m_formula.literals[begin + p1];

            // Identify which slot held ~L. Track BOTH the slot index (for writing back
            // to watched_pos) and the slice positions (for the skip-mask in the search).
            std::size_t falsified_slot = 0;
            std::size_t falsified_pos = 0;
            std::size_t keep_pos = 0;
            
            int L_keep = 0;
            
            if (L0 == -L) {
                falsified_slot = 0; 
                falsified_pos = p0; 
                keep_pos = p1; 
                L_keep = L1;
            } else {
                falsified_slot = 1; 
                falsified_pos = p1; 
                keep_pos = p0; 
                L_keep = L0;
            }

            // Kept watch already true → clause sat; refresh blocker, leave watch in place.
            if (valueOf(L_keep) == LitVal::T) {
                m_threadView.watch_data[base + i].blocker_lit = L_keep;
                i += 1;
                continue;
            }

            // Search for a non-false lit at a position other than the two watched ones.
            std::size_t found = 0;
            bool did_find = false;
            
            for (std::size_t k = 0; k < len; k += 1) {
                if (k == falsified_pos || k == keep_pos) {
                    continue;
                }
                
                int Lk = m_formula.literals[begin + k];
                if (valueOf(Lk) != LitVal::F) {
                    found = k;
                    did_find = true;
                    break;
                }
            }

            if (did_find) {
                int Lf = m_formula.literals[begin + found];
                // Swap-and-pop out of bucket nb.
                std::size_t last = m_threadView.watch_size[nb] - 1;
                m_threadView.watch_data[base + i] = m_threadView.watch_data[base + last];
                m_threadView.watch_size[nb] = last;
                // Append into Lf's bucket; blocker = the kept watch (a non-false lit).
                watchAppend(lit_idx(Lf), w.clause_idx, L_keep);
                // Update the falsified slot's slice position.
                m_threadView.watched_pos[2 * c + falsified_slot] = found;
                // Do not advance i: a new entry now occupies position i (from swap).
                continue;
            }

            // No replacement found: propagate the kept watch, or conflict.
            LitVal v_keep = valueOf(L_keep);
            if (v_keep == LitVal::U) {
                pushAssign(L_keep);
                i += 1;
                continue;
            }
            // L_keep is FALSE → clause empty under current assignment.
            return BcpResult::CONFLICT;
        }
    }
    return BcpResult::OK;
}
