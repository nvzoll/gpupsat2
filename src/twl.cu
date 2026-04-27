#include "twl.cuh"

namespace cu = cuda::std;

DEVICE BcpResult TwlPropagator::init()
{
    for (auto& s : m_threadView.twl.watch_size) {
        s = 0;
    }

    for (auto& s : m_threadView.twl.learned_watch_size) {
        s = 0;
    }

    m_threadView.cdcl.learned_offsets[0] = 0;

    for (std::size_t c = 0; c < m_formula.n_clauses; ++c) {
        ClauseView lits = m_formula.clauseLits(c);

        if (lits.empty()) {
            return BcpResult::CONFLICT;
        }

        if (lits.size() == 1) {
            Lit L = lits[0];

            // Sentinel slots; this clause has no watcher entry, so they're never read.
            m_threadView.twl.watched_pos[2 * c + 0] = 0;
            m_threadView.twl.watched_pos[2 * c + 1] = 0;

            LitVal val = valueOf(L);
            if (val == LitVal::F) {
                return BcpResult::CONFLICT;
            }
            if (val == LitVal::U) {
                pushAssign(L, static_cast<int>(c));
            }
            continue;
        }

        Lit L0 = lits[0];
        Lit L1 = lits[1];

        m_threadView.twl.watched_pos[2 * c + 0] = 0;
        m_threadView.twl.watched_pos[2 * c + 1] = 1;

        watchAppendOrig(L0.idx(), static_cast<int>(c), L1);
        watchAppendOrig(L1.idx(), static_cast<int>(c), L0);
    }

    return BcpResult::OK;
}

DEVICE auto TwlPropagator::walkBucket(
    Lit nL,
    cu::span<Watcher> data,
    cu::span<std::size_t> sizes,
    cu::span<const std::size_t> offsets
) -> cu::optional<int>
{
    std::size_t nb = nL.idx();
    std::size_t base = offsets[nb];

    std::size_t i = 0;
    while (i < sizes[nb]) {
        Watcher w = data[base + i];

        // Blocker fast-path: blocker already true → clause sat, leave watch.
        if (valueOf(w.blocker_lit) == LitVal::T) {
            i += 1;
            continue;
        }

        std::size_t c = static_cast<std::size_t>(w.clause_idx);
        bool is_learned = c >= m_formula.n_clauses;
        std::size_t li = is_learned ? (c - m_formula.n_clauses) : 0;

        cu::span<const Lit> lits = clauseLits(c);
        std::size_t len = lits.size();

        std::size_t p0, p1;
        if (is_learned) {
            // Learned clauses keep their watched lits at slice positions 0 and 1
            // by invariant — no watched_pos table for them.
            p0 = 0;
            p1 = 1;
        }
        else {
            p0 = m_threadView.twl.watched_pos[2 * c + 0];
            p1 = m_threadView.twl.watched_pos[2 * c + 1];
        }

        Lit L0 = lits[p0];
        Lit L1 = lits[p1];

        // Identify which slot held ~L. Track BOTH the slot index (for writing back
        // to watched_pos / for in-place permutation) and the slice positions (for
        // the skip-mask in the search).
        std::size_t falsified_slot = 0;
        std::size_t falsified_pos = 0;
        std::size_t keep_pos = 0;

        Lit L_keep{ 0 };

        if (L0 == nL) {
            falsified_slot = 0;
            falsified_pos = p0;
            keep_pos = p1;
            L_keep = L1;
        }
        else {
            falsified_slot = 1;
            falsified_pos = p1;
            keep_pos = p0;
            L_keep = L0;
        }

        // Kept watch already true → clause sat; refresh blocker, leave watch in place.
        if (valueOf(L_keep) == LitVal::T) {
            data[base + i].blocker_lit = L_keep;
            i += 1;
            continue;
        }

        // Search for a non-false lit at a position other than the two watched ones.
        std::size_t found = 0;
        bool is_found = false;

        for (std::size_t k = 0; k < len; ++k) {
            if (k == falsified_pos || k == keep_pos) {
                continue;
            }

            Lit Lk = lits[k];
            if (valueOf(Lk) != LitVal::F) {
                found = k;
                is_found = true;
                break;
            }
        }

        if (is_found) {
            Lit Lf = lits[found];

            // For learned clauses, the destination bucket may be full (per-bucket
            // capacity is a pad on top of original-occurrence counts; learned
            // clauses can spike a bucket if many learned clauses involve the same
            // lit). Detect overflow and signal restart-and-flush; leave this
            // watcher in place so state stays consistent for the flush path.
            if (is_learned && m_threadView.twl.learned_watch_size[Lf.idx()] >= learnedBucketCap(Lf.idx())) {
                m_needsFlush = true;
                i += 1;
                continue;
            }

            // Swap-and-pop out of bucket nb.
            std::size_t last = sizes[nb] - 1;
            data[base + i] = data[base + last];
            sizes[nb] = last;

            // Move the watch into Lf's bucket within the same arena.
            if (is_learned) {
                watchAppendLearned(Lf.idx(), w.clause_idx, L_keep);
                // Permute learned_lits in place so the new watch sits at slot
                // `falsified_slot` (0 or 1). The old falsified lit moves to position
                // `found` — we don't need to track its position elsewhere.
                std::size_t off = m_threadView.cdcl.learned_offsets[li];
                Lit* mut = m_threadView.cdcl.learned_lits.data() + off;
                Lit tmp = mut[falsified_slot];
                mut[falsified_slot] = mut[found];
                mut[found] = tmp;
            }
            else {
                watchAppendOrig(Lf.idx(), w.clause_idx, L_keep);
                m_threadView.twl.watched_pos[2 * c + falsified_slot] = found;
            }
            // Do not advance i: a new entry now occupies position i (from swap).
            continue;
        }

        // No replacement found: propagate the kept watch, or conflict.
        LitVal v_keep = valueOf(L_keep);
        if (v_keep == LitVal::U) {
            pushAssign(L_keep, w.clause_idx);
            i += 1;
            continue;
        }

        // L_keep is FALSE → clause empty under current assignment.
        return static_cast<int>(c);
    }

    return cu::nullopt;
}

DEVICE auto TwlPropagator::propagate() -> cu::optional<int>
{
    while (m_propHead < m_trailSize) {
        Lit L = m_threadView.trail[m_propHead];
        m_propHead += 1;

        // L is now true → ~L is now false. Walk both arenas' buckets for ~L.
        Lit nL = ~L;

        if (auto conflict = walkBucket(
            nL,
            m_threadView.twl.watch_data,
            m_threadView.twl.watch_size,
            m_threadView.twl.watch_offset)) {
            return conflict;
        }

        if (m_needsFlush) {
            return cu::nullopt;
        }

        if (auto conflict = walkBucket(
            nL,
            m_threadView.twl.learned_watch_data,
            m_threadView.twl.learned_watch_size,
            m_threadView.twl.learned_watch_offset)) {
            return conflict;
        }

        if (m_needsFlush) {
            return cu::nullopt;
        }
    }

    return cu::nullopt;
}

DEVICE bool TwlPropagator::wouldOverflow(cu::span<const Lit> learned) const
{
    // Clause-count cap (mlc).
    std::size_t mlc = m_threadView.cdcl.learned_offsets.size() - 1;
    if (m_learnedCount >= mlc) {
        return true;
    }

    // Lit-count cap (mll).
    std::size_t cur_off = m_threadView.cdcl.learned_offsets[m_learnedCount];
    if (cur_off + learned.size() > m_threadView.cdcl.learned_lits.size()) {
        return true;
    }

    // Per-bucket cap for the two watched lits.
    if (learned.size() >= 2) {
        std::size_t b0 = learned[0].idx();
        std::size_t b1 = learned[1].idx();
        
        if (m_threadView.twl.learned_watch_size[b0] >= learnedBucketCap(b0) 
            || m_threadView.twl.learned_watch_size[b1] >= learnedBucketCap(b1)) {
            return true;
        }
    }

    return false;
}

DEVICE void TwlPropagator::addLearnedClause(cu::span<const Lit> learned)
{
    std::size_t li = m_learnedCount;
    int c = static_cast<int>(m_formula.n_clauses + li);

    // Append lits into the learned arena.
    std::size_t off = m_threadView.cdcl.learned_offsets[li];
    for (std::size_t i = 0; i < learned.size(); ++i) {
        m_threadView.cdcl.learned_lits[off + i] = learned[i];
    }

    m_threadView.cdcl.learned_offsets[li + 1] = off + learned.size();
    m_threadView.cdcl.learned_activity[li] = 0.0f;
    m_learnedCount += 1;

    if (learned.size() >= 2) {
        watchAppendLearned(learned[0].idx(), c, learned[1]);
        watchAppendLearned(learned[1].idx(), c, learned[0]);
    }

    // Push the asserting lit with reason = c
    pushAssign(learned[0], c);

    // LBD = number of distinct levels among learned lits
    std::uint16_t lbd = 0;
    for (std::size_t i = 0; i < learned.size(); ++i) {
        int lvl = m_threadView.cdcl.level[learned[i].var()];

        bool first = true;
        for (std::size_t j = 0; j < i; ++j) {
            if (m_threadView.cdcl.level[learned[j].var()] == lvl) {
                first = false;
                break;
            }
        }

        if (first) {
            lbd += 1;
        }
    }

    m_threadView.cdcl.learned_lbd[li] = lbd;
}

DEVICE void TwlPropagator::flushLearned()
{
    m_learnedCount = 0;
    for (auto& s : m_threadView.twl.learned_watch_size) {
        s = 0;
    }

    m_threadView.cdcl.learned_offsets[0] = 0;
}
