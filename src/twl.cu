#include "twl.cuh"

#include "stats.cuh"

DEVICE bool TwlPropagator::tryInitUnitClause(std::size_t c, Lit L)
{
    m_threadView.twl.watched_pos[2 * c + 0] = 0;
    m_threadView.twl.watched_pos[2 * c + 1] = 0;

    LitVal val = valueOf(L);
    if (val == LitVal::F) {
        return false;
    }
    if (val == LitVal::U) {
        pushAssign(L, static_cast<int>(c));
    }
    return true;
}

DEVICE void TwlPropagator::initBinaryOrLargerClause(std::size_t c, ClauseView lits)
{
    Lit L0 = lits[0];
    Lit L1 = lits[1];

    m_threadView.twl.watched_pos[2 * c + 0] = 0;
    m_threadView.twl.watched_pos[2 * c + 1] = 1;

    watchAppendOrig(L0.idx(), static_cast<int>(c), L1);
    watchAppendOrig(L1.idx(), static_cast<int>(c), L0);
}

DEVICE BcpResult TwlPropagator::init()
{
    resetOrigWatchSizes();
    resetLearnedWatchSizes();

    m_threadView.cdcl.learned_offsets[0] = 0;

    for (std::size_t c = 0; c < m_formula.n_clauses; ++c) {
        ClauseView lits = m_formula.clauseLits(c);

        if (lits.empty()) {
            return BcpResult::CONFLICT;
        }

        if (lits.size() == 1) {
            if (!tryInitUnitClause(c, lits[0])) {
                return BcpResult::CONFLICT;
            }
            continue;
        }

        initBinaryOrLargerClause(c, lits);
    }

    return BcpResult::OK;
}

DEVICE auto TwlPropagator::identifyWatchedSlots(std::size_t c, Lit nL, bool is_learned) const -> WatchedSlots
{
    cu::span<const Lit> lits = clauseLits(c);

    std::size_t p0 = 0;
    std::size_t p1 = 0;

    if (is_learned) {
        p0 = 0;
        p1 = 1;
    }
    else {
        p0 = m_threadView.twl.watched_pos[2 * c + 0];
        p1 = m_threadView.twl.watched_pos[2 * c + 1];
    }

    Lit L0 = lits[p0];
    Lit L1 = lits[p1];

    if (L0 == nL) {
        return WatchedSlots{
            .falsifiedSlot = 0,
            .falsifiedPos = p0,
            .keepPos = p1,
            .keepLit = L1,
        };
    }

    return WatchedSlots{
        .falsifiedSlot = 1,
        .falsifiedPos = p1,
        .keepPos = p0,
        .keepLit = L0,
    };
}

DEVICE auto TwlPropagator::findReplacementLit(
    cu::span<const Lit> lits,
    std::size_t falsified_pos,
    std::size_t keep_pos
) const -> cu::optional<std::size_t>
{
    for (std::size_t k = 0; k < lits.size(); ++k) {
        if (k == falsified_pos || k == keep_pos) {
            continue;
        }
        if (valueOf(lits[k]) != LitVal::F) {
            return k;
        }
    }
    return cu::nullopt;
}

DEVICE void TwlPropagator::installMigratedWatcher(
    int clause_idx,
    Lit Lf,
    std::size_t found_pos,
    WatchedSlots const& slots
)
{
    std::size_t c = static_cast<std::size_t>(clause_idx);

    if (isLearnedClause(c)) {
        watchAppendLearned(Lf.idx(), clause_idx, slots.keepLit);
        permuteLearnedLits(learnedSliceIndex(c), slots.falsifiedSlot, found_pos);
    }
    else {
        watchAppendOrig(Lf.idx(), clause_idx, slots.keepLit);
        m_threadView.twl.watched_pos[2 * c + slots.falsifiedSlot] = found_pos;
    }
}

DEVICE auto TwlPropagator::resolveNoReplacement(Lit L_keep, int clause_idx) -> cu::optional<int>
{
    LitVal v_keep = valueOf(L_keep);
    if (v_keep == LitVal::U) {
        pushAssign(L_keep, clause_idx);
        return cu::nullopt;
    }
    return clause_idx;
}

DEVICE auto TwlPropagator::walkBucket(
    Lit nL,
    cu::span<Watcher> data,
    cu::span<std::uint32_t> sizes,
    cu::span<const std::uint32_t> offsets
) -> cu::optional<int>
{
    std::size_t nb = nL.idx();
    std::size_t base = offsets[nb];

    std::size_t i = 0;
    while (i < sizes[nb]) {
        Watcher w = data[base + i];

        if (valueOf(w.blocker_lit) == LitVal::T) {
            i += 1;
            continue;
        }

        std::size_t c = static_cast<std::size_t>(w.clause_idx);
        bool is_learned = isLearnedClause(c);
        cu::span<const Lit> lits = clauseLits(c);

        WatchedSlots slots = identifyWatchedSlots(c, nL, is_learned);

        if (valueOf(slots.keepLit) == LitVal::T) {
            data[base + i].blocker_lit = slots.keepLit;
            i += 1;
            continue;
        }

        auto found = findReplacementLit(lits, slots.falsifiedPos, slots.keepPos);

        if (found) {
            Lit Lf = lits[*found];

            if (is_learned && learnedDestBucketFull(Lf.idx())) {
                m_needsFlush = true;
                i += 1;
                continue;
            }

            std::size_t last = sizes[nb] - 1;
            data[base + i] = data[base + last];
            sizes[nb] = last;

            installMigratedWatcher(w.clause_idx, Lf, *found, slots);
            continue;
        }

        if (auto conflict = resolveNoReplacement(slots.keepLit, w.clause_idx)) {
            return conflict;
        }
        i += 1;
    }

    return cu::nullopt;
}

DEVICE auto TwlPropagator::propagate() -> cu::optional<int>
{
    StatTimer t{ m_threadView.stats.cycles_propagate.data() };
    while (m_propHead < m_trailSize) {
        Lit L = m_threadView.trail[m_propHead];
        m_propHead += 1;

        Lit nL = ~L;

        if (auto conflict = walkOriginalArena(nL)) {
            return conflict;
        }
        if (m_needsFlush) {
            return cu::nullopt;
        }

        if (auto conflict = walkLearnedArena(nL)) {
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
    std::size_t mlc = m_threadView.cdcl.learned_offsets.size() - 1;
    if (m_learnedCount >= mlc) {
        return true;
    }

    std::size_t cur_off = m_threadView.cdcl.learned_offsets[m_learnedCount];
    if (cur_off + learned.size() > m_threadView.cdcl.learned_lits.size()) {
        return true;
    }

    if (learned.size() >= 2) {
        if (learnedDestBucketFull(learned[0].idx()) || learnedDestBucketFull(learned[1].idx())) {
            return true;
        }
    }

    return false;
}

DEVICE void TwlPropagator::appendLearnedLits(std::size_t li, cu::span<const Lit> learned)
{
    std::size_t off = m_threadView.cdcl.learned_offsets[li];
    for (std::size_t i = 0; i < learned.size(); ++i) {
        m_threadView.cdcl.learned_lits[off + i] = learned[i];
    }
    m_threadView.cdcl.learned_offsets[li + 1] = off + learned.size();
}

DEVICE std::uint16_t TwlPropagator::computeLbd(cu::span<const Lit> learned) const
{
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
    return lbd;
}

DEVICE void TwlPropagator::addLearnedClause(cu::span<const Lit> learned)
{
    std::size_t li = m_learnedCount;
    int c = static_cast<int>(learnedClauseIndex(li));

    appendLearnedLits(li, learned);
    m_threadView.cdcl.learned_activity[li] = 0.0f;
    m_learnedCount += 1;
    m_threadView.stats.learned_added[0] += 1;

    if (learned.size() >= 2) {
        watchAppendLearned(learned[0].idx(), c, learned[1]);
        watchAppendLearned(learned[1].idx(), c, learned[0]);
    }

    pushAssign(learned[0], c);

    m_threadView.cdcl.learned_lbd[li] = computeLbd(learned);
}

DEVICE void TwlPropagator::evictNonGlue()
{
    m_threadView.stats.learned_evictions[0] += 1;
    std::size_t write = 0;
    std::size_t lit_write = 0;

    for (std::size_t read = 0; read < m_learnedCount; ++read) {
        if (m_threadView.cdcl.learned_lbd[read] > m_threadView.cfg.twl.glueLbdThreshold) {
            continue;
        }

        std::size_t old_begin = m_threadView.cdcl.learned_offsets[read];
        std::size_t old_end = m_threadView.cdcl.learned_offsets[read + 1];
        std::size_t len = old_end - old_begin;

        if (lit_write != old_begin) {
            for (std::size_t k = 0; k < len; ++k) {
                m_threadView.cdcl.learned_lits[lit_write + k] =
                    m_threadView.cdcl.learned_lits[old_begin + k];
            }
        }

        m_threadView.cdcl.learned_offsets[write] = lit_write;
        m_threadView.cdcl.learned_lbd[write] = m_threadView.cdcl.learned_lbd[read];
        m_threadView.cdcl.learned_activity[write] = m_threadView.cdcl.learned_activity[read];

        lit_write += len;
        write += 1;
    }
    m_threadView.cdcl.learned_offsets[write] = lit_write;
    m_learnedCount = write;

    resetLearnedWatchSizes();
    for (std::size_t li = 0; li < m_learnedCount; ++li) {
        std::size_t begin = m_threadView.cdcl.learned_offsets[li];
        std::size_t end = m_threadView.cdcl.learned_offsets[li + 1];
        if (end - begin >= 2) {
            Lit l0 = m_threadView.cdcl.learned_lits[begin];
            Lit l1 = m_threadView.cdcl.learned_lits[begin + 1];
            int c = static_cast<int>(learnedClauseIndex(li));
            watchAppendLearned(l0.idx(), c, l1);
            watchAppendLearned(l1.idx(), c, l0);
        }
    }
}

DEVICE void TwlPropagator::flushLearned()
{
    m_threadView.stats.learned_flushes[0] += 1;
    m_learnedCount = 0;
    resetLearnedWatchSizes();
    m_threadView.cdcl.learned_offsets[0] = 0;
}
