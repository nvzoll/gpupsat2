#pragma once

#include <cuda/std/optional>
#include <cuda/std/span>

#include "solver.cuh"

constexpr const float VSIDS_MULT = 1e-30f;
constexpr const float VSIDS_THRESHOLD = 1e30f;

constexpr const std::uint16_t GLUE_LBD_THRESHOLD = 2;

// Two-watched-literals propagator. Owns the watcher arenas; shares assign and trail
// (and the trail_size / prop_head / dl ints) with the surrounding solver via references.
class TwlPropagator {
public:
    DEVICE
        TwlPropagator(
            FlatFormulaView f,
            ThreadView const& v,
            std::size_t& trail_size,
            std::size_t& prop_head,
            std::size_t& dl,
            std::size_t& learned_count,
            float& var_inc,
            bool& needs_flush
        ) : m_formula{ f }
        , m_threadView{ v }
        , m_trailSize{ trail_size }
        , m_propHead{ prop_head }
        , m_decisionLevel{ dl }
        , m_learnedCount{ learned_count }
        , m_varInc{ var_inc }
        , m_needsFlush{ needs_flush }
    {
    }

    // Build watcher state from the formula. Pushes any level-0 unit-clause literal
    // onto the trail. CONFLICT on empty clause or contradicting units.
    DEVICE BcpResult init();

    // Walk the trail from m_propHead to m_trailSize, propagating each newly-true
    // literal. Returns the conflicting clause idx on conflict, nullopt on OK.
    DEVICE auto propagate() -> cu::optional<int>;

    // Push a literal onto the trail and update assign[]. Used by the propagator (for
    // unit-propagated lits, where reason_idx is the propagating clause) AND by the
    // search engine (for decision lits, where reason_idx == REASON_DECISION).
    DEVICE INLINE void pushAssign(Lit lit, int reason_idx) {
        Var v = lit.var();
        m_threadView.assignment[v] = lit.polarity();
        m_threadView.trail[m_trailSize] = lit;
        m_threadView.cdcl.reason[v] = reason_idx;
        m_threadView.cdcl.level[v] = static_cast<int>(m_decisionLevel);
        m_trailSize += 1;
    }

    DEVICE INLINE bool isLearnedClause(std::size_t c) const { return c >= m_formula.n_clauses; }
    DEVICE INLINE std::size_t learnedSliceIndex(std::size_t c) const { return c - m_formula.n_clauses; }
    DEVICE INLINE std::size_t learnedClauseIndex(std::size_t li) const { return m_formula.n_clauses + li; }

    // Lits of clause c. Dispatches to the formula or to the per-thread learned arena.
    DEVICE INLINE auto clauseLits(std::size_t c) const -> cu::span<const Lit> {
        if (!isLearnedClause(c)) {
            return m_formula.clauseLits(c);
        }

        std::size_t li = learnedSliceIndex(c);
        std::size_t begin = m_threadView.cdcl.learned_offsets[li];
        std::size_t end = m_threadView.cdcl.learned_offsets[li + 1];

        return cu::span<const Lit>{ m_threadView.cdcl.learned_lits.data() + begin, end - begin };
    }

    // Bump clause activity (only meaningful for learned clauses; no-op for original).
    DEVICE INLINE void bumpClauseActivity(std::size_t c) {
        if (isLearnedClause(c)) {
            m_threadView.cdcl.learned_activity[learnedSliceIndex(c)] += 1.0f;
        }
    }

    DEVICE INLINE void bumpVar(Var v) {
        float a = m_threadView.activity[v] + m_varInc;

        if (a > VSIDS_THRESHOLD) {
            for (auto& x : m_threadView.activity) {
                x *= VSIDS_MULT;
            }

            a *= VSIDS_MULT;
            m_varInc *= VSIDS_MULT;
        }

        m_threadView.activity[v] = a;
    }

    // Decay step — call once per conflict after analysis bumps every var seen during
    // resolution. Equivalent to scaling all activity scores by 0.95 each conflict.
    DEVICE INLINE void decayVarActivity() { m_varInc *= 1.0f / 0.95f; }

    // True if appending `learned` (with size >= 2 watched at lits[0]/lits[1]) would
    // exceed any per-thread cap: clause count, lit count, or per-bucket watcher capacity.
    DEVICE bool wouldOverflow(cu::span<const Lit> learned) const;

    // Append `learned` into the per-thread learned arena, install watchers (if size >= 2),
    // and push the asserting lit (learned[0]) onto the trail with reason = new clause idx.
    // Caller must have backjumped to the appropriate level and must have ordered:
    //   learned[0] = asserting lit (currently unassigned)
    //   learned[1] = highest-level falsified lit (the surviving second watch)
    DEVICE void addLearnedClause(cu::span<const Lit> learned);

    DEVICE void evictNonGlue();

    // Drop all learned clauses and learned watchers. Called by the search loop on
    // overflow (or by future restart hooks). Activity scores and m_varInc retained.
    DEVICE void flushLearned();

    DEVICE INLINE bool needsFlush() const { return m_needsFlush; }
    DEVICE INLINE void clearFlushSignal() { m_needsFlush = false; }

private:
    FlatFormulaView m_formula;
    ThreadView m_threadView;

    std::size_t& m_trailSize;
    std::size_t& m_propHead;
    std::size_t& m_decisionLevel;
    std::size_t& m_learnedCount;
    float& m_varInc;
    bool& m_needsFlush;

    DEVICE INLINE LitVal valueOf(Lit lit) const {
        LitVal cur = m_threadView.assignment[lit.var()];
        if (cur == LitVal::U) {
            return LitVal::U;
        }

        return cur == lit.polarity() ? LitVal::T : LitVal::F;
    }

    DEVICE INLINE void watchAppendOrig(std::size_t bucket, int clause_idx, Lit blocker_lit) {
        std::size_t pos = m_threadView.twl.watch_offset[bucket] + m_threadView.twl.watch_size[bucket];
        m_threadView.twl.watch_data[pos] = Watcher{ .clause_idx = clause_idx, .blocker_lit = blocker_lit };
        m_threadView.twl.watch_size[bucket] += 1;
    }

    DEVICE INLINE void watchAppendLearned(std::size_t bucket, int clause_idx, Lit blocker_lit) {
        std::size_t pos = m_threadView.twl.learned_watch_offset[bucket] + m_threadView.twl.learned_watch_size[bucket];
        m_threadView.twl.learned_watch_data[pos] = Watcher{ .clause_idx = clause_idx, .blocker_lit = blocker_lit };
        m_threadView.twl.learned_watch_size[bucket] += 1;
    }

    // Capacity of bucket `b` in the learned arena.
    DEVICE INLINE std::size_t learnedBucketCap(std::size_t b) const {
        return m_threadView.twl.learned_watch_offset[b + 1] - m_threadView.twl.learned_watch_offset[b];
    }

    DEVICE INLINE bool learnedDestBucketFull(std::size_t bucket) const {
        return m_threadView.twl.learned_watch_size[bucket] >= learnedBucketCap(bucket);
    }

    DEVICE INLINE void resetOrigWatchSizes() {
        for (auto& s : m_threadView.twl.watch_size) {
            s = 0;
        }
    }

    DEVICE INLINE void resetLearnedWatchSizes() {
        for (auto& s : m_threadView.twl.learned_watch_size) {
            s = 0;
        }
    }

    DEVICE INLINE void permuteLearnedLits(std::size_t li, std::size_t a, std::size_t b) {
        std::size_t off = m_threadView.cdcl.learned_offsets[li];
        Lit* mut = m_threadView.cdcl.learned_lits.data() + off;
        Lit tmp = mut[a];
        mut[a] = mut[b];
        mut[b] = tmp;
    }

    struct WatchedSlots {
        std::size_t falsifiedSlot;
        std::size_t falsifiedPos;
        std::size_t keepPos;
        Lit         keepLit;
    };

    DEVICE auto identifyWatchedSlots(std::size_t c, Lit nL, bool is_learned) const -> WatchedSlots;

    DEVICE auto findReplacementLit(
        cu::span<const Lit> lits,
        std::size_t falsified_pos,
        std::size_t keep_pos
    ) const -> cu::optional<std::size_t>;

    DEVICE void installMigratedWatcher(
        int clause_idx,
        Lit Lf,
        std::size_t found_pos,
        WatchedSlots const& slots
    );

    DEVICE auto resolveNoReplacement(Lit L_keep, int clause_idx) -> cu::optional<int>;

    DEVICE bool tryInitUnitClause(std::size_t c, Lit L);
    DEVICE void initBinaryOrLargerClause(std::size_t c, ClauseView lits);

    DEVICE std::uint16_t computeLbd(cu::span<const Lit> learned) const;
    DEVICE void appendLearnedLits(std::size_t li, cu::span<const Lit> learned);

    // Walk one watcher arena's bucket for the falsified lit `nL` (= ~propagated_lit).
    // Returns the conflicting clause idx if a conflict is detected within this bucket;
    // otherwise nullopt. The caller invokes this once for the original arena and once
    // for the learned arena per propagation step.
    DEVICE auto walkBucket(
        Lit nL,
        cu::span<Watcher> data,
        cu::span<std::uint32_t> sizes,
        cu::span<const std::uint32_t> offsets
    ) -> cu::optional<int>;

    DEVICE INLINE auto walkOriginalArena(Lit nL) -> cu::optional<int> {
        return walkBucket(
            nL,
            m_threadView.twl.watch_data,
            m_threadView.twl.watch_size,
            m_threadView.twl.watch_offset);
    }

    DEVICE INLINE auto walkLearnedArena(Lit nL) -> cu::optional<int> {
        return walkBucket(
            nL,
            m_threadView.twl.learned_watch_data,
            m_threadView.twl.learned_watch_size,
            m_threadView.twl.learned_watch_offset);
    }
};
