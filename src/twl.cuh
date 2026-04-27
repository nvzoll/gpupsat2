#pragma once

#include "solver.cuh"

constexpr const float ACTIVITY_MULTIPLIER = 1e-30f;
constexpr const float ACTIVITY_THRESHOLD = 1e30f;

// Two-watched-literals propagator. Owns the watcher arenas; shares assign and trail
// (and the trail_size / prop_head ints) with the surrounding solver via references.
class TwlPropagator {
public:
    DEVICE
        TwlPropagator(
            FlatFormulaView f,
            ThreadView const& v,
            std::size_t& trail_size,
            std::size_t& prop_head,
            float& var_inc
        ) : m_formula{ f }
        , m_threadView{ v }
        , m_trailSize{ trail_size }
        , m_propHead{ prop_head }
        , m_varInc{ var_inc }
    {
    }

    // Build watcher state from the formula. Pushes any level-0 unit-clause literal
    // onto the trail. CONFLICT on empty clause or contradicting units.
    DEVICE BcpResult init();

    // Walk the trail from m_propHead to m_trailSize, propagating each newly-true
    // literal. CONFLICT when a clause becomes empty under the current assignment.
    DEVICE BcpResult propagate();

    // Push a literal onto the trail and update assign[]. Used by the propagator (for
    // unit-propagated lits) AND by the search engine (for decision lits).
    DEVICE INLINE void pushAssign(Lit lit) {
        m_threadView.assign[lit.var()] = lit.polarity();
        m_threadView.trail[m_trailSize] = lit;
        m_trailSize += 1;
    }

private:
    FlatFormulaView m_formula;
    ThreadView m_threadView;

    std::size_t& m_trailSize;
    std::size_t& m_propHead;
    float& m_varInc;

    DEVICE INLINE LitVal valueOf(Lit lit) const {
        LitVal cur = m_threadView.assign[lit.var()];
        if (cur == LitVal::U) {
            return LitVal::U;
        }
        
        return cur == lit.polarity() ? LitVal::T : LitVal::F;
    }

    DEVICE INLINE void watchAppend(std::size_t bucket, int clause_idx, Lit blocker_lit) {
        std::size_t pos = m_threadView.watch_offset[bucket] + m_threadView.watch_size[bucket];
        m_threadView.watch_data[pos] = Watcher{ .clause_idx = clause_idx, .blocker_lit = blocker_lit };
        m_threadView.watch_size[bucket] += 1;
    }

    DEVICE INLINE void bumpVar(Var v) {
        float a = m_threadView.activity[v] + m_varInc;
        
        if (a > ACTIVITY_THRESHOLD) {
            for (auto& x : m_threadView.activity) {
                x *= ACTIVITY_MULTIPLIER;
            }
            a *= ACTIVITY_MULTIPLIER;
            m_varInc *= ACTIVITY_MULTIPLIER;
        }
        
        m_threadView.activity[v] = a;
    }

    DEVICE INLINE void bumpClause(std::size_t c) {
        for (Lit L : m_formula.clauseLits(c)) {
            bumpVar(L.var());
        }
    }
};
