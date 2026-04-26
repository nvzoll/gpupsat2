#pragma once

#include "solver.cuh"

// Two-watched-literals propagator. Owns the watcher arenas; shares assign and trail
// (and the trail_size / prop_head ints) with the surrounding solver via references.
class TwlPropagator {
public:
    __device__ 
    TwlPropagator(
        FlatFormulaView f, 
        ThreadView const& v,
        std::size_t& trail_size, 
        std::size_t& prop_head
    )   : m_formula{f}
        , m_threadView{v}
        , m_trailSize{trail_size}
        , m_propHead{prop_head}
    {}

    // Build watcher state from the formula. Pushes any level-0 unit-clause literal
    // onto the trail. CONFLICT on empty clause or contradicting units.
    __device__ BcpResult init();

    // Walk the trail from m_propHead to m_trailSize, propagating each newly-true
    // literal. CONFLICT when a clause becomes empty under the current assignment.
    __device__ BcpResult propagate();

    // Push a literal onto the trail and update assign[]. Used by the propagator (for
    // unit-propagated lits) AND by the search engine (for decision lits).
    __device__ inline void pushAssign(int lit) {
        m_threadView.assign[var_of(lit)] = polarity_of(lit);
        m_threadView.trail[m_trailSize] = lit;
        m_trailSize += 1;
    }

private:
    FlatFormulaView m_formula;
    ThreadView m_threadView;
    
    std::size_t& m_trailSize;
    std::size_t& m_propHead;

    __device__ inline LitVal valueOf(int lit) const {
        int8_t cur = m_threadView.assign[var_of(lit)];
        if (cur == UNASSIGNED) {
            return LitVal::U;
        }
        return cur == polarity_of(lit) ? LitVal::T : LitVal::F;
    }

    __device__ inline void watchAppend(std::size_t bucket, int clause_idx, int blocker_lit) {
        std::size_t pos = m_threadView.watch_offset[bucket] + m_threadView.watch_size[bucket];
        m_threadView.watch_data[pos] = Watcher{ .clause_idx = clause_idx, .blocker_lit = blocker_lit };
        m_threadView.watch_size[bucket] += 1;
    }
};
