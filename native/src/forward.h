// Internal forward recursion for validated CSR transition arrays.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace madmom {
struct BeatRun {
    size_t first, end;
};

// Consecutive beat-phase states usually have one unit-weight transition
// from the preceding state and share an observation density.
std::vector<BeatRun> beat_runs(size_t count, const uint32_t *states,
    const uint32_t *pointers, const double *weights, const uint32_t *labels);
double forward_row(size_t count, const uint32_t *states,
    const uint32_t *pointers, const double *weights, const uint32_t *labels,
    const double *density, const double *previous, double *current,
    const std::vector<BeatRun>& runs);
}
