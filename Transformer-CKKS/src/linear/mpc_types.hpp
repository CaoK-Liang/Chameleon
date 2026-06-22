#pragma once

#include "matrix.hpp"

#include <vector>

namespace transformer_ckks::linear {

using HostMatrix = ckks_matrix::HostMatrix;

struct MpcMatrixShares {
    HostMatrix p0;
    HostMatrix p1;
};

struct MpcScoreShares {
    std::vector<HostMatrix> p0;
    std::vector<HostMatrix> p1;
};

}  // namespace transformer_ckks::linear
