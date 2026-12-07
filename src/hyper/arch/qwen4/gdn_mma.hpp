// Stub for the milestone build: the flat src/hyper/gdn_mma.hpp is compiled once (its body
// lives in the shared kernels library), so this copy only forwards to it and adds no second
// declaration set inside hs_<arch>.
#pragma once
#include "../../gdn_mma.hpp"
