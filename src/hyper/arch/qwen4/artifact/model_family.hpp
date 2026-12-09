// include/hyper/artifact/model_family.hpp - the family tag a geometry carries.
//
// This engine runs one model (`qwen4exp`) and reads its shape through model/qwen4_layout.hpp, so the
// only value left is Unknown: there is no architecture table here and no family name in it.  The tag
// stays because model/geometry.hpp carries it in ModelGeometry, and kernels/verify_kernels.cu
// compiles that header.
#pragma once

namespace hyper {

enum class ModelFamily {
    Unknown = 0,
};

}  // namespace hyper
