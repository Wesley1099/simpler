/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#pragma once
#include "layer_features.h"
#include "output_chain.h"
#include "bindings.h"

namespace dsv41::l0_swa {
using orchestration::RankSegments;

inline orchestration::Tasks deploy_output_ffn_direct(
    orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &attended
) {
    namespace b = l0_bindings;
    const RankSegments wo_input_args{{b::wo_input0(root), b::wo_input1(root), b::wo_input2(root), b::wo_input3(root)}};
    const RankSegments wo{{b::wo0(root), b::wo1(root), b::wo2(root), b::wo3(root)}};
    const RankSegments hc{{b::hc_ffn0(root), b::hc_ffn1(root), b::hc_ffn2(root), b::hc_ffn3(root)}};
    const RankSegments gate_args{{b::gate0(root), b::gate1(root), b::gate2(root), b::gate3(root)}};
    const RankSegments ffn_args{{b::ffn0(root), b::ffn1(root), b::ffn2(root), b::ffn3(root)}};
    const auto experts = deploy_output_chain(graph, wo_input_args, wo, hc, gate_args, ffn_args, attended);
#if DSV41_COMBINE
    const RankSegments combine{{b::combine0(root), b::combine1(root), b::combine2(root), b::combine3(root)}};
    return ffn::deploy_combine_direct(graph, combine.args(), experts);
#else
    return experts;
#endif
}

}  // namespace dsv41::l0_swa
