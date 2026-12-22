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
#if DSV41_ENGRAM
#include "../../../../operators/engram/kernels/orchestration/deploy.h"
#endif
#include "../../../../operators/mla_prolog/kernels/orchestration/bound_direct.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/deploy.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"
#if !DSV41_L0_FRONT_ONLY
#include "output.h"
#endif
#if DSV41_L0_DIRECT
#include "sparse_bindings.h"
#endif

namespace dsv41::l0_swa {
using orchestration::Panels;

inline orchestration::Tasks deploy_input_window(
    orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &incoming = {}
) {
    namespace b = l0_bindings;
    auto ready = incoming;
#if DSV41_ENGRAM
    const Panels stage{{b::engram0(root), b::engram1(root), b::engram2(root), b::engram3(root)}};
    ready = engram::deploy_direct(graph, stage.args(), incoming);
#endif
    auto front = b::front(root);
    return mla_prolog::deploy_bound_direct(graph, front->value, ready);
}

#if DSV41_L0_DIRECT
inline orchestration::Tasks
deploy_direct(orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &incoming = {}) {
    const auto front = deploy_input_window(graph, root, incoming);
    {
        namespace b = sparse_attn::bindings;
        auto attention = l0_bindings::swa(root);
        const auto &args = attention->value;
        const Panels stage{{b::storage0(args), b::storage1(args), b::storage2(args), b::storage3(args)}};
        const auto attended = sparse_attn::deploy_direct(graph, stage.args(), front);
        return deploy_output_ffn_direct(graph, root, attended);
    }
}
#endif
}  // namespace dsv41::l0_swa
