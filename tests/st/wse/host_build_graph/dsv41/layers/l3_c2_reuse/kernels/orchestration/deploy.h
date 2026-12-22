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
#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"
namespace l0_bindings = paged_bindings;
#include "../../../l0_swa/kernels/orchestration/deploy.h"

namespace dsv41::l3_c2_reuse {
inline void deploy(const ChipTaskArgs &root) {
    namespace b = paged_bindings;
    orchestration::Composition graph;
    const auto front = l0_swa::deploy_input_window(graph, root);
    const orchestration::Panels attention{
        {b::attention0(root), b::attention1(root), b::attention2(root), b::attention3(root)}
    };
    const auto attended = sparse_attn::deploy_direct(graph, attention.args(), front);
    l0_swa::deploy_output_ffn_direct(graph, root, attended);
}
}  // namespace dsv41::l3_c2_reuse
