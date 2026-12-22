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
#include "deploy.h"
#include "../../../../common/orchestration/native_arguments.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    const auto tensors = 36;
    constexpr unsigned ScalarsPerPanel = 6;
    if (root.tensor_count() != 4 * tensors || root.scalar_count() != 4 * ScalarsPerPanel)
        throw std::invalid_argument("invalid window_qkv root arguments");
    std::array<ChipTaskArgs, 4> panels;
    for (unsigned shard = 0; shard < panels.size(); ++shard) {
        auto &panel = panels[shard];
        for (int i = 0; i < tensors; ++i) {
            const auto &tensor = root.tensor(shard * tensors + i).ref();
            if (i < 26) panel.add_inout(tensor);
            else panel.add_input(tensor);
        }
        for (unsigned i = 0; i < ScalarsPerPanel; ++i)
            panel.add_scalar(root.scalar<uint64_t>(shard * ScalarsPerPanel + i));
    }
    const std::array<const ChipTaskArgs *, 4> parts = {&panels[0], &panels[1], &panels[2], &panels[3]};
    using namespace dsv41;
    orchestration::Composition graph;
    window_qkv::direct_phase(graph, parts, true);
    window_qkv::direct_phase(graph, parts, false);
}
