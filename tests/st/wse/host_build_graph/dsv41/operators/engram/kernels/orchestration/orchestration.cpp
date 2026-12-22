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
    constexpr unsigned Owners = 80, PanelBlocks = 20;
    if (root.tensor_count() != 3 * Owners || root.scalar_count() != 1 + Owners / 8)
        throw std::invalid_argument("invalid standalone Engram arguments");
    constexpr uint32_t Shard = 4096;
    std::array<std::unique_ptr<dsv41::orchestration::NativeArguments>, 4> panels;
    for (unsigned segment = 0; segment < panels.size(); ++segment) {
        auto panel = std::make_unique<dsv41::orchestration::NativeArguments>(4 * PanelBlocks);
        for (unsigned i = 0; i < PanelBlocks; ++i) {
            const unsigned rank = segment * PanelBlocks + i, slot = 3 * rank;
            const auto &frame = root.tensor(slot).ref();
            if (frame.nbytes() <= Shard || frame.nbytes() > UINT32_MAX)
                throw std::invalid_argument("invalid standalone Engram Frame");
            const uint32_t arena = frame.nbytes() - Shard;
            panel->tensor(4 * i, root, slot, 0, DataType::UINT8, {arena}, {1}, TensorArgType::INOUT);
            panel->tensor_ref(4 * i + 1, root, slot + 1, TensorArgType::INPUT);
            panel->tensor_ref(4 * i + 2, root, slot + 2, TensorArgType::INPUT);
            panel->tensor(4 * i + 3, root, slot, arena, DataType::UINT8, {Shard}, {1}, TensorArgType::INOUT);
        }
        panel->value.add_scalar(0u, root.scalar<unsigned>(0), segment * PanelBlocks);
        for (unsigned i = 0; i < PanelBlocks; i += 8) {
            uint64_t word = 0;
            for (unsigned j = 0; j < 8 && i + j < PanelBlocks; ++j) {
                const unsigned rank = segment * PanelBlocks + i + j;
                const auto core = (root.scalar<uint64_t>(1 + rank / 8) >> (8 * (rank % 8))) & 255;
                word |= core << (8 * j);
            }
            panel->value.add_scalar(word);
        }
        panels[segment] = std::move(panel);
    }
    dsv41::orchestration::Composition graph;
    dsv41::engram::deploy_direct(graph, {&panels[0]->value, &panels[1]->value, &panels[2]->value, &panels[3]->value});
}
