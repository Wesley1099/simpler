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
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"

#include <array>
#include <vector>

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    auto p0 = native_bindings::panel0(root), p1 = native_bindings::panel1(root), p2 = native_bindings::panel2(root),
         p3 = native_bindings::panel3(root);
    const std::array<const ChipTaskArgs *, 4> panels = {&p0->value, &p1->value, &p2->value, &p3->value};
    constexpr unsigned PerShard = 30, Blocks = 4 * PerShard;
    std::vector<CoreTaskArgs> blocks(Blocks);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned shard = 0; shard < panels.size(); ++shard) {
        const auto &args = *panels[shard];
        if (args.tensor_count() != 4 * PerShard || (args.scalar_count() != 2 && args.scalar_count() != 6) ||
            args.scalar<unsigned>(0) != PerShard || args.scalar<unsigned>(1) != shard)
            throw std::invalid_argument("invalid direct LM panel arguments");
        for (unsigned i = 0; i < PerShard; ++i) {
            auto &block = blocks[shard * PerShard + i];
            for (unsigned f = 0; f < 4; ++f) {
                if (f == 1) block.add_inout(args.tensor(4 * i + f).ref());
                else block.add_input(args.tensor(4 * i + f).ref());
            }
            block.add_scalar(shard + 4 * i, rt_wse_device_id());
            launch.placement.emplace_back(dsv41::physical_core_id(args, 2, i, PerShard * shard + i));
            launch.block_args.push_back(&block);
        }
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Blocks);
    rt_submit_wse_task(2, invocation, launch);
}
