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
#include <array>
#include <stdexcept>
#include <vector>
#include "../../../../common/orchestration/composition.h"

namespace dsv41::hc_ffn {
#include "layout.h"
inline constexpr unsigned Owners = 80, Tensors = 4 * Owners;

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const orchestration::RootViewArguments &args,
    const orchestration::Tasks &incoming = {}
) {
    return graph.call(
        args,
        [&](const ChipTaskArgs &) {
            if (args.tensor_count() != Tensors || args.scalar_count() != 1 + Owners)
                throw std::invalid_argument("invalid HC FFN stage views");
            const auto device = rt_wse_device_id(), id = args.scalar<unsigned>(0);
            if (id >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid HC FFN Group");
            std::vector<wse::GroupEndpoint> members;
            std::vector<CoreTaskArgs> blocks(Owners);
            std::vector<std::array<Tensor, 4>> views(Owners);
            WseLaunchSpec launch;
            launch.thread_num = 4;
            launch.group_ids = {id};
            for (unsigned rank = 0; rank < Owners; ++rank) {
                const unsigned word = args.scalar<unsigned>(1 + rank);
                const unsigned core = word & 255u, mask = word >> 8;
                if (mask >= 8) throw std::invalid_argument("invalid HC FFN peer mask");
                for (unsigned pe = 0; pe < 4; ++pe)
                    members.push_back({device, core, pe});
                auto &v = views[rank];
                v[0] = args.tensor(rank).ref();
                for (unsigned field = 0; field < 3; ++field)
                    v[field + 1] = args.tensor(Owners + 3 * rank + field).ref();
                for (auto &field : v)
                    field.manual_dep = true;
                auto &block = blocks[rank];
                block.add_inout(v[0]);
                block.add_input(v[1], v[2], v[3]);
                block.add_scalar(rank, device, id, mask);
                launch.placement.emplace_back(core);
                launch.block_args.push_back(&block);
            }
            orchestration::define_group(id, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(234, invocation, launch);
        },
        incoming
    );
}

}  // namespace dsv41::hc_ffn
