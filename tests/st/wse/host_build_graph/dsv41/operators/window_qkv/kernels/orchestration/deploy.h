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
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"
#include <array>
#include <vector>

namespace dsv41::window_qkv {
inline constexpr unsigned Tensors = 36, QueryKernel = 17, CompensatedKernel = 137, KvKernel = 18;

using DirectParts = std::array<const ChipTaskArgs *, 4>;

inline orchestration::Tasks direct_phase(
    orchestration::Composition &graph, const DirectParts &parts, bool query, const orchestration::Tasks &incoming = {}
) {
    return graph.call(
        *parts[0],
        [&](const ChipTaskArgs &) {
            const auto device = rt_wse_device_id();
            const unsigned group = parts[0]->scalar<unsigned>(0), mode = parts[0]->scalar<unsigned>(1);
            if (group >= WSE_GROUP_COUNT || mode > 1) throw std::invalid_argument("invalid direct QKV Group or mode");
            std::vector<CoreTaskArgs> qb(64), kvb(40);
            std::vector<Tensor> queries(64), keys(40), tables(40);
            std::vector<wse::GroupEndpoint> members;
            WseLaunchSpec q_launch, kv_launch;
            q_launch.thread_num = kv_launch.thread_num = 4;
            kv_launch.group_ids = {group};
            for (unsigned shard = 0; shard < parts.size(); ++shard) {
                const auto &args = *parts[shard];
                if (args.tensor_count() != 36 || (args.scalar_count() != 2 && args.scalar_count() != 6) ||
                    args.scalar<unsigned>(0) != group || args.scalar<unsigned>(1) != mode)
                    throw std::invalid_argument("invalid direct QKV argument segment");
                for (unsigned local = 0; local < 16; ++local) {
                    const unsigned rank = 4 * local + shard;
                    queries[rank] = args.tensor(local).ref();
                    queries[rank].manual_dep = true;
                    qb[rank].add_inout(queries[rank]);
                    q_launch.placement.emplace_back(physical_core_id(args, 2, local, shard * 30 + local));
                    q_launch.block_args.push_back(&qb[rank]);
                }
                for (unsigned local = 0; local < 10; ++local) {
                    const auto core = physical_core_id(args, 2, 16 + local, shard * 30 + 20 + local);
                    for (unsigned pe = 0; pe < 4; ++pe)
                        members.push_back({device, core, pe});
                    const unsigned rank = 4 * local + shard;
                    keys[rank] = args.tensor(16 + local).ref();
                    tables[rank] = args.tensor(26 + local).ref();
                    keys[rank].manual_dep = tables[rank].manual_dep = true;
                    kvb[rank].add_inout(keys[rank]);
                    kvb[rank].add_input(tables[rank]);
                    kvb[rank].add_scalar(rank, device, group);
                    kv_launch.placement.emplace_back(core);
                    kv_launch.block_args.push_back(&kvb[rank]);
                }
            }
            CoreTaskArgs q_args, kv_args;
            q_args.launch_spec.set_block_num(qb.size());
            kv_args.launch_spec.set_block_num(kvb.size());
            kv_args.launch_spec.set_require_sync_start(true);
            orchestration::define_group(group, members, true);
            if (query) orchestration::submit(mode ? CompensatedKernel : QueryKernel, q_args, q_launch);
            else orchestration::submit(KvKernel, kv_args, kv_launch);
        },
        incoming
    );
}
}  // namespace dsv41::window_qkv
