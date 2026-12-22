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

namespace dsv41::window_cache {
inline constexpr unsigned Tensors = 92, Kernel = 20, ReplicaKernel = 221;
inline bool receiver(unsigned core) { return core % 3 != 2; }
inline Tensor view(const ChipTaskArgs &args, unsigned index) {
    auto tensor = args.tensor(index).ref();
    tensor.manual_dep = true;
    return tensor;
}

using DirectParts = std::array<const ChipTaskArgs *, 4>;

inline orchestration::Tasks direct_phase(
    orchestration::Composition &graph, const DirectParts &parts, bool replicas_phase,
    const orchestration::Tasks &incoming = {}
) {
    return graph.call(
        *parts[0],
        [&](const ChipTaskArgs &) {
            const auto device = rt_wse_device_id();
            const unsigned group = parts[0]->scalar<unsigned>(1);
            if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid Window Cache Group");
            std::vector<CoreTaskArgs> computation(32), replicas(120);
            std::vector<std::array<Tensor, 4>> compute_views(32);
            std::vector<std::array<Tensor, 3>> replica_views(120);
            std::vector<wse::GroupEndpoint> members;
            WseLaunchSpec prepare, gather;
            prepare.thread_num = gather.thread_num = 4;
            gather.group_ids = {group};
            for (unsigned shard = 0; shard < parts.size(); ++shard) {
                const auto &args = *parts[shard];
                if (args.tensor_count() != window_cache::Tensors ||
                    (args.scalar_count() != 2 && args.scalar_count() != 6 && args.scalar_count() != 7) ||
                    args.scalar<unsigned>(1) != group)
                    throw std::invalid_argument("invalid direct Window Cache arguments");
                auto physical = [&](unsigned local) {
                    return physical_core_id(args, 2, local, 30 * shard + local);
                };
                for (unsigned local = 0; local < 8; ++local) {
                    const auto rank = 4 * local + shard;
                    auto &v = compute_views[rank];
                    for (unsigned i = 0; i < 3; ++i)
                        v[i] = window_cache::view(args, 28 + i * 8 + local);
                    v[3] = window_cache::view(args, local);
                    auto &op = computation[rank];
                    op.add_input(v[0], v[1], v[2]);
                    op.add_inout(v[3]);
                    op.add_scalar(rank, args.scalar<uint32_t>(0));
                    const auto core = args.scalar_count() == 7 ?
                                          physical_core_id(args, 6, local, 30 * shard + 20 + local) :
                                          physical(20 + local);
                    prepare.placement.emplace_back(core);
                    prepare.block_args.push_back(&op);
                }
                for (unsigned local = 0; local < 30; ++local) {
                    const unsigned core = physical(local), slot = shard * 30 + local;
                    const unsigned receiver = 2 * (local / 3) + (local % 3 == 1);
                    for (unsigned pe = 0; pe < 4; ++pe)
                        members.push_back({device, core, pe});
                    auto &v = replica_views[slot];
                    v[0] = window_cache::view(args, 8 + receiver);
                    v[1] = window_cache::view(args, 52 + receiver);
                    v[2] = window_cache::view(args, 72 + receiver);
                    auto &op = replicas[slot];
                    op.add_inout(v[0]);
                    op.add_input(v[1], v[2]);
                    op.add_scalar(group, window_cache::receiver(local));
                    gather.placement.emplace_back(core);
                    gather.block_args.push_back(&op);
                }
            }
            CoreTaskArgs compute, replicate;
            compute.launch_spec.set_block_num(computation.size());
            replicate.launch_spec.set_block_num(replicas.size());
            replicate.launch_spec.set_require_sync_start(true);
            orchestration::define_group(group, members, true);
            if (replicas_phase) orchestration::submit(ReplicaKernel, replicate, gather);
            else orchestration::submit(Kernel, compute, prepare);
        },
        incoming
    );
}
}  // namespace dsv41::window_cache
