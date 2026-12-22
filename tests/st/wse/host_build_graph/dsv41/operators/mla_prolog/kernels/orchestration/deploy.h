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
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../hc_qa/kernels/orchestration/deploy.h"
#include "../../../qa_norm/kernels/orchestration/deploy.h"
#include "../../../window_qkv/kernels/orchestration/deploy.h"
#include "../../../window_cache/kernels/orchestration/deploy.h"
namespace dsv41::mla_prolog {

using DirectParts = std::array<const ChipTaskArgs *, 4>;

inline orchestration::Tasks direct_delivery(
    orchestration::Composition &graph, const DirectParts &parts, unsigned kernel, const orchestration::Tasks &incoming
) {
    const bool qr = kernel == 226, hidden = kernel == 229;
    const unsigned receivers = qr ? 16 : hidden ? 10 : 20, count = qr ? 20 : 30;
    const auto device = rt_wse_device_id();
    const auto group = parts[0]->scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid direct MLA delivery Group");
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(4 * count);
    std::vector<std::array<Tensor, 2>> views(4 * count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned shard = 0; shard < parts.size(); ++shard) {
        const auto &args = *parts[shard];
        if (args.tensor_count() != 2 * receivers || args.scalar<unsigned>(0) != group ||
            (args.scalar_count() != 1 && args.scalar_count() != 1 + (count + 7) / 8))
            throw std::invalid_argument("invalid direct MLA delivery arguments");
        for (unsigned local = 0; local < count; ++local) {
            const unsigned owner = qr || hidden ? 4 * local + shard : 30 * shard + local;
            const unsigned index = qr || hidden ? local % receivers : 2 * (local / 3) + (local % 3 == 1);
            const auto core = physical_core_id(args, 1, local, 30 * shard + local);
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            const unsigned block_id = shard * count + local;
            auto &v = views[block_id];
            v[0] = args.tensor(index).ref();
            v[1] = args.tensor(receivers + index).ref();
            v[0].manual_dep = v[1].manual_dep = true;
            auto &block = blocks[block_id];
            block.add_inout(v[0]);
            block.add_input(v[1]);
            block.add_scalar(owner, group);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&block);
        }
    }
    return graph.call(
        *parts[0],
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs args;
            args.launch_spec.set_block_num(blocks.size());
            args.launch_spec.set_require_sync_start(true);
            orchestration::submit(kernel, args, launch);
        },
        incoming
    );
}

inline orchestration::Tasks deploy_direct(
    orchestration::Composition &graph, const DirectParts &hc, const ChipTaskArgs &qa, const DirectParts &qkv,
    const DirectParts &cache, const DirectParts &hidden, const DirectParts &qr, const DirectParts &query,
    const orchestration::Tasks &incoming = {}
) {
    const auto norm = hc_qa::direct_phase(graph, hc, true, incoming);
    const auto delivered = direct_delivery(graph, hidden, 229, norm);
    const auto front = hc_qa::direct_phase(graph, hc, false, delivered);
    const auto normalized = graph.call(qa, qa_norm::deploy_direct, front);
    const auto kv = window_qkv::direct_phase(graph, qkv, false, delivered);
    const auto cached = window_cache::direct_phase(graph, cache, false, kv);
    const auto qr_ready = direct_delivery(graph, qr, 226, normalized);
    const auto q = window_qkv::direct_phase(graph, qkv, true, qr_ready);
    const auto query_ready = direct_delivery(graph, query, 216, q);
    const auto window_ready = window_cache::direct_phase(graph, cache, true, cached);
    return orchestration::joined(query_ready, window_ready);
}
}  // namespace dsv41::mla_prolog
