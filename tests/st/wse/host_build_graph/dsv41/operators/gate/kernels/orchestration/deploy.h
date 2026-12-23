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
#include <cstdint>
#include <vector>
#include "layout.h"
#include "../../../../common/orchestration/role_arguments.h"
#include "../../../../common/orchestration/composition.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>
namespace dsv41::gate {

inline uint32_t role_word(const ChipTaskArgs &root, unsigned rank) {
    constexpr unsigned Blocks = 120, Header = 4, Packed = Header + Blocks / 2;
    if (rank >= Blocks || root.tensor_count() < Blocks || root.tensor_count() > 144 || root.scalar_count() < Packed)
        throw std::invalid_argument("invalid gate rank arguments");
    return static_cast<uint32_t>(root.scalar<uint64_t>(Header + rank / 2) >> (32 * (rank % 2)));
}

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &root,
    const orchestration::Tasks &incoming = {}
) {
    constexpr unsigned Blocks = 120;
    const auto device = rt_wse_device_id(), groups = root.scalar<unsigned>(0);
    const unsigned capacity = root.scalar<unsigned>(1), extra = root.scalar<unsigned>(2);
    const auto rows = root.scalar<uint64_t>(3);
    const unsigned score_group = groups & 255, dispatch_group = groups >> 8;
    if (!capacity || capacity % 8 || score_group >= WSE_GROUP_COUNT || dispatch_group >= WSE_GROUP_COUNT ||
        score_group == dispatch_group)
        throw std::invalid_argument("invalid gate Group or capacity");

    std::vector<CoreTaskArgs> blocks(120);
    std::vector<Tensor> views(120);
    std::vector<wse::GroupEndpoint> members, scoring;
    std::array<bool, 144> seen{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {score_group, dispatch_group};
    if (root.tensor_count() < Blocks || root.scalar<unsigned>(0) != groups || root.scalar<unsigned>(1) != capacity ||
        root.scalar<unsigned>(2) != extra || (rows >> 48))
        throw std::invalid_argument("invalid gate root arguments");
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        auto word = gate::role_word(root, rank);
        const auto slot = ((word >> 16) & 7u);
        if (!slot || slot > 4) throw std::invalid_argument("invalid gate role slot");
        if (slot < 4) word |= ((rows >> (16 * (slot - 1))) & 0x3fu) << 26;
        const unsigned core = word & 255;
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid gate owner");
        seen[core] = true;
        for (unsigned pe = 0; pe < 4; ++pe) {
            members.push_back({device, core, pe});
            if (((word >> 8) & 127) < 80) scoring.push_back(members.back());
        }
        auto &v = views[rank];
        v = root.tensor(rank).ref();
        v.manual_dep = true;
        if (!v.is_contiguous || v.dtype != DataType::UINT8 || v.nbytes() < sizeof(Layout))
            throw std::invalid_argument("invalid gate frame");
        auto &block = blocks[rank];
        block.add_inout(v);
        block.add_scalar(capacity, extra, device, word, groups);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    return graph.call(
        root,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(score_group, scoring, true);
            orchestration::define_group(dispatch_group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(238, invocation, launch);
        },
        incoming
    );
}

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const std::array<const ChipTaskArgs *, 4> &parts,
    const orchestration::Tasks &incoming = {}
) {
    constexpr unsigned Blocks = 120;
    const auto device = rt_wse_device_id(), groups = parts[0]->scalar<unsigned>(0);
    const unsigned capacity = parts[0]->scalar<unsigned>(1), extra = parts[0]->scalar<unsigned>(2);
    const unsigned score_group = groups & 255, dispatch_group = groups >> 8;
    if (!capacity || capacity % 8 || score_group >= WSE_GROUP_COUNT || dispatch_group >= WSE_GROUP_COUNT ||
        score_group == dispatch_group)
        throw std::invalid_argument("invalid gate Group or capacity");
    std::vector<CoreTaskArgs> blocks(Blocks);
    std::vector<Tensor> views(Blocks);
    std::vector<wse::GroupEndpoint> members, scoring;
    std::array<bool, 144> seen{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {score_group, dispatch_group};
    for (unsigned shard = 0; shard < parts.size(); ++shard) {
        const auto &args = *parts[shard];
        if (args.tensor_count() != 30 || args.scalar_count() != 33 || args.scalar<unsigned>(0) != groups)
            throw std::invalid_argument("invalid gate rank segment");
        for (unsigned local = 0; local < 30; ++local) {
            const unsigned rank = 4 * local + shard;
            auto word = static_cast<uint32_t>(args.scalar<unsigned>(3 + local));
            const unsigned core = word & 255;
            if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid gate owner");
            seen[core] = true;
            for (unsigned pe = 0; pe < 4; ++pe) {
                members.push_back({device, core, pe});
                if (((word >> 8) & 127) < 80) scoring.push_back(members.back());
            }
            auto &view = views[rank] = args.tensor(local).ref();
            view.manual_dep = true;
            blocks[rank].add_inout(view);
            blocks[rank].add_scalar(capacity, extra, device, word, groups);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&blocks[rank]);
        }
    }
    return graph.call(
        *parts[0],
        [&](const ChipTaskArgs &) {
            orchestration::define_group(score_group, scoring, true);
            orchestration::define_group(dispatch_group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(238, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::gate
