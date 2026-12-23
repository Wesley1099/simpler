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
#include "../../../../common/core_map.h"

namespace dsv41::ffn {
inline void bind_combine_block(
    const ChipTaskArgs &args, unsigned index, unsigned rank, unsigned device, unsigned group, CoreTaskArgs &block,
    Tensor &frame, Tensor &table
) {
    frame = args.tensor(index).ref();
    table = args.tensor(index + 1).ref();
    if (args.tag(index) != TensorArgType::INOUT || args.tag(index + 1) != TensorArgType::INPUT || frame.ndims != 1 ||
        table.ndims != 1 || !frame.is_contiguous || !table.is_contiguous || frame.dtype != DataType::UINT8 ||
        table.dtype != DataType::UINT8 || table.nbytes() != sizeof(CombineSources) ||
        (frame.nbytes() != OutputBytes && frame.nbytes() != OutputBytes + CoefficientScratch))
        throw std::invalid_argument("Combine frame or source table");
    frame.manual_dep = table.manual_dep = true;
    block.add_inout(frame);
    block.add_input(table);
    block.add_scalar(rank, device, group);
}

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &root,
    const orchestration::Tasks &incoming = {}
) {
    constexpr unsigned Blocks = 120;
    const auto device = rt_wse_device_id(), groups = root.scalar<unsigned>(0);
    const unsigned capacity = root.scalar<unsigned>(1), extra = root.scalar<unsigned>(2);

    if (!capacity || capacity % 8 || groups >= WSE_GROUP_COUNT)
        throw std::invalid_argument("invalid ffn Group or capacity");

    std::vector<CoreTaskArgs> blocks(120);
    std::vector<std::array<Tensor, 1>> views(120);
    std::vector<wse::GroupEndpoint> members;
    std::array<bool, 144> seen{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {groups};
    if (root.tensor_count() < Blocks || root.scalar<unsigned>(0) != groups || root.scalar<unsigned>(1) != capacity ||
        root.scalar<unsigned>(2) != extra)
        throw std::invalid_argument("invalid ffn root arguments");
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto word = orchestration::role_word(root, rank);
        const unsigned core = word & 255;
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid ffn owner");
        seen[core] = true;
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        v[0] = root.tensor(rank).ref();
        v[0].manual_dep = true;
        if (!v[0].is_contiguous || v[0].dtype != DataType::UINT8 || v[0].nbytes() < sizeof(Layout))
            throw std::invalid_argument("invalid ffn frame");
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        block.add_scalar(capacity, extra, word, groups);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    return graph.call(
        root,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(groups, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(244, invocation, launch);
        },
        incoming
    );
}

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const std::array<const ChipTaskArgs *, 4> &parts,
    const orchestration::Tasks &incoming = {}
) {
    constexpr unsigned Blocks = 120;
    const auto device = rt_wse_device_id(), group = parts[0]->scalar<unsigned>(0);
    const unsigned capacity = parts[0]->scalar<unsigned>(1), extra = parts[0]->scalar<unsigned>(2);
    if (!capacity || capacity % 8 || group >= WSE_GROUP_COUNT)
        throw std::invalid_argument("invalid ffn Group or capacity");
    std::vector<CoreTaskArgs> blocks(Blocks);
    std::vector<Tensor> views(Blocks);
    std::vector<wse::GroupEndpoint> members;
    std::array<bool, 144> seen{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned shard = 0; shard < parts.size(); ++shard) {
        const auto &args = *parts[shard];
        if (args.tensor_count() != 30 || args.scalar_count() != 33 || args.scalar<unsigned>(0) != group)
            throw std::invalid_argument("invalid ffn rank segment");
        for (unsigned local = 0; local < 30; ++local) {
            const unsigned rank = 4 * local + shard;
            const auto word = static_cast<uint32_t>(args.scalar<unsigned>(3 + local));
            const unsigned core = word & 255;
            if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid ffn owner");
            seen[core] = true;
            for (unsigned pe = 0; pe < 4; ++pe) members.push_back({device, core, pe});
            auto &view = views[rank] = args.tensor(local).ref();
            view.manual_dep = true;
            blocks[rank].add_inout(view);
            blocks[rank].add_scalar(capacity, extra, word, group);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&blocks[rank]);
        }
    }
    return graph.call(
        *parts[0],
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(blocks.size());
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(244, invocation, launch);
        },
        incoming
    );
}
inline orchestration::Tasks deploy_combine(
    orchestration::Composition &graph, const std::array<const ChipTaskArgs *, 4> &panels,
    const orchestration::Tasks &incoming
) {
    constexpr unsigned PanelBlocks = 20, Blocks = 80;
    const auto device = rt_wse_device_id(), group = panels[0]->scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid direct Combine Group");
    std::vector<CoreTaskArgs> tasks(Blocks);
    std::vector<std::array<Tensor, 2>> views(Blocks);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned panel = 0; panel < panels.size(); ++panel) {
        const auto &args = *panels[panel];
        if (args.tensor_count() != 2 * PanelBlocks || args.scalar_count() != 1 || args.scalar<unsigned>(0) != group)
            throw std::invalid_argument("invalid Combine rank segment");
        for (unsigned block = 0; block < PanelBlocks; ++block) {
            const auto rank = panel * PanelBlocks + block;
            const auto core = physical_core_id(30 * (rank % 4) + rank / 4);
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            bind_combine_block(args, 2 * block, rank, device, group, tasks[rank], views[rank][0], views[rank][1]);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&tasks[rank]);
        }
    }
    return graph.call(
        *panels[0],
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(Blocks);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(136, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::ffn
