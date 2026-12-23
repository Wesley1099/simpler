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

#include "core_map.h"
#include "orchestration/composition.h"

namespace dsv41::compressor {
struct Format {
    unsigned kernel;
    unsigned source_directory_bytes;
    unsigned prefix_rows;
};

inline uint64_t activation(const Tensor &tensor, unsigned table_bytes) {
    const auto dtype = tensor.dtype;
    if (!tensor.is_contiguous ||
        !((dtype == DataType::UINT8 && tensor.nbytes() == table_bytes) ||
          (dtype == DataType::BFLOAT16 && tensor.ndims == 2 && tensor.shapes[0] == 8 && tensor.shapes[1] == 64)))
        throw std::invalid_argument("invalid direct compressor activation");
    return tensor.buffer.addr + tensor.start_offset * get_element_size(dtype);
}

inline orchestration::Tasks deploy_root(
    orchestration::Composition &graph, const ChipTaskArgs &root, Format format, uint64_t home,
    const orchestration::Tasks &incoming = {}
) {
    constexpr unsigned Blocks = 80, Header = 3, PlacementWords = 10;
    static_assert(Blocks * 3 <= CHIP_MAX_TENSOR_ARGS, "direct compressor Root exceeds Tensor ABI");
    const auto device = rt_wse_device_id();
    if (root.scalar_count() != Header + PlacementWords)
        throw std::invalid_argument("invalid direct compressor root scalars");
    const auto group = root.scalar<unsigned>(0), mode = root.scalar<unsigned>(1), batches = root.scalar<unsigned>(2);
    if (group >= WSE_GROUP_COUNT || batches == 0 || batches > 2 || root.tensor_count() != Blocks * (batches + 1))
        throw std::invalid_argument("invalid direct compressor root");

    const unsigned stride = 1 + batches;
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(Blocks);
    std::vector<std::array<Tensor, 2>> views(Blocks);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    bool directions_mixed = false;
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto index = stride * rank;
        directions_mixed |= root.tensor(index + 1).ref().dtype == DataType::UINT8;
    }
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto core = physical_core_id(root, Header, rank, 30 * (rank % 4) + rank / 4);
        const auto index = stride * rank;
        auto &v = views[rank];
        v[0] = root.tensor(index).ref();
        v[1] = root.tensor(index + 1).ref();
        if (v[0].dtype != DataType::UINT8 || !v[0].is_contiguous)
            throw std::invalid_argument("invalid direct compressor workspace");
        const auto x = activation(v[1], format.source_directory_bytes);
        const auto following =
            batches == 2 ? activation(root.tensor(index + 2).ref(), format.source_directory_bytes) : 0;
        if (directions_mixed && v[1].dtype == DataType::BFLOAT16) {
            constexpr uint32_t size = 1024, step = 1;
            v[1].copy(simpler::hbg::make_tensor_strided(reinterpret_cast<void *>(x), &size, &step, 1, DataType::UINT8));
        }
        v[0].manual_dep = v[1].manual_dep = true;
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        block.add_input(v[1]);
        block.add_scalar(rank, device, group, mode, batches, following, 0u, home);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    return graph.call(
        root,
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(Blocks);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(format.kernel, invocation, launch);
        },
        incoming
    );
}

inline uint64_t destination(const Tensor &tensor, unsigned rows) {
    if (!tensor.is_contiguous || tensor.dtype != DataType::BFLOAT16 || tensor.ndims != 2 || tensor.shapes[0] != rows ||
        tensor.shapes[1] != 64)
        throw std::invalid_argument("invalid direct compressor destination");
    return tensor.buffer.addr + tensor.start_offset * sizeof(uint16_t);
}

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const std::array<const ChipTaskArgs *, 4> &panels, Format format, uint64_t home,
    const orchestration::Tasks &incoming = {}
) {
    constexpr unsigned PanelBlocks = 20, BlockCount = 80;
    const auto device = rt_wse_device_id();
    const auto group = panels[0]->scalar<unsigned>(0);
    const auto mode = panels[0]->scalar<unsigned>(1), batches = panels[0]->scalar<unsigned>(2);
    if (group >= WSE_GROUP_COUNT || batches == 0 || batches > 2)
        throw std::invalid_argument("invalid direct compressor Group or batch count");

    const unsigned stride = 1 + batches, prefix_start = PanelBlocks * stride;
    bool directions_mixed = false;
    for (unsigned shard = 0; shard < panels.size(); ++shard) {
        const auto &args = *panels[shard];
        const unsigned prefix_mask = args.scalar<unsigned>(4), writer_mask = args.scalar<unsigned>(5);
        if ((args.scalar_count() != 6 && args.scalar_count() != 9) || args.scalar<unsigned>(0) != group ||
            args.scalar<unsigned>(1) != mode || args.scalar<unsigned>(2) != batches ||
            args.scalar<unsigned>(3) != shard * PanelBlocks || (prefix_mask | writer_mask) >> PanelBlocks ||
            args.tensor_count() != prefix_start + __builtin_popcount(prefix_mask) || (!home && writer_mask))
            throw std::invalid_argument("invalid direct compressor rank segment");
        for (unsigned block = 0; block < PanelBlocks; ++block)
            directions_mixed |= args.tensor(stride * block + 1).ref().dtype == DataType::UINT8;
    }

    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(BlockCount);
    std::vector<std::array<Tensor, 2>> views(BlockCount);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned shard = 0; shard < panels.size(); ++shard) {
        const auto &args = *panels[shard];
        const auto prefix_mask = args.scalar<unsigned>(4), writer_mask = args.scalar<unsigned>(5);
        unsigned next_prefix = prefix_start;
        for (unsigned i = 0; i < PanelBlocks; ++i) {
            const unsigned rank = shard * PanelBlocks + i;
            const auto core = physical_core_id(args, 6, i, 30 * (rank % 4) + rank / 4);
            const auto prefix =
                prefix_mask & (1u << i) ? destination(args.tensor(next_prefix++).ref(), format.prefix_rows) : 0;
            const unsigned index = stride * i;
            auto &v = views[rank];
            v[0] = args.tensor(index).ref();
            v[1] = args.tensor(index + 1).ref();
            if (v[0].dtype != DataType::UINT8 || !v[0].is_contiguous)
                throw std::invalid_argument("invalid direct compressor workspace");
            const auto x = activation(v[1], format.source_directory_bytes);
            const auto following =
                batches == 2 ? activation(args.tensor(index + 2).ref(), format.source_directory_bytes) : 0;
            if (directions_mixed && v[1].dtype == DataType::BFLOAT16) {
                constexpr uint32_t size = 1024, step = 1;
                v[1].copy(
                    simpler::hbg::make_tensor_strided(reinterpret_cast<void *>(x), &size, &step, 1, DataType::UINT8)
                );
            }
            v[0].manual_dep = v[1].manual_dep = true;
            auto &block = blocks[rank];
            block.add_inout(v[0]);
            block.add_input(v[1]);
            block.add_scalar(
                rank, device, group, mode, batches, following, prefix, (writer_mask & (1u << i)) ? home : 0
            );
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&block);
        }
    }
    return graph.call(
        *panels[0],
        [&](const ChipTaskArgs &) {
            orchestration::define_group(group, members, true);
            CoreTaskArgs invocation;
            invocation.launch_spec.set_block_num(BlockCount);
            invocation.launch_spec.set_require_sync_start(true);
            orchestration::submit(format.kernel, invocation, launch);
        },
        incoming
    );
}
}  // namespace dsv41::compressor
