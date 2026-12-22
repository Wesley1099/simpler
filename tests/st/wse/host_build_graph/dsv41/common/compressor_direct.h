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

inline void split_chip_args(const ChipTaskArgs &root, std::array<ChipTaskArgs, 4> &panels) {
    constexpr unsigned PanelBlocks = 20, Header = 3, PlacementWords = 10;
    if (root.scalar_count() != Header + PlacementWords) throw std::invalid_argument("invalid compressor root scalars");
    const auto batches = root.scalar<unsigned>(2);
    if (batches == 0 || batches > 2 || root.tensor_count() != 80 * (batches + 1))
        throw std::invalid_argument("invalid compressor root Tensors");
    for (unsigned shard = 0; shard < panels.size(); ++shard) {
        auto &args = panels[shard];
        std::array<uint64_t, 3> packed{};
        for (unsigned i = 0; i < PanelBlocks; ++i) {
            const auto rank = shard * PanelBlocks + i;
            const auto offset = rank * (batches + 1);
            args.add_inout(root.tensor(offset).ref());
            for (unsigned batch = 0; batch < batches; ++batch)
                args.add_input(root.tensor(offset + batch + 1).ref());
            const auto core = physical_core_id(root, Header, rank, 0);
            packed[i / 8] |= uint64_t(core) << (8 * (i % 8));
        }
        for (unsigned field = 0; field < Header; ++field)
            args.add_scalar(root.scalar<uint64_t>(field));
        args.add_scalar(shard * PanelBlocks, 0, 0);
        for (auto word : packed)
            args.add_scalar(word);
    }
}

inline uint64_t activation(const Tensor &tensor, unsigned table_bytes) {
    const auto dtype = tensor.dtype;
    if (!tensor.is_contiguous ||
        !((dtype == DataType::UINT8 && tensor.nbytes() == table_bytes) ||
          (dtype == DataType::BFLOAT16 && tensor.ndims == 2 && tensor.shapes[0] == 8 && tensor.shapes[1] == 64)))
        throw std::invalid_argument("invalid direct compressor activation");
    return tensor.buffer.addr + tensor.start_offset * get_element_size(dtype);
}

inline uint64_t destination(const Tensor &tensor, unsigned rows) {
    if (!tensor.is_contiguous || tensor.dtype != DataType::BFLOAT16 || tensor.ndims != 2 || tensor.shapes[0] != rows ||
        tensor.shapes[1] != 64)
        throw std::invalid_argument("invalid direct compressor destination");
    return tensor.buffer.addr + tensor.start_offset * sizeof(uint16_t);
}

inline orchestration::Tasks deploy_direct(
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
            throw std::invalid_argument("invalid direct compressor panel");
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
