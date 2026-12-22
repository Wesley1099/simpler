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
inline constexpr unsigned Tensors = 20 + 60;

inline orchestration::Tasks deploy_direct(
    orchestration::Composition &graph, const std::array<const ChipTaskArgs *, 4> &panels,
    const orchestration::Tasks &incoming = {}
) {
    const auto device = rt_wse_device_id(), id = panels[0]->scalar<unsigned>(0);
    if (id >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid direct HC FFN Group");
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(80);
    std::vector<std::array<Tensor, 4>> views(80);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {id};
    for (unsigned shard = 0; shard < panels.size(); ++shard) {
        const auto &args = *panels[shard];
        if (args.tensor_count() != Tensors || args.scalar_count() != 21 || args.scalar<unsigned>(0) != id)
            throw std::invalid_argument("invalid direct HC FFN arguments");
        for (unsigned i = 0; i < 20; ++i) {
            const unsigned rank = shard * 20 + i, word = args.scalar<unsigned>(i + 1);
            const unsigned core = word & 255, mask = word >> 8;
            if (mask >= 8) throw std::invalid_argument("invalid direct HC FFN peer mask");
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            auto &v = views[rank];
            auto &block = blocks[rank];
            v[0] = args.tensor(i).ref();
            v[0].manual_dep = true;
            block.add_inout(v[0]);
            unsigned extent = layout::INPUTS;
            constexpr unsigned bytes[] = {4096, 1024, 768};
            for (unsigned field = 0; field < 3; ++field) {
                auto &source = v[field + 1];
                source = args.tensor(20 + 3 * i + field).ref();
                if (!source.is_contiguous || source.nbytes() != bytes[field] ||
                    source.dtype != (field == 2 ? DataType::FLOAT32 : DataType::BFLOAT16))
                    throw std::invalid_argument("invalid direct HC FFN activation");
                if (mask & (1u << field)) extent += bytes[field];
                source.manual_dep = true;
                block.add_input(source);
            }
            if (v[0].nbytes() != extent || v[0].dtype != DataType::UINT8 || !v[0].is_contiguous)
                throw std::invalid_argument("invalid direct HC FFN frame");
            block.add_scalar(rank, device, id, mask);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&block);
        }
    }
    return graph.call(
        *panels[0],
        [&](const ChipTaskArgs &) {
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
