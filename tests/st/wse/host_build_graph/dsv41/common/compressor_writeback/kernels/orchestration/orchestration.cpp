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
#include "../../../orchestration/native_arguments.h"
#include "../../../compressor_direct.h"
#include "../../../../operators/k/kernels/orchestration/deploy.h"
#include "../../../../operators/q/kernels/orchestration/deploy.h"
#include "../../../../operators/weights/kernels/orchestration/deploy.h"
#include "../../../../operators/retrieval/kernels/orchestration/deploy.h"
#include "deploy.h"
#include "../../../orchestration/native_arguments.h"
#include "bindings.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    orchestration::Composition graph;
    orchestration::Tasks ready;
    if (native_bindings::pool(root)->value.tensor_count()) {
        const auto compression = orchestration::Panels{
            {native_bindings::compressor0(root), native_bindings::compressor1(root), native_bindings::compressor2(root),
             native_bindings::compressor3(root)}
        };
        const auto pool = native_bindings::pool(root);
        const auto rows = pool->value.scalar<unsigned>(0);
        if (rows != 4 && rows != 8) throw std::invalid_argument("invalid writeback compression format");
        const auto format = rows == 8 ? compressor::Format{60, 40, 8} : compressor::Format{61, 320, 4};
        const auto &home = pool->value.tensor(0).ref();
        ready = compressor::deploy_direct(graph, compression.args(), format, home.buffer.addr + home.start_offset);
    }
    auto key = native_bindings::key(root), probe = native_bindings::probe(root);
    ready = k::deploy(graph, key->value, ready, true);
    ready = compressor_writeback::deploy_direct(graph, probe->value, ready);
    if (native_bindings::next_key(root)->value.tensor_count()) {
        auto following = native_bindings::next_key(root), next = native_bindings::next_probe(root);
        ready = k::deploy(graph, following->value, ready, true);
        ready = compressor_writeback::deploy_direct(graph, next->value, ready);
    }
    if (native_bindings::scan0(root)->value.tensor_count()) {
        auto weights = native_bindings::idx_weights(root);
        const auto projected_w = graph.call(weights->value, weights::submit_direct);
        const auto qb = orchestration::Panels{
            {native_bindings::idx_qb0(root), native_bindings::idx_qb1(root), native_bindings::idx_qb2(root),
             native_bindings::idx_qb3(root)}
        };
        const auto projected_q = q::deploy_direct(graph, qb.args(), {});
        const auto post = orchestration::Panels{
            {native_bindings::idx_post0(root), native_bindings::idx_post1(root), native_bindings::idx_post2(root),
             native_bindings::idx_post3(root)}
        };
        const auto projected = q::deploy_direct(graph, post.args(), orchestration::joined(projected_q, projected_w));
        const auto scan = orchestration::Panels{
            {native_bindings::scan0(root), native_bindings::scan1(root), native_bindings::scan2(root),
             native_bindings::scan3(root)}
        };
        retrieval::deploy_direct(graph, scan.args(), orchestration::joined(ready, projected));
    }
}
