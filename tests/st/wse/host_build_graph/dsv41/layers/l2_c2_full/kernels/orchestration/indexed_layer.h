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
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../../operators/q/kernels/orchestration/deploy.h"
#include "scan_attention.h"
#include "../../../../operators/weights/kernels/orchestration/deploy.h"
#include "../../../l0_swa/kernels/orchestration/deploy.h"

namespace dsv41::indexed_layer {
template <class DeployCache>
inline void deploy_direct(orchestration::Composition &graph, const ChipTaskArgs &root, DeployCache deploy_cache) {
    using namespace dsv41;
    using orchestration::joined;
    using orchestration::Panels;
    namespace b = indexed_bindings;
    orchestration::Tasks ready;
#if DSV41_ENGRAM
    const Panels engram_args{{b::engram0(root), b::engram1(root), b::engram2(root), b::engram3(root)}};
    ready = engram::deploy_direct(graph, engram_args.args());
#endif
    auto front_args = b::front(root);
    const auto front = mla_prolog::bind_front(front_args->value);
    const auto norm = hc_qa::direct_phase(graph, front.hc.args(), true, ready);
    const auto delivered = mla_prolog::direct_delivery(graph, front.hidden.args(), 229, norm);
    const auto kv = window_qkv::direct_phase(graph, front.qkv.args(), false, delivered);
    const auto updated = window_cache::direct_phase(graph, front.cache.args(), false, kv);

    const auto stored = deploy_cache(graph, root, norm);
    auto w = b::idx_weights(root);
    const auto weights_ready = graph.call(w->value, weights::submit_direct, norm);

    const auto projected = hc_qa::direct_phase(graph, front.hc.args(), false, delivered);
    const auto normalized = graph.call(front.qa->value, qa_norm::deploy_direct, projected);
    const auto qr = mla_prolog::direct_delivery(graph, front.qr.args(), 226, normalized);
    const auto query = window_qkv::direct_phase(graph, front.qkv.args(), true, qr);
    const Panels qb_args{{b::idx_qb0(root), b::idx_qb1(root), b::idx_qb2(root), b::idx_qb3(root)}};
    const auto qb = q::deploy_direct(graph, qb_args.args(), qr);
    const auto visible =
        mla_prolog::direct_delivery(graph, front.query.args(), 216, joined(query, joined(qb, weights_ready)));
    const auto window = window_cache::direct_phase(graph, front.cache.args(), true, updated);
    const Panels post_args{{b::idx_post0(root), b::idx_post1(root), b::idx_post2(root), b::idx_post3(root)}};
    const auto post = q::deploy_direct(graph, post_args.args(), joined(visible, joined(qb, weights_ready)));
    const auto attended = deploy_scan_attention(graph, root, stored, post, visible, window);
    l0_swa::deploy_output_ffn_direct(graph, root, attended);
}
}  // namespace dsv41::indexed_layer
