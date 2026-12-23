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
#include "deploy.h"
#include "mla_bindings.h"

namespace dsv41::mla_prolog {
using orchestration::RankSegments;

struct BoundFront {
    RankSegments hc, qkv, cache, hidden, qr, query;
    std::unique_ptr<orchestration::NativeArguments> qa;
};

inline BoundFront bind_front(const ChipTaskArgs &root) {
    namespace b = dsv41::mla_prolog::bindings;
    return {
        {{b::hc0(root), b::hc1(root), b::hc2(root), b::hc3(root)}},
        {{b::qkv0(root), b::qkv1(root), b::qkv2(root), b::qkv3(root)}},
        {{b::cache0(root), b::cache1(root), b::cache2(root), b::cache3(root)}},
        {{b::hidden0(root), b::hidden1(root), b::hidden2(root), b::hidden3(root)}},
        {{b::qr0(root), b::qr1(root), b::qr2(root), b::qr3(root)}},
        {{b::query0(root), b::query1(root), b::query2(root), b::query3(root)}},
        b::qa(root),
    };
}

inline orchestration::Tasks deploy_bound_direct(
    orchestration::Composition &graph, const ChipTaskArgs &root, const orchestration::Tasks &incoming = {}
) {
    const auto front = bind_front(root);
    return deploy(
        graph, front.hc.args(), front.qa->value, front.qkv.args(), front.cache.args(), front.hidden.args(),
        front.qr.args(), front.query.args(), incoming
    );
}
}  // namespace dsv41::mla_prolog
