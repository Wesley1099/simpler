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
#include "deploy.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "bindings.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    const auto hc =
                   orchestration::RankSegments{
                       {native_bindings::hc0(root), native_bindings::hc1(root), native_bindings::hc2(root),
                        native_bindings::hc3(root)}
                   },
               qkv =
                   orchestration::RankSegments{
                       {native_bindings::qkv0(root), native_bindings::qkv1(root), native_bindings::qkv2(root),
                        native_bindings::qkv3(root)}
                   },
               cache =
                   orchestration::RankSegments{
                       {native_bindings::cache0(root), native_bindings::cache1(root), native_bindings::cache2(root),
                        native_bindings::cache3(root)}
                   },
               hidden =
                   orchestration::RankSegments{
                       {native_bindings::hidden0(root), native_bindings::hidden1(root), native_bindings::hidden2(root),
                        native_bindings::hidden3(root)}
                   },
               qr =
                   orchestration::RankSegments{
                       {native_bindings::qr0(root), native_bindings::qr1(root), native_bindings::qr2(root),
                        native_bindings::qr3(root)}
                   },
               query = orchestration::RankSegments{
                   {native_bindings::query0(root), native_bindings::query1(root), native_bindings::query2(root),
                    native_bindings::query3(root)}
               };
    const auto qa = native_bindings::qa(root);
    orchestration::Composition graph;
    mla_prolog::deploy(
        graph, hc.args(), qa->value, qkv.args(), cache.args(), hidden.args(), qr.args(), query.args()
    );
}
