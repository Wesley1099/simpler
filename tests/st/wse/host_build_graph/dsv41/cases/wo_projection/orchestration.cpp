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
#include "../../common/orchestration/composition.h"
#include "../../common/orchestration/native_arguments.h"
#include "../../operators/wo_input/kernels/orchestration/deploy.h"
#include "../../operators/wo_projection/kernels/orchestration/deploy.h"
#include "../../operators/hc_ffn/kernels/orchestration/deploy.h"
#include "bindings.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    dsv41::orchestration::Composition graph;
    using dsv41::orchestration::RankSegments;
    namespace b = native_bindings;
    const RankSegments pack{{b::pack0(args), b::pack1(args), b::pack2(args), b::pack3(args)}};
    const RankSegments wo{{b::wo0(args), b::wo1(args), b::wo2(args), b::wo3(args)}};
    const RankSegments hc{{b::hc0(args), b::hc1(args), b::hc2(args), b::hc3(args)}};
    const auto packed = dsv41::wo_input::deploy(graph, pack.args());
    const auto projected = dsv41::wo_projection::deploy(graph, wo.args(), packed);
    dsv41::hc_ffn::deploy(graph, hc.args(), projected);
}
