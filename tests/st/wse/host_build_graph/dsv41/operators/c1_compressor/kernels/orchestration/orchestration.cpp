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
#if __has_include("bindings.h")
#include "bindings.h"
#endif

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    uint64_t home = 0;
#if __has_include("bindings.h")
    const dsv41::orchestration::Panels panels{
        {native_bindings::panel0(root), native_bindings::panel1(root), native_bindings::panel2(root),
         native_bindings::panel3(root)}
    };
    auto pool = native_bindings::pool(root);
    if (pool->value.tensor_count()) {
        const auto &tensor = pool->value.tensor(0).ref();
        if (tensor.dtype != DataType::UINT8 || tensor.ndims != 2 || tensor.shapes[1] != 320 || !tensor.is_contiguous)
            throw std::invalid_argument("invalid compressor main pool");
        home = tensor.buffer.addr + tensor.start_offset;
    }
    const auto args = panels.args();
#else
    std::array<ChipTaskArgs, 4> panels;
    dsv41::compressor::split_chip_args(root, panels);
    const std::array<const ChipTaskArgs *, 4> args{&panels[0], &panels[1], &panels[2], &panels[3]};
#endif
    dsv41::orchestration::Composition graph;
    dsv41::c1_compressor::deploy(graph, args, home);
}
