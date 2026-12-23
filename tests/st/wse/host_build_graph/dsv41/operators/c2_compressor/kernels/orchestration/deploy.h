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
#include "../../../../common/compressor_direct.h"

namespace dsv41::c2_compressor {
inline orchestration::Tasks deploy_root(
    orchestration::Composition &graph, const ChipTaskArgs &root, uint64_t home,
    const orchestration::Tasks &incoming = {}
) {
    return compressor::deploy_root(graph, root, {61, 320, 4}, home, incoming);
}

inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const std::array<const ChipTaskArgs *, 4> &panels, uint64_t home,
    const orchestration::Tasks &incoming = {}
) {
    return compressor::deploy(graph, panels, {61, 320, 4}, home, incoming);
}
}  // namespace dsv41::c2_compressor
