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

#include "orchestration_api.h"
#include <cstdint>
#include <stdexcept>

namespace dsv41::orchestration {

inline uint64_t role_word(const ChipTaskArgs &root, unsigned rank) {
    constexpr unsigned Blocks = 120, Header = 3, Packed = Header + Blocks / 2;
    const auto tensors = root.tensor_count(), scalars = root.scalar_count();
    if (tensors < Blocks || tensors > 144 || scalars < Packed)
        throw std::invalid_argument("invalid role frame arguments");
    if (rank >= Blocks) throw std::invalid_argument("invalid role rank");
    return uint32_t(root.scalar<uint64_t>(Header + rank / 2) >> (32 * (rank % 2)));
}

}  // namespace dsv41::orchestration
