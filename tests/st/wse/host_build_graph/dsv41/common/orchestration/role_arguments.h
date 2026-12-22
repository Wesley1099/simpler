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
#include <cstdint>
#include <stdexcept>

namespace dsv41::orchestration {

inline void unpack_role_arguments(const ChipTaskArgs &root, std::array<ChipTaskArgs, 4> &panels) {
    constexpr unsigned Blocks = 120, PerPanel = 30, Header = 3, Packed = Header + Blocks / 2;
    const auto tensors = root.tensor_count(), scalars = root.scalar_count();
    const bool packed = scalars != Header + Blocks;
    if (tensors < Blocks || tensors > 144 || (packed && (scalars < Packed || scalars > Packed + 3)))
        throw std::invalid_argument("invalid role frame arguments");

    std::array<uint64_t, Blocks> words{};
    for (unsigned rank = 0; rank < Blocks; ++rank)
        words[rank] = packed ? uint32_t(root.scalar<uint64_t>(Header + rank / 2) >> (32 * (rank % 2))) :
                               root.scalar<uint64_t>(Header + rank);
    if (packed) {
        for (unsigned i = Packed; i < scalars; ++i) {
            const auto extension = root.scalar<uint64_t>(i);
            const unsigned rank = extension & 255;
            if (rank >= Blocks || (words[rank] >> 32)) throw std::invalid_argument("invalid role frame extension");
            words[rank] |= (extension >> 8) << 32;
        }
    }
    for (unsigned panel = 0; panel < panels.size(); ++panel) {
        auto &args = panels[panel];
        for (unsigned i = 0; i < PerPanel; ++i)
            args.add_inout(root.tensor(panel * PerPanel + i).ref());
        for (unsigned i = 0; i < Header; ++i)
            args.add_scalar(root.scalar<uint64_t>(i));
        for (unsigned i = 0; i < PerPanel; ++i)
            args.add_scalar(words[panel * PerPanel + i]);
    }
}

}  // namespace dsv41::orchestration
