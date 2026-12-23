# DSv4.1 R6–R8 参数与 SRAM Window 整改方案

本文说明本轮整改的设计边界、算子参数布局、代码修改动作和验收方式。Qwen 入口不在本轮范围内。

## 1. 目标和边界

本轮只解决 4 Device 迁移到 1 Device 后的参数组织问题。

Host 侧每个算子只提交一个 Chip Root。Root 只携带模型结构真正需要的参数，不能把四个旧 Task 的参数直接拼接。公共 SRAM Window、共享 GM Tensor 和公共 Scalar 只出现一次。逻辑 rank、算法 Group、生产者依赖和并行关系继续保留。

本轮不做以下事情：

- 不扩大 `CHIP_MAX_TENSOR_ARGS`。
- 不扩大 `CHIP_MAX_SCALAR_ARGS`。
- 不修改 `ChipCallable` 的公共 Signature 容量。
- 不修改公共 `worker.py`。
- 不为容纳重复参数增加二级参数表。

## 2. R6 的实现规则

### 2.1 三种参数数量必须分开统计

| 层次 | 含义 | 本轮处理 |
| --- | --- | --- |
| Host → Chip Root | Host 实际一次下发的 Tensor 和 Scalar | 只保留去重后的 Window、外部 Tensor 和公共元数据 |
| Chip 编排内部 View | C++ 根据 Root Window、Frame offset 和 rank 恢复的视图 | 可以构造，不计入 Host Root 参数数量 |
| Core Task 参数 | 每个 Core Task 的输入输出和 Scalar | 保持原阶段计算契约，不改变算法顺序 |

编排内部需要 80 个或 120 个视图时，不能直接推导出 Host 必须下发同样数量的独立描述符。C++ 应优先从一个真实 Window 通过固定 offset 恢复视图。

### 2.2 参数分类

每个算子按下面五类核算参数：

1. 全局 SRAM Window。由物理 Core 唯一决定，只下发一次。
2. 共享 GM Tensor。多个 rank 引用同一对象时只保留一份。
3. 公共 Scalar。Group、模式、批次数、epsilon 等只保留一份。
4. Device、Child 和旧的局部 Core 信息。删除，不再作为算法参数传递。
5. Owner 独立参数。只有不同 rank 确实使用不同数据或视图时才保留。

## 3. R7 的 NativeBindings 边界

`NativeBindings` 保留为原有 SRAM Window 方案的一部分，职责限定为以下内容：

- 记录真实物理 Core 的 SRAM Window。
- 校验 Tensor View 是否属于正确 Window。
- 校验 offset、shape、stride、读写方向和 retained allocation。
- 在提交前验证 Worker、SRAM batch、Window 和 Callable 仍然有效。
- 管理固定 Window 的生命周期和完成确认。

`NativeBindings` 不应被用来重复携带四份模型参数。需要编排阶段视图时，C++ 应使用 Root Window 加固定 Frame offset 恢复。阶段内部的 rank 顺序可以保留，不能再把它解释成四个 Device、四个 Child 或四个独立 Host 任务。

## 4. R8 各算子修改动作

### 4.1 Gate

当前 Root 由 120 个 rank Frame、去重后的生产者 Window、3 个公共 Scalar 和 rank word 组成。

修改动作：

- 删除独立入口的旧 rank segment 参数构造。
- Root 只保留一次 Group、capacity 和 external row 元数据。
- C++ 直接按 rank 读取 Frame，并由 rank word 得到物理 Core。
- 生产者 Window 按物理 Core 去重。
- 保留 Gate → FFN 的生产者依赖。

### 4.2 FFN

参数布局与 Gate 对齐。

修改动作：

- 删除独立入口的旧 rank segment 参数构造。
- Root 只携带一次 Group、capacity 和 keep-down 标志。
- C++ 按 rank 恢复 Frame、输入和输出视图。
- 保留 Expert Group、Reduction 顺序和 Gate 输出依赖。

### 4.3 Window QKV

Root 预算为 144 Tensor，Scalar 为 2 或显式 placement 所需数量。

修改动作：

- Query、Key、Directory 按逻辑 rank 直接排列。
- 共享 Group 和模式 Scalar 只出现一次。
- 删除 Host 侧四段参数再合并的步骤。
- C++ 直接从统一 Root 构造 Query 和 KV Core Task。

### 4.4 WO Input

Root 包含 128 个基础 Tensor，Attention 输入最多额外携带 16 个视图。

修改动作：

- Arena、Rotation、Attention 和 packet 输入按 Root 固定顺序排列。
- Attention 输入只下发一次。
- C++ 按 rank 和固定 slice 恢复 8 个 Attention 子视图。
- 保留 local packet Group 和原有同步关系。

### 4.5 WO Projection

WO Projection 的完整阶段视图数量较大，不能通过拼接四段参数解决。

修改动作：

- Root 只提交真实 SRAM Window 和必要的 placement metadata。
- Arena、Table 和 projection field 从 Frame offset 恢复。
- projection mask、Group 和物理 Core 映射压缩为紧凑 Scalar。
- 删除依赖四段参数表恢复视图的入口代码。

### 4.6 HC QA

HC QA 的 Arena 已包含 `x`、`pre_mix`、权重、统计和输出区域。Root 应优先携带 Arena Window，C++ 根据固定 offset 恢复内部字段。

修改动作：

- 不重复下发 Arena、Table 和 Arena 内字段的多个 Tensor 描述符。
- 仅对确实来自其他物理 Window 的 resident 输入保留必要 Window metadata。
- Group、epsilon、mask 和 placement 只各保留一份。
- 两个阶段继续使用同一 Root 和原有依赖。

### 4.7 HC FFN

HC FFN 的每个 rank 使用一个 Frame。Residual、Attention 和 Coeff 如果位于本地 Frame，直接按 `layout.h` offset 恢复。如果来自其他物理 Window，只保留 Window 和紧凑的 rank metadata。

修改动作：

- 删除四段 TaskArgs 的重复参数组织。
- 不把 80 个 Frame 再展开成 240 个独立输入描述符。
- 通过 Frame offset 和 source mask 恢复 Core Task 输入。
- 保留 80 个逻辑 rank、peer mask、统计依赖和原 Kernel ID。

### 4.8 Window Cache

Window Cache 的 Shard、Window、Slots 和 Tables 都有固定布局。

修改动作：

- Root 只携带真实物理 Window。
- C++ 根据固定 offset 恢复 Shard、Cache Window、Slots 和 Tables。
- compute Core 和 selected Core 的映射使用统一的 8 bit physical Core metadata。
- 不再为每个旧 rank segment 生成一份参数表。

### 4.9 Engram

Engram 独立入口使用 80 个 Frame、Residual 和 Directory 视图。Frame 尾部已经包含部分可恢复字段。

修改动作：

- 保留独立入口一次 Root 下发。
- 按 Frame offset 恢复 Directory 和输出区域。
- `lookup_outputs` 保持运行时语义，不绑定到专用二进制。
- 80 个逻辑 owner 的顺序保持不变。

### 4.10 C1/C2 Compressor

单批 Root 为 160 Tensor，双批 Root 为 240 Tensor，Scalar 固定为 13。

修改动作：

- 直接入口按 rank 读取一个 Root。
- 删除 `split_chip_args`、四段直接参数拼接和重复公共 Scalar。
- 物理 Core 使用统一 8 bit 编码。
- 驻留模式继续使用原有 SRAM Window 生命周期，但不重复携带模型参数。

### 4.11 Retrieval、Indexer 和 Sparse Attention

修改动作：

- Retrieval 独立入口使用单 Root 和一次提交。
- Indexer 的 placement 使用统一的 8 bit Core word。
- Sparse Attention 保留算法 Group 和副本语义，Root 只携带实际 Window 和 metadata。
- 不把物理 Core、Child 或 Device ID 当成重复的模型参数。

## 5. Panel 清理规则

代码中不再使用 `Panels`、`panel0` 到 `panel3` 表达四 Device 或四个逻辑算法分组。需要受 ABI 限制保留 rank 区间时，统一称为 rank segment，只表示内部恢复顺序。

rank segment 不允许携带一份重复的 Group、Device、GM 或 Window 参数。Host 仍然只提交一个 Root，C++ 在同一编排调用中构造所有 Core Task。

## 6. 当前实现状态

| 项目 | 状态 |
| --- | --- |
| C1/C2 独立 Root | 已完成 |
| Gate/FFN 独立 Root | 已完成 |
| Retrieval 单 Device Root | 已完成 |
| 8 bit 物理 Core 编码 | 已完成 |
| `Panels`/`panel0`–`panel3` 命名清理 | 已完成 |
| HC QA 固定 Frame Root | 待完成 |
| HC FFN 固定 Frame Root | 待完成 |
| Window Cache 固定 Frame Root | 待完成 |
| WO Projection 固定 Frame Root | 待完成 |
| 整层 Root 的全链路回归 | 待完成 |

## 7. 验收标准

- 每个入口只有一次 Host Chip 提交。
- Host Root 中没有重复的公共 Scalar、共享 Window 或共享 GM Tensor。
- 不生成用于承载重复算子参数的二级参数表。
- 不扩大现有 Tensor、Scalar 和 Callable ABI 上限。
- 未选中的物理 Core 不产生 Core Task。
- Core 143 可以正常映射和提交。
- SRAM retained 输入不产生额外 H2D。
- L20 → L24 → L25 继续保持原有依赖和三次提交关系。
- 原有 Golden、负例和精度基线保持不变。

