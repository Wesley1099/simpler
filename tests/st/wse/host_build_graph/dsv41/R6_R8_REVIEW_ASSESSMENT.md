# DSv4.1 R6–R8 整改方案 Review 评估

这份文档用于单独复制到 Review 讨论中。它评估最新的 R6–R8 整改方案，不替代参数布局设计文档。

## 总体结论

方案的总体架构方向合理。三层参数模型、范式 A/范式 B、删除四段中间 `ChipTaskArgs`、保留 `NativeBindings` 的 SRAM Window 校验职责，这些设计可以作为后续实现基础。

方案暂时不能直接作为最终实现基线。预算数字、Panel 清理状态和 NativeBindings 的代码生成边界还需要收紧。

## 1. 需要保留的设计结论

- L1 是 Host → Chip Root 参数，必须满足当前 Tensor 和 Scalar 上限。
- L2 是 C++ 编排内部 View，可以超过 256 个，但不能重新装入中间 `ChipTaskArgs`。
- L3 是原有 Core Task 参数，计算阶段、Group、归约顺序和生产者依赖保持不变。
- `NativeBindings` 可以继续负责物理 Window、offset、读写方向、生命周期和 retained allocation 校验。
- `NativeBindings` 不应继续以四个阶段入口承载重复模型参数。

## 2. 预算数字的核验状态

部分数字属于设计目标，不能直接标成已验证结果。

| 项目 | 当前判断 |
| --- | --- |
| Gate / FFN | 当前 resident 压缩协议约为 144 Tensor + 66 Scalar，合计约 210。`120 + 64` 和 `120 + 63` 需要统一 rank word 后再实测 |
| Window QKV | 104 个完整 Frame 的方向合理。显式 placement 的 119 总槽位需要按最终 Root 构造验证 |
| WO Input | 64 个 Arena 加 Attention 的方向合理。Rotation 是否完全可由 Arena 恢复、远端 Replica 数量和 Scalar 数仍需核算 |
| Engram | Host-init x、外部 x 和 Layer 驻留 y 必须分开预算。`80 + 12`、`160 + 12` 和 Window Root 不能合并成一个模式 |
| C1/C2 | `80 + 13` 只可作为 Frame 已包含 Activation 的独立模式目标。双批驻留是否共享 Window 仍需验证 |
| Q/K | 需要同时列出 Tensor、Scalar、Cache destination 和 placement metadata。Qwen 是否属于排除范围需要显式说明 |

“所有算子最坏不超过 208”目前缺少逐模式 Root 构造证据，应作为验收目标，不能作为现状结论。

## 3. Panel 清理的结构性标准

把 `panel0..3` 改成 `segment0..3` 只属于命名清理。下面的结构仍然属于四段中间参数容器：

```cpp
std::array<std::unique_ptr<NativeArguments>, 4>
```

R5/R6.3 真正完成时需要满足以下条件：

- C++ 入口只接收一个 Root。
- C++ 直接按 rank 循环构造 Core Task。
- 不再保存四个 `NativeArguments`。
- 不再调用 `add("segment0"...` 到 `add("segment3"...`。
- 不再存在 `join_panels`、`split_chip_args` 或功能等价的四段拆分实现。

## 4. NativeBindings 的保留与移除边界

可以保留的职责包括：

- 物理 Window 发现。
- Root Window 去重。
- `IN`/`INOUT` 检查。
- retained 生命周期检查。
- Worker、Batch 和 Callable 身份校验。

需要移除的职责包括：

- 生成四个阶段 `NativeArguments`。
- 生成四个阶段入口函数。
- 为突破中间 `ChipTaskArgs` 上限而保存重复 Scalar 或 Tensor 描述。
- 根据每次独立算子布局重新编译 Chip Callable。

同一物理 Window 同时存在读写区域时，Root 可以标记为 `INOUT`。子区间的只读保护继续由 `disjoint`、`live` 和 retained 生命周期校验负责。

## 5. 实施前的硬性修订

1. 补充覆盖默认、显式重映射、resident、双批和 Layer 的完整 Tensor/Scalar 预算表。
2. 明确 Q、K 是否落在 Qwen 排除范围内。
3. 将 `ViewDesc` 限定为 C++ 内部编排描述，禁止它重新形成中间 `ChipTaskArgs`。
4. 以结构性标准判断 Panel 清理完成，命名修改不能计入完成。

## 6. 对具体算子的判断

### Gate / FFN

当前压缩协议并未直接造成 `267 > 256` 的实际溢出。resident 模式会使用压缩 rank word，但仍然保留两套 Scalar 协议。需要统一编码格式，并重新验证默认、重排和 resident 三种 Root。

### Window QKV

QKV Frame 已经包含 KV 目录区域。Root 传完整 Frame、C++ 用固定 offset 恢复目录的方向成立。104 Frame 和显式 placement 的 Scalar 预算需要通过最终 Root 构造实测。

### WO Input

Attention 去重方向成立。Rotation 是否全部位于本地 Arena、远端 Replica 是否可以按物理 Window 去重，以及公共 Scalar 是否能压缩到统一格式，还需要逐模式核算。

### Engram

Directory 位于 Frame 尾部，按 offset 恢复的方向成立。Host-init x、外部 x 和 Layer 驻留 y 的参数布局不同，必须分别给出预算。不能用一个 `80 + 12` 覆盖所有模式。

### C1/C2 Compressor

独立模式可以考虑完整 Frame + 固定 offset。当前 C1/C2 仍然存在独立 ABI 和 resident ABI 两条路径，双批是否共享物理 Window、prefix 和 pool 是否引入额外 Window，需要先验证再统一。

### Q / K

Q 的 360 个内部 View 可以在 C++ 内部构造，Root 保持物理 Window。K 还需要把 Cache destination、placement metadata 和 Scalar 单独核算。Qwen 排除范围必须在方案中显式标注。

### HC QA / HC FFN / Window Cache / WO Projection

固定 Frame offset + SRAM Window Root 的方向成立。每个算子还需要列出本地字段、远端字段、source mask、物理 Core 映射和 Window 权限，不能只写“按 layout.h 恢复”。
