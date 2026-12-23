# DSv4.1 R6–R8 修改版方案 Review 评估

这份文档用于评估最新的 R6–R8 参数预算与 SRAM Window 方案，方便单独复制到 Review 讨论中。它不修改原始设计文档。

## 总体结论

修改版方案比上一版严谨很多，已经可以作为设计讨论基线。它补充了 Panel 清理标准、L1/L2/L3 分层、NativeBindings 边界、Q/K 范围和逐算子预算。

落地前仍需收紧 7 个地方。主要问题集中在预算数字的证据、远端 source metadata 和 NativeBindings 代码生成边界。

## 1. 范式 A/B 的方向成立

范式 A 使用完整 Frame 加固定 offset，适合固定布局的独立算子。

范式 B 使用唯一物理 Window 加内部 `ViewDesc`，适合 Layer、Q/K 和动态驻留场景。

`ViewDesc` 只要满足以下条件，就不会违反 R6：

- 只存在于 C++ 编排内部。
- 不重新封装成 `ChipTaskArgs`。
- 不携带重复模型 Tensor。
- 只描述 Window、offset、shape、stride、权限和必要 metadata。

## 2. `<=208` 应该是目标，不应该是硬约束

R6 的硬约束是：

```text
Tensor + Scalar <= 256
Scalar <= 128
```

`<=208` 可以作为安全余量目标。当前证据不足以证明所有模式都能达到这个目标，尤其是以下场景：

- HC QA/FFN 的远端 resident 输入
- WO Projection 的远端 codes/scales
- C1/C2 双 Batch 的 cache 和 prefix
- Layer 跨阶段 Window 并集

验收条件应区分两层：

- 硬性条件是 `Tensor + Scalar <= 256` 和 `Scalar <= 128`
- 目标条件是预留明确 ABI 余量
- 每个算子每种模式都必须用真实 Root 构造实测并回填

## 3. Gate / FFN 的预算方向正确，但编码改动不只是压缩

Gate 的 32 bit rank word 设计可以成立，FFN 也可以统一成相同协议。Gate 当前 role word 还包含以下字段：

- owner
- score
- slot
- lane
- routed row 数

把 routed row 数移入公共 Header 后，需要同时修改：

- Host `words` 构造
- C++ role word 解包
- `role_arguments.h`
- Gate/FFN 的负例校验
- 依赖 `words` 的测试和输出审计

这项不能只改打包函数，需要作为完整 ABI 修改验证。

## 4. HC QA/FFN 的 remote source metadata 还不够

方案中写了 `resident_mask` 和 `source_mask`，但 mask 只能说明字段是否远端，无法单独说明：

- 远端字段位于哪个物理 Core
- 对应哪个 Root Window
- 使用哪个 offset
- 读写权限是什么

HC QA 至少需要为 x、pre_mix 记录远端来源的物理 Core 或 Window index。HC FFN 的 residual、attention、coeff 也需要类似信息。

建议把 source metadata 定义成：

```text
source_kind
source_window_index
source_offset
source_shape
source_direction
```

这些字段可以压缩成 Root Scalar 或内部 `ViewDesc`，不能只保留一个 bit mask。

## 5. C1/C2 的 `80 + 13` 需要增加前置条件

这个预算只有在以下条件都满足时成立：

- 完整 Frame 包含 x0
- 双 Batch 的 x1 也位于同一 Frame，或者可以由固定 offset 恢复
- prefix 不需要额外外部 Tensor
- cache/pool 使用范式 B 的唯一 Window Root
- resident source 不引入无法由物理 Window 恢复的独立 Tensor

当前 C1 会把 Frame 截断到 `workspace`，C2 的 x/source 字段也会根据输入模式动态出现。因此 `80 + 13` 应写成独立 Host 模式的目标预算，驻留和 Cache 模式需要单独核算。

## 6. Engram 的三种模式拆分是正确的

需要分别核算以下模式：

- Host-init x
- 外部 resident x
- Layer 驻留 x/y

Directory 位于 Frame 尾部，按 offset 恢复的方向成立。还需要验证 y 为外部 `targets` 时的处理。y 不在当前 Frame 内时，必须使用外部 Window 或 Layer 的 Window Root。

当 x 是外部 resident 输入时，需要验证 x 是否与 owner Frame 同 Core，不能默认总能降到 80 Tensor。

## 7. Window Cache 和 WO Projection 的 Window 并集需要实测

这两个算子的预算不能只由逻辑数量推导：

- Window Cache 的 compute Core 和 receiver Core 可能重叠，也可能因为显式重排产生更大的并集。
- WO Projection 的本地权重、远端 codes/scales 和 exchange 目标需要分别判断是否属于同一 Window。
- `INOUT` Window 与纯 `INPUT` Window 的排序需要继续沿用现有 `NativeBindings` 规则。

方案已经写出正确的核算方向，落地时需要把实际 Window index 和权限写入 UT。

## 8. NativeBindings 的改造边界成立

可以保留的职责包括：

- Window 发现与去重
- offset、shape、stride 校验
- `IN`/`INOUT` 权限检查
- `disjoint`/`live` 检查
- retained 生命周期
- Worker、Batch、Callable 一致性

需要移除的职责包括：

- 四个 `NativeArguments`
- `panel0..3`、`segment0..3`、`storage0..3`
- 为绕过中间 256 限制而生成的重复参数
- 独立固定布局算子的实例级 codegen

## 结论

修改版方案可以作为新的设计基线，前提是补齐以下三项：

1. 把 `<=208` 改成安全余量目标，把 `<=256` 保留为硬上限。
2. 给 HC QA/FFN、WO Projection 和 C1/C2 补齐远端 source 的 Window、offset 和权限 metadata。
3. 把目标预算和已验证预算分开，最终由 Root 构造 UT 回填。

这版已经解决了上一版最严重的换名绕过问题，后续重点是证明每个模式的真实 Root 参数和 Window 权限。
