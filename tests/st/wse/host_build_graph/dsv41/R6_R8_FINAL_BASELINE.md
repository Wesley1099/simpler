# DSv4.1 R6–R8 最终实现基线

本文作为 R6–R8 代码整改的最终实现基线。详细参数核算沿用 [R6_R8_ROOT_PARAMETER_LAYOUT.md](R6_R8_ROOT_PARAMETER_LAYOUT.md)，Review 结论沿用 [R6_R8_REVISED_DESIGN_REVIEW.md](R6_R8_REVISED_DESIGN_REVIEW.md)。

## 1. 硬约束

- 不修改 `CHIP_MAX_TENSOR_ARGS=256`、`CHIP_MAX_SCALAR_ARGS=128`、公共 `ChipCallable` ABI 和 `worker.py`。
- 每个入口的 Root 满足 `Tensor + Scalar <= 256` 且 `Scalar <= 128`。
- `<=208` 是安全余量目标，最终以真实 Root 构造 UT 回填，不是当前已验证结果。
- L2 编排内部可以构造超过 256 个 View，但不能重新装入中间 `ChipTaskArgs`。
- Root 只保留唯一物理 SRAM Window、共享 GM、公共 Scalar、必要 Owner 参数和统一 8 bit 物理映射。

## 2. 两种编排范式

### 范式 A

固定 Frame 布局的独立算子使用完整 Frame 和固定 offset。入口一次编译，C++ 按 rank 直接切片构造 Core Task。

### 范式 B

整层、Q/K 和跨 Core resident 输入使用唯一物理 Window Root。C++ 通过内部 `ViewDesc`/`SourceDesc` 恢复 View，不能把描述符重新封装成中间 `ChipTaskArgs`。

`NativeBindings` 只负责物理 Window 发现、去重、offset/shape/stride 校验、`IN`/`INOUT` 权限、`disjoint`/`live`、retained 生命周期和身份校验。它不再生成四段 `NativeArguments`，也不为独立固定布局算子做实例级 codegen。

## 3. 内部描述符规范

远端 resident 源不能只使用 bit mask。内部描述符至少记录：

```cpp
struct ViewDesc {
    uint8_t source_kind;
    uint16_t source_window_index;
    uint32_t source_offset;
    uint8_t dtype;
    uint8_t ndims;
    uint32_t shape[5];
    uint32_t stride[5];
    uint8_t source_direction;
};
```

`ViewDesc` 只存在于 C++ 编排内部或编译期静态表中，直接用于构造 `CoreTaskArgs`。它不能携带重复模型 Tensor，也不能重新形成 `ChipTaskArgs`。

## 4. 预算表填写规则

每个算子和每种模式都必须填写完整的：

```text
Tensor 数 + Scalar 数 = 总槽位
```

必须覆盖默认、显式重映射、resident、双批和 Layer 模式。Q/K 的 Scalar 不能写成 0，需要计入 Group、阶段、cache、placement 和 exchange metadata。

`<=208` 只作为安全余量目标。硬性验收仍然是 `<=256` 和 `Scalar<=128`。

## 5. 重点算子前置条件

- Gate/FFN 统一单一 rank word 协议，删除双协议和 extension word，完成默认、重排、resident 三种 Root 实测。
- Window QKV 传递 104 个完整 Frame，KV directory 从 Frame offset 恢复。
- WO Input 先核算本地 Rotation 和远端 Replica 的真实数量，再确定 Scalar 布局。
- Engram 分开核算 Host-init x、外部 resident x 和外部 targets y 三种模式。
- C1/C2 只有在完整 Frame 包含 x0/x1 且无额外外部 prefix/pool 时，才能采用 `80+13` 目标。驻留/Cache 模式单独核算。
- HC QA/FFN、WO Projection 的远端源必须记录 Window、offset、shape、stride 和权限。
- Q/K 进入本轮范围。Q 的 360 个内部 View 直接在 C++ 构造，K 的 cache destination 和 exchange metadata 单独计入预算。

## 6. 结构性验收

- 不存在 `Panels`、`panel0..3`、`segment0..3`、`storage0..3` 形式的四段中间参数容器。
- 不存在 `join_panels`、`split_chip_args` 或等价四段拆包逻辑。
- C++ 入口只接收一个 Root，并按 rank/Group 直接构造所有 Core Task。
- UT 回填每个模式的 Tensor、Scalar、总槽位和 ABI 余量。
- UT 校验 Window 的 `INOUT`/`INPUT` 排序、子区间只读保护、retained 生命周期、Core 143、未选中 Core、无额外 H2D 和 L20 → L24 → L25 三次提交链路。

## 7. 实施顺序

1. Gate/FFN，统一 rank word 和单 Root。
2. Window QKV，使用完整 Frame 恢复 KV directory。
3. Q，删除 `qb0..3`/`post0..3`，直接构造 360 个内部 View。
4. WO Input、Engram、C1/C2。
5. K、HC QA、HC FFN、Window Cache、WO Projection。
6. Sparse Attention 和全部 Layer 图。
7. 回填预算表，执行独立算子、整层和 L20 → L24 → L25 全链路回归。
