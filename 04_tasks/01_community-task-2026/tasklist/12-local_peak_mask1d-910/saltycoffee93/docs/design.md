# local_peak_mask1d 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「local_peak_mask1d 算子开发」，面向中石油 AIFWI（AI 全波形反演）地震波反演项目。
- 合入目标仓：`https://gitcode.com/cann/oil-gas-ops-prospect`，文档提交目录 `docs/experiment/design/local_peak_mask1d/`（任务书「PR 申请合入」节）。
- 验收流程引用：cann-competitions `04_tasks/01_community-task-2026`，设计文档模板 [design_template.md](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md)。
- 上游参考：[scipy/signal/_peak_finding.py](https://github.com/scipy/scipy/blob/main/scipy/signal/_peak_finding.py)。

## 背景介绍

### 算子功能定位

一句话：逐点标记一维信号（按批组织）中的严格局部峰值，输出同形 bool 掩码。

$$m_{b,t}=[x_{b,t}>x_{b,t-1}]\land[x_{b,t}>x_{b,t+1}]\quad(1\le t\le T-2;\ \text{首尾恒 False})$$

### 业界对标

- 对标接口：SciPy `_peak_finding.py` 中局部峰值判定语义（严格大于两侧邻居），验收口径为 PyTorch 层 `local_peak_mask1d()`。
- 语义差异点：SciPy 面向 CPU、支持平台（plateau）展开与坐标返回；本算子固定「平台不标峰」的严格比较语义，输出布尔掩码而非峰坐标（任务书 §4.2、§4.3）。

### 工程形态

- 工程模式：PyTorch 层接口（必选）+ Ascend C Kernel（oil-gas 仓 ascendc 算子模式），测试按 `tests/ascendc/local_peak_mask1d/` 组织。
- 代码落位（任务书目录结构）：
  - `ascendc/operators/local_peak_mask1d/op_host/` 与 `op_kernel/`；
  - `ascendc/pybind/local_peak_mask1d.py` 与 `ascendc/pybind/csrc/local_peak_mask1d/bindings.cpp`；
  - `tests/ascendc/local_peak_mask1d/{golden.py,test_local_peak_mask1d.py,benchmark_local_peak_mask1d.py}`；
  - 在 `ascendc/operators/manifest.tsv` 注册算子、`tests/suites.json` 登记测试入口。
- 仓内近亲调研结论：oil-gas-ops-prospect 仓内**没有**已合入的 seismic/信号处理类算子（`ascendc/operators/` 现有 complex64_mul、complex_mul、conv3d_gelu、custom_gru_v2、fused_bias_softmax、fused_softmax_grad、roi_align_rotated、swap_align2nat 等）。因此选取结构最接近的两处作近亲，并在本文档中说明：
  1. `ascendc/operators/fused_bias_softmax/`（仓内首选）：`op_host/fused_bias_softmax_tiling.cpp` 展示了「形状/dtype 校验 → tiling_impl 委托 → 切分算法在 *_tiling_core.h」的 host 分层范式；`op_kernel/fused_bias_softmax.cpp` 是逐行元素级 vector kernel 的直接模板。
  2. `/workspace/opdev/repos/ops-gnn/csrc/npu/index_select/op_kernel/arch22/index_select.cpp`：AIV chunk 轮询分核 + DataCopyPad 非对齐尾块处理，本算子的逐段搬运写法照此展开。
- 复用方式：host 分层与校验风格取自 fused_bias_softmax；kernel 的分块/流水骨架取自 ops-gnn index_select；两者结合后本算子新增的只有「左右邻居比较 + 边界清 False」逻辑。

### 接口规格

函数签名（与任务书 §1 逐字一致）：

```python
def local_peak_mask1d(x: torch.Tensor) -> torch.Tensor: ...
```

参数规格固定表（官方栏目，逐行）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|------|----------|----------|--------------|------|------|
| `x` | 一维信号（按批） | Tensor（输入） | float32 | 连续 ND 布局、位于 NPU；B,T≥1；有限值；不修改输入 | [B, T] |
| `mask` | 严格局部峰值标记 | Tensor（返回值） | bool | 同形；独立分配输出；首尾恒 False | [B, T] |

非法值行为：不支持的 shape、dtype（非 float32）或标量属性应明确报错（任务书 §4.5）；首尾元素、T=1/T=2 全 False（§4.1）。

### 数学公式

与 golden 同一形态：m_{b,t} = [x_{b,t} > x_{b,t-1}] ∧ [x_{b,t} > x_{b,t+1}]，1≤t≤T-2；否则 False。按数值大小比较（含负值、±0），不做平台展开（§4.2、TC-05/06）。

# 需求分析（required）

## 需求描述

采用 Ascend C AIV elementwise 邻域比较路线实现 `local_peak_mask1d`：仅支持 float32 [B,T] 输入、bool 同形输出，首尾/短道恒 False；双架构（arch35 与 arch22）同时适配；精度为逐元素布尔完全一致（任务书 §7），性能 ≥0.3 倍 H100 标杆（任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|----------|------------|
| 1 | 数学定义与可白嫖的代数量 | 严格局部极大逐点判定；无可白嫖的代数量；每点只依赖左右各 1 个邻居，天然可按段并行，无跨点累积 |
| 2 | 接口原型 | `local_peak_mask1d(x) -> Tensor`，单输入单输出，与任务书 §1 逐字一致 |
| 3 | 参数规格 | float32 [B,T]，B,T≥1，有限值；bool 输出同形；见参数规格表 |
| 4 | 支持数据类型 | L1 级：float32 输入、bool 输出（任务书 §3），仅此一档 |
| 5 | 目标芯片与 arch 映射 | 本设计按 arch35（Ascend 950）与 arch22（Atlas A2/A3）双架构编写，kernel 分别落 `op_kernel/` 对应架构子目录；注意：任务书「核心开发要求」节硬件栏写为「Ascend 910 系列」，与社区任务 2026-03-25 刷新口径（950/A2/A3 双架构）存在出入，以评审口径为准（未确定点，见文末） |
| 6 | 精度要求 | mask 与 CPU 逐点布尔参考逐元素完全一致，shape 与 bool dtype 精确一致；首尾 False；相邻两点不能同时为严格峰（§7） |
| 7 | 性能预期 | ≥0.3 倍标杆性能（§6）；标杆为 NVIDIA H100 80GB 自编 PyTorch 参考实现，全测点 46.544~70.976 μs（§6 标杆表） |
| 8 | 代码架构选型 + 可行性 | AIV-only 逐段 elementwise kernel：每核处理若干连续 t 段，段内先 CopyIn 原始段（含各 1 个 halo），向量比较后写 bool。可行依据：仓内 `fused_bias_softmax` 的 op_kernel 即同型逐行 vector 写法；`ops-gnn .../index_select.cpp` 提供非对齐尾块范式。已排除死路：① 排序/扫描式峰值检测——只为一维逐点比较，复杂度无收益；② 全量读入 UB 做跨核前缀类处理——本算子无顺序依赖，无需 |
| 9 | 评测来源 | 功能/精度：`tests/ascendc/local_peak_mask1d/golden.py` + `test_local_peak_mask1d.py`（CPU 布尔参考）；性能：`benchmark_local_peak_mask1d.py`，测试点与 §6 标杆表 20 行一致 |

# 详细设计（required）

## 算子分析

### 数学公式

- m_{b,t} = [x_{b,t} > x_{b,t-1}] ∧ [x_{b,t} > x_{b,t+1}]，1≤t≤T-2；
- t=0 与 t=T-1 恒 False；T=1、T=2 时全 False（§4.1）；
- 平台（相等值）不标峰：`>` 严格比较天然处理（TC-03：[0,1,1,0] 无峰）；±0 相等同样不标峰（TC-06）。

### 支持数据类型

| 级别 | dtype | 路径 | 性能考核 |
|------|-------|------|----------|
| L1 | float32（输入） | NPU | 是（§3） |
| 索引/状态 | bool（输出） | NPU；随主接口验收 | 随主接口 |

### 支持形状

| 参数 | 形状约束 | 退化处理 |
|------|----------|----------|
| x | [B, T]，B,T≥1；T 无上限（覆盖 TC-08 的 T=8193） | T=1 或 T=2 → 全 False；仍正常 launch 或 host 直接填 False |
| mask | [B, T] | 同上 |

quick return：B=0 或 T=0（若上层允许）返回空张量。

## 算子实现

### 实现方案

#### 总体架构与数据流

kernel 变体划分表：

| 变体 | 触发条件 | 职责 |
|------|----------|------|
| `local_peak_mask1d_f32` | dtype=float32 编译期唯一入口 | 通用路径：段内逐点比较 + 边界清 False |
| 短道快速路径 | T=1/T=2 | host 直接写全 False 结果（或 kernel 内 t 循环体自然越界保护） |

数据流（单核视角）：

```text
GM: x (B,T) float32
   │ CopyIn(MTE2): 每段拷 [T_seg + 2] 个点（左右各 1 halo）
   ▼
UB: xSeg (fp32) → 向量 Greater 比较 x[t]>x[t-1]、x[t]>x[t+1] → And
   ▼
UB: maskSeg (int8/bool) → CopyOut(MTE3) → GM: mask (B,T) bool
```

- 每批道（b）独立：段不跨 b 边界，halo 只在道内取值，道边界点强制 False。
- 写 bool：Ascend C 无 1-bit bool 张量搬运，按 int8 字节写（每字节一个 0/1），shape/dtype 语义在 pybind 层映射为 torch.bool。

#### host 侧设计

- **分核策略**：满核原则。总工作量 = B·T 个点，按固定段长（如 TileT=8192 点，取 32KB/4B）切成段，段轮询均分到 AIV 核；段与道的边界对齐以道为优先——每道独立起止，尾道不足段长时 DataCopyPad 收尾。B·T 极小（TC-01 [1,1]）时单核完成。
- **数据分块和内存优化策略**：UB 内 xSeg 与 maskSeg 各 double buffer；CopyIn 段含左右 halo，段间重叠仅 2 点，冗余访存可忽略；比较用 vector Greater + And，全程 fp32 比较（§4.2）。
- **tilingkey 规划策略**：

| key 位 | 取值 |
|--------|------|
| [1:0] 道长档 | 0: T≤2（全 False 快速路径），1: T 为段长整数倍，2: 尾段 pad 路径 |

（dtype 固定 float32，不进 key。）

- **数据检测**（host 校验顺序，逐条对齐任务书 §2/§4）：
  1. x 存在、为 2D、dtype==float32（否则明确报错，§4.5）；
  2. x 位于 NPU 且为连续 ND 布局（§4.4）；
  3. B,T≥1 校验（§2）；
  4. T≤2 走快速路径，不 launch 比较 kernel（§4.1）。

#### kernel 侧设计

```mermaid
flowchart TD
    A[Init: 解析 tiling, 分配 xSeg/maskSeg double buffer] --> B[Process: for seg in mySegs]
    B --> C[CopyIn: DataCopyPad 拷 x[seg-1 .. seg+TileT] 含 halo]
    C --> D[Compute: Greater+And 生成 int8 掩码; 段内首尾、道边界清 False]
    D --> E[CopyOut: DataCopyPad 写 bool 段]
    E --> F{还有 seg?}
    F -- 是 --> C
    F -- 否 --> G[结束]
```

- arch22/arch35 均为同一 vector 写法，仅 TileT/缓冲常量按架构 UB 容量在各自 arch 目录的常量头中调整。
- workspace 布局：无需 GM workspace；tiling 结构经 kernel 参数传入，UB 内完成全部中间量。

#### 性能优化要点（终态）

| 优化项 | 预期效果 | 依据 |
|--------|----------|------|
| 含 halo 的一次性段拷入 | 每点仅 1 次全局读（halo 冗余 2 点/段），比较全在 UB | 读码推导，未实测 |
| double buffer | MTE2 与比较计算流水 | 读码推导，未实测 |
| T≤2 快速路径 | 极小测点省去 launch 开销 | 读码推导，未实测 |
| 未采用：先 diff 再符号判别（两次向量 pass） | 排除原因：单 pass Greater+And 更少指令与 UB 往返 | 本设计分析 |

> 注：本节均为读码与推导的推荐方案，性能数字仅引用任务书 §6 标杆表（NVIDIA H100 实测），未含 NPU 实测数据。

#### 数据分块与 UB 预算细化

| 缓冲 | 用途 | 单缓冲大小（TileT=8192） | 说明 |
|------|------|--------------------------|------|
| xSeg0/xSeg1 | 输入段 double buffer | 8192×4B = 32 KiB ×2 | fp32，含左右 halo |
| maskSeg0/maskSeg1 | 输出掩码 double buffer | 8192×1B = 8 KiB ×2 | int8 语义 bool |

总 UB 占用约 80 KiB，AIV 核典型 UB 容量（数百 KiB）内富余；若架构 UB 更小，TileT 可降为 4096，tilingkey 不变。

#### 分核与段边界的正确性论证

- 段不跨道：每道独立切段，halo 只读本道元素，道首/道尾点在掩码侧强制 False（§4.1），因此 B 道并行无任何共享状态。
- 相邻段重叠仅 halo 2 点，两次比较各自在段内完成，不存在「同一 t 被两段各自判定」的歧义——每个 t 恰好属于一个段，由该段的完整三元组 (t−1,t,t+1) 判定。
- 该论证保证 TC-08（B=128,T=8193）的每道边界独立性质。

#### 与 golden 的一致性说明

golden 使用 CPU 逐点布尔逻辑（与任务书 §7 同一形态），kernel 与 golden 的唯一语义差异风险点是 ±0 与 NaN：±0 相等 → 平台不标峰（TC-06）；NaN 输入属于「有限值」约束之外的非法输入，由 host 校验拦截，kernel 不做特殊分支。

#### 极小规模与性能口径备注

- TC-01（[1,1]）、TC-02（[1,3]）等极小测点在 H100 标杆表中的耗时（46.5~70.2 μs）几乎全是调用派发开销（§6 口径说明：多次调用取中位数）；NPU 侧达标的关键是压低单次调用固定开销——host 校验路径保持 O(1)、避免任何 device→host 同步拷贝，kernel launch 走最短路径。该点为读码分析结论，无上板数据支撑。
- 大测点（[4,262145]，标杆 70.208 μs）为纯带宽型负载：读 4B/点、写 1B/点，约 1.25 MB 输入，理论耗时在 μs 量级，达标压力集中在固定开销而非吞吐。

#### 实现自查清单（评审对照）

| 检查项 | 本设计落点 |
|--------|------------|
| 首尾恒 False | kernel 段内首尾清零 + T≤2 快速路径（§4.1） |
| 平台/±0 不标峰 | 严格 `>` 比较，无平台展开（§4.2，TC-03/06） |
| 不修改输入、输出独立分配 | 输出张量独立分配，无原地写回（§4.4） |
| 非法输入明确报错 | host 校验顺序第 1~3 步（§4.5） |
| bool 输出 dtype/shape 精确一致 | int8 字节掩码 + pybind 层 torch.bool 映射（§7） |
| 双架构适配 | arch22/arch35 同一 vector 写法、常量分目录（§4 硬件要求） |

## 支持硬件

| 支持的芯片版本 | 涉及 |
|----------------|------|
| Atlas A2（arch22） | ✔ |
| Atlas A3（arch22） | ✔ |
| Ascend 950 系列（arch35，含 950PR） | ✔ |
| Ascend 910 系列 | 任务书硬件栏原文，与本任务开发/测试环境口径存在出入，见「未确定点」 |

## 算子约束限制

按任务书 §4 逐条：

1. 首尾始终 False；T=1 或 T=2 时全部 False。
2. 平台不标峰，按数值大小比较，负值也可为局部峰。
3. 输出为同形布尔掩码，不返回压缩峰坐标。
4. 输入采用连续 ND 布局并位于同一 NPU；不修改输入，输出独立分配。
5. 不支持的 shape、dtype 或标量属性明确报错。
6. 不支持：非 float32 输入、广播、非连续视图、跨道混合处理。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
|----------|------------------------|----------|
| 精度标准 | mask 与 CPU 逐点布尔参考逐元素完全一致，shape 与 bool dtype 精确一致；补充检查：首尾 False、全常量与单调序列无峰、相邻位置不同时为严格峰；遵循《生态算子开源精度标准》（[mixed_tolerance_standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)） | 任务书 §7 |
| 性能标准 | 全用例 ≥0.3 倍标杆性能；标杆为 NVIDIA H100 80GB HBM3 自编 PyTorch 参考实现（CUDA Event 中位数，预热 10 测量 30），20 个测点耗时 46.544~70.976 μs | 任务书 §6 |

## 测试概览

- 用例分类：TC-01~TC-08（短道、孤立峰、平台、单调、负峰、零符号、交替、批量尾部），共 8 类，逐条对应任务书 §5 表。
- 性能口径：CUDA Event（或 NPU 等价计时）中位数，预热 10 次、测量 30 次；测试点与 §6 标杆表 20 行一致。
- 复现入口：`tests/ascendc/local_peak_mask1d/` 下按 README 执行 `test_local_peak_mask1d.py` 与 `benchmark_local_peak_mask1d.py`。

## 兼容性分析

- 新算子，无兼容性问题；需在 `ascendc/operators/manifest.tsv` 注册、`tests/suites.json` 登记、更新相关 README 导航，均为追加式改动。
- 双架构 kernel 共享比较与边界逻辑，任一架构修改需另一架构回归 TC-01~TC-08。

---

### 未确定点

1. 任务书「核心开发要求及验收标准」硬件栏写「Ascend 910 系列」，而同批社区任务刷新口径为 950（arch35）/A2/A3（arch22）双架构；本文按双架构编写，最终以评审/任务刷新口径为准。
