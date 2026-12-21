# muscl_minmod_reconstruct 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「muscl_minmod_reconstruct 算子开发」，面向中石油 AIFWI（AI 全波形反演）地震波反演项目。
- 合入目标仓：`https://gitcode.com/cann/oil-gas-ops-prospect`，文档提交目录 `docs/experiment/design/muscl_minmod_reconstruct/`（任务书「PR 申请合入」节）。
- 验收流程引用：cann-competitions `04_tasks/01_community-task-2026`，设计文档模板 [design_template.md](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md)。
- 上游参考：[OpenFOAM Minmod.H](https://github.com/OpenFOAM/OpenFOAM-dev/blob/master/src/finiteVolume/interpolation/surfaceInterpolation/limitedSchemes/Minmod/Minmod.H)（MUSCL 有限体积重构）。

## 背景介绍

### 算子功能定位

一句话：对一维有限体积单元场使用 minmod 限制器重构每个单元左右界面的外推值，输出 (left, right) 两个同形张量，是 CFD/AIFWI 中限制器重构的核心一步。

### 业界对标

- 对标接口：OpenFOAM `limitedSchemes/Minmod` 的 surfaceInterpolation 重构语义；验收口径为 PyTorch 层 `muscl_minmod_reconstruct()`。
- 语义差异点：OpenFOAM 面向非结构网格面插值、以系数形式暴露；本算子固定一维周期网格、三点差分公式，直接输出左右界面值（任务书 §4.1、§4.2）。

### 工程形态

- 工程模式：PyTorch 层接口（必选）+ Ascend C Kernel（oil-gas 仓 ascendc 算子模式），测试按 `tests/ascendc/muscl_minmod_reconstruct/` 组织。
- 代码落位（任务书目录结构）：
  - `ascendc/operators/muscl_minmod_reconstruct/op_host/` 与 `op_kernel/`；
  - `ascendc/pybind/muscl_minmod_reconstruct.py` 与 `ascendc/pybind/csrc/muscl_minmod_reconstruct/bindings.cpp`（返回 tuple 的绑定在此层拆分两个输出）；
  - `tests/ascendc/muscl_minmod_reconstruct/{golden.py,test_muscl_minmod_reconstruct.py,benchmark_muscl_minmod_reconstruct.py}`；
  - 在 `ascendc/operators/manifest.tsv` 注册算子、`tests/suites.json` 登记测试入口。
- 仓内近亲调研结论：oil-gas-ops-prospect 仓内**没有**已合入的 seismic/信号处理或 CFD 类算子（`ascendc/operators/` 现有 complex64_mul、complex_mul、conv3d_gelu、custom_gru_v2、fused_bias_softmax、fused_softmax_grad、roi_align_rotated、swap_align2nat 等）。选取结构最接近者并说明：
  1. `ascendc/operators/fused_bias_softmax/`（仓内首选）：`op_host/fused_bias_softmax_tiling.cpp` 的「校验 → tiling_impl/core 分层」与 `op_kernel/fused_bias_softmax.cpp` 的逐行 vector kernel，是本算子 host/kernel 骨架的直接模板。
  2. `/workspace/opdev/repos/ops-gnn/csrc/npu/index_select/op_kernel/arch22/index_select.cpp`：AIV chunk 轮询分核与 DataCopyPad 非对齐尾块处理，本算子的分段搬运照此展开。
- 复用方式：host 分层与单文件 kernel 组织取自 fused_bias_softmax；分段含 halo 的搬运与流水取自 index_select 范式；本算子新增的只有 minmod 三分支与左右值计算。

### 接口规格

函数签名（与任务书 §1 逐字一致）：

```python
def muscl_minmod_reconstruct(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
```

参数规格固定表（官方栏目，逐行）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|------|----------|----------|--------------|------|------|
| `q` | 一维周期网格单元值 | Tensor（输入） | float32 | 连续 ND 布局、位于 NPU；B≥1，N≥3；有限且 abs≤1e6；不修改输入 | [B, N] |
| `left` | 每个单元左侧界面外推值 q_i^L | Tensor（返回值 1） | float32 | 独立分配；与 q 同形 | [B, N] |
| `right` | 每个单元右侧界面外推值 q_i^R | Tensor（返回值 2） | float32 | 独立分配；与 q 同形；返回顺序为 (left, right) | [B, N] |

非法值行为：不支持的 shape（N<3）、dtype（非 float32）或非有限/超界输入应明确报错（任务书 §4.4）。

### 数学公式

$$d_i^-=q_i-q_{i-1},\quad d_i^+=q_{i+1}-q_i,\quad s_i=\operatorname{minmod}(d_i^-,d_i^+)$$
$$\operatorname{minmod}(a,b)=\begin{cases}\min(a,b),&a>0,\ b>0\\\max(a,b),&a<0,\ b<0\\0,&\text{otherwise}\end{cases}$$
$$q_i^L=q_i-\frac{s_i}{2},\qquad q_i^R=q_i+\frac{s_i}{2}$$

相邻索引按 N 周期取模（§4.1）；零差分或异号差分对应零斜率。

# 需求分析（required）

## 需求描述

采用 Ascend C AIV 逐段 elementwise 路线实现 `muscl_minmod_reconstruct`：float32 [B,N]（N≥3）输入，输出左右两个同形 float32 张量；周期取模邻居、minmod 三分支限幅；双架构（arch35 与 arch22）同时适配；精度满足 abs 误差 ≤2e-5+3e-6·abs(ref)（任务书 §7），性能 ≥0.3 倍 H100 标杆（任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|----------|------------|
| 1 | 数学定义与可白嫖的代数量 | minmod(a,b) 与 sign(a)·max(0,min(abs(a),abs(b))) �价，可用向量指令无分支实现；左右值共享同一 s_i，一次 minmod 两处使用，无冗余计算 |
| 2 | 接口原型 | `muscl_minmod_reconstruct(q) -> (left, right)`，单输入双输出，与任务书 §1 逐字一致 |
| 3 | 参数规格 | float32 [B,N]，B≥1、N≥3、有限 abs≤1e6、周期网格；见参数规格表 |
| 4 | 支持数据类型 | L1 级：float32（任务书 §3），仅此一档 |
| 5 | 目标芯片与 arch 映射 | arch35（Ascend 950）与 arch22（Atlas A2/A3）双架构，kernel 分别落 `op_kernel/` 对应架构子目录；任务书硬件栏写「Ascend 910 系列」，与刷新口径存在出入，见文末未确定点 |
| 6 | 精度要求 | CPU float64 按三点公式计算后转 float32 为参考，两输出分别满足 abs 误差 ≤2e-5+3e-6·abs(ref)；常量保持、局部极值处左右均为 q_i（§7） |
| 7 | 性能预期 | ≥0.3 倍标杆性能（§6）；标杆为 NVIDIA H100 80GB 自编 PyTorch 参考实现，20 测点 181.248~190.192 μs（§6 标杆表） |
| 8 | 代码架构选型 + 可行性 | AIV-only 逐段 elementwise kernel：每核处理若干连续 i 段，段拷入含左右各 1 个 halo，UB 内无分支 minmod + 两次仿射得到左右值。可行依据：`fused_bias_softmax` op_kernel 同型逐行 vector 写法已合入；`ops-gnn .../index_select.cpp` 提供分段搬运与尾块范式。已排除死路：① 逐点标量三分支 if-else——向量谓词/无分支实现更少指令；② 将左值右值拆两个 kernel 两遍访存——q 只需读一次，双输出单 pass 更优 |
| 9 | 评测来源 | 功能/精度：`tests/ascendc/muscl_minmod_reconstruct/golden.py` + `test_muscl_minmod_reconstruct.py`；性能：`benchmark_muscl_minmod_reconstruct.py`，测试点与 §6 标杆表 20 行一致 |

# 详细设计（required）

## 算子分析

### 数学公式

- d_i^- = q_i − q_{i−1}，d_i^+ = q_{i+1} − q_i，i 的邻居按 N 周期取模（TC-07 周期边界峰跨 0/N−1）；
- s_i = minmod(d_i^-, d_i^+)，零差分或异号差分 → s_i = 0（§4.1，TC-05 锯齿斜率 0）；
- q_i^L = q_i − s_i/2，q_i^R = q_i + s_i/2；返回顺序 (left, right)（§4.2）。

### 支持数据类型

| 级别 | dtype | 路径 | 性能考核 |
|------|-------|------|----------|
| L1 | float32 | NPU | 是（§3） |

### 支持形状

| 参数 | 形状约束 | 退化处理 |
|------|----------|----------|
| q | [B, N]，B≥1，N≥3；N 覆盖 TC-08 的 N=8193 | N=3 最小周期网格；N<3 报错 |
| left / right | [B, N] | 独立分配，不回写输入 |

## 算子实现

### 实现方案

#### 总体架构与数据流

kernel 变体划分表：

| 变体 | 触发条件 | 职责 |
|------|----------|------|
| `muscl_minmod_f32` | dtype=float32 �一编译入口 | 通用路径：分段拷入（含周期 halo）→ 无分支 minmod → 左右值写出 |
| 周期绕回变体 | 段跨 0/N−1 边界（N<段长+2 或段贴边） | halo 索引取模后仍用 DataCopyPad 连续段拷贝 + 单点标量补拷 |

数据流（单核、单段视角）：

```text
GM: q (B,N) float32
   │ CopyIn(MTE2): x[segStart-1 .. segStart+TileN]（含左右 halo, 周期取模）
   ▼
UB: qSeg → dMinus = q[t]-q[t-1], dPlus = q[t+1]-q[t]
        → 无分支 minmod → s
        → left = q - 0.5*s ; right = q + 0.5*s   (两路结果)
   ▼
UB: leftSeg/rightSeg → CopyOut(MTE3) ×2 → GM: left, right (B,N)
```

- 周期取模在 host tiling 中为每段预计算 halo 地址（绝大多数段 halo 在道内连续，可一次拷 [TileN+2] 个点；贴边段的越界 halo 由标量单点补拷自道首/尾），kernel 内只做段内比较，避免逐点取模。
- minmod 无分支实现：s = sign(a)·max(0, min(|a|,|b|))·(sign(a)==sign(b) ? 1 : 0) 的等价向量形式，或直接用 vector Min/Max/位运算组合，全部为向量指令，无标量分支。
- 中间计算在 fp32（与输入同型），满足「差分和周期常量使用 FP32」（任务书 §4.1）。

#### host 侧设计

- **分核策略**：满核原则。总工作量 = B·N 点，按段长 TileN（推荐 8192 点，32KB fp32）切段，每段独立含 halo；段轮询均分到 AIV 核；B·N 小于核数时单核/少核执行。
- **数据分块和内存优化策略**：qSeg、leftSeg、rightSeg 各 double buffer；单次 CopyIn 产出两路 CopyOut，MTE2 与 MTE3 通过 vector 计算重叠；段长取 32B 对齐，尾段 DataCopyPad 收尾（覆盖 N=8193 等非对齐规模，TC-08）。
- **tilingkey 规划策略**：

| key 位 | 取值 |
|--------|------|
| [0] 段类型 | 0: 道内连续段（halo 无绕回），1: 贴边/绕回段（标量补 halo） |

（dtype 固定 float32，不进 key。）

- **数据检测**（host 校验顺序，逐条对齐任务书 §2/§4）：
  1. q 存在、为 2D、dtype==float32（否则明确报错，§4.4）；
  2. N≥3 校验（§2）；
  3. 数值域校验：有限且 abs≤1e6 在 PyTorch 层以 `torch.isfinite`/`abs().max()` 抽查或文档约定（§2）；
  4. 连续 ND 布局与同 NPU 校验（§4.3）。

#### kernel 侧设计

```mermaid
flowchart TD
    A[Init: 解析 tiling, 分配 qSeg/leftSeg/rightSeg double buffer] --> B[Process: for seg in mySegs]
    B --> C[CopyIn: 连续段拷入 + 周期 halo 标量补拷]
    C --> D[Compute: 差分 → 无分支 minmod → left/right 仿射]
    D --> E[CopyOut: 两路 DataCopyPad 写 left/right]
    E --> F{还有 seg?}
    F -- 是 --> C
    F -- 否 --> G[结束]
```

- arch22/arch35 同一 vector 写法，TileN/缓冲常量按架构容量在各自 arch 目录调整。
- workspace 布局：无需 GM workspace；tiling 结构经 kernel 参数传入。

#### 性能优化要点（终态）

| 优化项 | 预期效果 | 依据 |
|--------|----------|------|
| 单 pass 读 q、双输出写出 | 访存量 = N 读 + 2N 写，为理论下限 | 读码推导，未实测 |
| 无分支 minmod 向量化 | 消除标量发散，向量单元满载 | 读码推导，未实测 |
| halo 预计算 + 连续段拷 | 避免逐点取模的标量循环 | 读码推导，未实测 |
| 未采用：两个 kernel 分别算 left/right | 排除原因：q 读两遍，访存翻倍 | 本设计分析 |

> 注：本节为读码与推导的推荐方案，性能数字仅引用任务书 §6 标杆表（NVIDIA H100 实测），未含 NPU 实测数据。

#### 数据分块与 UB 预算细化

| 缓冲 | 用途 | 单缓冲大小（TileN=8192） | 说明 |
|------|------|--------------------------|------|
| qSeg0/qSeg1 | 输入段 double buffer | 8192×4B = 32 KiB ×2 | fp32，含左右 halo |
| leftSeg0/leftSeg1 | left 输出 double buffer | 8192×4B = 32 KiB ×2 | fp32 |
| rightSeg0/rightSeg1 | right 输出 double buffer | 8192×4B = 32 KiB ×2 | fp32 |

总 UB 占用约 160 KiB；若目标架构 UB 容量偏小，TileN 降为 4096（约 80 KiB），tiling key 不变。

#### 无分支 minmod 的向量实现细节

以向量指令组合实现（a=dMinus, b=dPlus）：

- `same = And(Greater(a,0), Greater(b,0))` → 取 `Min(a,b)`；
- `both_neg = And(Less(a,0), Less(b,0))` → 取 `Max(a,b)`；
- `s = Select(same, Min(a,b), Select(both_neg, Max(a,b), 0))`。

全程 Greater/Less/Min/Max/Select 向量指令，无标量发散；精度与 CPU float64 参考的差距来自 fp32 输入本身，乘 0.5 为精确运算（2 的幂），不影响 §7 容差达成。

#### 与 golden 的一致性说明

golden 在 CPU 以 float64 按三点公式计算后转 float32；kernel 全 fp32 计算同型公式，误差仅来自 fp32 表示与舍入，满足 abs ≤ 2e-5+3e-6·abs(ref)（§7）。补充检查中「局部极值处左右输出均为 q_i」由 minmod 在 d^-=−d^+（极值处异号）时输出 0 自动保证。

#### 极小规模与性能口径备注

- 标杆表（§6）20 个测点耗时集中在 181~190 μs，与规模基本无关（N 从 3 到 262145 仅增长约 4%），说明 H100 标杆被多算子链式 PyTorch 参考实现的派发开销主导；NPU 侧达标的关键同样是压低单次调用固定开销：host 校验 O(1)、不发生 device→host 同步、双输出一次性分配。
- 大测点（[4,262145]，标杆 190.192 μs）吞吐压力：读 4B/点、写 8B/点，约 12.6 MB 流量，AIV 带宽充裕，达标压力在固定开销而非带宽。
- TC-08（B=32,N=8193）含非对齐尾块与多道隔离双重要求：段切分以道为单位，8193 = 2×4096 + 1，尾点由 DataCopyPad 收尾；道间无共享 halo，不串道。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|----------------|------|
| Atlas A2（arch22） | ✔ |
| Atlas A3（arch22） | ✔ |
| Ascend 950 系列（arch35，含 950PR） | ✔ |
| Ascend 910 系列 | 任务书硬件栏原文，与开发/测试环境口径存在出入，见「未确定点」 |

## 算子约束限制

按任务书 §4 逐条：

1. 相邻索引按 N 周期取模；零差分或异号差分对应零斜率。
2. left_i/right_i 分别为单元 i 的左右界面外推值，返回顺序 (left, right)。
3. 输入连续 ND 布局并位于同一 NPU；不修改输入，输出独立分配。
4. 不支持的 shape、dtype 或标量属性明确报错。
5. 不支持：非 float32、N<3、非周期语义的边界（本算子固定周期边界）、广播、非连续视图。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
|----------|------------------------|----------|
| 精度标准 | CPU float64 按三点公式计算后转 float32 为参考；两输出分别满足 abs 误差 ≤2e-5+3e-6·abs(ref)；补充检查：常量保持（两输出等于 q）、left/right 位于本单元与相邻值构成的局部范围内、局部极值处左右输出均为 q_i；遵循《生态算子开源精度标准》（[mixed_tolerance_standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)） | 任务书 §7 |
| 性能标准 | 全用例 ≥0.3 倍标杆性能；标杆为 NVIDIA H100 80GB HBM3 自编 PyTorch 参考实现（CUDA Event 中位数，预热 10 测量 30），20 测点 181.248~190.192 μs | 任务书 §6 |

## 测试概览

- 用例分类：TC-01~TC-08（最小周期、常量、光滑正弦、阶跃、锯齿、局部线性、周期边界、多道尾部），共 8 类，逐条对应任务书 §5 表。
- 性能口径：CUDA Event（或 NPU 等价计时）中位数，预热 10 次、测量 30 次；测试点与 §6 标杆表 20 行一致。
- 复现入口：`tests/ascendc/muscl_minmod_reconstruct/` 下按 README 执行 `test_muscl_minmod_reconstruct.py` 与 `benchmark_muscl_minmod_reconstruct.py`。

## 兼容性分析

- 新算子，无兼容性问题；`manifest.tsv` 注册、`tests/suites.json` 登记、README 导航更新均为追加式改动。
- 双架构共享 minmod 与分段逻辑，任一架构修改需另一架构回归 TC-01~TC-08。

---

### 未确定点

1. 任务书硬件栏写「Ascend 910 系列」，而同批社区任务刷新口径为 950（arch35）/A2/A3（arch22）双架构；本文按双架构编写，最终以评审/任务刷新口径为准。
2. 数值域（有限且 abs≤1e6）是运行时校验还是文档约定由验收人确认；本设计按 PyTorch 层校验处理。
