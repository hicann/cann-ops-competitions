# phase_unwrap_1d 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「phase_unwrap_1d 算子开发」，面向中石油 AIFWI（AI 全波形反演）地震波反演项目。
- 合入目标仓：`https://gitcode.com/cann/oil-gas-ops-prospect`，文档提交目录 `docs/experiment/design/phase_unwrap_1d/`（任务书「PR 申请合入」节）。
- 验收流程引用：cann-competitions `04_tasks/01_community-task-2026`，设计文档模板 [design_template.md](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md)。
- 上游参考：[numpy/lib/_function_base_impl.py](https://github.com/numpy/numpy/blob/main/numpy/lib/_function_base_impl.py) 的 `numpy.unwrap()` 一维逻辑。

## 背景介绍

### 算子功能定位

一句话：沿最后一维消除相邻相位的 2π 周期跳变，输出解缠后的相位序列，首采样点保持不变——是地震波反演频谱/相位处理链路的核心后处理。

### 业界对标

- 对标接口：NumPy `numpy.unwrap()`（一维、默认 period 2π）；验收口径为 PyTorch 层 `phase_unwrap_1d()`。
- 语义差异点：NumPy 的 `discont` 参数与多维 axis 支持在本算子中固定为「最后一维 + 半周期 H=π」；额外固化了半周期平局规则（r_t=-H 且 d_t>0 时置 +H，任务书 §4.2），与 NumPy 的舍入方向细节对齐后语义更明确。

### 工程形态

- 工程模式：PyTorch 层接口（必选）+ Ascend C Kernel（oil-gas 仓 ascendc 算子模式），测试按 `tests/ascendc/phase_unwrap_1d/` 组织。
- 代码落位（任务书目录结构）：
  - `ascendc/operators/phase_unwrap_1d/op_host/` 与 `op_kernel/`；
  - `ascendc/pybind/phase_unwrap_1d.py` 与 `ascendc/pybind/csrc/phase_unwrap_1d/bindings.cpp`；
  - `tests/ascendc/phase_unwrap_1d/{golden.py,test_phase_unwrap_1d.py,benchmark_phase_unwrap_1d.py}`；
  - 在 `ascendc/operators/manifest.tsv` 注册算子、`tests/suites.json` 登记测试入口。
- 仓内近亲调研结论：oil-gas-ops-prospect 仓内**没有**已合入的 seismic/信号处理类算子（`ascendc/operators/` 现有 complex64_mul、complex_mul、conv3d_gelu、custom_gru_v2、fused_bias_softmax、fused_softmax_grad、roi_align_rotated、swap_align2nat 等）。本算子的关键差异点是**道内前缀累积（串行依赖）**，因此近亲选取两处并说明：
  1. `ascendc/operators/fused_bias_softmax/`（仓内首选）：`op_host/fused_bias_softmax_tiling.cpp` 的 host 分层校验范式与 `op_kernel/fused_bias_softmax.cpp` 的逐行 vector kernel 组织，是本算子骨架模板。
  2. `/workspace/opdev/repos/ops-gnn/csrc/npu/index_select/op_kernel/arch22/index_select.cpp`：AIV chunk 轮询分核、double buffer 与 DataCopyPad 尾块处理，本算子的分段搬运照此展开。
- 复用方式：host 分层取自 fused_bias_softmax；分段双缓冲取自 index_select 范式；本算子新增的是「段内无分支修正量计算 + 段间单标量状态接力（跨核用 GM workspace 归约）」。

### 接口规格

函数签名（与任务书 §1 逐字一致）：

```python
def phase_unwrap_1d(phase: torch.Tensor) -> torch.Tensor: ...
```

参数规格固定表（官方栏目，逐行）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|------|----------|----------|--------------|------|------|
| `phase` | 输入相位（弧度） | Tensor（输入） | float32 | 连续 ND 布局、位于 NPU；B,T≥1，T≤1048576；有限且 abs≤1e4；不修改输入 | [B, T] |
| `unwrapped` | 解缠后相位 | Tensor（返回值） | float32 | 同形；沿最后轴解缠；首采样不变（y_0=φ_0）；独立分配 | [B, T] |

非法值行为：不支持的 shape（T>1048576 或 T<1）、dtype（非 float32）或标量属性明确报错（任务书 §4.6）。

### 数学公式

与 golden 同一形态：
$$d_t=\phi_t-\phi_{t-1},\quad P=\operatorname{float32}(2\pi),\quad H=P/2$$
$$r_t=((d_t+H)\bmod P)-H,\qquad c_t=\begin{cases}0,&|d_t|<H\\r_t-d_t,&\text{otherwise}\end{cases}$$
$$y_0=\phi_0,\qquad y_t=\phi_t+\sum_{j=1}^t c_j$$

其中：差分与周期常量用 FP32；r_t=-H 且 d_t>0 时 r_t 置 +H（§4.2）；取模结果落在 [0,P)（§4.1）。

# 需求分析（required）

## 需求描述

采用 Ascend C AIV 「段内修正 + 前缀和」路线实现 `phase_unwrap_1d`：float32 [B,T]（T≤1048576）输入，输出同形 float32；每道独立累加、首元素不变；双架构（arch35 与 arch22）同时适配；精度满足每点误差 ≤8e-6·(1+abs(phase_t)+Σabs(c_j))（任务书 §7），性能 ≥0.3 倍 H100 标杆（任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|----------|------------|
| 1 | 数学定义与可白嫖的代数量 | c_t 只依赖相邻两点（局部量），可全并行预计算；y_t=φ_t+prefix(c)，串行性被压缩为「对 c 的前缀和」，可用分段扫描（seg-scan）白嫖出并行度：段内 vector 前缀和 + 段间单标量接力 |
| 2 | 接口原型 | `phase_unwrap_1d(phase) -> Tensor`，单输入单输出，与任务书 §1 逐字一致 |
| 3 | 参数规格 | float32 [B,T]，B,T≥1，T≤1048576，有限 abs≤1e4，单位弧度；见参数规格表 |
| 4 | 支持数据类型 | L1 级：float32（任务书 §3），仅此一档 |
| 5 | 目标芯片与 arch 映射 | arch35（Ascend 950）与 arch22（Atlas A2/A3）双架构，kernel 分别落 `op_kernel/` 对应架构子目录；任务书硬件栏写「Ascend 910 系列」，与刷新口径存在出入，见文末未确定点 |
| 6 | 精度要求 | CPU 参考：FP32 算 d 与单步取模/平局，FP64 累加已定修正量后转 FP32；每点误差 ≤8e-6·(1+abs(phase_t)+Σabs(c_j))；首元素保持、恒相位保持、相邻解缠差 ≤ 半周期（§7）；半周期平局按 §4.2 固定规则 |
| 7 | 性能预期 | ≥0.3 倍标杆性能（§6）；标杆为 NVIDIA H100 80GB 自编 PyTorch 参考实现，20 测点 116.896~508.704 μs（§6 标杆表） |
| 8 | 代码架构选型 + 可行性 | AIV-only 两阶段 kernel：阶段 1 并行计算各段 c_t（纯局部）；阶段 2 段内 vector 前缀和 + 段间状态接力后一次仿射加回 φ_t。可行依据：`fused_bias_softmax` op_kernel 与 `ops-gnn .../index_select.cpp` 的分段 double-buffer 范式已合入验证；段间接力仅每段 1 个 fp32 标量，GM 往返可忽略。已排除死路：① 单核串行整道累加——大 T（262145）时无法达到 0.3 倍标杆；② 双精度（fp64）NPU 累加——arch22/35 vector 无 fp64 高吞吐支持且 §7 允许 FP32 算 d、FP64 仅在 CPU golden 侧 |
| 9 | 评测来源 | 功能/精度：`tests/ascendc/phase_unwrap_1d/golden.py` + `test_phase_unwrap_1d.py`；性能：`benchmark_phase_unwrap_1d.py`，测试点与 §6 标杆表 20 行一致 |

# 详细设计（required）

## 算子分析

### 数学公式

见「数学公式」节；实现侧注意三点（任务书 §4）：

1. d_t 与周期常量 P=2π、H=π 全程 FP32，取模结果在 [0,P)；
2. 平局规则：若 r_t=-H 且 d_t>0，则 r_t 置 +H（§4.2；对应 NumPy 半周期方向约定，TC-05 覆盖 ±H 及相邻 float32 数）；
3. 每道独立累加，首元素不变，T=1 原样返回（§4.3，TC-01）。

### 支持数据类型

| 级别 | dtype | 路径 | 性能考核 |
|------|-------|------|----------|
| L1 | float32 | NPU | 是（§3） |

### 支持形状

| 参数 | 形状约束 | 退化处理 |
|------|----------|----------|
| phase | [B, T]，B,T≥1，T≤1048576 | T=1 → 原样返回（含首值不变语义）；道间互不影响（TC-08） |
| unwrapped | [B, T] | 独立分配，不回写输入 |

## 算子实现

### 实现方案

#### 总体架构与数据流

kernel 变体划分表：

| 变体 | 触发条件 | 职责 |
|------|----------|------|
| `phase_unwrap_f32` | dtype=float32 唯一编译入口 | 通用路径：段内 c_t 计算 → 段内前缀和 → 段间接力 → 输出 |
| T=1 快速路径 | host 拦截 | 直接拷贝输入（原样返回，§4.3） |

数据流（单道、分段视角）：

```text
阶段 1（并行）:
GM: phi (B,T) ─CopyIn(段含 1 个前 halo)→ UB
      → d_t = phi_t - phi_{t-1}（段首用 halo）
      → r = fmod(d+H, P) - H（fmod 结果 <0 时 +P 保证 [0,P)）
      → 平局修正: (r==-H && d>0) ? +H : r
      → c_t = (|d| < H) ? 0 : (r - d)          // c_t 存 UB
阶段 2（段内前缀 + 段间接力）:
      → 段内 vector 前缀和 scanC
      → 段尾累计 offset_seg 写 GM workspace（或块内归约）
      → offset_base = 前序段累计（同行前一接力段）
      → y_t = phi_t + offset_base + scanC_t → CopyOut
```

- 修正量 c_t 的计算无跨点依赖，阶段 1 完全并行；
- 串行性只剩「对 c 的前缀和」：段内用 vector 扫描（Kogge-Stone 式 log2(TileS) 步），段间每段只需接力 1 个 fp32 偏移量，接力通过 GM workspace + 核间屏障（同一道内按段序串行化，或每核负责一道内连续段的分块归约）实现；
- 每道独立：B 道之间的状态互不可见，workspace 按道分段。

#### host 侧设计

- **分核策略**：满核原则。以「道 × 段」为粒度：每道切成长度 TileS（推荐 8192 点）的段，段尽量均分到 AIV 核；一道内段数不足核数时，多道并行填充。B·T 极小（TC-01 [1,1]）走 T=1 快速路径或单核执行。
- **数据分块和内存优化策略**：phi 段（含前 halo）、c 段、输出段各 double buffer；workspace 布局：`[B × 段数上限] 个 fp32 段偏移` + 核间同步标志，按 32B 对齐；TileS 尾段用 DataCopyPad。
- **tilingkey 规划策略**：

| key 位 | 取值 |
|--------|------|
| [1:0] 段排布 | 0: 单核单段（T≤TileS，无接力），1: 多段接力（需 workspace 屏障） |

- **数据检测**（host 校验顺序，逐条对齐任务书 §2/§4）：
  1. phase 存在、为 2D、dtype==float32（否则明确报错，§4.6）；
  2. B,T≥1 且 T≤1048576（§2）；
  3. 有限值与 abs≤1e4 域校验在 PyTorch 层完成（§2）；
  4. 连续 ND 布局与同 NPU 校验（§4.5）；
  5. T=1 快速路径直接返回拷贝（§4.3）。

#### kernel 侧设计

```mermaid
flowchart TD
    A[Init: 解析 tiling, 分配 UB 与 workspace] --> B[阶段1: for seg in mySegs, CopyIn phi 段含 halo]
    B --> C[Compute: d/r/平局修正 → c_t 存 UB, 段尾 c 累计写 workspace]
    C --> D[核间同步: 按段序归约段偏移 offset_base]
    D --> E[阶段2: 段内前缀和 scanC → y=phi+offset_base+scanC → CopyOut]
    E --> F{还有 seg?}
    F -- 是 --> B
    F -- 否 --> G[结束]
```

- 段间同步采用「写 workspace 标志 + 自旋等待前段标志」的最小屏障（同道内段间为全序）；单段（T≤TileS）时跳过全部同步，走 tiling key=0 路径。
- arch22/arch35 同一 vector 写法，TileS 与 workspace 常量按架构容量在各自 arch 目录调整。
- workspace 布局表：

| 偏移 | 内容 | 大小 |
|------|------|------|
| 0 | 段偏移数组 segOffset[B × maxSegs] | 4·B·maxSegs 字节，32B 对齐 |
| 对齐后 | 同步标志 flags[B × maxSegs] | 4·B·maxSegs 字节 |
| 末尾 | 保留对齐填充 | — |

#### 性能优化要点（终态）

| 优化项 | 预期效果 | 依据 |
|--------|----------|------|
| c_t 并行预计算 + 段内 vector 前缀和 | 串行依赖压缩到 log2(TileS) 步向量扫描 | 读码推导，未实测 |
| �段仅 1 个 fp32 接力标量 | 核间通信量最小化 | 读码推导，未实测 |
| double buffer | 拷入与计算流水 | 读码推导，未实测 |
| T=1 / 单段快速路径 | 极小测点省去同步开销 | 读码推导，未实测 |
| 未采用：fp64 NPU 累加 | 排除原因：架构无 fp64 向量高吞吐，且 §7 精度口径允许 FP32 算 d、FP64 仅在 CPU golden | 本设计分析 |
| 未采用：单核整道串行 | 排除原因：T=262145 大测点无法达 0.3 倍标杆 | 本设计分析 |

> 注：本节为读码与推导的推荐方案，性能数字仅引用任务书 §6 标杆表（NVIDIA H100 实测），未含 NPU 实测数据。

#### 数据分块与 UB 预算细化

| 缓冲 | 用途 | 单缓冲大小（TileS=8192） | 说明 |
|------|------|--------------------------|------|
| phiSeg0/phiSeg1 | 输入段 double buffer | 8192×4B = 32 KiB ×2 | fp32，含前 halo |
| cSeg0/cSeg1 | 修正量 double buffer | 8192×4B = 32 KiB ×2 | fp32 |
| scanSeg | 段内前缀和工作区 | 32 KiB | 可与 cSeg 复用 |
| ySeg0/ySeg1 | 输出段 double buffer | 32 KiB ×2 | fp32 |

总 UB 占用约 160~192 KiB；架构 UB 偏小时 TileS 降为 4096。workspace 按 T 上限 1048576、B 上限按 tiling 申请：segOffset + flags ≈ 8·B·(T/TileS) 字节，即便 T=1048576、B=32 也仅约 10 MiB 量级，可控。

#### 平局与取模的向量实现细节

- 取模：r = fmod(d+H, P) − H；fmod 结果可能为负，需 `r = Select(Less(r,0), r+P, r)` 修正到 [0,P)（§4.1）；
- 平局：`r = Select(And(EQ(r,-H), Greater(d,0)), H, r)`（§4.2）；
- 修正量：`c = Select(Less(Abs(d), H), 0, r−d)`；
- 全部为向量比较/选择指令，无标量分支；常量 P、H 以 fp32 精确表示 2π/π 的 float32 值，与 golden（FP32 算 d 与单步取模）逐指令同型，保证「半周期边界及相邻 FP32 值使用相同周期数判定」（§4.4）。

#### 与 golden 的一致性说明

golden 用 FP64 累加已定修正量、再转 FP32；kernel 用 fp32 前缀和累加 c。两者差异仅在前缀和的舍入累积，§7 容差以 Σabs(c_j) 线性放大项 8e-6·(1+…+Σabs(c_j)) 覆盖该差异，逐元素判定即可达成；每步修正周期数一致性由「与 golden 同型的 FP32 单步 d/r/平局判定」保证（TC-05/06 专项覆盖）。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|----------------|------|
| Atlas A2（arch22） | ✔ |
| Atlas A3（arch22） | ✔ |
| Ascend 950 系列（arch35，含 950PR） | ✔ |
| Ascend 910 系列 | 任务书硬件栏原文，与开发/测试环境口径存在出入，见「未确定点」 |

## 算子约束限制

按任务书 §4 逐条：

1. 差分和周期常量使用 FP32；取模结果在 [0,P)。
2. 计算修正量前，若 r_t=-H 且 d_t>0，将 r_t 置为 +H。
3. 每道独立累加，首元素不变；T=1 原样返回，不将初始相位置零。
4. 半周期边界及相邻 FP32 值须使用相同周期数判定。
5. 输入采用连续 ND 布局并位于同一 NPU；不修改输入，输出独立分配。
6. 不支持的 shape、dtype 或标量属性明确报错。
7. 不支持：非 float32、T>1048576、多维 axis 解缠、广播、非连续视图。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
|----------|------------------------|----------|
| 精度标准 | 独立 CPU 参考：FP32 算 d 与单步取模/平局，FP64 累加已定修正量后转 FP32；每点误差 ≤8e-6·(1+abs(phase_t)+Σabs(c_j))；小型边界测试要求每步修正周期数一致；补充检查：首元素保持、恒相位保持、非边界相邻解缠差 ≤ 半周期（允许 FP32 舍入）、每输出与输入相差整数周期；遵循《生态算子开源精度标准》（[mixed_tolerance_standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)） | 任务书 §7 |
| 性能标准 | 全用例 ≥0.3 倍标杆性能；标杆为 NVIDIA H100 80GB HBM3 自编 PyTorch 参考实现（CUDA Event 中位数，预热 10 测量 30），20 测点 116.896~508.704 μs | 任务书 §6 |

## 测试概览

- 用例分类：TC-01~TC-08（单点、常量、正/负绕回、半周期平局、多周期跳变、大偏置、多道尾部），共 8 类，逐条对应任务书 §5 表。
- 性能口径：CUDA Event（或 NPU 等价计时）中位数，预热 10 次、测量 30 次；测试点与 §6 标杆表 20 行一致。
- 复现入口：`tests/ascendc/phase_unwrap_1d/` 下按 README 执行 `test_phase_unwrap_1d.py` 与 `benchmark_phase_unwrap_1d.py`。

## 兼容性分析

- 新算子，无兼容性问题；`manifest.tsv` 注册、`tests/suites.json` 登记、README 导航更新均为追加式改动。
- 本算子使用 GM workspace 做段间接力，workspace 大小随 B 与段数增长，host tiling 需按 T=1048576 上限核算最大 workspace 并在上下文申请，避免越界。
- 双架构共享 c_t 与前缀和逻辑，任一架构修改需另一架构回归 TC-01~TC-08。

---

### 未确定点

1. 任务书硬件栏写「Ascend 910 系列」，而同批社区任务刷新口径为 950（arch35）/A2/A3（arch22）双架构；本文按双架构编写，最终以评审/任务刷新口径为准。
2. 段间接力的核间同步原语（workspace 标志自旋 vs 分块归约两次 launch）需在板端按实测取舍；本文给出推荐（workspace 标志）但无实测数据支撑。
