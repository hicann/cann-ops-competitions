# trace_linear_detrend 算子设计文档

> 说明：本仓（oil-gas-ops-prospect）目前没有已合入的 seismic/信号处理类算子，本文的工程形态与实现方案以仓内 `fused_bias_softmax`（行内归约+逐元素变换）、`complex64_mul`（三级流水骨架）与 `ops-gnn` 的 `edge_softmax`（行归一化 + arch22/arch35 双架构目录）为近亲推导，未引用任何未经实测的 NPU 数字。

# 需求背景（required）

## 需求来源

- 任务名称/批次：2026 年 12 月社区任务「trace_linear_detrend 算子开发」。
- 任务来源：SciPy Signal 数字信号处理核心模块 [`scipy/signal/_signaltools.py`](https://github.com/scipy/scipy/blob/main/scipy/signal/_signaltools.py)。
- 合入目标仓：[oil-gas-ops-prospect](https://gitcode.com/cann/oil-gas-ops-prospect)，算子目录 `ascendc/operators/trace_linear_detrend/`，设计文档提交目录 `docs/experiment/design/trace_linear_detrend/`。
- 验收流程：在 [cann-competitions](https://gitcode.com/cann/cann-competitions/tree/master/04_tasks/01_community-task-2026/tasklist) 以 PR 提交设计文档，评审通过后合入。

## 背景介绍

### 算子功能定位

- 一句话定义：对每条地震道 `[B,T]` 独立做最小二乘直线拟合，返回去除线性趋势（去均值 + 去斜率）后的残差，不返回拟合参数。
- 数学公式：

$$
u_t=t-\frac{T-1}{2},\quad \mu_b=\frac1T\sum_t x_{b,t},\quad
a_b=\frac{\sum_t u_t x_{b,t}}{T(T^2-1)/12}
$$
$$
y_{b,t}=x_{b,t}-\mu_b-a_bu_t\qquad(T\ge2)
$$

### 业界对标

- 对标 SciPy `scipy.signal.detrend`（type='linear'），但其语义为整体调用；本算子固定按 2D 输入逐道（沿最后一维）拟合，且只返回残差（任务书 §4.2）。
- 语义差异点：`T=1` 时残差精确为零；`T=2` 时参考残差为零（任务书 §4.1）；斜率分母 `T(T^2-1)/12` 即中心化时间向量 `u` 的平方和 `Σu_t^2`，可解析预计算，无需在 kernel 内求平方和。

### 工程形态

- 工程模式：Host C API + Kernel 直调（aclnn 两段式），Python 层经 pybind 暴露 `trace_linear_detrend(x)`，导入方式 `from oil_gas_ops_prospect.trace_linear_detrend import trace_linear_detrend`（任务书「验收交付件」）。
- 代码落位：
  - `ascendc/operators/trace_linear_detrend/op_host/`（tiling 与 shape 校验、`Σu^2` 常量计算）
  - `ascendc/operators/trace_linear_detrend/op_kernel/`（AIV kernel，双架构共用实现，按 arch35/arch22 编译目标分别出包）
  - `ascendc/pybind/trace_linear_detrend.py` 与 `ascendc/pybind/csrc/trace_linear_detrend/bindings.cpp`
  - `tests/ascendc/trace_linear_detrend/`（golden.py / test_*.py / benchmark_*.py）
- 仓内近亲（已合入、可复用结构）：
  - `oil-gas-ops-prospect/ascendc/operators/fused_bias_softmax/op_kernel/fused_bias_softmax.cpp`：行内归约出统计量（softmax 的行 max/sum）再广播回逐元素变换的两遍式结构，与本算子「行内求 Σx 与 Σux → 逐元素 x−μ−a·u」同构，作为推荐方案直接推导依据。
  - `oil-gas-ops-prospect/ascendc/operators/complex64_mul/op_kernel/complex64_mul_impl.h`：MTE2/V/MTE3 三级流水与 `OgOpsKernel::ElementwiseTileKernel` 基类，逐 tile 访存-计算-写回复用该骨架。
  - `oil-gas-ops-prospect/ascendc/operators/_common/op_host/og_elementwise_tiling.h`、`og_index_tiling.h`：公共分核/tile 结构。
  - 跨仓近亲（仓内无同类信号处理算子，参考结构最接近的实现）：`ops-gnn/csrc/npu/edge_softmax/`——按行在线归约 + 广播逐元素计算，`op_kernel/` 下分 `arch22/` 与 `arch35/` 双架构目录。

### 接口规格

- Python 层函数签名（任务书 §1，必选）：

```python
def trace_linear_detrend(x: torch.Tensor) -> torch.Tensor: ...
```

- aclnn/Host 层原型（与 pybind 头一致）：`trace_linear_detrend(x: aclTensor, residual: aclTensor)`（输出独立分配，不修改输入）。

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
| --- | --- | --- | --- | --- | --- |
| x | 输入地震道 | 张量 | float32 | B,T≥1；有限 abs≤1e4；连续 ND 布局、同 NPU；不可修改 | [B,T] |
| residual | 去趋势残差 | 张量 | float32 | 逐道独立拟合；只返回残差，不返回斜率/截距 | [B,T] |

- 非法值行为：非 float32 dtype、维度≠2、B/T=0、非连续布局，均明确报错并拒绝（任务书 §2.4）。本算子无标量参数。

### 数学公式

- 中心化时间 `u_t = t − (T−1)/2`；行均值 `μ_b = (1/T)Σx_{b,t}`；行斜率 `a_b = Σu_t x_{b,t} / Σu_t^2`，其中 `Σu_t^2 = T(T^2−1)/12` 解析可算；残差 `y_{b,t} = x_{b,t} − μ_b − a_b·u_t`（`T≥2`）。与 §7 golden（CPU float64 中心化公式）同一形态。

# 需求分析（required）

## 需求描述

- 用 AscendC 向量算子（AIV）实现逐道最小二乘去趋势：支持 float32 `[B,T]`，T=1 精确零、T=2 参考残差为零，精度满足单标杆策略（每元素误差 ≤5e-5·max(1, max_t abs(x[b,t]))，任务书 §7），性能 ≥0.3 倍 H100 标杆（任务书 §6），目标硬件 Ascend 950（arch35）与 Atlas A2/A3（arch22）双架构。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义与可白嫖的代数量 | 每行两个内积（Σx、Σux）+ 逐元素线性组合；可白嫖量：① `Σu_t^2 = T(T²−1)/12` host 解析预计算，kernel 不需求平方和；② `Σu_t = 0`（中心化）使斜率与均值解耦，两内积可独立归约；③ `u_t = t − (T−1)/2` 逐 tile 由向量指令生成（iota + 缩放偏移），不需从 GM 搬运 |
| 2 | 接口原型 | Python `trace_linear_detrend(x)`；Host C API 追加 `residual` 出参；见「接口规格」 |
| 3 | 参数规格 | x: float32 [B,T] 连续，B,T≥1，有限 abs≤1e4；无标量参数（任务书 §2.4） |
| 4 | 支持数据类型 | 仅 L1：float32（任务书 §3），参与功能与 NPU 性能验收 |
| 5 | 目标芯片与 arch 映射 | Ascend 950（arch35）与 Atlas A2/A3（arch22），双架构同源 kernel、按编译目标分别出包；AIV 向量算子，不涉及 Cube |
| 6 | 精度要求 | float32：CPU float64 按中心化公式计算、逐道转 float32 为参考；每元素误差 ≤5e-5·max(1, max_t(abs(x[b,t])))；T=1 精确 0（任务书 §7）；补充检查：常数/直线残差近零；残差与常数向量、中心化时间向量内积近零 |
| 7 | 性能预期 | 所有用例 ≥0.3 倍标杆；标杆为 NVIDIA H100 80GB HBM3 自编 PyTorch 参考实现 CUDA Event 完整调用耗时中位数（预热 10 次、测量 30 次），20 个用例 20.528–133.120 μs（任务书 §6 标杆表，如用例 19 [2,262145] 为 131.488 μs）；门槛按各用例数字 ÷0.3 计算，禁止引用任何 NPU 实测数字 |
| 8 | 代码架构选型 + 可行性 | 选 AIV 向量流水 + 行均分核，两遍式（先归约后逐元素）。已排除死路：① Normal Equation 通用矩阵解——退化为对角问题，通用解法徒增计算与精度风险；② 在 kernel 内求 `Σu²`——host 解析式零成本且精确；③ 逐行单遍在线更新——两遍式已受 H100 标杆（约 116–133 μs，纯访存+归约量级）约束，单遍递推精度不足且无收益 |
| 9 | 评测来源 | golden.py（CPU float64 参考）+ test_trace_linear_detrend.py（TC-01~TC-08）+ benchmark（msprof op 口径，对标任务书 §6 标杆表） |

# 详细设计（required）

## 算子分析

### 数学公式

- 每道两个标量统计量：`Sx_b = Σ_t x_{b,t}`，`Sux_b = Σ_t u_t·x_{b,t}`（`u_t = t − (T−1)/2`）。
- `μ_b = Sx_b / T`；`a_b = Sux_b / (T(T²−1)/12)`；残差 `y_{b,t} = (x_{b,t} − μ_b) − a_b·u_t`。
- `T=1`：公式退化为残差恒 0（拟合点即自身）；`T=2`：两点精确落在线上，参考残差为 0（数值上按公式计算亦为 0 量级）。

### 支持数据类型

- 输入/输出均为 float32；无 host→device 标量参数。

### 支持形状

| 接口 | 形状约束 | 退化场景 |
| --- | --- | --- |
| trace_linear_detrend | x/residual: float32 `[B,T]`，B,T≥1 | `T=1`：残差精确 0（快速返回全零）；`T=2`：参考残差为零；`T=4096+`：归约走 tree-reduce，尾部用例 TC-06 覆盖 |

## 算子实现

### 实现方案

#### 总体架构与数据流

- 纯 AIV（向量核）算子，两层并行：核间按行均分——每核负责若干完整道，行归约不跨核；核内按 tile 沿时间轴切分。
- kernel 变体划分：

| 变体 | 触发条件（host 判定后编入 tilingkey） | 职责 |
| --- | --- | --- |
| SINGLE_PASS | `T=1` | 直接写零输出，不进流水 |
| TWO_PASS | `T≥2` | 第一遍逐 tile 归约 Σx 与 Σux（向量两通道并行累加）；第二遍逐 tile 逐元素 `y=(x−μ)−a·u` |

- 数据流（TWO_PASS）：

```mermaid
flowchart LR
    GM[GM: x float32] -->|MTE2 double buffer| UB1[UB: x tile 第一遍]
    UB1 -->|RedSum| S1[寄存器: Σx tile 部分和]
    UB1 -->|u=iota 缩放, mul, RedSum| S2[寄存器: Σux tile 部分和]
    S1 --> MU[标量: mu=Sx/T, a=Sux/Σu2]
    S2 --> MU
    GM2[GM: x 第二遍] --> UB2[UB: x tile]
    MU --> UB3[UB: y = x - mu - a*u]
    UB3 -->|MTE3| GM3[GM: residual]
```

#### host 侧设计

- **分核策略**：满核原则——`coreNum = min(B, 可用 AIV 核数)`；B < 核数时对大 T 行（如标杆用例 18/19 的 T=131073/262145）启用「一行多核」：各核先算本段部分和写入 GM workspace，再归约出 μ/a 广播，第二遍各核只处理本段。均分 + 余块：`rowsPerCore = B / coreNum`，余数行由前 `B % coreNum` 个核各多担一行。
- **数据分块和内存优化策略**：`u_t` 由 `WholeGenIota`/等价向量生成（tile 内 iota × 1.0 + tile 全局偏移 − (T−1)/2），避免时间向量占 GM 带宽；两遍各读一遍 GM，第二遍可复用第一遍 UB 缓存仅当 tile 足够小，否则以再读 GM 换 UB 空间（大 T 时 GM 带宽冗余可接受）；第一遍归约用 double buffer 覆盖 MTE2 延迟。
- **tilingkey 规划策略**：

| 分支 | tilingkey | 说明 |
| --- | --- | --- |
| SINGLE_PASS（T=1） | 0 | 写零快速路径 |
| TWO_PASS 单行单核 | 1 | 默认 |
| TWO_PASS 一行多核 | 2 | 段间 workspace 协同 |

- **数据检测**（host 校验顺序，对齐任务书 §2.4）：① x 为 2 维、dtype==float32、B,T≥1；② x 连续 ND 且同设备；本算子无标量参数，无额外标量校验；任一不满足即返回对应错误码并明确报错，不触发 kernel（有限值与 abs≤1e4 由调用方按 §2 保证）。

#### kernel 侧设计

- Init 阶段：解析 tilingdata（B、T、invT、invSu2、coreRows、tileElems、tileOffset），设置 GM buffer、分配 UB、按 tilingkey 分支。
- Process（TWO_PASS，单行单核）：

```mermaid
flowchart TB
    A[Init: 读 tiling / 申请 UB / SetBuffer] --> B[循环每道]
    B --> C[第一遍: 逐 tile CopyIn x, 向量归约 Σx 与 Σux 累进寄存器]
    C --> D{行内还有 tile?}
    D -- 是 --> C
    D -- 否 --> E[标量收尾: mu=Sx/T, a=Sux/Σu2, Σu2 为 host 下发常数]
    E --> F[第二遍: 逐 tile CopyIn x, 生成 u, y=x-mu-a*u, CopyOut]
    F --> G{还有道?}
    G -- 是 --> B
    G -- 否 --> H[结束]
```

- SINGLE_PASS（T=1）：跳过归约，直接以 `Dup` 写零输出。
- workspace 布局（仅「一行多核」分支使用）：

| 区域 | 内容 | 大小 | 说明 |
| --- | --- | --- | --- |
| ws_partial | 各核每段部分和 (Σx, Σux) | coreNum × segPerCore × 2 × 4B | 归约前缓存 |

单行单核分支 workspace 大小为 0。

#### 性能优化要点（终态）

- 设计阶段无上板数据，下表为优化项与预期机理，终态数据待自测报告补齐，本文不引用任何 NPU 实测数字。

| 优化项 | 预期效果 | 状态 |
| --- | --- | --- |
| host 解析 `Σu²=T(T²−1)/12` | 省一遍平方归约，消除一项 O(T) 计算 | 设计采用，未实测 |
| `u_t` 向量 iota 生成 | 时间向量不占 GM 带宽与 UB 常驻空间 | 设计采用，未实测 |
| Σx 与 Σux 双通道并行归约 | 第一遍单次读入同时产出两个统计量 | 设计采用，未实测 |
| T=1 写零快速路径 | 最小用例（标杆 20.528 μs 档）免空跑流水 | 设计采用，未实测 |
| 未采用：Normal Equation 通用求解 | 对角退化问题，徒增计算与精度风险 | 已排除 |
| 未采用：f16 / 递归单遍 | 精度不满足 §7 | 已排除 |

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Ascend 950（arch35，950PR） | 是 |
| Atlas A2 / A3（arch22） | 是 |
| 其他（按仓 README 惯例默认不勾选） | 否 |

说明：任务书「开发/测试硬件要求」表述为 Ascend 910 系列（CANN 9.1.0+、PyTorch 2.7+、配套 torch_npu），本任务按双架构 arch35+arch22 同源实现适配，仓内以编译目标区分。

## 算子约束限制

- 仅支持 float32 `[B,T]` 连续 ND 输入；不支持非连续布局、广播、多维输入（任务书 §2.4.3）。
- 不修改输入，输出独立分配（任务书 §2.4.3）。
- 只返回残差，不返回斜率或截距；各道独立拟合（任务书 §4.2）。
- `T=1` 残差精确为零；`T=2` 参考残差为零（任务书 §4.1）。
- 不支持的 shape、dtype 明确报错（任务书 §2.4.4）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
| --- | --- | --- |
| 精度标准 | float32：CPU float64 按中心化公式计算、逐道转 float32 为参考；每元素误差 ≤5e-5·max(1, max_t(abs(x[b,t])))；T=1 精确 0；补充检查常数/直线残差近零、残差与常数及中心化时间向量内积近零 | 任务书 §7 精度要求表 |
| 精度容差标准名与版本 | 《生态算子开源精度标准》mixed_tolerance_standard，单标杆精度验收 | [mixed_tolerance_standard.md](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 性能标准 | 所有用例耗时 ≤ 对应用例 H100 标杆耗时 ÷ 0.3（即 ≥0.3 倍标杆性能）；标杆为 NVIDIA H100 80GB HBM3 自编 PyTorch 参考实现 CUDA Event 完整调用耗时中位数（预热 10、测量 30），20 个用例区间 20.528–133.120 μs，如用例 19 [2,262145] 为 131.488 μs，门槛即 ≤438.30 μs | 任务书 §6 性能标杆表 |

## 测试概览

- 功能用例：TC-01~TC-08（单点、两点、精确直线、常数、趋势加扰动、大尾部、小幅值、时间反转），对照任务书 §5 表；golden 采用 CPU float64 独立参考。

| 编号 | 场景要点 | 覆盖点 |
| --- | --- | --- |
| TC-01 | B=3,T=1 | 残差精确零快速路径 |
| TC-02 | T=2 正负混合 | 两点参考残差为零 |
| TC-03 | T=127, x=2t+3 | 精确直线残差近零 |
| TC-04 | B=4,T=4096, x=-7 | 常数输入残差近零 |
| TC-05 | T=257 线性项+正弦 | 保留非线性残差 |
| TC-06 | B=32,T=8193 | 大尾部归约 |
| TC-07 | abs(x)≈1e-5 | 小幅值绝对精度 |
| TC-08 | 沿时间反转 | 残差相应反转（斜率符号） |

- 性能用例：任务书 §6 标杆表 20 组 shape 一一对应；性能口径为 msprof op 完整调用耗时，warmup 10 次 + 采样 30 次取中位数，与标杆同口径。
- 复现入口：`tests/ascendc/trace_linear_detrend/` 下 `test_trace_linear_detrend.py`（精度）与 `benchmark_trace_linear_detrend.py`（性能），README 给出 hidevlab webIDE（A2/A3/950）申请与执行步骤。

## 环境依赖与风险

- 软件版本：CANN 9.1.0 及以上、PyTorch 2.7+、配套 torch_npu（任务书「核心开发要求」）。
- 算力资源：hidevlab webIDE 申请 A2/A3/950（950 需白名单），开源仓 100 小时免费时长，注意保存与备份（任务书「环境获取」）。
- 风险与对策：
  - 大 T 归约精度：第一遍 Σx/Σux 按 tile 部分和 + 标量 Kahan 收尾；若 TC-07 小幅值用例临界，改部分和数组按多通道交错累加以降低相关性。
  - T=1/T=2 快速路径与主路径行为差异：golden 与 kernel 均显式分支，用 TC-01/TC-02 锁定。
  - 一行多核分支同步：部分和经 GM workspace 两阶段归约，需 host 保证 workspace 清零与同步；先用单行单核通过精度用例再启用。

## 设计检查单（评审对照）

- [x] 六段结构完整：需求背景 / 需求分析 / 详细设计 / 支持硬件 / 算子约束限制 / 可维可测分析。
- [x] 固定表齐全：参数规格表、支持硬件勾选表、验收标准来源表。
- [x] 精度与性能标准均标注任务书 § 条款号；性能数字仅引用 §6 H100 标杆表，无编造 NPU 实测。
- [x] 双架构（arch35 + arch22）同时适配并在工程形态中说明落位。
- [x] 分核策略、tilingkey 规划、host 校验顺序、kernel 流水与 workspace 布局均已具体化。

## 附录：golden 计算伪代码（与 §7 精度判定同形态）

```python
def golden(x: np.ndarray) -> np.ndarray:          # x: float32 [B,T]
    x64 = x.astype(np.float64)
    B, T = x64.shape
    if T == 1:
        return np.zeros_like(x, dtype=np.float32)  # 残差精确零
    u = np.arange(T, dtype=np.float64) - (T - 1) / 2
    mu = x64.mean(axis=1, keepdims=True)
    a = (u[None, :] * x64).sum(axis=1, keepdims=True) / (T * (T * T - 1) / 12)
    y = x64 - mu - a * u[None, :]
    return y.astype(np.float32)
```

## 兼容性分析

- 新增算子，无存量接口兼容性问题。
- 需在 `ascendc/operators/manifest.tsv` 注册、`tests/suites.json` 登记测试入口、更新 README 导航（任务书「PR 申请合入」）；公共头无修改，不影响其他 arch 与产品线。
- 若后续扩展返回斜率/截距的接口变体，仅新增出参绑定，kernel 归约部分完全复用，无存量波及。
- 设计文档、自测用例、自测报告、待验收代码四类交付件按任务书「验收交付件」同步提交；本文档随 PR 提交至 `docs/experiment/design/trace_linear_detrend/`。
