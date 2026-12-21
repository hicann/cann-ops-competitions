# trace_agc_rms 算子设计文档

> 说明：本仓（oil-gas-ops-prospect）目前没有已合入的 seismic/信号处理类算子，本文的工程形态与实现方案以仓内 `complex64_mul`（流水骨架）、`fused_bias_softmax`（行内归约+归一化）与 `ops-gnn` 的 `edge_softmax`（行归一化 + arch22/arch35 双架构目录）为近亲推导，未引用任何未经实测的 NPU 数字。

# 需求背景（required）

## 需求来源

- 任务名称/批次：2026 年 12 月社区任务「trace_agc_rms 算子开发」。
- 任务来源：Seismic Unix 地震勘探数据处理软件 [`src/su/main/amplitudes/sugain.c`](https://github.com/JohnWStockwellJr/SeisUnix/blob/master/src/su/main/amplitudes/sugain.c)。
- 合入目标仓：[oil-gas-ops-prospect](https://gitcode.com/cann/oil-gas-ops-prospect)，算子目录 `ascendc/operators/trace_agc_rms/`，设计文档提交目录 `docs/experiment/design/trace_agc_rms/`。
- 验收流程：在 [cann-competitions](https://gitcode.com/cann/cann-competitions/tree/master/04_tasks/01_community-task-2026/tasklist) 以 PR 提交设计文档，评审通过后合入。

## 背景介绍

### 算子功能定位

- 一句话定义：沿地震道时间轴，对每点用「长度为 `window` 的居中窗内均方根（RMS）」作为分母做自动增益控制（AGC），输出归一化后的道数据。
- 数学公式：

$$
r=(W-1)/2,\quad L_t=\max(0,t-r),\quad R_t=\min(T-1,t+r)
$$
$$
e_{b,t}=\frac{\sum_{j=L_t}^{R_t}x_{b,j}^2}{R_t-L_t+1},\qquad
y_{b,t}=\frac{x_{b,t}}{\max(\sqrt{e_{b,t}},\epsilon)}
$$

### 业界对标

- 对标 Seismic Unix `sugain.c` 的 AGC 增益模式（局部 RMS/均值能量归一化）。
- 语义差异点：分母为开方后的幅度 `sqrt(e)`，epsilon 作用于开方之后（任务书 §4.2）；窗在时间边界截断、分母为实际采样数（任务书 §4.1）；`window=1` 时退化为 `x/max(abs(x), epsilon)`（任务书 §4.3）。

### 工程形态

- 工程模式：Host C API + Kernel 直调（aclnn 两段式），Python 层经 pybind 暴露 `trace_agc_rms(x, window, epsilon)`，导入方式 `from oil_gas_ops_prospect.trace_agc_rms import trace_agc_rms`（任务书「验收交付件」）。
- 代码落位：
  - `ascendc/operators/trace_agc_rms/op_host/`（tiling 与 shape/标量校验）
  - `ascendc/operators/trace_agc_rms/op_kernel/`（AIV kernel，双架构共用实现，按 arch35/arch22 编译目标分别出包）
  - `ascendc/pybind/trace_agc_rms.py` 与 `ascendc/pybind/csrc/trace_agc_rms/bindings.cpp`
  - `tests/ascendc/trace_agc_rms/`（golden.py / test_*.py / benchmark_*.py）
- 仓内近亲（已合入、可复用结构）：
  - `oil-gas-ops-prospect/ascendc/operators/complex64_mul/op_kernel/complex64_mul_impl.h`：MTE2/V/MTE3 三级流水（搬下一拍、算本拍、写上一拍）与 `OgOpsKernel::ElementwiseTileKernel` 基类，本算子逐 tile 访存-计算-写回复用该骨架（float32 输入省去拆/合平面两步）。
  - `oil-gas-ops-prospect/ascendc/operators/fused_bias_softmax/op_kernel/fused_bias_softmax.cpp`：行内归约出统计量再逐元素归一化的两遍式结构，与本算子「行内平方和→RMS→逐点除法」同构。
  - `oil-gas-ops-prospect/ascendc/operators/_common/op_host/og_elementwise_tiling.h`、`og_index_tiling.h`：公共分核/tile 结构。
  - 跨仓近亲（仓内无同类信号处理算子，参考结构最接近的实现）：`ops-gnn/csrc/npu/edge_softmax/`——按行在线归约 + 逐元素归一化，`op_kernel/` 下分 `arch22/` 与 `arch35/` 双架构目录；其分核与流水设计直接作为本算子推荐方案的推导依据。

### 接口规格

- Python 层函数签名（任务书 §1，必选）：

```python
def trace_agc_rms(x: torch.Tensor, window: int, epsilon: float = 1e-6) -> torch.Tensor: ...
```

- aclnn/Host 层原型（与 pybind 头一致）：`trace_agc_rms(x: aclTensor, window: int, epsilon: float, y: aclTensor)`（输出独立分配，不修改输入）。

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
| --- | --- | --- | --- | --- | --- |
| x | 输入地震道 | 张量 | float32 | B,T≥1；有限值 abs≤1e4；连续 ND 布局、同 NPU；不可修改 | [B,T] |
| window | AGC 窗长 | 标量 int | int（必传） | 正奇数，≤65535；可大于 T | — |
| epsilon | 幅度下界（与振幅同单位） | 标量 float | float | ∈[1e-6,1e4]，默认 1e-6 | — |
| y | 归一化输出 | 张量 | float32 | 非法输入显式报错 | [B,T] |

- 非法值行为：非 float32 dtype、维度≠2、B/T=0、非连续布局、window 非正/偶数/超 65535、epsilon 越界（≤0 或 >1e4），均明确报错并拒绝（任务书 §2.4.5、TC-08）。

### 数学公式

- 均方能量 `e_{b,t}` 为窗 `[L_t, R_t]` 内 `x^2` 的算术平均；分母 `max(sqrt(e_{b,t}), epsilon)`；输出 `y_{b,t} = x_{b,t} / max(sqrt(e_{b,t}), epsilon)`。与 §7 精度判定 golden（CPU float64 逐窗平方求和）同一形态。

# 需求分析（required）

## 需求描述

- 用 AscendC 向量算子（AIV）实现逐道 RMS-AGC：支持 float32 `[B,T]`、window 正奇数 ≤65535（可大于 T）、边界截断，精度满足单标杆策略（每元素 abs 误差 ≤3e-5+3e-5·abs(ref)，全零精确 0，任务书 §7），性能 ≥0.3 倍 H100 标杆（任务书 §6），目标硬件 Ascend 950（arch35）与 Atlas A2/A3（arch22）双架构。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义与可白嫖的代数量 | 滑窗平方均值 + 开方 + 逐点除法；可白嫖量：滑窗平方和 = 平方序列前缀和之差 `Q[R_t+1]-Q[L_t]`，O(T·W) 降为 O(T)；窗计数 `n_t = min(t+r,T-1)-max(t-r,0)+1` 解析可算 |
| 2 | 接口原型 | Python `trace_agc_rms(x, window, epsilon=1e-6)`；Host C API 追加 `y` 出参；见「接口规格」 |
| 3 | 参数规格 | x: float32 [B,T] 连续；window 正奇数 ≤65535 可大于 T；epsilon ∈[1e-6,1e4]；非法显式报错（任务书 §2.4，含 TC-08 偶数窗/0/负 epsilon 发射前拒绝） |
| 4 | 支持数据类型 | 仅 L1：float32（任务书 §3），参与功能与 NPU 性能验收 |
| 5 | 目标芯片与 arch 映射 | Ascend 950（arch35）与 Atlas A2/A3（arch22），双架构同源 kernel、按编译目标分别出包；AIV 向量算子，不涉及 Cube |
| 6 | 精度要求 | float32：CPU float64 逐窗平方求和为独立参考；每元素 abs 误差 ≤3e-5+3e-5·abs(ref)；全零输入精确输出 0（任务书 §7）；补充检查：常量且 abs(x)≥epsilon 时输出其符号；正幅值整体缩放且下界未激活时结果保持 |
| 7 | 性能预期 | 所有用例 ≥0.3 倍标杆；标杆为 NVIDIA H100 80GB HBM3 自编 PyTorch 参考实现 CUDA Event 完整调用耗时中位数（预热 10 次、测量 30 次），20 个用例 63.776–78.144 μs（任务书 §6 标杆表，如用例 20 [4,262145]/W=255 为 78.144 μs）；门槛按各用例数字 ÷0.3 计算，禁止引用任何 NPU 实测数字 |
| 8 | 代码架构选型 + 可行性 | 选 AIV 向量流水 + 行均分核；平方滑窗走前缀和（大窗）或直接窗求和（小窗）两个 kernel 变体。已排除死路：① Cube/Matmul 做滑窗——1D 滑窗无矩阵语义且 T·W 展开内存爆炸；② 递归滑窗更新（减头加尾）——浮点误差随步进累积，W=65535 时长尾用例（TC-07）精度不满足 §7，故大窗改用 Kahan 前缀和；③ f16 计算——§7 容差不满足 |
| 9 | 评测来源 | golden.py（CPU float64 参考）+ test_trace_agc_rms.py（TC-01~TC-08）+ benchmark（msprof op 口径，对标任务书 §6 标杆表） |

# 详细设计（required）

## 算子分析

### 数学公式

- 平方：`p_{b,j} = x_{b,j}^2`。
- 截断窗：`L_t = max(0, t-r)`, `R_t = min(T-1, t+r)`, `r = (W-1)/2`；计数 `n_t = R_t - L_t + 1`。
- 前缀和形态：`Q_k = Σ_{j<k} p_{b,j}`，则 `e_{b,t} = (Q_{R_t+1} - Q_{L_t}) / n_t`，分母 `d_{b,t} = max(sqrt(e_{b,t}), epsilon)`。
- 输出：`y_{b,t} = x_{b,t} / d_{b,t}`；全零窗口输出精确零。

### 支持数据类型

- 输入/输出均为 float32；`window`/`epsilon` 为 host 侧标量，不落 NPU 内存。

### 支持形状

| 接口 | 形状约束 | 退化场景 |
| --- | --- | --- |
| trace_agc_rms | x/y: float32 `[B,T]`，B,T≥1 | `window>T`：整行截断为全行 RMS；`window=1`：`y=x/max(abs(x),epsilon)`（任务书 §4.3）；`T=1`：单点退化为 window=1 语义；全零输入：精确 0 |

## 算子实现

### 实现方案

#### 总体架构与数据流

- 纯 AIV（向量核）算子，两层并行：核间按行（道维）均分——每核负责若干完整道，滑窗不跨核；核内按 tile 沿时间轴切分，行内跨 tile 用寄存器 carry 顺序推进。
- kernel 变体划分：

| 变体 | 触发条件（host 判定后编入 tilingkey） | 职责 |
| --- | --- | --- |
| DIRECT_WIN | `W ≤ 32` 或 `W ≥ T`（截断后即整行） | 逐点直接对窗内平方求和，不建前缀和 |
| PREFIX_SUM | `32 < W < T` | 每行先做平方前缀和（Kahan 补偿），再逐点查表求滑窗平方和 |

- 数据流（以 PREFIX_SUM 为例）：

```mermaid
flowchart LR
    GM[GM: x float32] -->|MTE2 double buffer| UB1[UB: x tile]
    UB1 -->|自乘求平方| UB2[UB: 平方 tile]
    UB2 --> UB3[UB: Kahan 前缀和 + 行 carry]
    GM2[GM: x 本拍] --> UB4[UB: x tile 第二遍]
    UB3 -->|e 开方 + max eps| UB5[UB: y = x / d]
    UB5 -->|MTE3| GM3[GM: y]
```

#### host 侧设计

- **分核策略**：满核原则——`coreNum = min(B, 可用 AIV 核数)`；B < 核数时对大 T 行（如标杆用例 19/20 的 T=262145）启用「一行多核」沿时间轴均分，段间重叠 `r` 个点，段边界用 GM workspace 传递各段前缀和修正量。均分 + 余块：`rowsPerCore = B / coreNum`，余数行由前 `B % coreNum` 个核各多担一行。
- **数据分块和内存优化策略**：UB 分配——输入 double buffer（2×tileBytes）、平方与前缀和各 1×tileBytes、输出复用输入 UB buffer（GM 输出独立）；MTE2/V/MTE3 三级流水；window、epsilon 随 tilingdata 下发；`sqrt` 用向量 `Sqrt` 指令在 V 阶段完成，除法用向量 `Div`/倒数乘法。
- **tilingkey 规划策略**：

| 分支 | tilingkey | 说明 |
| --- | --- | --- |
| DIRECT_WIN 单行单核 | 0 | 小窗/整行截断，直接窗求和 |
| DIRECT_WIN 一行多核 | 2 | 大 T 段间 workspace 协同 |
| PREFIX_SUM 单行单核 | 1 | 大窗，前缀和查表 |
| PREFIX_SUM 一行多核 | 3 | 大窗 + 大 T，workspace 协同 |

- **数据检测**（host 校验顺序，对齐任务书 §2.4 与 TC-08）：① x 为 2 维、dtype==float32、B,T≥1；② x 连续 ND 且同设备；③ window 为 int 且正奇数（拒绝偶数、0、负数）、≤65535；④ epsilon > 0 且 ≤1e4；任一不满足即返回对应错误码并明确报错，不触发 kernel（有限值与 abs≤1e4 由调用方按 §2 保证，host 做 dtype/stride 级检查）。

#### kernel 侧设计

- Init 阶段：解析 tilingdata（B、T、W、r、epsilon、coreRows、tileElems），设置 GM buffer、分配 UB、按 tilingkey 分支。
- Process（PREFIX_SUM 分支，单行单核）：

```mermaid
flowchart TB
    A[Init: 读 tiling / 申请 UB / SetBuffer] --> B[循环每道]
    B --> C[CopyIn: MTE2 搬入本 tile x double buffer]
    C --> D[Compute: 平方]
    D --> E[Kahan 累加前缀和写回 UB 表]
    E --> F{行内还有 tile?}
    F -- 是 --> C
    F -- 否 --> G[第二遍循环: 逐 tile CopyIn x, 查前缀和得 e, Sqrt+max eps, Div, CopyOut y]
    G --> H{还有道?}
    H -- 是 --> B
    H -- 否 --> I[结束]
```

- DIRECT_WIN 分支：无前缀和表，Compute 内对每点直接在 `[max(0,t-r), min(T-1,t+r)]` 区间累加平方（窗 ≤32，按 8 点一组向量展开），其余流水一致。
- workspace 布局（仅「一行多核」分支使用）：

| 区域 | 内容 | 大小 | 说明 |
| --- | --- | --- | --- |
| ws_seg_prefix | 各段段首 r+1 点的段内平方前缀和 | coreNum × (r+1) × 4B | 段边界拼接修正 |
| ws_seg_offset | 各段时间轴起始偏移 | coreNum × 4B | 对齐用 |

单行单核分支 workspace 大小为 0。

#### 性能优化要点（终态）

- 设计阶段无上板数据，下表为优化项与预期机理，终态数据待自测报告补齐，本文不引用任何 NPU 实测数字。

| 优化项 | 预期效果 | 状态 |
| --- | --- | --- |
| 前缀和替代 O(T·W) 直接求和 | 大窗用例（W=255）计算量从 W 倍降为 1 倍 + 查表 | 设计采用，未实测 |
| 复用 complex64_mul 三级流水骨架 | MTE2/V/MTE3 重叠，访存不阻塞计算 | 设计采用，未实测 |
| 小窗 DIRECT_WIN 分支 | 省去前缀和预扫描一遍读 | 设计采用，未实测 |
| 未采用：递归滑窗（减头加尾） | 浮点误差长程累积，不满足 §7 精度 | 已排除 |
| 未采用：Cube 滑窗 / f16 | 无矩阵语义 / 精度不足 | 已排除 |

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Ascend 950（arch35，950PR） | 是 |
| Atlas A2 / A3（arch22） | 是 |
| 其他（按仓 README 惯例默认不勾选） | 否 |

说明：任务书「开发/测试硬件要求」表述为 Ascend 910 系列（CANN 9.1.0+、PyTorch 2.7+、配套 torch_npu），本任务按双架构 arch35+arch22 同源实现适配，仓内以编译目标区分。

## 算子约束限制

- 仅支持 float32 `[B,T]` 连续 ND 输入；不支持非连续布局、广播、多维输入（任务书 §2.4.4）。
- 不修改输入，输出独立分配（任务书 §4.4）。
- 边界窗口截断，分母为实际采样数；`window` 可大于 `T`（任务书 §4.1）。
- epsilon 作用于开方后的幅度；全零窗口输出零（任务书 §4.2）。
- `window=1` 时输出 `x/max(abs(x),epsilon)`（任务书 §4.3）。
- 不支持的 shape、dtype、标量属性明确报错（任务书 §4.5）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
| --- | --- | --- |
| 精度标准 | float32：CPU float64 逐窗平方求和为独立参考；每元素 abs 误差 ≤3e-5+3e-5·abs(ref)；全零输入精确输出 0；补充检查常量输入符号保持与整体缩放不变性 | 任务书 §7 精度要求表 |
| 精度容差标准名与版本 | 《生态算子开源精度标准》mixed_tolerance_standard，单标杆精度验收 | [mixed_tolerance_standard.md](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 性能标准 | 所有用例耗时 ≤ 对应用例 H100 标杆耗时 ÷ 0.3（即 ≥0.3 倍标杆性能）；标杆为 NVIDIA H100 80GB HBM3 自编 PyTorch 参考实现 CUDA Event 完整调用耗时中位数（预热 10、测量 30），20 个用例区间 63.776–78.144 μs，如用例 20 [4,262145]/W=255 为 78.144 μs，门槛即 ≤260.48 μs | 任务书 §6 性能标杆表 |

## 测试概览

- 功能用例：TC-01~TC-08（普通窗口、window=1 解析式、窗口超长、全零、孤立脉冲、小振幅 epsilon 分支、大尾部、非法属性发射前拒绝），对照任务书 §5 表；golden 采用 CPU float64 独立参考。

| 编号 | 场景要点 | 覆盖点 |
| --- | --- | --- |
| TC-01 | B=1,T=127,window=31 | 首尾截断窗动态计数 |
| TC-02 | T=257,window=1 | 退化为 x/max(abs(x),epsilon) 解析式 |
| TC-03 | T=7,window=31 | 窗口超长，每点 L/R 正确 |
| TC-04 | B=3,T=4096 全零 | 精确零输出 |
| TC-05 | 首/中/末孤立脉冲,window=255 | 边界归一化与窗能量覆盖 |
| TC-06 | abs(x)<epsilon | epsilon 下界分支 |
| TC-07 | B=32,T=8193,window=255 | 大尾部、多道独立 |
| TC-08 | 偶数 window、window=0、epsilon≤0 | 发射前 host 拒绝 |

- 性能用例：任务书 §6 标杆表 20 组 shape/参数一一对应；性能口径为 msprof op 完整调用耗时，warmup 10 次 + 采样 30 次取中位数，与标杆同口径。
- 复现入口：`tests/ascendc/trace_agc_rms/` 下 `test_trace_agc_rms.py`（精度）与 `benchmark_trace_agc_rms.py`（性能），README 给出 hidevlab webIDE（A2/A3/950）申请与执行步骤。

## 环境依赖与风险

- 软件版本：CANN 9.1.0 及以上、PyTorch 2.7+、配套 torch_npu（任务书「核心开发要求」）。
- 算力资源：hidevlab webIDE 申请 A2/A3/950（950 需白名单），开源仓 100 小时免费时长，注意保存与备份（任务书「环境获取」）。
- 风险与对策：
  - 大窗（W=255）+ 大 T（T=262145）用例为性能与精度双压力点：前缀和采用 Kahan 补偿；若精度仍临界，回退为按 tile 局部重算窗口和（分段直接求和），以计算换精度。
  - 一行多核分支的段边界 carry 逻辑复杂：先用单行单核通过全部精度用例，再开多核分支并单独用 TC-07/标杆用例 20 验证。

## 设计检查单（评审对照）

- [x] 六段结构完整：需求背景 / 需求分析 / 详细设计 / 支持硬件 / 算子约束限制 / 可维可测分析。
- [x] 固定表齐全：参数规格表、支持硬件勾选表、验收标准来源表。
- [x] 精度与性能标准均标注任务书 § 条款号；性能数字仅引用 §6 H100 标杆表，无编造 NPU 实测。
- [x] 双架构（arch35 + arch22）同时适配并在工程形态中说明落位。
- [x] 分核策略、tilingkey 规划、host 校验顺序（含 TC-08 非法属性拒绝）、kernel 流水与 workspace 布局均已具体化。

## 附录：golden 计算伪代码（与 §7 精度判定同形态）

```python
def golden(x: np.ndarray, window: int, epsilon: float = 1e-6) -> np.ndarray:
    x64 = x.astype(np.float64)                     # CPU float64 独立参考
    T = x.shape[1]
    r = (window - 1) // 2
    t = np.arange(T)
    L = np.maximum(0, t - r)
    R = np.minimum(T - 1, t + r)                   # 边界截断，分母为实际采样数
    cs = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x64 * x64, axis=1)], axis=1)
    e = (cs[:, R + 1] - cs[:, L]) / (R - L + 1)    # 滑窗均方能量
    y = x64 / np.maximum(np.sqrt(e), epsilon)      # epsilon 作用于开方后幅度
    return y.astype(np.float32)
```

## 兼容性分析

- 新增算子，无存量接口兼容性问题。
- 需在 `ascendc/operators/manifest.tsv` 注册、`tests/suites.json` 登记测试入口、更新 README 导航（任务书「PR 申请合入」）；公共头无修改，不影响其他 arch 与产品线。
