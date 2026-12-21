# spectral_whitening_smooth 算子设计文档

> 说明：本仓（oil-gas-ops-prospect）目前没有已合入的 seismic/信号处理类算子，本文的工程形态与实现方案以仓内 `complex64_mul`（complex64 拆平面流水）与 `ops-gnn` 的 `edge_softmax`（行归一化 + arch22/arch35 双架构目录）为近亲推导，未引用任何未经实测的 NPU 数字。

# 需求背景（required）

## 需求来源

- 任务名称/批次：2026 年 12 月社区任务「spectral_whitening_smooth 算子开发」。
- 任务来源：NoisePy 地震信号处理库 [`src/noisepy/seis/noise_module.py`](https://github.com/noisepy/NoisePy/blob/main/src/noisepy/seis/noise_module.py)。
- 合入目标仓：[oil-gas-ops-prospect](https://gitcode.com/cann/oil-gas-ops-prospect)，算子目录 `ascendc/operators/spectral_whitening_smooth/`，设计文档提交目录 `docs/experiment/design/spectral_whitening_smooth/`。
- 验收流程：在 [cann-competitions](https://gitcode.com/cann/cann-competitions/tree/master/04_tasks/01_community-task-2026/tasklist) 以 PR 提交设计文档，评审通过后合入。

## 背景介绍

### 算子功能定位

- 一句话定义：对输入复数频谱 `z ∈ complex64[B,F]`，逐频率点用「幅值在长度为 `window` 的频率窗内的滑动均值」作为归一化分母，输出 `y = z / max(A, epsilon)`。
- 数学公式：

$$
r=(W-1)/2,\quad L_f=\max(0,f-r),\quad R_f=\min(F-1,f+r)
$$
$$
A_{b,f}=\frac{\sum_{j=L_f}^{R_f}|z_{b,j}|}{R_f-L_f+1},\qquad
y_{b,f}=\frac{z_{b,f}}{\max(A_{b,f},\epsilon)}
$$

### 业界对标

- 对标 NoisePy `noise_module.py` 中 spectral whitening 的 smooth 步骤（滑动均值归一化）。
- 语义差异点：本算子只做「幅值滑窗均值归一化」，输入已是频谱，**不执行 FFT/IFFT**（任务书 §4.3）；窗在频率边界截断、不做周期延拓（任务书 §4.1）；实虚部使用同一正分母，保持相位（任务书 §4.3）。

### 工程形态

- 工程模式：Host C API + Kernel 直调（`aclnn` 两段式入口），Python 层经 pybind 暴露 `spectral_whitening_smooth(z, window, epsilon)`，导入方式 `from oil_gas_ops_prospect.spectral_whitening_smooth import spectral_whitening_smooth`（任务书「验收交付件」）。
- 代码落位：
  - `ascendc/operators/spectral_whitening_smooth/op_host/`（tiling 与 shape/标量校验）
  - `ascendc/operators/spectral_whitening_smooth/op_kernel/`（AIV kernel，双架构共用实现，按 arch35/arch22 编译目标分别出包）
  - `ascendc/pybind/spectral_whitening_smooth.py` 与 `ascendc/pybind/csrc/spectral_whitening_smooth/bindings.cpp`
  - `tests/ascendc/spectral_whitening_smooth/`（golden.py / test_*.py / benchmark_*.py）
- 仓内近亲（已合入、可复用结构）：
  - `oil-gas-ops-prospect/ascendc/operators/complex64_mul/op_kernel/complex64_mul_impl.h`：complex64 在 GM 上按 `[r,i,r,i,...]` float 交错存放，kernel 用 16×8 拆平面、三路流水（MTE2 搬下一拍 / V 算本拍 / MTE3 写上一拍）。本算子同样吃 complex64、输出 complex64，直接复用该「拆平面-算-合回」的搬运骨架与 `OgOpsKernel::ElementwiseTileKernel` 基类。
  - `oil-gas-ops-prospect/ascendc/operators/complex64_mul/op_host/complex64_mul_tiling_impl.h`：按元素数均分核 + 余块尾核的 host tiling 模板，本算子的行划分复用同一套思路。
  - `oil-gas-ops-prospect/ascendc/operators/_common/op_kernel/og_elementwise_kernel.h`、`_common/op_host/og_elementwise_tiling.h`、`og_index_tiling.h`：公共 tile 结构。
  - 跨仓近亲（仓内无同类信号处理算子，参考结构最接近的实现）：`ops-gnn/csrc/npu/edge_softmax/`——按行做在线归约再逐元素归一化，且 `op_kernel/` 下分 `arch22/` 与 `arch35/` 双架构目录；其「行数据进 UB → 行内规约出标量 → 广播回逐元素计算」的数据流与本算子「行内滑窗均值 → 广播做除法」同构，据此推导本算子的分核与流水设计。

### 接口规格

- Python 层函数签名（任务书 §1，必选）：

```python
def spectral_whitening_smooth(z: torch.Tensor, window: int, epsilon: float = 1e-6) -> torch.Tensor: ...
```

- aclnn/Host 层原型（与 pybind 头一致）：`spectral_whitening_smooth(z: aclTensor, window: int, epsilon: float, y: aclTensor)`（输出独立分配，不修改输入）。

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
| --- | --- | --- | --- | --- | --- |
| z | 输入复数频谱（调用方已做 FFT） | 张量 | complex64 | B,F≥1；实虚部有限且 abs≤1e4；连续 ND 布局、同 NPU；不可修改 | [B,F] |
| window | 滑动均值窗长 | 标量 int | int（必传） | 正奇数，≤65535；可大于 F | — |
| epsilon | 幅值下界 | 标量 float | float | ∈[1e-6,1e4]，默认 1e-6 | — |
| y | 输出归一化频谱 | 张量 | complex64 | 实虚部分别除以同一正分母；非法输入显式报错 | [B,F] |

- 非法值行为：非 complex64 dtype、维度≠2、B/F=0、非连续布局、window 非正/偶数/超 65535、epsilon 越界，均明确报错并拒绝（任务书 §2.4.5）。

### 数学公式

- 幅值 `|z_{b,j}| = sqrt(re^2 + im^2)`；滑窗均值 `A_{b,f}` 为幅值在 `[L_f, R_f]` 上的算术平均（分母为截断后实际点数 `R_f-L_f+1`）；输出 `y_{b,f} = z_{b,f} / max(A_{b,f}, epsilon)`。与 §7 精度判定 golden（CPU complex128/float64 计算幅值与滑窗均值）同一形态。

# 需求分析（required）

## 需求描述

- 用 AscendC 向量算子（AIV）实现 complex64 频谱的滑动均值白化：支持 complex64 `[B,F]`、window 正奇数 ≤65535（可大于 F）、边界截断，精度满足单标杆策略（实虚部 abs 误差 ≤3e-5+3e-5·abs(ref)，零谱精确零，任务书 §7），性能 ≥0.3 倍 H100 标杆（任务书 §6），目标硬件 Ascend 950（arch35）与 Atlas A2/A3（arch22）双架构。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义与可白嫖的代数量 | 幅值滑窗均值 + 逐点除法；可白嫖量：滑窗和 = 幅值前缀和之差 `S[R_f+1]-S[L_f]`，把 O(F·W) 降为 O(F)；窗为偶对称，边界计数 `n_f = min(f+r,F-1)-max(f-r,0)+1` 解析可算 |
| 2 | 接口原型 | Python `spectral_whitening_smooth(z, window, epsilon=1e-6)`；Host C API 追加 `y` 出参；见「接口规格」 |
| 3 | 参数规格 | z: complex64 [B,F] 连续；window 正奇数 ≤65535 可大于 F；epsilon ∈[1e-6,1e4]；非法显式报错（任务书 §2.4） |
| 4 | 支持数据类型 | 仅 L1：complex64（任务书 §3），参与功能与 NPU 性能验收 |
| 5 | 目标芯片与 arch 映射 | Ascend 950（arch35）与 Atlas A2/A3（arch22），双架构同源 kernel、按编译目标分别出包；AIV 向量算子，不涉及 Cube |
| 6 | 精度要求 | complex64：CPU complex128/float64 计算幅值与滑窗均值后转 complex64，实虚部分别 abs 误差 ≤3e-5+3e-5·abs(ref_component)；零谱精确零（任务书 §7）；补充检查：相位保持、正实分母、window=1 无下界触发时 abs(y)≈1 |
| 7 | 性能预期 | 所有用例 ≥0.3 倍标杆；标杆为 NVIDIA H100 80GB HBM3 自编 PyTorch 参考实现 CUDA Event 完整调用耗时中位数（预热 10 次、测量 30 次），全表 70.400–73.136 μs（任务书 §6 标杆表）；门槛按各用例数字 ÷0.3 计算，禁止引用任何 NPU 实测数字 |
| 8 | 代码架构选型 + 可行性 | 选 AIV 向量流水 + 行均分核；幅值归约走前缀和（大窗）或直接窗求和（小窗）两个 kernel 变体。已排除死路：① 借助 Cube/Matmul 做滑窗卷积——F 最大 262145、窗 65535，矩阵展开内存爆炸，且纯 1D 滑窗无矩阵语义；② 离线在 host 预计算均值——window/shape 泛化不可行；③ float16 加速——L1 仅 complex64，且幅值动态范围大，f16 精度不满足 §7 |
| 9 | 评测来源 | golden.py（CPU complex128/float64 参考）+ test_spectral_whitening_smooth.py（TC-01~TC-08）+ benchmark（msprof op 口径，对标任务书 §6 标杆表） |

# 详细设计（required）

## 算子分析

### 数学公式

- 幅值：`m_{b,j} = sqrt(re_j^2 + im_j^2)`。
- 截断窗：`L_f = max(0, f-r)`, `R_f = min(F-1, f+r)`, `r = (W-1)/2`；窗计数 `n_f = R_f - L_f + 1`。
- 前缀和形态：`S_k = Σ_{j<k} m_{b,j}`（`S_0=0`），则 `A_{b,f} = (S_{R_f+1} - S_{L_f}) / n_f`。
- 输出：`y_{b,f} = z_{b,f} / max(A_{b,f}, epsilon)`；全零频谱（A=0 且 epsilon 分支）输出零。

### 支持数据类型

- 输入/输出均为 complex64（内部按 float 平面处理）；`window`/`epsilon` 为 host 侧标量，不落 NPU 内存。

### 支持形状

| 接口 | 形状约束 | 退化场景 |
| --- | --- | --- |
| spectral_whitening_smooth | z/y: complex64 `[B,F]`，B,F≥1 | `window>F`：整行截断为全行均值；`window=1`：`A=abs(z_f)` 本点；`F=1`：窗退化为单点；全零输入：输出精确零 |

## 算子实现

### 实现方案

#### 总体架构与数据流

- 纯 AIV（向量核）算子，两层并行：核间按行（batch 维）均分——每核负责若干完整行，避免滑窗跨核通信；核内按 tile 沿频率轴切分，行内跨 tile 用寄存器 carry 顺序推进。
- kernel 变体划分：

| 变体 | 触发条件（host 判定后编入 tilingkey） | 职责 |
| --- | --- | --- |
| DIRECT_WIN | `W ≤ 32` 或 `W ≥ F`（截断后即整行） | 逐点直接对窗内幅值求和，不建前缀和，省 UB 与一遍预扫描 |
| PREFIX_SUM | `32 < W < F` | 每行先在 UB 内做幅值前缀和（Kahan 补偿），再逐点查表求滑窗和 |

- 数据流（以 PREFIX_SUM 为例）：

```mermaid
flowchart LR
    GM[GM: z 交错 r,i float] -->|MTE2 double buffer| UB1[UB: 交错 float tile]
    UB1 -->|16x8 拆平面 + abs| UB2[UB: 幅值 m tile]
    UB2 --> UB3[UB: Kahan 前缀和 tile + 行 carry]
    GM2[GM: z 本拍数据] --> UB4[UB: 复数 tile]
    UB3 -->|A 均值分母| UB5[UB: y = z / max A,eps]
    UB5 -->|16x8 合回 + MTE3| GM3[GM: y]
```

#### host 侧设计

- **分核策略**：满核原则——`coreNum = min(B, 可用 AIV 核数)`；当 B < 核数时，大行（F 很大，如标杆用例 19/20 的 F=262145）按「一行多核」沿频率轴再均分，段间重叠窗（各核多读 `r` 个边界点）后各段独立求前缀和，仅段边界 `r` 个点的 A 需要邻段数据，用 GM workspace 传递段边界前缀值。均分 + 余块：`rowsPerCore = B / coreNum`，余数行由前 `B % coreNum` 个核各多担一行。
- **数据分块和内存优化策略**：complex64 按 float 交错存取，搬入 tile 按 float 对齐到 32B；UB 分配：交错输入 double buffer（2×tileBytes）、幅值/前缀和各 1×tileBytes、输出复用输入 buffer（In-place 于 UB，GM 输出独立）以压缩 footprint；MTE2/V/MTE3 三级流水，window、epsilon 作为 tiling 标量随 tilingdata 下发。
- **tilingkey 规划策略**：

| 分支 | tilingkey | 说明 |
| --- | --- | --- |
| DIRECT_WIN 单行单核 | 0 | 小窗/整行截断，直接窗求和 |
| DIRECT_WIN 一行多核 | 2 | 大 F 段间 workspace 协同 |
| PREFIX_SUM 单行单核 | 1 | 大窗，前缀和查表 |
| PREFIX_SUM 一行多核 | 3 | 大窗 + 大 F，workspace 协同 |

- **数据检测**（host 校验顺序，对齐任务书 §2.4）：① z 为 2 维、dtype==complex64、B,F≥1；② z 连续 ND 且同设备；③ window 为 int 且正奇数、≤65535；④ epsilon ∈[1e-6,1e4]；任一不满足即返回对应错误码并明确报错，不触发 kernel（数值域 abs≤1e4 与有限性由调用方按 §2 保证，host 做 stride/dtype 级检查）。

#### kernel 侧设计

- Init 阶段：解析 tilingdata（B、F、W、r、epsilon、coreRows、tileFloats），设置 GM buffer、分配 UB、按 tilingkey 走 DIRECT_WIN 或 PREFIX_SUM 分支。
- Process（PREFIX_SUM 分支，单行单核）：

```mermaid
flowchart TB
    A[Init: 读 tiling / 申请 UB / SetBuffer] --> B[循环每行]
    B --> C[CopyIn: MTE2 搬入本 tile 复数数据 double buffer]
    C --> D[Compute: 拆平面 abs 得幅值]
    D --> E[Kahan 累加前缀和写回 UB 表]
    E --> F{行内还有 tile?}
    F -- 是 --> C
    F -- 否 --> G[第二遍循环: 逐 tile CopyIn z, 查前缀和得 A, 除法, CopyOut y]
    G --> H{还有行?}
    H -- 是 --> B
    H -- 否 --> I[结束]
```

- DIRECT_WIN 分支：无前缀和表，Compute 内对每点直接在 `[max(0,f-r), min(F-1,f+r)]` 区间累加幅值（窗 ≤32，向量指令按 8 点一组展开），其余流水一致。
- workspace 布局（仅「一行多核」分支使用）：

| 区域 | 内容 | 大小 | 说明 |
| --- | --- | --- | --- |
| ws_seg_prefix | 各段行首 r+1 点的段内前缀和 | coreNum × (r+1) × 4B | 段边界拼接修正 |
| ws_seg_count | 各段起始全局偏移 | coreNum × 4B | 对齐用 |

单行单核分支 workspace 大小为 0。

#### 性能优化要点（终态）

- 本文档为设计阶段产出，尚无上板数据；下表为优化项与预期机理，终态数据待自测报告补齐，本文不引用任何 NPU 实测数字。

| 优化项 | 预期效果 | 状态 |
| --- | --- | --- |
| 前缀和替代 O(F·W) 直接求和 | 大窗用例（如 W=63、F=262145）计算量从 W 倍降为 1 倍 + 查表 | 设计采用，未实测 |
| complex64 拆平面 16×8 + 三级流水 | 复用 complex64_mul 骨架，MTE2/V/MTE3 重叠，消除访存瓶颈 | 设计采用，未实测 |
| 小窗 DIRECT_WIN 分支 | 省去前缀和预扫描一遍读 | 设计采用，未实测 |
| 未采用：Cube 滑窗卷积 | 1D 滑窗无矩阵语义、内存展开不可行 | 已排除 |
| 未采用：f16 计算 | 精度不满足 §7 容差 | 已排除 |

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Ascend 950（arch35，950PR） | 是 |
| Atlas A2 / A3（arch22） | 是 |
| 其他（按仓 README 惯例默认不勾选） | 否 |

说明：任务书「开发/测试硬件要求」表述为 Ascend 910 系列（CANN 9.1.0+、PyTorch 2.7+、配套 torch_npu），本任务按双架构 arch35+arch22 同源实现适配，仓内以编译目标区分。

## 算子约束限制

- 仅支持 complex64 `[B,F]` 连续 ND 输入；不支持非连续布局、广播、多维频谱（任务书 §2.4.4）。
- 不执行 FFT/IFFT；不修改输入，输出独立分配（任务书 §4.3/§4.4）。
- 边界截断不做周期延拓；`window>F` 仍按截断窗口计算（任务书 §4.1/§4.2）。
- 全零频谱输出零；实虚部共用同一正分母（任务书 §4.2/§4.3）。
- 不支持的 shape、dtype、标量属性明确报错（任务书 §4.5）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
| --- | --- | --- |
| 精度标准 | complex64：CPU complex128/float64 计算幅值与滑窗均值后转 complex64 为参考；实部、虚部分别满足 abs 误差 ≤3e-5+3e-5·abs(ref_component)；零谱精确零；补充检查相位保持与 window=1 单位模 | 任务书 §7 精度要求表 |
| 精度容差标准名与版本 | 《生态算子开源精度标准》mixed_tolerance_standard，单标杆精度验收 | [mixed_tolerance_standard.md](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 性能标准 | 所有用例耗时 ≤ 对应用例 H100 标杆耗时 ÷ 0.3（即 ≥0.3 倍标杆性能）；标杆为 NVIDIA H100 80GB HBM3 自编 PyTorch 参考实现 CUDA Event 完整调用耗时中位数（预热 10、测量 30），20 个用例区间 70.400–73.136 μs，如用例 19 [2,262145]/W=63 为 71.616 μs，门槛即 ≤238.72 μs | 任务书 §6 性能标杆表 |

## 测试概览

- 功能用例：TC-01~TC-08（普通谱、零谱、单频尖峰、随机相位、window=1、超长窗口、边界尖峰、小幅值），对照任务书 §5 表；golden 采用 CPU complex128/float64 独立参考。

| 编号 | 场景要点 | 覆盖点 |
| --- | --- | --- |
| TC-01 | B=2,F=129,window=9 | 显式窗均值 |
| TC-02 | F=2049 全零 | 全零谱精确零 |
| TC-03 | F=4097,window=63 | 周围窗能量影响（尖峰） |
| TC-04 | 幅值 1 随机相位 | 相位保持 |
| TC-05 | window=1 | 单位模或 epsilon 分支 |
| TC-06 | F=7,window=31 | 超长窗口截断计数 |
| TC-07 | f=0/F-1 非零尖峰 | 边界不循环取窗 |
| TC-08 | abs(z)<epsilon | 小幅值缩放比例明确 |

- 性能用例：任务书 §6 标杆表 20 组 shape/参数一一对应；性能口径为 msprof op 完整调用耗时，warmup 10 次 + 采样 30 次取中位数，与标杆同口径。
- 复现入口：`tests/ascendc/spectral_whitening_smooth/` 下 `test_spectral_whitening_smooth.py`（精度）与 `benchmark_spectral_whitening_smooth.py`（性能），README 给出 hidevlab webIDE（A2/A3/950）申请与执行步骤。

## 环境依赖与风险

- 软件版本：CANN 9.1.0 及以上、PyTorch 2.7+、配套 torch_npu（任务书「核心开发要求」）。
- 算力资源：hidevlab webIDE 申请 A2/A3/950（950 需白名单），开源仓 100 小时免费时长，注意保存与备份（任务书「环境获取」）。
- 风险与对策：
  - complex64 交错存取的拆/合平面指令序列：直接复用 complex64_mul 已验证的 16×8 拆合路径，降低首版风险。
  - 大窗（W=63）+ 大 F（F=262145）前缀和精度：采用 Kahan 补偿；若 §7 相对容差临界，回退分段直接求和。
  - 一行多核段边界拼接：先以单行单核通过全部精度用例，再启用多核分支并用标杆用例 19/20 验证。

## 兼容性分析

- 新增算子，无存量接口兼容性问题。
- 需在 `ascendc/operators/manifest.tsv` 注册、`tests/suites.json` 登记测试入口、更新 README 导航（任务书「PR 申请合入」）；公共头无修改，不影响其他 arch 与产品线。

## 设计检查单（评审对照）

- [x] 六段结构完整：需求背景 / 需求分析 / 详细设计 / 支持硬件 / 算子约束限制 / 可维可测分析。
- [x] 固定表齐全：参数规格表、支持硬件勾选表、验收标准来源表。
- [x] 精度与性能标准均标注任务书 § 条款号；性能数字仅引用 §6 H100 标杆表，无编造 NPU 实测。
- [x] 双架构（arch35 + arch22）同时适配并在工程形态中说明落位。
- [x] 分核策略、tilingkey 规划、host 校验顺序、kernel 流水与 workspace 布局均已具体化。

## 附录：golden 计算伪代码（与 §7 精度判定同形态）

```python
def golden(z: np.ndarray, window: int, epsilon: float = 1e-6) -> np.ndarray:
    z128 = z.astype(np.complex128)                 # complex128 幅值与滑窗均值
    m = np.abs(z128)                               # [B,F] float64
    r = (window - 1) // 2
    F = z.shape[1]
    f = np.arange(F)
    L = np.maximum(0, f - r)
    R = np.minimum(F - 1, f + r)                   # 边界截断，不周期延拓
    cs = np.concatenate([np.zeros((z.shape[0], 1)), np.cumsum(m, axis=1)], axis=1)
    A = (cs[:, R + 1] - cs[:, L]) / (R - L + 1)    # 截断窗计数
    y = z128 / np.maximum(A, epsilon)              # 实虚部同一正分母
    return y.astype(np.complex64)
```
