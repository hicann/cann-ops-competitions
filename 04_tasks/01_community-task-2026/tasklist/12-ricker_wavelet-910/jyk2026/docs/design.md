# ricker_wavelet 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务 - ricker_wavelet 算子开发（中石油 AIFWI 地震波反演项目）。
- 合入目标仓：[oil-gas-ops-prospect](https://gitcode.com/cann/oil-gas-ops-prospect)，设计文档提交目录 `docs/experiment/design/ricker_wavelet/`，代码合入目录 `ascendc/operators/ricker_wavelet/{op_host,op_kernel}/`、`ascendc/pybind/ricker_wavelet.py` 与 `ascendc/pybind/csrc/ricker_wavelet/bindings.cpp`、`tests/ascendc/ricker_wavelet/`（任务书「PR 申请合入」节）。
- 验收流程：在 [cann-competitions 社区任务目录](https://gitcode.com/cann/cann-competitions/tree/master/04_tasks/01_community-task-2026/tasklist) 以 PR 形式提交设计文档，评审通过后合入；详细流程见 [README](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/README.md)。
- 验收口径：PyTorch 层 `ricker_wavelet()` 为准（任务书「任务概述」节）。

## 背景介绍

### 算子功能定位

`ricker_wavelet` 按主频 f、中心时间 tc 与振幅 A 对时间采样张量 t（[N]，单位秒）生成 Ricker 子波：$w_i = A\,(1-2u_i^2)\,e^{-u_i^2}$，$u_i = \pi f (t_i - t_c)$。是"一元逐元素 + 三标量参数"的最简融合算子，用于 AIFWI 地震数据预处理中的震源子波生成。

### 业界对标

- 对标实现：[Devito examples/seismic/source.py](https://github.com/devitocodes/devito/blob/master/examples/seismic/source.py)（任务书「任务来源」节指定）中的 Ricker 波源表达式。
- 语义差异点：Devito 的波源在时间循环内做波场注入；本算子仅返回子波采样值、不做波场注入（任务书 §4 条 3）；PyTorch 层语义下负振幅/零振幅均为合法输入（任务书 §5 TC-04/TC-05）。

### 工程形态

- 工程模式：Ascend C 自定义算子（op_host + op_kernel）+ pybind Python 适配层，经 `ascendc/operators/manifest.tsv` 注册、`tests/suites.json` 登记测试入口（任务书「PR 申请合入」节）。
- 代码落位：`ascendc/operators/ricker_wavelet/op_host/`（校验、tiling、下发）、`ascendc/operators/ricker_wavelet/op_kernel/`（任务书目录结构为单 op_kernel 目录，未要求 arch22/arch35 分叉）、`ascendc/pybind/ricker_wavelet.py`、`tests/ascendc/ricker_wavelet/{golden.py,test_ricker_wavelet.py,benchmark_ricker_wavelet.py}`。
- 仓内近亲（oil-gas-ops-prospect 仓内检索后确认：**目前没有已合入的 seismic/信号处理类算子**——算子清单为 complex_mul、complex64_mul、conv3d_gelu、custom_gru_v2、fused_bias_softmax、fused_softmax_grad、roi_align_rotated、swap_align2nat 及其 grad，均非本领域；故参考仓内结构最接近的逐元素计算型算子）：
  - `ascendc/operators/fused_bias_softmax/op_kernel/fused_bias_softmax.cpp`：kernel 入口按 `TILING_KEY_IS` 分发数据 dtype 并实例化 `AscendC::FusedBiasSoftmax<T>` 模板（fp32/half/bf16 三分支）的写法，本算子入口直接仿写；其 `Init/Process` 两阶段类结构为 kernel 骨架。
  - `ascendc/operators/fused_bias_softmax/op_host/`（`fused_bias_softmax_tiling.cpp`、`fused_bias_softmax_tiling_data_def.h`、`fused_bias_softmax_tiling_core.h`）：tiling 数据定义、host 侧 tiling 计算与注册的文件组织方式。
  - `ascendc/operators/conv3d_gelu/op_kernel/{conv3d_gelu_tiling_data.h,conv3d_gelu_tiling_key.h,conv3d_gelu_vec.h}`：tiling data/tiling key �立头文件 + 向量实现分文件的工程组织，本算子照此拆分。
  - `ascendc/pybind/conv3d_gelu.py` 与 `ascendc/pybind/csrc/`：pybind 层（Python 包装 + bindings.cpp）的组织方式。
  - 补充参照（非本仓）：`workspace/opdev/repos/ops-gnn` 的 `csrc/npu/binary_elewise/op_host/binary_elewise.cpp` 中 `kElementsPerBlock` 满核均分与 `numel()==0` 早退的逐元素 host 骨架，与本算子形态完全同构。

### 接口规格

Python 层签名（与任务书 §1 逐字一致；导入方式 `from oil_gas_ops_prospect.ricker_wavelet import ricker_wavelet`）：

```python
def ricker_wavelet(t: torch.Tensor, f: float, tc: float, amplitude: float = 1.0) -> torch.Tensor: ...
```

参数规格固定表（官方栏目；约束来源任务书 §2、§4）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|------|----------|----------|--------------|------|------|
| `t` | 采样时间（秒） | Tensor | float32 | N ≥ 1；有限值；不要求排序或等间隔（§4 条 1）；连续 ND 布局、同一 NPU（§4 条 4） | (N,) |
| `f` | 主频（Hz） | Python float | — | 正有限，f ≤ 0 报错（§5 TC-08） | 标量 |
| `tc` | 中心时间（秒） | Python float | — | 有限 | 标量 |
| `amplitude` | 振幅 | Python float | — | 默认 1；有限，\|amplitude\| ≤ 1e6；零振幅输出全零 | 标量 |
| `wavelet`（返回值） | Ricker 子波采样值 | Tensor | float32 | 与 t 同形同布局；输出独立分配，不修改输入（§4 条 4） | (N,) |

非法值行为汇总：f ≤ 0、t 非一维、不支持的 shape/dtype/标量属性 → 明确报错（任务书 §2 表、§4 条 5、§5 TC-08）。

### 数学公式

$u_i=\pi f(t_i-t_c)$，$w_i=A(1-2u_i^2)e^{-u_i^2}$。与精度判定同一形态：CPU float64 按公式独立生成后转 float32 作真值（任务书 §7 精度策略行）；kernel 侧指数在 fp32 向量 Exp 上计算。

# 需求分析（required）

## 需求描述

采用 Ascend C 向量化 Kernel（fp32 逐元素计算：一次标量乘 → 一次 Exp → 一次乘加融合）实现 `ricker_wavelet`，支持 float32 [N]（N ≥ 1，含 N=1 单点与大规模 N=1,048,576）、无序/非等间隔时间，精度达到任务书 §7 容差，性能 ≥ 0.3 倍标杆（NVIDIA H100 自编 PyTorch 参考实现，任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|----------|------------|
| 1 | 数学定义与可白嫖的代数量 | $w=A(1-2u^2)e^{-u^2}$，u=πf(t−tc)。可白嫖的代数量：πf 为编译期常量，u 只需一次乘加；$1-2u^2$ 与 $e^{-u^2}$ 共享 $u^2$，一次 Mul 复用；f=0 非法无需特判；amplitude=0 可短路为全零输出（省 Exp，且 TC-05 明确全零） |
| 2 | 接口原型 | 任务书 §1 四参签名（`t, f, tc, amplitude=1.0`），Python 层负责 dtype/shape/标量合法性校验后下发 kernel |
| 3 | 参数规格 | 见「接口规格」固定表：t(N,) float32 有限；f>0；tc 有限；\|amplitude\|≤1e6；输出 (N,) float32 独立分配 |
| 4 | 支持数据类型 | L1：float32（任务书 §3），无索引输入；单 dtype 单路径，无 Cast 分支 |
| 5 | 目标芯片与 arch 映射 | 适配硬件为 Ascend 910 系列（任务书「核心开发要求」节）；合入目录为单 `op_kernel/`（任务书目录结构无 arch 分叉），kernel 不做 arch 条件编译，按仓内现有算子默认编译路径 |
| 6 | 精度要求 | CPU float64 真值转 float32；逐点 abs 误差 ≤ 1e-6·max(1,\|amplitude\|) + 2e-5·\|ref\|；补充检查：中心峰值=amplitude、中心对称采样相等、负振幅反号（任务书 §7 表） |
| 7 | 性能预期 | 全用例 ≥ 0.3×标杆；标杆为 NVIDIA H100 80GB 上的自编 PyTorch 参考实现、CUDA Event 中位数（任务书 §6 表：N ≤ 1025 约 94~95μs，N=1,048,576 为 91.5μs——小规模点耗时被派发开销主导） |
| 8 | 代码架构选型 + 可行性（含死路） | 选型：仿 `fused_bias_softmax` 的 Init/Process 单类逐元素 kernel + host 满核均分。死路已排除：(a) 查表法预生成子波再插值——t 无序且非等间隔（§4 条 1），插值精度不可控，放弃；(b) host 侧用 torch 组合算子拼（mul/sub/exp 三次派发）——三次 kernel 派发，在 94μs 量级标杆下派发开销即超标，必须单 kernel 融合，放弃；(c) fp64 计算——910 向量核无 fp64 向量 Exp 收益，且容差按 fp32 制定，放弃 |
| 9 | 评测来源 | 功能/精度：`tests/ascendc/ricker_wavelet/test_ricker_wavelet.py` + `golden.py`；性能：`benchmark_ricker_wavelet.py`，用例与任务书 §5/§6 表对应 |

# 详细设计（required）

## 算子分析

### 数学公式

$u_i=\pi f(t_i-t_c)$，$w_i=A(1-2u_i^2)e^{-u_i^2}$。实现要点：`\|u_i\| ≤ 16`（任务书 §4 条 2），$e^{-256}$ 下溢为 0 属正常（任务书 §5 TC-06：远端小值/下溢按绝对误差判定）；u=0 时输出恰为 A（对称中心，§5 TC-01）。

### 支持数据类型

| 级别 | dtype | 路径 | 性能考核 |
|------|-------|------|----------|
| L1 | float32 | NPU；参与功能与 NPU 性能验收 | 是（任务书 §3） |

### 支持形状

| 输入 | 形状约束 | 退化行为 |
|------|----------|----------|
| t | (N,)，N ≥ 1 | 不接受空输入与 0 维；非法 shape 报错（§4 条 5） |
| 退化规模 | N=1 | 单核覆盖，输出恰为 amplitude（§5 TC-01） |
| 尾块 | N 非 32B 对齐（如 N=4097、65537 标杆点） | 尾块逐元素搬运补齐 |

## 算子实现

### 实现方案

#### 总体架构与数据流

kernel 变体划分表：

| 变体 | 触发条件 | 职责 |
|------|----------|------|
| fp32 通用 | tiling key 0 | 标准 CopyIn→Compute→CopyOut 逐元素流水 |
| fp32 × 零振幅 | tiling key 1（host 判 amplitude==0） | 跳过 Compute 的 Exp，直接输出全零（对齐 §5 TC-05） |

数据流：GM(t 分块) → UB → Compute（u=πf(t−tc) → u² → (1−2u²)·Exp(−u²)·A）→ GM(out 分块)。仅一路输入、一路输出，无中间 buffer。

#### host 侧设计

**分核策略**：满核均分。核数取 `PlatformAscendCManager::GetCoreNumAiv()`（近亲 `binary_elewise.cpp` 同款接口），每核处理 `ceil(N / cores)` 向上取整到对齐粒度，余块归末核。小规模（N ≤ 数千）时按公式本应少核，但任务书 §6 表显示 N ≤ 1025 的标杆耗时 ≈ 派发开销（94~95μs 与 N 无关），**性能瓶颈在派发而非计算**，故分核策略以保证大 N 吞吐为唯一目标，小 N 仍满核无额外代价。

**数据分块和内存优化策略**：

- 每核按 TILE_LEN（1024 元素，4KB fp32）分块，输入/输出各双 buffer，CopyIn 与 CopyOut 重叠。
- 标量参数（πf、tc、A）经 tiling struct 下发，不占 UB。
- 无第二输入，UB 占用极小，无需 L1/L0 分层优化。

**tilingkey 规划策略**：

| 分支 | key 取值 | 说明 |
|------|----------|------|
| 通用 fp32 | 0 | 标准路径 |
| 零振幅 | 1 | host 检测 amplitude==0，直接写零，省 Exp（TC-05 全零判定） |

单数据 dtype，无 dtype 维度 key（对照近亲 `fused_bias_softmax.cpp` 的 0/1/2 三 dtype 分发，本算子仅保留一个分支）。

**数据检测**（host 校验顺序，对齐任务书 §2 表、§4 条 1~5）：

1. `t` defined、NPU tensor、float32（否则明确报错，§4 条 5）；
2. `t.dim()==1` 且 `N ≥ 1`（§2 表、§5 TC-08「t 非一维」）；
3. `f` 正有限（f ≤ 0 或非有限报错，§5 TC-08）；
4. `tc` 有限、`amplitude` 有限且 \|amplitude\| ≤ 1e6（§2 表）；
5. 非连续输入 `.contiguous()` 后下发（§4 条 4 连续布局约定）；
6. 输出 `at::empty` 独立分配，不修改输入（§4 条 4）。

#### kernel 侧设计

Init 阶段：解析 tiling（N、nBegin/nEnd、kPiF、tc、amplitude），申请输入/输出 UB 双 buffer。

Process 流水（每核）：

```text
for tile in [nBegin, nEnd) step TILE_LEN:
    CopyIn  GM t tile → UB                        ← double buffer
    Compute:
        u    = kPiF * (t_ub - tc)                 ← FusedScalar: Muls + Adds
        u2   = u * u
        w    = A * (1 - 2*u2) * Exp(-u2)          ← Muls/Adds/Mul/Exp/Mul
        out_ub = w
    CopyOut  out_ub → GM out tile                 ← double buffer
```

- `u=0`（即 t=tc）时 Exp(0)=1、(1−0)=1，输出精确等于 A，无需特判（§5 TC-01 峰值检查）。
- 远端 \|u\|=16 时 Exp(−256) → 0 下溢，按绝对误差判定（§5 TC-06），无 special-case。
- 尾块：最后 TILE_LEN 不足时按剩余元素数逐元素处理。
- workspace 布局：无跨核依赖、无中间物化，workspace 大小为 0；tiling 经 `GET_TILING_DATA` 传入（近亲同款）。

#### 性能优化要点（终态）

以下为设计期优化项与预期机理（**均为读码推导，无上板实测数据**）：

| 优化项 | 预期效果 |
|--------|----------|
| 单 kernel 融合（u→u²→Exp→乘加） | 消除 PyTorch 组合算子的 3 次派发与 2 次中间 (N,) 读写——标杆小规模点 94μs 几乎全是派发/框架开销，单 kernel 是达标（0.3×）的必要条件 |
| 零振幅短路 | amplitude=0 时省 Exp 与全部算术，且严格满足全零输出 |
| 双 buffer 逐元素流水 | 访存与计算重叠，逐元素算子标准收益 |
| 标量参数走 tiling 不占 GM | 消除参数张量的额外搬运 |

未采用路线：查表+插值（t 非等间隔）、fp64 计算、多 kernel 拼装（见需求拆解 #8）。标杆值（任务书 §6 表，H100 自编 PyTorch 实现）直接引用，NPU 实测数字待上板后回填。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|----------------|------|
| Ascend 910 系列 | ✅（本任务目标，任务书「核心开发要求及验收标准」节） |
| Ascend 950 系列（arch35） | ❌（任务书未要求；如后续刷新为双架构需另行评估） |
| Atlas A2/A3 系列（arch22） | ❌（任务书未要求） |

## 算子约束限制

- 仅支持 float32 一维输入（任务书 §3 L1 单 dtype）。
- 不支持 t 非一维、空输入、N=0（§4 条 5、§2 表）。
- 不做波场注入，仅返回采样值（§4 条 3）。
- f ≤ 0、非有限标量参数、\|amplitude\| > 1e6 明确报错（§2 表、§5 TC-08）。
- 输入不排序、不等间隔均合法，算子不做顺序假设（§4 条 1）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|----------|------|----------|
| 精度-容差 | CPU float64 独立生成真值转 float32；逐点 abs ≤ 1e-6·max(1,\|amplitude\|) + 2e-5·\|ref\|；非有限输出失败 | 任务书 §7 精度策略行 |
| 精度-补充检查 | 中心峰值=amplitude（TC-01）；中心对称采样相等（TC-02）；f=10/25/50 波形收缩规律（TC-03）；负振幅反号（TC-04）；零振幅全零（TC-05）；远端下溢按绝对误差（TC-06） | 任务书 §7 表、§5 TC-01~06 |
| 性能 | 全用例 ≥ 0.3×标杆；标杆 = NVIDIA H100 80GB 自编 PyTorch 参考实现、CUDA Event 中位数（预热 10 测量 30） | 任务书 §6 表（如 N=1,048,576 为 91.536μs） |
| 精度-容差标准名 | 《生态算子开源精度标准》单标杆精度 | [mixed_tolerance_standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |

## 测试概览

- 用例分类：功能（TC-01 中心、TC-02 对称、TC-03 主频、TC-04 负振幅、TC-05 零振幅）、边界（TC-06 远端/下溢、TC-07 无序时间 N=65537）、非法参数（TC-08 报错）。
- 性能口径：任务书 §6 表 20 个测试点全量跑，CUDA Event 中位数（预热 10、测量 30），验收取最优实现。
- 复现入口：`tests/ascendc/ricker_wavelet/` 下 golden.py / test_ricker_wavelet.py / benchmark_ricker_wavelet.py；测试入口登记 `tests/suites.json`（任务书「PR 申请合入」节）。

## 兼容性分析

- 新算子独立新增 `ascendc/operators/ricker_wavelet/` 与 pybind 条目，在 `ascendc/operators/manifest.tsv` 注册一行、`tests/suites.json` 登记一个入口，均为追加式改动，不波及已有算子（任务书「PR 申请合入」节）。
- 同步更新仓内 README 导航（任务书同节）。
- 单 dtype 单路径，无 arch 分叉，验证面收敛在 Ascend 910 系列硬件 + 编译门禁（仓内 PR-pipeline CI）。
