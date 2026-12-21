# seismic_time_power_gain 算子设计文档

# 需求来源

- 任务名称/批次：12 月社区任务 - seismic_time_power_gain 算子开发（中石油 AIFWI 地震波反演项目）。
- 合入目标仓：[oil-gas-ops-prospect](https://gitcode.com/cann/oil-gas-ops-prospect)，设计文档提交目录 `docs/experiment/design/seismic_time_power_gain/`，代码合入目录 `ascendc/operators/seismic_time_power_gain/{op_host,op_kernel}/`、`ascendc/pybind/seismic_time_power_gain.py` 与 `ascendc/pybind/csrc/seismic_time_power_gain/bindings.cpp`、`tests/ascendc/seismic_time_power_gain/`（任务书「PR 申请合入」节）。
- 验收流程：在 [cann-competitions 社区任务目录](https://gitcode.com/cann/cann-competitions/tree/master/04_tasks/01_community-task-2026/tasklist) 以 PR 形式提交设计文档，评审通过后合入；详细流程见 [README](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/README.md)。
- 验收口径：PyTorch 层 `seismic_time_power_gain()` 为准（任务书「任务概述」节）。

# 需求背景（required）

## 背景介绍

### 算子功能定位

`seismic_time_power_gain` 对地震道数据按采样时间施加幂增益：$y_{b,t}=x_{b,t}\,(t_0+t\,\Delta t)^p$，t=0..T−1。输入 x 为 float32 [B,T]，时间沿最后一轴；t0/Δt/p 为 float 标量。是"逐元素乘上仅依赖列号 t 的增益因子"的融合算子，用于 AIFWI 地震数据预处理中的振幅补偿（补偿球面扩散等随时间的能量衰减）。

### 业界对标

- 对标实现：[Seismic Unix 的 sugain.c](https://github.com/JohnWStockwellJr/SeisUnix/blob/master/src/su/main/amplitudes/sugain.c)（任务书「任务来源」节指定）中的 `powgain`：SU 在 CPU 循环内对每道乘 $(t)^p$。
- 语义差异点：SU 的 sugain 支持多种增益类型（tpow、epow、agc 等）并在道内循环；本算子按任务书 §功能定义 只实现 time-power 一种，且增益因子只依赖列号 t——同一批（B 维各道）相同 t 使用相同增益（任务书 §7 补充检查行），故增益向量长度为 T 而非 B×T。

### �工程形态

- 工程模式：Ascend C 自定义算子（op_host + op_kernel）+ pybind Python 适配层，经 `ascendc/operators/manifest.tsv` 注册、`tests/suites.json` 登记测试入口（任务书「PR 申请合入」节）。
- 代码落位：`ascendc/operators/seismic_time_power_gain/op_host/`、`ascendc/operators/seismic_time_power_gain/op_kernel/`（任务书目录结构为单 op_kernel 目录，无 arch 分叉）、`ascendc/pybind/`、`tests/ascendc/seismic_time_power_gain/`。
- 仓内近亲（oil-gas-ops-prospect 仓内检索后确认：**目前没有已合入的 seismic/信号处理类算子**，现有清单为 complex_mul、conv3d_gelu、custom_gru_v2、fused_bias_softmax、roi_align_rotated、swap_align2nat 等，均非本领域；故参考仓内结构最接近的逐元素计算型算子）：
  - `ascendc/operators/fused_bias_softmax/op_kernel/fused_bias_softmax.cpp`：kernel 入口按 `TILING_KEY_IS` 分发并实例化模板类、`Init/Process` 两阶段的结构，本算子 kernel 骨架直接仿写。
  - `ascendc/operators/fused_bias_softmax/op_host/`（`fused_bias_softmax_tiling.cpp`、`fused_bias_softmax_tiling_data_def.h`、`fused_bias_softmax_tiling_core.h`）：host tiling 计算、tiling data 定义与注册的文件组织。
  - `ascendc/operators/conv3d_gelu/op_kernel/{conv3d_gelu_tiling_data.h,conv3d_gelu_tiling_key.h,conv3d_gelu_vec.h}`：tiling data / tiling key 独立头文件 + 向量实现分文件的工程组织。
  - 补充参照（非本仓）：ops-gnn `csrc/npu/binary_elewise/op_host/binary_elewise.cpp` 的满核均分与 `numel()==0` 早退 host 骨架。

### 接口规格

Python 层签名（与任务书 §1 逐字一致；导入方式 `from oil_gas_ops_prospect.seismic_time_power_gain import seismic_time_power_gain`）：

```python
def seismic_time_power_gain(x: torch.Tensor, t0: float, dt: float, p: float) -> torch.Tensor: ...
```

参数规格固定表（官方栏目；约束来源任务书 §2、§4）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|------|----------|----------|--------------|------|------|
| `x` | 地震道数据 | Tensor | float32 | B,T ≥ 1；有限值，\|x\| ≤ 1e6；连续 ND 布局、同一 NPU；时间沿最后轴；不接受空输入；不修改输入（§2 表、§4 条 3/4） | (B, T) |
| `t0` | 起始时间（秒） | Python float | — | `t0 > 0`，违反报错（§2 表、§4 条 1） | 标量 |
| `dt` | 采样间隔（秒） | Python float | — | `dt ≥ 0`；dt=0 时每道使用相同增益（§4 条 3） | 标量 |
| `p` | 幂指数 | Python float | — | 有限实数，负指数合法（§4 条 1） | 标量 |
| `y`（返回值） | 增益后数据 | Tensor | float32 | 与 x 同形；独立分配（§2 表、§4 条 4） | (B, T) |

非法值行为汇总：域校验「两个时间端点须有限且为正，且 −40 ≤ p·log(t0), p·log(t0+(T−1)·dt) ≤ 40」，域外抛 `ValueError`（任务书 §4 条 2、§5 TC-08）。

### 数学公式

$y_{b,t}=x_{b,t}\,(t_0+t\,\Delta t)^p$。与精度判定同一形态：CPU float64 按公式计算后转 float32 作真值（任务书 §7）；kernel 侧幂运算以 `Exp(p·Ln(t))` 形态在 fp32 向量指令上实现。

# 需求分析（required）

## 需求描述

采用 Ascend C 向量化 Kernel（fp32 逐元素：增益因子 Exp(p·Ln(t)) 与数据一次 Mul 融合）实现 `seismic_time_power_gain`，支持 float32 [B,T]（B,T ≥ 1，含 T=1 单点与非对齐尾块），精度达到任务书 §7 容差，性能 ≥ 0.3 倍标杆（NVIDIA H100 自编 PyTorch 参考实现，任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|----------|------------|
| 1 | 数学定义与可白嫖的代数量 | y = x·g(t)，g(t)=(t0+t·Δt)^p **只依赖列号 t、与行 b 无关**（任务书 §7 补充检查「相同参数的各道使用相同增益」）。可白嫖：同一 tile 的 T 个列号内，Ln(t) 与 Exp(p·Ln(t)) 每列只算一次，B 维整块复用——B=4、T=262145 的最大标杆点上，Exp 调用量降为 1/B |
| 2 | 接口原型 | 任务书 §1 四参签名（`x, t0, dt, p`），Python/Host 层负责 shape/dtype/标量域校验后下发 kernel |
| 3 | 参数规格 | 见「接口规格」固定表：x(B,T) float32 有限；t0>0；dt≥0；p 有限实数；y(B,T) 独立分配 |
| 4 | 支持数据类型 | L1：float32（任务书 §3），无索引输入；单 dtype 单路径 |
| 5 | 目标芯片与 arch 映射 | 适配硬件为 Ascend 910 系列（任务书「核心开发要求」节）；合入目录为单 `op_kernel/`（任务书目录结构无 arch 分叉），kernel 不做 arch 条件编译 |
| 6 | 精度要求 | CPU float64 真值转 float32；每元素 abs(y−ref) ≤ 2e-5 + 2e-5·\|ref\|，非有限输出失败；补充：p=0 逐元素精确保留 x（TC-03）、x=0 输出 0、符号保持（TC-05）（任务书 §7 表） |
| 7 | 性能预期 | 全用例 ≥ 0.3×标杆；标杆为 NVIDIA H100 80GB 自编 PyTorch 参考实现、CUDA Event 中位数（任务书 §6 表：小规模点 ≈77μs 派发开销主导，最大点 [4,262145] 为 98.976μs） |
| 8 | 代码架构选型 + 可行性（含死路） | 选型：Init/Process 单类逐元素 kernel + 满核按行均分 + tile 内增益因子复用。死路已排除：(a) host 预计算 T 长增益表再 H2D 传入——T 最大 262145，每次调用引入一次 PCIe/HCCL 拷贝与 host 循环，把计算搬到了 host，且派发开销主导的小规模点上反而更慢，放弃；(b) PyTorch 组合算子拼（pow/mul 两次派发 + 中间 (B,T) 幂表物化）——最大点多 512MB 级读写，且小规模点派发翻倍，必须单 kernel 融合，放弃；(c) 增益表缓存进 GM workspace 供多次调用复用——首调仍要生成，且引入缓存一致性/生命周期管理，首版不做，列为备选（见精度风险说明） |
| 9 | 评测来源 | 功能/精度：`tests/ascendc/seismic_time_power_gain/test_seismic_time_power_gain.py` + `golden.py`；性能：`benchmark_seismic_time_power_gain.py`，用例与任务书 §5/§6 表对应 |

# 详细设计（required）

## 算子分析

### 数学公式

$y_{b,t}=x_{b,t}\,(t_0+t\,\Delta t)^p$。实现形态：kernel 内对每列算 $t^{(time)}_t = t_0 + t\,\Delta t$，增益 $g = \mathrm{Exp}(p \cdot \mathrm{Ln}(t^{(time)}))$，输出 y = x·g。

**精度风险与备选**：容差为 abs ≤ 2e-5 + 2e-5·|ref|（任务书 §7），贴着 fp32 单次 Exp/Ln 的舍入极限。主方案：fp32 向量 Ln/Exp 各一次、全流程单次舍入。若上板自测超差，备选方案（按序）：① p 为整数时改用不超过 log2(\|p\|)+1 次向量 Mul 的幂次展开（p=±1、±2 时零舍入误差）；② kernel 首调在 workspace 生成 fp32 增益表并复用，逐元素只 Mul 不 Exp。**此为设计期判断，未经实测，须以自测数据回填。**

### 支持数据类型

| 级别 | dtype | 路径 | 性能考核 |
|------|-------|------|----------|
| L1 | float32 | NPU；参与功能与 NPU 性能验收 | 是（任务书 §3） |

### 支持形状

| 输入 | 形状约束 | 退化行为 |
|------|----------|----------|
| x | (B,T)，B,T ≥ 1 | 不接受空输入（§4 条 3）；非法 shape 报错（§4 条 5） |
| 退化规模 | T=1（§5 TC-07 单点，只用 t0） | 单核覆盖，t^(time)=t0 |
| 尾块 | B·T 非 32B 对齐（如 T=8193 标杆点） | 尾块逐元素搬运补齐（§5 TC-06） |

## 算子实现

### 实现方案

#### 总体架构与数据流

kernel 变体划分表：

| 变体 | 触发条件 | 职责 |
|------|----------|------|
| 通用 fp32 | tiling key 0 | CopyIn→Compute(Exp/Ln+Mul)→CopyOut |
| 恒等 p=0 | tiling key 1 | y=x，直拷不进 Exp/Ln（§4 条 3、TC-03「精确保留输入」） |
| 常增益 dt=0 | tiling key 2 | g=t0^p 每核算一次标量，Compute 退化为 Muls（TC-02） |

数据流：GM(x 分块) → UB；增益因子在核内由 tiling 下发的 t0/Δt/p 与列号向量现算（Ln→Mul→Exp），不落 GM → Compute（Mul 融合）→ GM(y 分块)。

#### host 侧设计

**分核策略**：满核按行均分。B ≤ 核数时按行分核（每核若干道，行内 T 连续，访存友好）；B < 核数且 T 较大时（如 B=1、T=1,048,576 不出现但 B=1,T=131073 出现）退化为行内按列段均分：核 c 负责 [tBegin_c, tEnd_c) 列段 × 所有行。统一实现为「把 B·T 展平后满核均分、对齐到行内 tile」，余块归末核（近亲 `binary_elewise.cpp` 的 ChooseBlocks 同式）。

**数据分块和内存优化策略**：

- 每核每次处理一行的一个 TILE_LEN 列段（1024 元素）：x 块 CopyIn（double buffer），列号向量 t = tBase + [0..TILE_LEN) 由标量加法生成、不占 GM。
- 增益因子 g 在 tile 内一次算出后，对落入同一 tile 的所有行复用（按行分核时天然成立；列段分核时对每行重算或存 UB，取 B 与 TILE_LEN 的较小重算代价）。
- 输出 y 块 double buffer 写回。

**tilingkey 规划策略**：

| 分支 | key 取值 | 说明 |
|------|----------|------|
| 通用 | 0 | Exp/Ln 完整路径 |
| 恒等 p=0 | 1 | y=x 直拷，逐元素精确保留（TC-03） |
| 常增益 dt=0 | 2 | 标量 t0^p，Muls 路径（TC-02） |

单数据 dtype，无 dtype 维度 key；三 key 判定在 host 侧完成（p==0.0f / dt==0.0f 的浮点精确比较合法：两值来自 Python float 直传）。

**数据检测**（host 校验顺序，对齐任务书 §2 表、§4 条 1~5）：

1. `x` defined、NPU tensor、float32、dim==2、B,T ≥ 1（否则明确报错，§4 条 5）；
2. `t0 > 0`、`dt ≥ 0`、`p` 有限（§4 条 1）；
3. 端点域校验：两个时间端点（t0 与 t0+(T−1)·dt）有限且为正，且 −40 ≤ p·log(t0)、p·log(t0+(T−1)·dt) ≤ 40，域外抛 `ValueError`——**必须在 kernel 发射前完成**（§4 条 2、§5 TC-08「发射前报错」）；
4. 输出 `at::empty` 独立分配，不修改输入（§4 条 4）；
5. 不接受空输入（§4 条 3）。

#### kernel 侧设计

Init 阶段：解析 tiling（B、T、tile 划分、t0、dt、p），申请 x/y UB 双 buffer。

Process 流水（每核）：

```text
for tile in [tBegin, tEnd) step TILE_LEN:        ← CopyIn (double buffer)
    CopyIn GM x tile → UB
    t_time = t0 + (tBase + [0..n)) * dt           ← 向量 Mula/Adds，无 GM 访问
    g      = Exp(p * Ln(t_time))                  ← 向量 Ln/Muls/Exp
    y_ub   = x_ub * g                             ← 向量 Mul
    CopyOut y_ub → GM y tile                      ← CopyOut
```

- p=0 分支（key 1）：y=x 直拷，保证「逐元素精确保留输入」（任务书 §7 补充检查行——Exp(p·Ln) 路径即使 p=0 也有一次舍入，不满足「精确保留」，故必须独立分支）。
- dt=0 分支（key 2）：g=t0^p 单标量，Compute 退化为 `Muls(x, g)`。
- 尾块：行尾不足 TILE_LEN 时按剩余列数处理（TC-06「不遗漏非对齐尾部」）。
- workspace 布局：主方案无 workspace（增益现算于 UB）；备选方案②启用时 workspace = T×4B（fp32 增益表，首核生成、其余核只读）。tiling 经 `GET_TILING_DATA` 传入（近亲同款）。

#### 性能优化要点（终态）

以下为设计期优化项与预期机理（**均为读码推导，无上板实测数据**）：

| 优化项 | 预期效果 |
|--------|----------|
| 单 kernel 融合（幂 + 乘） | 消除 PyTorch pow/mul 组合的二次派发与中间 (B,T) 幂表读写；标杆小规模点 ≈77μs 为派发开销，单 kernel 是 0.3× 达标的必要条件 |
| 增益因子 tile 内复用、不落 GM | 相比物化 (B,T) 幂表，最大点 [4,262145] fp32 省约 1MB×2 级中间流量，且省 B−1 重 Ln/Exp |
| p=0 / dt=0 独立 tiling key | 对应标杆点 TC-02/TC-03 走直拷/Muls 快路径 |
| 双 buffer 逐元素流水 | 访存与计算重叠，逐元素算子标准收益 |

未采用路线：host 增益表 H2D、组合算子拼装、workspace 增益表缓存（列为备选，见精度风险说明，见需求拆解 #8）。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|----------------|------|
| Ascend 910 系列 | ✅（本任务目标，任务书「核心开发要求及验收标准」节） |
| Ascend 950 系列（arch35） | ❌（任务书未要求；如后续刷新为双架构需另行评估） |
| Atlas A2/A3 系列（arch22） | ❌（任务书未要求） |

## 算子约束限制

- 仅支持 float32 二维输入 (B,T)，时间沿最后轴；不支持 3D 及以上、不支持广播（任务书 §2）。
- 不接受空输入（§4 条 3）；不支持 t0 ≤ 0、dt < 0、非有限 p（§4 条 1/2）。
- 端点 log 增益域 (−40, 40) 外报错，不静默截断（§4 条 2）。
- dt=0 与 p=0 有专门分支但不改变接口语义（§4 条 3）。
- 无 aclnn 接口（任务书未列为必选）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|----------|------|----------|
| 精度-容差 | CPU float64 按式计算后转 float32；每元素 abs(y−ref) ≤ 2e-5 + 2e-5·\|ref\|；非有限输出失败 | 任务书 §7 精度策略行 |
| 精度-补充检查 | p=0 逐元素保留 x（TC-03）；相同参数各道增益一致（TC-02）；x=0 输出 0、符号保持（TC-05） | 任务书 §7 表、§5 |
| 性能 | 全用例 ≥ 0.3×标杆；标杆 = NVIDIA H100 80GB 自编 PyTorch 参考实现、CUDA Event 中位数（预热 10、测量 30） | 任务书 §6 表（如 [4,262145] fp32 = 98.976μs） |
| 精度-容差标准名 | 《生态算子开源精度标准》单标杆精度 | [mixed_tolerance_standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |

## 测试概览

- 用例分类：功能（TC-01 基础、TC-04 负幂、TC-05 符号）、边界（TC-02 常增益 dt=0、TC-03 恒等 p=0、TC-06 尾部、TC-07 单点）、非法属性（TC-08 发射前报错）。
- 性能口径：任务书 §6 表 20 个测试点全量跑，CUDA Event 中位数，验收取最优实现。
- 复现入口：`tests/ascendc/seismic_time_power_gain/` 下 golden.py / test_seismic_time_power_gain.py / benchmark_seismic_time_power_gain.py；测试入口登记 `tests/suites.json`（任务书「PR 申请合入」节）。

## 兼容性分析

- 新算子独立新增 `ascendc/operators/seismic_time_power_gain/` 与 pybind 条目，`manifest.tsv` 注册一行、`tests/suites.json` 登记一个入口，均为追加式改动，不波及已有算子（任务书「PR 申请合入」节）。
- 同步更新仓内 README 导航（任务书同节）。
- 单 dtype 单路径、无 arch 分叉，验证面收敛在 Ascend 910 系列硬件 + 编译门禁（仓内 PR-pipeline CI）。
- 若启用备选 workspace 增益表方案，需补充 workspace 大小上报与多算子并发下的显存占用说明（当前主方案 workspace=0，无此波及）。
