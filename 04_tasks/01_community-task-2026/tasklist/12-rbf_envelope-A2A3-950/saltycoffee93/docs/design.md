# rbf_envelope 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务 - rbf_envelope 算子开发。
- 合入目标仓：[ops-gnn](https://gitcode.com/cann/ops-gnn)，设计文档提交目录 `docs/experiment/design/rbf_envelope/`（需新建），代码合入目录 `csrc/npu/rbf_envelope/`、`python/ops_gnn/rbf_envelope.py`、`test/rbf_envelope/{arch22,arch35}/`（任务书「PR 申请合入」节）。
- 验收流程：在 [cann-competitions 社区任务目录](https://gitcode.com/cann/cann-competitions/tree/master/04_tasks/01_community-task-2026/tasklist) 以 PR 形式提交设计文档，评审通过后合入；详细流程见 [README](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/README.md)。
- 验收口径：以 PyTorch 层 `rbf_envelope()` 的功能、精度、性能为唯一验收基准；aclnn 为可选（任务书「任务概述」节）。

## 背景介绍

### 算子功能定位

`rbf_envelope` 融合计算「径向基展开 + 平滑余弦截断包络」：对 1D 边距离张量 `dist`（E 个边），与 1D 基函数参数 `centers_or_freq`（K 个），输出 2D（E, K）径向基边特征，是单个"读 E 元素 → 广播 K 路超越函数 → 写 E×K 元素"的纯向量化融合算子。

### 业界对标

- 对标实现：[PyG SchNet](https://pytorch-geometric.readthedocs.io/en/2.5.3/_modules/torch_geometric/nn/models/schnet.html) 与 [PyG DimeNet](https://pytorch-geometric.readthedocs.io/en/2.7.0/_modules/torch_geometric/nn/models/dimenet.html) 中的径向基展开模块（任务书「任务概述」节指定）。
- 语义差异点：PyG 中 Bessel 展开与截断包络是两个独立模块；本算子按任务书 §功能定义 融合为一次算子调用，包络 $u(x)=\frac{1}{2}(\cos(\pi x)+1)\cdot\mathbb{I}(x<1)$ 直接作用在输出上，`d ≥ cutoff` 的分量严格为 0（任务书 §2 表、§4 条 6、§7 精度表「截断边界」行）。

### 工程形态

- 工程模式：Host C API（pybind 直调）+ Ascend C Kernel 直调，与仓内已有算子一致——不走 aclnn 两段式（任务书：aclnn 为可选）。
- 代码落位：`csrc/npu/rbf_envelope/op_host/`（参数校验、tiling、下发）、`csrc/npu/rbf_envelope/op_kernel/{arch22,arch35,common}/`、`python/ops_gnn/rbf_envelope.py`、`csrc/pybind.cpp` 新增 `m.def("rbf_envelope", ...)`。
- 仓内近亲（已合入，浅克隆仓按接口符号确认存在）：
  - `csrc/npu/binary_elewise/op_host/binary_elewise.cpp`：host 侧「校验 → contiguous → empty_like → ChooseBlocks 满核均分 → 流上下发」的完整骨架，本算子 host 代码直接仿写；其 `kElementsPerBlock = 8192` 的每核元素数与 `ChooseBlocks()`（`PlatformAscendCManager::GetCoreNumAiv()` 取核数、向上取整后与核数取小）的满核策略可直接复用。
  - `csrc/npu/binary_elewise/op_kernel/arch22/binary_elewise.cpp` 与 `arch22/binary_elewise_tiling.h`：单输入逐元素 kernel 的 CopyIn/Compute/CopyOut 三段流水与 tiling 结构体定义。
  - `csrc/npu/index_select/`：按索引从大表取行的 GM 访问模式（本算子 Bessel/Gaussian 均为纯计算、无第二张量索引，仅在组织方式上参考）。
  - `csrc/npu/knn/`：任务书交付件节点名的参考算子（API 文档登记方式的示例）。

### 接口规格

Python 层签名（与任务书 §1 逐字一致）：

```python
def rbf_envelope(
    dist: torch.Tensor,
    centers_or_freq: torch.Tensor,
    cutoff: float,
    mode: str = "bessel",
    gamma: float = 1.0,
) -> torch.Tensor: ...
```

参数规格固定表（官方栏目；约束来源任务书 §2、§4）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|------|----------|----------|--------------|------|------|
| `dist` | 原子对/边欧氏距离 | Tensor | float32 / float16 / bfloat16 | 非负；`cutoff > 0`；位于 NPU；非连续时 host 自动 `.contiguous()`；空张量合法 | (E,) |
| `centers_or_freq` | Gaussian 中心 μ_k 或 Bessel 频率 (k+1)π/c | Tensor | 与 `dist` 一致 | 长度必须等于 K；与 `dist` 同设备 | (K,) |
| `cutoff` | 截断半径 c | Python float | — | `c > 0`，否则抛异常；`x = d/c ≥ 1` 处输出严格为 0 | 标量 |
| `mode` | 基函数类型 | Python str | — | 仅 `'bessel'` / `'gaussian'`，其他值抛异常 | 标量 |
| `gamma` | Gaussian 宽度系数 | Python float | — | 默认 1.0；仅 gaussian 模式生效 | 标量 |
| `out`（返回值） | 径向基边特征 | Tensor | dtype/device 与 `dist` 一致 | 形状 (E, K)；E=0 或 K=0 时返回对应形状空张量 | (E, K) |

非法值行为汇总：设备不一致 → `RuntimeError`；dtype 不满足 → `ValueError`；`cutoff ≤ 0` / `mode` 非法 / `centers_or_freq` 长度 ≠ K → `RuntimeError` 或 `ValueError`（任务书 §1 表、§5 TC-10）。

### 数学公式

- Bessel 模式：$\text{out}[e,k] = \sqrt{2/c}\,\sin(\text{freq}_k \cdot d_e)/(d_e+\epsilon)\cdot u(d_e/c)$
- Gaussian 模式：$\text{out}[e,k] = \exp(-\gamma\,(d_e-\mu_k)^2)\cdot u(d_e/c)$
- 包络：$u(x) = \frac{1}{2}(\cos(\pi x)+1)\cdot\mathbb{I}(x<1)$，$x = d_e/c$
- 与精度判定同一形态：golden 按 CPU 参考实现逐元素计算（任务书 §7「真值生成方式」），kernel 内三角函数/指数一律在 fp32 中计算、末端单次舍入（任务书 §4 条 7）。

# 需求分析（required）

## 需求描述

采用 Ascend C 向量化 Kernel（fp32 内部计算、末端单次舍入）同时适配 Atlas A2/A3（arch22）与 Ascend 950（arch35），支持 float32/float16/bfloat16 三种 dtype 与 (E, K) 任意规模（含 E=0、K=0、E=1、K=1 及非 32B 对齐尾块），精度达到任务书 §7 三档容差，性能达到 A2/A3 ≥ 0.15 倍标杆、A5 ≥ 0.35 倍标杆（任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|----------|------------|
| 1 | 数学定义与可白嫖的代数量 | §功能定义 两式 + 包络 u(x)。可白嫖的代数量：包络因子 $u(d_e/c)$ 与 $\sqrt{2/c}$ 仅依赖 e 不依赖 k，每边算一次后按 k 广播；Gaussian 的 $(d_e-\mu_k)^2$ 逐元素一次乘法，无可约简的累加 |
| 2 | 接口原型 | 任务书 §1 五参签名（`dist, centers_or_freq, cutoff, mode, gamma`），Python/Host 层逻辑表（空输入、contiguous、设备与类型检查）逐条落实 |
| 3 | 参数规格 | 见「接口规格」参数规格固定表：dist(E,) 非负、centers_or_freq(K,)、cutoff>0、mode∈{bessel,gaussian}、gamma 默认 1.0、out(E,K) |
| 4 | 支持数据类型 | 主力 dtype：float32 / float16 / bfloat16（任务书 §3），无索引输入；内部一律升 fp32 计算、输出前单次舍入回目标 dtype |
| 5 | 目标芯片与 arch 映射 | Atlas A2/A3 → `op_kernel/arch22/`；Ascend 950 → `op_kernel/arch35/`；共享 tiling 结构放 `op_kernel/common/`（任务书 §4 条 4、合入目录结构） |
| 6 | 精度要求 | fp32：rel ≤ 1e-4、abs ≤ 1e-5；fp16：rel/abs ≤ 1e-3；bf16：rel/abs ≤ 5e-3；`d ≥ cutoff` 分量严格为 0（任务书 §7 表） |
| 7 | 性能预期 | A2/A3 ≥ 0.15×标杆、A5 ≥ 0.35×标杆；标杆为 NVIDIA RTX 5880 Ada 48GB 实测（任务书 §6 表，如 500,000×64 gaussian fp32 = 1.682ms）；按 dtype 逐列比对 |
| 8 | 代码架构选型 + 可行性（含死路） | 选型：仿 `binary_elewise` 的「host 满核均分 + 单 kernel 逐元素流水」+ 每核内按边循环、K 路广播。死路已排除：(a) 把 (E,K) 拉平成 N=E·K 后用 n/K 取边号——每元素一次整数除法/取模，在 1e6×64 规模下纯浪费，放弃；(b) 把 centers_or_freq 在 host 预广播成 (E,K)——内存放大 K 倍，放弃；(c) 用标量算三角函数——逐元素吞吐不足，全部走向量 Exp/Sin/Cos 指令 |
| 9 | 评测来源 | 功能/精度：`test/rbf_envelope/{arch22,arch35}/test_rbf_envelope.py` + `golden.py`；性能：`benchmark_rbf_envelope.py`，SHAPES 与任务书 §6 表逐行一致 |

# 详细设计（required）

## 算子分析

### 数学公式

见「需求背景-数学公式」。实现要点：包络 $u(x)$ 的指示函数 $\mathbb{I}(x<1)$ 用比较 + Select 实现，保证 `d ≥ cutoff` 处输出精确 0.0（而非 exp/cos 的 eps 级残差），对齐任务书 §7「截断边界」行。

### 支持数据类型

| 级别 | 数据 dtype | 索引 dtype | 路径 | 性能考核 |
|------|-----------|------------|------|----------|
| 主力 | float32 / float16 / bfloat16 | —（无索引输入） | Ascend C Kernel（fp32 内部计算） | 是（任务书 §3） |

### 支持形状

| 输入 | 形状约束 | 退化行为 |
|------|----------|----------|
| dist | (E,)，E ≥ 0 | E=0：返回 (0, K) 空张量，host 直接 return，不启动 kernel（对齐 binary_elewise 的 numel==0 早退） |
| centers_or_freq | (K,)，K ≥ 0 | K=0：返回 (E, 0) 空张量，同样早退 |
| 退化规模 | E=1 或 K=1 | 正常走 kernel，单核单块覆盖，无特殊分支 |
| 尾块 | E·K 非 32B 对齐 | 尾块用逐元素搬运补齐（见 kernel 侧设计） |

## 算子实现

### 实现方案

#### 总体架构与数据流

kernel 变体划分表：

| 变体 | 触发条件 | 职责 |
|------|----------|------|
| fp32 × bessel | tiling key 组合 | fp32 载入，Sin/Cos 向量指令，直接写 fp32 |
| fp32 × gaussian | 同上 | fp32 载入，Exp 向量指令 |
| fp16 × {bessel,gaussian} | 同上 | CopyIn 升 fp32，Compute 全 fp32，CopyOut 前一次 Cast 回 fp16 |
| bf16 × {bessel,gaussian} | 同上 | 同 fp16 路径，Cast 到 bf16 |

数据流（每核、每边内层循环）：GM(dist 分块) → GM(centers 全量，K≤64 很小，进 UB 常驻) → UB → Cast(fp32) → Compute（Sin|Exp、Cos 包络、乘法融合）→ Cast(目标 dtype) → GM(out 分块)。

- dist 流：每核分到连续一段边 [e0, e1)，按 TILE_LEN（如 1024）分块 CopyIn 到 UB，double buffer。
- centers 流：K ≤ 64（任务书 §6 标杆最大 K=64），一次 CopyIn 进 UB 常驻，不参与分块。
- out 流：计算结果按 (e, k) 行主序直接写 GM，地址 = out + (e·K + k)·dtypeSize，天然行主序、无需转置缓冲。

#### host 侧设计

**分核策略**：仿 `binary_elewise.cpp` 的 `ChooseBlocks()`——每核处理 `kElementsPerBlock = 8192` 个输出元素对应的边数（即 `ceil(8192/K)` 条边），`blockNum = min(ceil(E/edgesPerCore), GetCoreNumAiv())`，不满核时按实际块数下发，余块归最后一个核。E 很小（如 E=1）时单核覆盖。

**数据分块和内存优化策略**：

- UB 预算（arch22 每核约 256KB）：dist 块 fp32 占 4·TILE_LEN，centers 常驻占 4·K（≤256B），out 块目标 dtype 占 2~4·TILE_LEN，包络中间量复用同一 UB buffer；double buffer 覆盖 CopyIn/CopyOut 两端。
- TILE_LEN 取 1024：K≤64 时一次内层循环产生 ≤ 64KB fp32 中间量，无需二次分块。
- 每边只算一次的量（$\sqrt{2/c}$、$u(d_e/c)$）在行循环中标量复用，避免 K 次重复 Cos。

**tilingkey 规划策略**：

| 分支 | key 取值 | 说明 |
|------|----------|------|
| dtype | bit[2:0]：0=fp32, 1=fp16, 2=bf16 | 决定 CopyIn/CopyOut 的 Cast 路径 |
| mode | bit[3]：0=bessel, 1=gaussian | 决定 Compute 主体（Sin+Cos 包络 vs Exp） |

共 6 个组合，kernel 入口按 `TILING_KEY_IS` 分发并实例化模板，与近亲逐元素 kernel 的分发写法一致。

**数据检测**（host 校验顺序，对齐任务书 §4 条 1~5）：

1. `dist`、`centers_or_freq` 均 defined 且为 NPU tensor（`RuntimeError`）；
2. 两者同设备（`RuntimeError`，§4 条 1）；
3. dtype ∈ {fp32, fp16, bf16}（`ValueError`）；
4. `dist.dim()==1`、`centers_or_freq.dim()==1`（`ValueError`）；
5. `cutoff > 0`（`RuntimeError`，§4 条 5）；
6. `mode ∈ {'bessel','gaussian'}`（`RuntimeError`，§5 TC-10）；
7. 非连续输入自动 `.contiguous()`（任务书 §1 表）；
8. `numel()==0` 早退（§4 条 3）。

索引值域校验：本算子无索引输入，§4 条 2 不适用；`dist` 非负性不做 host 侧同步回读校验（1e6 规模逐元素回读代价过高），由精度用例 TC-05 覆盖 d=0 有限性。

#### kernel 侧设计

Init 阶段：解析 tiling（eBegin/eEnd、K、cutoff、gamma、mode 已由 key 分发），CopyIn centers 全量 + 第一块 dist。

Process 流水（每核）：

```text
for tile in [eBegin, eEnd) step TILE_LEN:        ← CopyIn (double buffer)
    GM dist tile → UB
for each edge e in tile:                          ← Compute
    d  = dist_ub[e - tile_start]
    x  = d * rcpCutoff
    uenv = (x < 1) ? 0.5f*(cos(pi*x)+1) : 0.0f    ← Select + Cos
    if mode == bessel:
        for k in [0, K):  out_tmp[k] = sqrt(2/c) * sin(freq[k]*d) / (d + eps) * uenv
    else:
        for k in [0, K):  out_tmp[k] = exp(-gamma*(d - mu[k])^2) * uenv
    Cast 回目标 dtype → GM out + (e*K)*dtypeSize  ← CopyOut
```

- Bessel 的 $\sin(\text{freq}_k\cdot d)$：K 条边共享 d，等价于对 freq 向量做 `MulScalar + Sin`，K≤64 一次向量指令完成；`1/(d+eps)` 用 Div 或 Rcp+Mul。
- Gaussian 的 $\exp(-\gamma(d-\mu_k)^2)$：先 `Sub(mu_vec, d)` → `Mul` → `MulScalar(-gamma)` → `Exp`，全部向量指令。
- 尾块：最后一块不足对齐宽度时用逐元素搬运通路补齐，与近亲 arch22 逐元素 kernel 尾块处理一致。
- workspace 布局：本算子为纯逐元素融合、无跨核归约，workspace 大小为 0；tiling struct 经 `GET_TILING_DATA` 从 global 传入（近亲同款）。

#### 性能优化要点（终态）

以下为设计期优化项与预期机理（**均为读码推导，无上板实测数据**）：

| 优化项 | 预期效果 |
|--------|----------|
| centers 常驻 UB，避免每边重复搬运 | K 路参数搬运量从 O(E·K) 降到 O(K) |
| 每边一次 Cos 包络、按 k 广播 | 包络计算量降 K 倍 |
| fp32 中间计算 + 单次末端舍入 | 同时满足三档 dtype 精度，避免 fp16 累计误差 |
| double buffer（CopyIn/Compute/CopyOut 重叠） | 逐元素算子标准收益，近亲同款 |
| 大规模标杆点（1e6×64 gaussian，fp32 标杆 3.399ms）访存量约 E·K·4B×2 ≈ 512MB | 带宽型负载，需冷读口径（任务书 §6.1）实测后回填 |

未采用路线：拉平 (E,K) 向量化（整数除法开销，见需求拆解 #8）、host 预广播 centers（内存放大 K 倍）。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|----------------|------|
| Atlas A2/A3 系列（arch22） | ✅（本任务目标，任务书 §4 条 4） |
| Ascend 950 系列（arch35） | ✅（本任务目标，950 用模拟器验证，任务书「特别注意事项」1） |
| 其他芯片版本 | ❌ |

## 算子约束限制

- 仅支持 1D `dist` / 1D `centers_or_freq`，不支持 ND 广播（任务书 §2）。
- 不支持 CPU 输入或多设备混布输入（§4 条 1）。
- `cutoff ≤ 0`、`mode` 非法、`centers_or_freq` 长度与 K 不符直接抛异常，不做静默修正（§5 TC-10）。
- 不支持 int 类 dtype（§3 主力级之外无要求）。
- 无 aclnn 两段式接口（可选交付，本任务不实现）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|----------|------|----------|
| 精度-功能 | 三组 TEST_SHAPES × mode × dtype 功能比对通过 | 任务书 §5 TC-01/TC-02 |
| 精度-容差 | fp32 rel≤1e-4/abs≤1e-5；fp16 1e-3；bf16 5e-3；截断边界严格 0；d=0 Bessel 输出有限 | 任务书 §7 表、§5 TC-04/TC-05 |
| 精度-容差标准名 | 《生态算子开源精度标准》单标杆精度 | [mixed_tolerance_standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 性能 | A2/A3 全用例 ≥ 0.15×标杆；A5 ≥ 0.35×标杆；按 dtype 逐列比对 | 任务书 §6（标杆：NVIDIA RTX 5880 Ada 实测，如 200,000×64 gaussian fp32 = 0.2490ms） |
| 精度基准 | 真值 = CPU 参考实现；NPU 结果经 PyTorch 层 `rbf_envelope()` 获取 | 任务书 §7「真值生成方式」 |

## 测试概览

- 用例分类：功能/精度（TC-01~03，需补项：bf16、gamma、空输入、退化规模）、边界（TC-04 截断、TC-05 零点）、压力（TC-09：E=1e6、K=64）、非法参数（TC-10，pytest.raises）。
- 性能口径：与 `benchmark_rbf_envelope.py` SHAPES 逐行一致，冷读（数据被挤出 L2）口径，按 dtype 分别对比标杆列（任务书 §6.1）。
- 复现入口：`test/rbf_envelope/{arch22,arch35}/` 下 golden.py / test_rbf_envelope.py / benchmark_rbf_envelope.py，conftest.py 按芯片型号分派架构目录（任务书「PR 申请合入」节）。

## 兼容性分析

- 新算子为独立新增目录 `csrc/npu/rbf_envelope/`，不修改任何已有算子头文件与公共头，无兼容性波及。
- `csrc/pybind.cpp` 新增一条 `m.def("rbf_envelope", ...)` 绑定、`python/ops_gnn/__init__.py` 新增导出，均为追加式改动。
- `docs/zh/api_reference.md`、`docs/en/api_reference.md` 与 `README.md` 算子表各新增一行（任务书交付件 4）。
- arch22 与 arch35 双套 kernel 均须通过编译与模拟器/上板测试；950 侧用模拟器验证（任务书「特别注意事项」1）。
