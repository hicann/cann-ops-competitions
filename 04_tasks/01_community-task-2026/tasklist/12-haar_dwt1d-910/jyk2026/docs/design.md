# haar_dwt1d 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12月社区任务 - haar_dwt1d 算子开发。
- 需求价值：面向中石油 AIFWI（AI 全波形反演）地震波反演项目，补齐昇腾在地震数据预处理、频谱分析、信号特征提取及小波变换等场景的核心算子能力（任务书「需求价值」）。
- 任务来源：PyWavelets（Python 开源小波变换计算库）[`pywt/_dwt.py`](https://github.com/PyWavelets/pywt/blob/main/pywt/_dwt.py) 中单层 Haar 小波分解。
- 合入目标仓：[cann/oil-gas-ops-prospect](https://gitcode.com/cann/oil-gas-ops-prospect)，算子目录 `ascendc/operators/haar_dwt1d/`，设计文档提交目录 `docs/experiment/design/haar_dwt1d/`。
- 验收口径：PyTorch 层 `haar_dwt1d()` 为准（任务书「任务概述」）。

## 背景介绍

### 算子功能定位

- 一句话定义：对一维信号 `x[B,T]` 做单层 Haar 小波分解，逐道（每个 b 独立）相邻两点配对，输出近似系数 `a` 与细节系数 `d`（任务书「功能定义」）。
- 数学公式（任务书原文）：

  $$u_i=x_{2i},\quad v_i=x_{\min(2i+1,\,T-1)},\qquad a_i=\frac{u_i+v_i}{\sqrt2},\quad d_i=\frac{u_i-v_i}{\sqrt2}$$

- 典型场景：AIFWI 地震道信号的时频多尺度分解（多级小波链的第一级）。

### 业界对标

- 对标接口：PyWavelets `pywt.wavedec(x, wavelet='haar', level=1)` 的第一层（`pywt.dwt`），滤波器 `[1/√2, 1/√2]`。
- 语义差异点：
  - PyWT 奇长信号默认周期/对称延拓模式可配；本算子固定为**复制最后一个样本**（`v_i = x[min(2i+1, T−1)]`，任务书 §4.1），不补零、不循环。
  - `T=1` 时 `a = √2·x`、`d = 0`（任务书 §4.2）——此时 `u=v=x`，公式自然退化，无特殊分支必要但必须建用例（TC-01）。
  - 输出顺序固定 `(a, d)`；`d` 的符号按 `u−v`（任务书 §4.3）。
  - 相对 PyWT 的多级/多小波泛型实现，本算子只做 Haar 单层，计算可完全向量化，无卷积核框架开销。

### 工程形态

- 工程模式：Ascend C 算子 + pybind Python 层封装（`from oil_gas_ops_prospect.haar_dwt1d import haar_dwt1d`），`ascendc/operators/manifest.tsv` 注册、`tests/suites.json` 登记测试入口（任务书「PR 申请合入」）。
- 代码落位：
  - `ascendc/operators/haar_dwt1d/op_host/`、`op_kernel/`
  - `ascendc/pybind/haar_dwt1d.py` + `ascendc/pybind/csrc/haar_dwt1d/bindings.cpp`
  - `tests/ascendc/haar_dwt1d/{golden.py, test_haar_dwt1d.py, benchmark_haar_dwt1d.py}`
  - `docs/experiment/design/haar_dwt1d/haar_dwt1d算子设计文档.md`
- 仓内近亲（oil-gas 仓内**没有**已合入的 seismic/信号处理/小波类算子——现有算子为 complex_mul、conv3d_gelu、custom_gru_v2、fused_bias_softmax、roi_align_rotated、swap_align2nat 等。故取仓内结构最接近的 conv3d_gelu 作工程范本，并与跨仓的逐元素+降维类实现对照，在此说明）：

  | 近亲 | 坐标 | 复用方式 |
  |---|---|---|
  | conv3d_gelu（host/kernel/tiling key/manifest 范本） | `/workspace/opdev/repos/oil-gas-ops-prospect/ascendc/operators/conv3d_gelu/op_host/conv3d_gelu.cpp`、`op_kernel/conv3d_gelu.cpp`、`op_kernel/conv3d_gelu_tiling_key.h`、`op_kernel/conv3d_gelu_tiling_data.h` | host 参数校验顺序、tiling 结构与 tiling key 组织、manifest 注册流程照搬 |
  | fused_bias_softmax（一维连续数据的逐元素流水范本） | `/workspace/opdev/repos/oil-gas-ops-prospect/ascendc/operators/fused_bias_softmax/op_kernel/` | 1D 大长度数据的分块 CopyIn-Compute-CopyOut 流水写法 |
  | 跨仓对照（降维算子 fp32 累加框架） | `/workspace/opdev/repos/ops-gnn/csrc/npu/scatter_std/op_kernel/common/scatter_std_kernel.h` | 行内配对归约的 UB 组织方式参考 |

### 接口规格

- PyTorch 层接口（任务书 §1 逐字对齐）：

  ```python
  def haar_dwt1d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
  ```

- 参数规格表（固定栏目，逐行）：

  | 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
  |---|---|---|---|---|---|
  | `x` | 输入一维信号（批内多道） | Tensor | float32（L1，任务书 §3） | B,T ≥ 1；有限且 abs ≤ 1e6；连续 ND 布局、同 NPU；不修改输入（任务书 §2、§4.4） | `[B,T]` |
  | `a`（返回值第 1 个） | 近似系数 | Tensor | float32 | 形状 `[B, ceil(T/2)]`；独立分配（任务书 §2） | `[B,⌈T/2⌉]` |
  | `d`（返回值第 2 个） | 细节系数 | Tensor | float32 | 形状 `[B, ceil(T/2)]`；顺序固定 `(a,d)`；复制尾样本的末项 `d` 精确为 0（任务书 §2、§4.1、§7） | `[B,⌈T/2⌉]` |
  | 非法值行为 | 不支持的 shape、dtype 或标量属性 | — | — | 发射前明确报错（任务书 §4.5） | — |

### 数学公式

- 见「算子功能定位」。golden 形态：CPU float64 按配对公式计算后转 float32（任务书 §7），与 kernel 的 fp32 配对加减同构（每输出点仅 1 次加/减与 1 次常数乘，误差极小）。

# 需求分析（required）

## 需求描述

- 用 Ascend C Kernel 实现单层 Haar DWT：仅 float32，输入 `[B,T]` → 输出 `(a, d)` 各 `[B,⌈T/2⌉]`，奇长复制尾样本、T=1 时 `a=√2·x`、`d=0`，精度按 CPU float64 golden abs ≤ 2e-6 + 3e-6·abs(ref)（任务书 §7），性能 ≥ 0.3 倍 H100 标杆（任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | Haar 正交配对。可白嫖：①能量守恒 `Σx² = Σa² + Σd²`（偶长，任务书 §7 补充检查）直接作自测断言；②奇长尾项 `v=x[T−1]` 复制 → `d_last = (u−v)/√2` 精确为 0，可用零向量直写而非算术结果；③两输出共享同一次配对读取，a/d 可同轮 Compute 分路写出 |
| 2 | 接口原型 | `haar_dwt1d(x) -> (a, d)`，单参数、双输出、无标量属性 |
| 3 | 参数规格 | 见「接口规格」参数规格表 |
| 4 | 支持数据类型 | L1：float32 唯一，参与功能与 NPU 性能验收（任务书 §3） |
| 5 | 目标芯片与 arch 映射 | 任务书标注「Ascend 910系列」（§核心开发要求）；按 910 单一架构开发，不建 arch22/arch35 双目录；任务书若刷新为双架构再扩展 |
| 6 | 精度要求 | CPU float64 按配对公式计算后转 float32；a、d 分别逐元素 abs ≤ 2e-6 + 3e-6·abs(ref)；复制尾样本的末项 d 应精确 0；补充检查：偶长能量守恒、奇长右侧能量关系、`(a±d)/√2` 可重建配对样本（任务书 §7） |
| 7 | 性能预期 | 所有用例 ≥ 0.3 倍标杆；标杆为 NVIDIA H100 80GB 自编 PyTorch 参考实现 CUDA Event 中位数（预热 10、测量 30，任务书 §6 表）：小点约 54–68 μs、最大点 [4,262145] 为 68.864 μs——H100 侧几乎全是固定开销，对 NPU 是有利口径 |
| 8 | 代码架构选型 + 可行性（含已排除的死路） | 选型：**逐道整行进 UB 的向量配对流水**（每道一行、CopyIn 偶/奇两个 stride 视图）。已排除的死路：①**stride 视图直接 DataCopy**——Ascend C 的 CopyIn 粒度为连续块，奇偶下标跨 stride 取数须先整行进 UB 再在 UB 内偶/奇分拣，不能省；②**单点标量路径处理 T=1**——公式自然退化（u=v=x），统一走主路径，特判反而引入分支不一致；③**转置后批处理**——`[B,T]` 行独立，无需转置 |
| 9 | 评测来源 | 功能/精度：TC-01~TC-08（任务书 §5 表）；性能：任务书 §6 表 20 个测试点 |

# 详细设计（required）

## 算子分析

### 数学公式

- 配对：`u_i = x[2i]`，`v_i = x[min(2i+1, T−1)]`；`a_i = (u_i+v_i)/√2`，`d_i = (u_i−v_i)/√2`，`i ∈ [0, ⌈T/2⌉)`。
- 奇长 `T=2k+1`：`i=k` 时 `u=x[2k]`、`v=x[2k]`（复制），`d_k=0` 精确成立。
- `T=1`：`a_0 = √2·x_0`（即 `(x+x)/√2`），`d_0 = 0`。

### 支持数据类型

- float32 唯一（L1，任务书 §3）；内部计算 fp32，常数 `1/√2` 以 fp32 常量向量参与（fp64 golden 的 2e-6 绝对容差远大于 fp32 舍入，读码估计无风险）。

### 支持形状

| 参数 | 形状 | 退化/约束 |
|---|---|---|
| `x` | `[B, T]`，2D | 最小 `[1,1]`（TC-01：a=√2·x、d=0）；奇长 `T=127/8193/131073`（TC-04/07/18）正常 |
| `a`,`d` | `[B, ⌈T/2⌉]` | 尾块（⌈T/2⌉ 非 32B 对齐）正常（TC-04、TC-07） |
| 非法 | 非 2D、T 或 B 为 0、dtype ≠ fp32 | 发射前报错（任务书 §4.5） |

## 算子实现

### 实现方案

#### 总体架构与数据流

- kernel 变体划分：

  | 变体 | 触发条件 | 职责 |
  |---|---|---|
  | MainPath | 通用 `[B,T]`，T ≥ 2 | 整行进 UB → 偶/奇分拣 → 向量 a/d 计算 |
  | SinglePoint | `T == 1` | 统一走主路径（u=v=x 自然退化），不特判 |

- 数据流：GM(x) → CopyIn（按道整行，`T` 最大 262145×4B ≈ 1MB 超单核 UB，故行内再按 ⌈T/2⌉ 输出点分 tile，每 tile 覆盖输入 `2·tile` 点）→ UB 内奇偶分拣（偶下标连续段 + 奇下标连续段两次 UB 内搬运）→ Compute（Add/Sub + ×1/√2）→ CopyOut（a、d 两路）。

#### host 侧设计

- **分核策略**：满核原则——按 `B × ⌈T/2⌉` 输出点总量均分到各核，每核拿到若干整道或道内连续 tile 段；每核最少任务量对齐 32B 对齐 tile，余块（T/2 尾块）由 DataCopyPad 处理。B=1、T 巨大时行内按 tile 均分（最大点 [4,262145] 输出 131072 点/道，足够满核）。
- **数据分块和内存优化策略**：输出 tile 长度取 2048（对应输入 4096 点，fp32 共 16KB×2 缓冲），双缓冲掩盖 CopyIn；a/d 两个输出缓冲同 tile 共用一次奇偶分拣结果。
- **tilingkey 规划策略**：

  | tiling key 位 | 含义 | 取值 |
  |---|---|---|
  | bit0 | T 奇偶 | 0=偶长，1=奇长（尾项 d 直写 0） |
  | bit1 | 单道退化 | 0=T>1，1=T=1（仍走主路径，仅日志/调试用） |

- **数据检测（校验顺序，对齐任务书 §4）**：
  1. dtype：必须 float32（违反报错，任务书 §4.5）；
  2. 形状：2D `[B,T]`，B,T ≥ 1（任务书 §2；B 或 T 为 0 报错）；
  3. 连续性与设备：连续 ND 布局、同 NPU；非连续自动 `.contiguous()`（任务书 §4.4、任务书 §1 惯例）；
  4. 只读输入、输出独立分配（任务书 §4.4）。

#### kernel 侧设计

- Init：解析 tiling data（T、每核输出 tile 数、奇偶标志），置双缓冲队列深度 2。
- Process（MainPath）：

  ```mermaid
  flowchart LR
    A[CopyIn: 输入 tile 2N 点] --> B[Compute: UB 偶/奇分拣 u,v → a=(u+v)/√2, d=(u−v)/√2]
    B --> C1[CopyOut: a tile]
    B --> C2[CopyOut: d tile]
    A2[下一 tile] -.double buffer.- B
  ```

  - CopyIn：`DataCopyPad` 搬入输入 tile（`2N` 点，尾 tile 由 Pad 补齐不越界）；奇长最后一个点不依赖 Pad 补零——`v` 的分拣以 `min(2i+1, T−1)` 在 UB 索引层面处理，尾项 `u==v`。
  - Compute：UB 内两次连续段搬运得到 u（偶下标）与 v（奇下标，奇长尾项取末点）；`a = (u+v)·c`、`d = (u−v)·c`（c = 1/√2 常量向量），Add/Sub/Mul 各一轮。
  - CopyOut：a、d 两路 `DataCopyPad` 写出，非对齐尾块由 Pad 保护。
- workspace 布局：无跨核归约，无 device workspace；tiling data 按值传递（T、outLenPerCore、flags）。

#### 性能优化要点（终态）

- 优化项 → 效果（**无 NPU 实测数据**，为读码/标杆口径推导；上板后补实测）：

  | 优化项 | 预期效果 |
  |---|---|
  | a/d 共享一次奇偶分拣 | 每输入点仅一次读、两输出共摊，访存量约为朴素两遍实现的一半 |
  | 奇长尾项直写 0 | 避免尾 tile 单点标量路径（正确性同时满足 §7「精确 0」） |
  | H100 标杆全为固定开销主导（54–70 μs） | NPU 侧小点受 launch 开销同样主导，0.3 倍线的主要风险在极大点 [2,262145]/[4,262145] 的持续带宽，需上板确认（未测） |

- 未采用的路线及原因：通用卷积框架实现（PyWT 式滤波器抽象，单层 Haar 无需泛型开销）；奇偶 stride 直接 GM 跨步读（CopyIn 不支持跨 stride 块拷，性能反而差）。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Ascend 910 系列 | ✅ 本任务目标（任务书「核心开发要求」标注 Ascend 910系列） |

- 说明：任务书单列 910 口径；沿用仓内单目录算子结构；若任务刷新为双架构，再按 arch 子目录规则扩展。

## 算子约束限制

- 每道独立配对；奇数长度复制最后一个样本，不补零、不循环（任务书 §4.1）。
- `T=1` 时 `a=√2·x`、`d=0`；返回顺序固定 `(a,d)`（任务书 §4.2、§4.3）。
- 只做单层分解；不支持多级、不支持其他小波基、不支持自定义延拓模式（任务书 §4.3）。
- 输入连续 ND 布局且位于同一 NPU；不修改输入，输出独立分配（任务书 §4.4）。
- 仅 float32；输入值域约定有限且 abs ≤ 1e6（任务书 §2）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
|---|---|---|
| 精度-通用 | 满足《生态算子开源精度标准》（mixed_tolerance_standard） | 任务书 §7，标准见 [opbase 链接](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 精度-float32 | CPU float64 按配对公式计算后转 float32；a、d 分别逐元素 abs ≤ 2e-6 + 3e-6·abs(ref)；复制尾样本的末项 d 精确 0 | 任务书 §7 表 |
| 精度-补充检查 | 偶长能量 Σx² ≈ Σa²+Σd²；奇长右侧能量等于原信号能量加末样本平方；(a±d)/√2 可重建配对样本 | 任务书 §7 表 |
| 性能 | 所有用例 ≥ 0.3 倍标杆；标杆为 NVIDIA H100 80GB 自编 PyTorch 参考实现 CUDA Event 中位数（预热 10、测量 30；如 [4,262145] 为 68.864 μs） | 任务书 §6 表 |

## 测试概览

- 功能/精度用例：TC-01~TC-08（任务书 §5 表）：单点/双点/偶长（能量与逆式）/奇长（末样本复制）/常数（d 为 0）/冲激（配对位置与符号）/尾部/正负大值（有限与抵消）。
- 性能口径：任务书 §6 表 20 个测试点；CUDA Event 完整调用耗时中位数（预热 10 次、测量 30 次），验收取最优实现。
- 复现入口：`tests/ascendc/haar_dwt1d/golden.py`（float64 参考实现）、`test_haar_dwt1d.py`、`benchmark_haar_dwt1d.py`；在 `tests/suites.json` 登记测试入口（任务书「PR 申请合入」）。

## 兼容性分析

- 新算子纯新增目录 `ascendc/operators/haar_dwt1d/`，`manifest.tsv` 注册一行；pybind 层独立模块文件，无公共头修改，无兼容性问题。
- README 导航同步更新（任务书「PR 申请合入」）；不波及其他算子与产品线。

# 附录（required 补充）

## 附录 A：host 校验伪码（顺序即实现顺序，对齐任务书 §4）

```python
def haar_dwt1d(x):
    # 1. dtype（任务书 §4.5：不支持的 dtype 明确报错）
    if x.dtype != torch.float32: raise ValueError("haar_dwt1d: only fp32")
    # 2. 形状（任务书 §2：B,T >= 1）
    if x.dim() != 2: raise ValueError("haar_dwt1d: expect [B,T]")
    B, T = x.shape
    if B < 1 or T < 1: raise ValueError("haar_dwt1d: B,T >= 1")
    # 3. 连续性与设备（任务书 §4.4）
    if not x.is_contiguous(): x = x.contiguous()
    check_same_npu_device(x)
    # 4. tiling：outLen = ceil(T/2)，按输出点均分核；下发单 kernel
    a, d = launch_haar_dwt1d(x, tiling=calc_tiling(B, T))
    return a, d   # 顺序固定 (a, d)，任务书 §4.3
```

## 附录 B：tiling data 字段表（新建，风格对齐 conv3d_gelu_tiling_data.h）

| 字段 | 类型 | 含义 |
|---|---|---|
| `rows` | uint32 | 道数 B |
| `T` | uint64 | 每道样本数（奇长标志由低位携带或单独字段） |
| `outPerCore` | uint32 | 每核处理的输出点数 |
| `oddLen` | uint32 | T 奇偶标志（1=奇长） |
| `reserved` | uint32 | 8 字节对齐保留 |

## 附录 C：kernel 主循环伪码（MainPath）

```text
for tile in [0, tilesPerCore):
    xin  = DataCopyPad(x[gmBase + 2*tile*N], 2*N)      // 尾 tile Pad 防越界
    u    = UB_GatherEven(xin)                          // 偶下标：x[2i]
    v    = UB_GatherOdd (xin, tailCopyLast)            // 奇下标：x[min(2i+1,T-1)]
    a    = (u + v) * C_1_OVER_SQRT2                    // fp32 向量
    d    = (u - v) * C_1_OVER_SQRT2
    DataCopyPad(aOut[tile*N], a); DataCopyPad(dOut[tile*N], d)  // 双路写出
// 奇长尾项：u==v -> d 精确 0（任务书 §7），由 UB 索引层保证而非算术巧合
```

## 附录 D：风险与未确定项

- 20 个性能点中 H100 侧 54–70 μs 几乎全是 launch 固定开销，NPU 侧 0.3 倍线的真正约束是极大点（[2,262145]、[4,262145]）的持续读带宽；该两点未实测，上板前不下结论。
- `1/√2` 常量以 fp32 存储：fp64 golden 容差 2e-6 绝对值充裕（读码估计），若 TC-08（±1e6 抵消场景）实测偏紧，可改 KaHi 类补偿或提升中间精度（预计无必要）。
- pybind 双输出返回 `(a, d)` 的 tuple 打包方式以仓内 `pybind/README.md` 惯例为准，未逐字核对（本仓现有算子均为单输出）。

## 附录 E：验收用例与设计点对照

| 编号 | 场景 | 设计落点 |
|---|---|---|
| TC-01 | T=1 单点 | 主路径自然退化：a=√2·x、d=0（§4.2，无特判分支） |
| TC-02 | x=[1,3] 双点 | a=√2、d=−√2·(1−3)/2=√2·… 的显式对拍 |
| TC-03/04 | 偶长 T=4096 / 奇长 T=127 | 奇长尾项 UB 索引层复制末样本（§4.1） |
| TC-05 | 常数 B=3,T=257 | d 全零（精确 0，尾项直写） |
| TC-06 | 首/中/末冲激 | 配对位置与符号（d=(u−v)/√2，§4.3） |
| TC-07 | T=8193 尾部 | ⌈T/2⌉=4097 非 32B 对齐尾块 DataCopyPad |
| TC-08 | ±1e6 大值 | 加减抵消后 a/d 仍有限（fp32 足够） |
| 性能 20 点 | [4,262145] 等 | 行内分 tile 满核 + 双缓冲（附录 C） |
