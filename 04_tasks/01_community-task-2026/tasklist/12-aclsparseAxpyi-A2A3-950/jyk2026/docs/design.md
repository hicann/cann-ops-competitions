# aclsparseAxpyi 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12月社区任务 - aclsparseAxpyi 算子开发（950_910）。
- 目标是让昇腾 ops-sparse 算子库具备稀疏 BLAS Level-1 标准接口 `cblas_?axpyi` 的等价能力（CUDA 侧对标 `cusparseAxpby`）：底层由 Ascend C Kernel 实现，上层提供 aclsparse / PyTorch 双封装，对外接口 `aclsparseAxpyi()`。
- 合入目标仓：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)，算子目录 `sparse/axpyi/`，设计文档提交目录 `docs/experiment/design/aclsparseAxpyi/`（需新建）。
- 验收流程：在 [cann-competitions 任务目录](https://gitcode.com/cann/cann-competitions/tree/master/04_tasks/01_community-task-2026/tasklist) 以 PR 形式提交设计文档，通过评审后合入；详见 [任务 README](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/README.md)。
- 验收口径：以 PyTorch 层 `aclsparse_axpyi()` 的功能、精度、性能为唯一验收基准；aclnn 为可选（任务书「任务概述」）。

## 背景介绍

### 算子功能定位

- 一句话定义：给定稀疏向量 `(xVal, xInd)`（非零元个数 `nnz`）与稠密向量 `y`（长度 `N`），执行稀疏向量缩放累加：
  `y[xInd[k]] ← α·xVal[k] + y[xInd[k]]，k ∈ [0, nnz)`（任务书「功能定义」）。
- 典型场景：CG、BiCGStab、GMRES 等稀疏迭代求解器中的残差与搜索方向向量更新；亦可用于稀疏特征嵌入向量的原地增量更新。

### 业界对标

- 对标接口：Netlib Sparse BLAS Level-1 的 `cblas_saxpyi/cblas_daxpyi`（`axpyi`），以及 CUDA `cusparseAxpby`。
- 语义差异点：
  - Netlib `axpyi` 常带 index base 参数（0/1），本算子按任务书采用 0-based 索引（`xInd` 值域 [0, N)）；host tiling 结构中保留 `idxBase` 字段以兼容扩展。
  - `cusparseAxpby` 支持稠密系数向量语义，本算子为纯标量 α，不做向量缩放。
  - 本算子约束 `xInd` 互不重复（重复索引属未定义行为，任务书 §4.5），故无需考虑原子累加次序问题——这是与 scatter_add 类实现最大的语义差异，也是可白嫖的代数量：**写入位置互斥，无需原子/归约，可自由乱序**。

### 工程形态

- 工程模式：aclsparse Host C API + Ascend C Kernel 直调；PyTorch 层经 `torch_extension/cann_ops_sparse` façade 机制暴露 `torch_npu.sparse.aclsparse_axpyi`（与仓内已有 `mm`/`addmm` façade 同一机制，任务书「验收交付件」）。
- 代码落位（多架构并存规则，任务书「PR 申请合入」）：
  - `sparse/axpyi/arch22/`：Atlas A2/A3（dav-2201）。**仓内已有已合入实现**（见下「仓内近亲」），本任务在其基础上保持并按评审意见对齐。
  - `sparse/axpyi/arch35/`：Ascend 950（dav-3510），与 arch22 独立维护，本任务需新写一套 host/kernel/tiling。
  - 编译期 `--soc` 自动选择架构目录，同一时刻只编入当前 SOC 对应源文件；不得在 `axpyi/` 根目录与多个 `arch*/` 下同时放置同名入口文件（符号冲突）。
- 仓内近亲（已合入，可参考实现与复用方式）：

  | 近亲 | 坐标 | 复用方式 |
  |---|---|---|
  | axpyi arch22（直接同语义） | `/workspace/opdev/repos/ops-sparse/sparse/axpyi/arch22/axpyi_host.cpp`、`axpyi_kernel.cpp`、`axpyi_kernel.h`、`axpyi_tiling_data.h` | arch22 侧整体沿用其分核（`AXPYI_MIN_NNZ_PER_CORE=16`）、tile 长度（`AXPYI_TILE_LENGTH=1024`）、Gather 快路径（`AXPYI_GATHER_SPAN_MAX=8000`）与标量写回批处理（`AXPYI_SCALAR_SLOT_BYTES=32`/`AXPYI_SCALAR_BATCH=1024`）框架 |
  | coo2csr（arch35 风格参考） | `/workspace/opdev/repos/ops-sparse/sparse/coo2csr/arch35/coo2csr_host.cpp`、`coo2csr_kernel.cpp`、`coo2csr_tiling_data.h` | arch35 新写文件时的 host 参数校验顺序、tiling 结构体与 kernel 文件骨架范本 |
  | 公共工具 | `/workspace/opdev/repos/ops-sparse/sparse/common/aclsparse_host_utils.h`、`aclsparse_fp16_utils.h` | dtype 检查、日志（`aclsparse_logger_manager`）等 host 公共函数直接调用 |

### 接口规格

- PyTorch 层接口（任务书 §1 逐字对齐）：

  ```python
  def aclsparse_axpyi(
      alpha: float,
      x_val: torch.Tensor,
      x_ind: torch.Tensor,
      y: torch.Tensor,
  ) -> torch.Tensor: ...
  ```

- aclsparse 层入口（`include/cann_ops_sparse.h` 新增 Doxygen 声明）：`aclsparseAxpyi(handle, alpha, xVal, xInd, y, out)`，host 负责把 `RuntimeError/ValueError` 异常透传给 PyTorch 层。
- 参数规格表（固定栏目，逐行）：

  | 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
  |---|---|---|---|---|---|
  | `alpha` | 标量缩放系数 | float 标量 | fp32 数值域 | `alpha=0` 时输出必须与输入 `y` 逐位一致（任务书 §4.6） | 标量 |
  | `x_val` | 稀疏向量非零值 | Tensor | float32 / float16 / bfloat16 | 1D；与 `y` dtype 一致；连续化后下发 | `[nnz]` |
  | `x_ind` | 稀疏向量非零元下标 | Tensor | int32 / int64 | 1D；值域 [0, N) 且互不重复（任务书 §4.5）；越界抛 `RuntimeError/ValueError`（任务书 §4.2） | `[nnz]` |
  | `y` | 目标稠密向量 | Tensor | float32 / float16 / bfloat16 | 1D；与 `x_val` 同 dtype、同 NPU 设备（任务书 §4.1）；非连续自动 `.contiguous()` | `[N]` |
  | `out`（返回值） | 更新后的稠密向量 | Tensor | 同 `y` | 按值返回新张量，不修改调用方传入的 `y`（任务书 §4.7）；dtype/device 与 `y` 一致 | `[N]` |
  | 非法值行为 | 长度不一致（`x_val`/`x_ind` 长度不等）、索引越界、dtype 不一致 | — | — | 抛 `RuntimeError` 或 `ValueError`（任务书 §5 TC-11） | — |

### 数学公式

- 计算公式（与精度判定 golden 同一形态，CPU 参考实现逐元素）：
  `out[i] = y[i] (i ∉ xInd)`；`out[xInd[k]] = α·xVal[k] + y[xInd[k]]，k ∈ [0, nnz)`。
- 内部累加路径：fp32 累加、末端单次舍入（任务书 §3）；`α=0` 直接返回输入 `y` 的拷贝，不走乘加运算，避免 +0/-0 与舍入漂移（任务书 §4.6）。

# 需求分析（required）

## 需求描述

- 用 Ascend C Kernel（arch22 与 arch35 两套独立维护）实现稀疏 axpyi：支持 float32/float16/bfloat16 数据、int32/int64 索引，1D 向量任意 N/nnz（含空输入与非 32B 对齐尾块），fp32 内部累加末端单次舍入，精度满足 mixed_tolerance_standard（fp32 rtol 1e-4/atol 1e-5，任务书 §7），性能达到标杆的 A2/A3 ≥ 0.15 倍、950 ≥ 0.35 倍（任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | `out[xInd[k]] = α·xVal[k] + y[xInd[k]]`。可白嫖：①`xInd` 互不重复（任务书 §4.5）→ 写入互斥，无需原子/去重/归约；②`α=0` 快速路径直接拷贝 `y`（任务书 §4.6）；③输出仅涉及 `nnz` 个元素的读改写 + `y` 的整份拷贝，计算访存比极低，纯带宽问题 |
| 2 | 接口原型 | PyTorch 层 `aclsparse_axpyi(alpha, x_val, x_ind, y) -> Tensor`（任务书 §1 逐字对齐）；aclsparse 层 `aclsparseAxpyi`，façade 机制注册 `TORCH_NPU_SPARSE_FACADE_APIS = {"aclsparse_axpyi": fn}` |
| 3 | 参数规格 | 见「接口规格」参数规格表；`x_val`/`x_ind` 长度必须同为 `nnz`；`y` 长度 `N` |
| 4 | 支持数据类型 | 主力：float32/float16/bfloat16 + int32/int64 索引，纳入性能考核（任务书 §3）；无兼容级 |
| 5 | 目标芯片与 arch 映射 | 双架构：Ascend 950系列 → `sparse/axpyi/arch35/`；Atlas A2/A3系列 → `sparse/axpyi/arch22/`（任务书 §4.4、「PR 申请合入」） |
| 6 | 精度要求 | fp32 rtol≤1e-4、atol≤1e-5；fp16 rtol/atol≤1e-3；bf16 rtol/atol≤5e-3；索引/输出整型逐位一致；fp32 累加末端单次舍入；`α=0` 逐位一致（任务书 §7） |
| 7 | 性能预期 | A2/A3 ≥ 0.15 倍标杆、950 ≥ 0.35 倍标杆；标杆为 NVIDIA RTX 5880 Ada 48GB 实测最优值（任务书 §6 表，如 N=1e7/nnz=5e5/int64/fp32 为 0.0125ms）；须按 dtype 逐列比对 |
| 8 | 代码架构选型 + 可行性（含已排除的死路） | 选型：SparseVec 逐核分块 + Gather 快路径 + 标量慢路径双路（arch22 已验证）。已排除的死路：①**scatter_add 原子路径**——`xInd` 互不重复，原子开销纯浪费；②**整段 y 驻留 UB 的 gather-only 路径**——N 最大 1e7（fp32 40MB），远超单核 UB，不可行，仅限 tile 内跨度 ≤ `AXPYI_GATHER_SPAN_MAX` 时启用；③**两 arch 共用一份 kernel**——违背多架构并存规则，会产生符号冲突 |
| 9 | 评测来源 | 功能/精度：`test_cases/test_aclsparseAxpyi.py`（TC-01~TC-11，任务书 §5）；性能：`test_cases/benchmark_aclsparseAxpyi.py` 的 `SHAPES`，与任务书 §6 标杆表逐行对应 |

# 详细设计（required）

## 算子分析

### 数学公式

- 见「接口规格/数学公式」：`out[xInd[k]] = α·xVal[k] + y[xInd[k]]`，`k ∈ [0, nnz)`；其余 `out[i] = y[i]`。
- golden 生成：CPU 参考实现按上述公式逐元素计算（fp64 中转后按输出 dtype 舍入），与任务书 §7 精度判定同形态。

### 支持数据类型

- 数据：float32（主力，内部 fp32 累加）、float16、bfloat16（计算在 fp32 精度下进行，末端单次舍入，任务书 §3）。
- 索引：int32 / int64；kernel 侧统一升位到 int64 地址计算（int32 输入先做 `Cast`）。

### 支持形状

| 参数 | 形状 | 退化/约束 |
|---|---|---|
| `x_val` | `[nnz]`，1D | `nnz=0`：`out` 为 `y` 拷贝，直接返回，不触发越界（TC-07，任务书 §5） |
| `x_ind` | `[nnz]`，1D | `nnz=1`、`N=1` 均正常（TC-08）；非 32B 对齐尾块正常（TC-02） |
| `y` | `[N]`，1D | `N=0`：返回空张量；`N=1e7` 压力用例（TC-10） |
| 规模上限 | 性能考核覆盖 N≤1e7、nnz≤5e5 | 大规模下核间负载按 nnz 均分 |

## 算子实现

### 实现方案

#### 总体架构与数据流

- kernel 变体划分（沿用 arch22 已合入框架，arch35 对齐该划分）：

  | 变体 | 触发条件 | 职责 |
  |---|---|---|
  | EmptyPath | `nnz==0` 或 `N==0` | 直接返回输入拷贝/空张量，无 kernel 下发 |
  | AlphaZeroPath | `α==0`（host 判定） | 返回 `y` 逐位拷贝（Memcpy），保证 +0/-0 与舍入不漂移 |
  | GatherFastPath | tile 内 `(maxIdx-minIdx+1) ≤ AXPYI_GATHER_SPAN_MAX` | 一次搬入整段 `y`，Gather 取数、向量乘加、GatherScatter 写回 |
  | ScalarSlowPath | 跨度超阈值 | 逐元素标量读改写，`AXPYI_SCALAR_BATCH=1024` 批量攒 32B 槽后统一写回 |

- 数据流（GatherFastPath）：GM(xVal/xInd/y) → CopyIn(DataCopyPad，32B 对齐) → UB(val/idx/yIn/yOut 四缓冲，tile=1024) → Compute(索引 Cast→Gather→Mul α→Add→舍入) → CopyOut(yOut→GM)。fp16/bf16 在 UB 内以 fp32 tile 参与运算。

#### host 侧设计

- **分核策略**：满核原则——按 `nnz` 均分到可用核，每核最少 `AXPYI_MIN_NNZ_PER_CORE=16` 个元素（低于该值减少活跃核数避免启动开销吃掉时间预算；arch22 评审记录：早期取 512 使 1K 规模只开 2 核、慢约 30 倍）；余数并入最后一个核（余块）。`y` 的整份拷贝按带宽均分核数，与稀疏更新流水并行。
- **数据分块和内存优化策略**：tile 长度 `AXPYI_TILE_LENGTH=1024`，idx(4B)+val(4B)+yIn(4B)+yOut(4B) 四缓冲合计约 16 KiB，远小于 arch22 单核 UB（192 KiB），arch35 UB 容量不同但该 tile 亦适用，留足 DataCopyPad 32B 对齐余量；val/idx 双缓冲（double buffer）掩盖搬运。
- **tilingkey 规划策略**：

  | tiling key 位 | 含义 | 取值 |
  |---|---|---|
  | bit0 | 数据 dtype | 0=fp32，1=fp16/bf16（fp32 tile 计算） |
  | bit1 | 索引 dtype | 0=int32，1=int64 |
  | bit2 | 路径 | 0=GatherFast，1=ScalarSlow |

  host 侧按首 tile 探测的索引跨度选定 bit2；key 仅作分支加速，不承载正确性（两路径结果逐位一致）。

- **数据检测（校验顺序，对齐任务书 §4）**：
  1. 同 NPU 设备（§4.1，违反抛 RuntimeError）；
  2. dtype 检查：`x_val` ∈ {fp32,fp16,bf16}，`x_ind` ∈ {int32,int64}，`y` 与 `x_val` 同 dtype（§2 表，违反抛 ValueError）；
  3. 形状检查：`x_val`/`x_ind` 均为 1D 且长度相等，`y` 为 1D（TC-11）；
  4. 索引值域：`x_ind ∈ [0, N)`，越界抛异常（§4.2；host 一次性完成，device 侧不重复检查）；
  5. 非连续输入：自动 `.contiguous()`（§1 表）；
  6. 空输入：`nnz=0`/`N=0` 提前返回（§4.3）。
  - 说明：`x_ind` 重复索引属未定义行为不予支持（§4.5），host 不做去重检查（O(nnz) 排查代价过高，语义上 UB）。

#### kernel 侧设计

- Init 阶段：解析 tiling data（按值传递，无需 device 缓冲区，`axpyi_tiling_data.h` 注释），按 tiling key 分支，置双缓冲队列深度。
- Process 流水（GatherFastPath）：

  ```mermaid
  flowchart LR
    A[CopyIn: xVal/xInd tile + yIn span] --> B[Compute: Cast idx → Gather y → α·x+y → 舍入]
    B --> C[CopyOut: yOut span → GM]
    A2[下一 tile CopyIn] -.double buffer.- B
  ```

  - CopyIn：`DataCopyPad` 搬入 val/idx（非 32B 对齐尾块由 Pad 保证不越界，§4.3）；yIn 按探测跨度整段搬入。
  - Compute：int32 索引升 int64 → `Gather` 取 `y` → `Mul` α（fp32）→ `Add` → 按 out dtype `Cast` 单次舍入。
  - CopyOut：`GatherScatter`/`DataCopyPad` 写回；ScalarSlowPath 攒 `AXPYI_SCALAR_BATCH=1024` 个 32B 独立槽批量写回，`PipeBarrier<PIPE_ALL>` 从每 64 元素一次降到每 tile 一次（arch22 评审意见，见 tiling 头注释）。
- workspace 布局：本算子无跨核归约，不需要 device workspace；tiling data 按值随 kernel 参数传递（`AxpyiTilingData`：nnz/yLen/nnzPerCore/idxBase/reserved）。

#### 性能优化要点（终态）

- 优化项 → 效果（以下为 arch22 已合入实现/评审中的仓内记录，非本任务新测；arch35 上板数据待开发后补）：

  | 优化项 | 效果 |
  |---|---|
  | `AXPYI_MIN_NNZ_PER_CORE` 512→16 | 1K 规模（yLen 100K/nnz 1K）提速约 30 倍（tiling 头注释，arch22 评审记录） |
  | 标量写回攒 32B 槽批量下发 | `PipeBarrier<PIPE_ALL>` 频次由每 64 元素降为每 tile 一次（tiling 头注释） |
  | `α=0` host 快速路径 | 免 kernel 下发，直接满足 §4.6 逐位一致 |

- 未采用的路线及原因：原子 scatter_add（索引互斥，无必要）；y 全量驻留 UB（UB 容量不足，见上）；host 侧重复去重检查（UB 语义 + O(nnz) 代价）。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2（arch22） | ✅ 本任务目标（任务书 §4.4） |
| Atlas A3（arch22） | ✅ 本任务目标 |
| 950PR（arch35） | ✅ 本任务目标 |
| 950DT（arch35） | ✅ 与 950PR 同 arch 目录，随 `--soc` 编译选择 |

## 算子约束限制

- 所有输入必须在同一 NPU 设备，否则抛异常（任务书 §4.1）。
- `x_ind` 值域 [0, N) 且互不重复；重复索引属未定义行为，不予支持（任务书 §4.5）。
- 不支持 `x_ind` 含重复索引的原子化处理；不支持 `y` 多维广播。
- `alpha=0` 时输出与输入 `y` 逐位一致，不做乘加（任务书 §4.6）。
- 对外接口按值返回新张量，不修改调用方传入的 `y`（任务书 §4.7）。
- 仅稀疏向量二元组输入；不支持 csr/coo 矩阵格式。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
|---|---|---|
| 精度-通用 | 满足《生态算子开源精度标准》（mixed_tolerance_standard） | 任务书 §7，标准见 [opbase 链接](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 精度-fp32 | rtol ≤ 1e-4，atol ≤ 1e-5 | 任务书 §7 表 |
| 精度-fp16 | rtol ≤ 1e-3，atol ≤ 1e-3 | 任务书 §7 表 |
| 精度-bf16 | rtol ≤ 5e-3，atol ≤ 5e-3 | 任务书 §7 表 |
| 精度-索引/整型输出 | 与 CPU 标杆逐元素完全一致 | 任务书 §7 表 |
| 精度-累加路径 | fp32 累加末端单次舍入；`α=0` 输出与输入逐位一致 | 任务书 §3、§4.6、§7 |
| 性能 | A2/A3 所有用例 ≥ 0.15 倍标杆；950 ≥ 0.35 倍标杆；标杆为 NVIDIA RTX 5880 Ada 48GB 实测最优值（如 N=1e7/nnz=5e5/int64/fp32：0.0125ms） | 任务书 §6 表及 §6.1 |
| 性能-比对方式 | 按 dtype 逐列比对，不得用 fp32 标杆卡 bf16 结果 | 任务书 §6 |

## 测试概览

- 功能/精度用例：TC-01~TC-11（任务书 §5），其中 bf16（TC-03）、alpha 轴（TC-05）、乱序索引（TC-06）、退化规模（TC-08）、非连续（TC-09）、压力（TC-10）、非法参数（TC-11）为骨架未覆盖、必须补齐项。
- 性能口径：`benchmark_aclsparseAxpyi.py` 的 `SHAPES` 与任务书 §6 表逐行对应；CUDA Event 计时，≥0.25ms 取整循环平均、更小点压进 CUDA Graph 回取纯 GPU 时间，取中位数（标杆口径，任务书 §6.1）。
- 复现入口：`test/axpyi/README.md` 说明测试入口与复现步骤（交付件 4，任务书「验收交付件」）；`test/axpyi/CMakeLists.txt` 使用 `ops_sparse_add_test(axpyi ${OPS_SPARSE})`。

## 兼容性分析

- 新算子无兼容性问题：`include/cann_ops_sparse.h` 为纯新增声明；`README.md`「算子支持情况」表新增一行（A2/A3、950PR/950DT 两列）；`docs/zh/api_list.md`、`docs/en/api_list.md` 新增接口条目。
- arch22 目录已有已合入实现，本任务对其仅做与 arch35 抽公共常量时的宏引用对齐（不改变符号与行为）；arch35 为纯新增目录，编译期由 `--soc` 选择，无符号冲突。
- 波及面验证：双 arch 分别编译（arch22 真机 A2、arch35 模拟器）跑通 TC-01~TC-11 后合入。

# 附录（required 补充）

## 附录 A：host 校验伪码（顺序即实现顺序，对齐任务书 §4）

```python
def aclsparse_axpyi(alpha, x_val, x_ind, y):
    # 1. 设备一致性（任务书 §4.1）
    check_same_npu_device(x_val, x_ind, y)          # 违反 -> RuntimeError
    # 2. dtype（任务书 §2 表）
    if x_val.dtype not in (fp32, fp16, bf16): raise ValueError(...)
    if x_ind.dtype not in (int32, int64):     raise ValueError(...)
    if y.dtype != x_val.dtype:                raise ValueError(...)
    # 3. 形状（TC-11）
    if x_val.dim() != 1 or x_ind.dim() != 1 or y.dim() != 1: raise ValueError(...)
    if x_val.shape[0] != x_ind.shape[0]:      raise ValueError(...)   # 长度不一致
    nnz, N = x_val.shape[0], y.shape[0]
    # 4. 空输入（任务书 §4.3，TC-07/TC-08）：nnz=0 -> out 为 y 的拷贝
    if nnz == 0: return y.clone()
    if N == 0:   return y
    # 5. alpha=0 快速路径（任务书 §4.6）：逐位一致，不走 kernel
    if alpha == 0: return y.clone()
    # 6. 非连续 -> contiguous（任务书 §1 表）
    x_val, x_ind, y = [t.contiguous() for t in (x_val, x_ind, y)]
    # 7. 索引值域检查（任务书 §4.2，host 一次性完成）
    if not (0 <= x_ind.min() and x_ind.max() < N): raise RuntimeError(...)
    # 8. tiling + 下发（不做去重检查：重复索引属 UB，任务书 §4.5）
    launch_axpyi(alpha, x_val, x_ind, y, tiling=calc_tiling(nnz, N))
    return out
```

## 附录 B：tiling data 字段表（沿用 `axpyi_tiling_data.h`）

| 字段 | 类型 | 含义 |
|---|---|---|
| `nnz` | uint64 | 稀疏非零元个数 |
| `yLen` | uint64 | 稠密向量长度（越界防护用） |
| `nnzPerCore` | uint32 | 每核处理的元素数 |
| `idxBase` | int32 | 0 或 1（本算子固定 0） |
| `reserved` | uint32 | 保持 8 字节对齐，避免不同编译器下结构体尺寸差异 |

## 附录 C：风险与未确定项

- arch35（950）侧为全新实现，Gather/GatherScatter 指令在 dav-3510 上的吞吐特性未经实测，`AXPYI_GATHER_SPAN_MAX` 阈值可能需按 arch35 实测重调（arch22 的 8000 仅为起点，读码得来、无上板数据）。
- 950 以模拟器验证（任务书「特别注意事项 1」），模拟器性能与真机可能存在偏差，性能达标结论以上板为准。
- 空输入分支的返回形态（克隆 vs 空张量）以验收用例 TC-07 实际断言为准（`test_aclsparseAxpyi.py::test_empty_nnz`）。
- int64 索引大跨度用例（N=1e7/nnz=5e5/int64）大概率命中 ScalarSlowPath，是性能标杆中最慢一格（0.0125ms@fp32），是 0.15/0.35 倍达标的关键风险点，需上板确认。
