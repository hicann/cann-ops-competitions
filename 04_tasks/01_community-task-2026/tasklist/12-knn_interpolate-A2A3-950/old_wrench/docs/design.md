# knn_interpolate 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「knn_interpolate 算子开发」。
- 合入目标仓：[cann/ops-gnn](https://gitcode.com/cann/ops-gnn)，文档提交目录 `docs/experiment/design/knn_interpolate/`（需新建），测试目录按 `test/knn_interpolate/arch35/` 与 `test/knn_interpolate/arch22/` 组织（任务书「PR 申请合入」节）。
- 验收流程引用：cann-competitions `04_tasks/01_community-task-2026`，设计文档模板 [design_template.md](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md)。
- 上游参考：[PyG knn_interpolate](https://pytorch-geometric.readthedocs.io/en/2.5.3/generated/torch_geometric.nn.unpool.knn_interpolate.html) 与 PointNet++ `three_interpolate`。

## 背景介绍

### 算子功能定位

一句话：给定粗粒度点特征与每个目标点的 k 近邻下标及归一化反距离权重，完成点云上采样特征传播（Feature Propagation）中的加权插值。

数学定义（与任务书「任务概述」节公式一致）：

$$\text{out}[b, n, c] = \sum_{j=0}^{k-1} \text{weight}[b, n, j] \cdot \text{features}[b, \text{idx}[b, n, j], c]$$

### 业界对标

- 对标接口：PyTorch Geometric 的 `torch_geometric.nn.unpool.knn_interpolate`（PyTorch 层），内部等价于 PointNet++ `three_interpolate`（gather + 加权求和）。
- 语义差异点：本算子的 k 近邻下标 `idx` 由上游给定（如 `knn()` 已在仓内落地），本算子只做「gather + 反距离加权求和」，不做近邻搜索；`torch_cluster.knn` 因顺带完成 kNN 搜索、口径不同，不参与性能对比（任务书 §6.1 明确说明）。

### 工程形态

- 工程模式：PyTorch 层接口（必选、逐字对齐）+ Ascend C Kernel；aclnn 为可选，不作为验收口径。
- 代码落位（任务书「PR 申请合入」节给出的目录结构）：
  - `csrc/pybind.cpp` 新增 `m.def("knn_interpolate", ...)` 绑定；
  - `csrc/npu/knn_interpolate/op_host/`（参数校验、tiling、任务下发）、`csrc/npu/knn_interpolate/op_kernel/arch22|arch35|common/`；
  - `python/ops_gnn/knn_interpolate.py`（签名与任务书 §1 逐字一致）；
  - `test/knn_interpolate/{arch22,arch35}/` 各含 `golden.py`、功能与性能测试。
- 仓内近亲（已合入、可直接参考的实现）：
  1. `csrc/npu/index_select/`：**首选参考**。`op_kernel/arch22/index_select.cpp` 展示了 AIV 核 chunk 轮询分核、`DataCopyPad` 处理非 32B 对齐尾块、标量 `GetValue` 实现 GM gather 的完整范式，其「host 校验保证索引合法、kernel 不重复检查」的约定直接适用于本算子。
  2. `csrc/npu/knn/`：同族点云算子。`op_host/knn.cpp` 的 TORCH_CHECK 参数校验顺序、`DispatchKernel` 模板分发、流句柄解析可照抄风格；`op_kernel/arch35/knn_kernel.cpp` 展示 arch35 的写法与 fp16 转换技巧。
  3. `csrc/npu/fps/`：同为点云算子，host 侧 tiling 与测试目录组织可参考。
- 复用方式：本算子的 kernel 骨架（CopyIn/Compute/CopyOut）取自 `index_select` 的 arch22 实现；idx/weight 双输入的搬运与 fp32 累加为本算子新增；arch35 侧参考 `knn` 的 arch35 目录新建对应实现。

### 接口规格

函数签名（与任务书 §1 逐字一致）：

```python
from typing import Optional, Tuple
import torch

def knn_interpolate(
    features: torch.Tensor,
    idx: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor: ...
```

参数规格固定表（官方栏目，逐行）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|------|----------|----------|--------------|------|------|
| `features` | 源点特征矩阵 | Tensor（输入） | float32 / float16 / bfloat16 | 连续 ND 布局；非连续输入在 Python 层 `.contiguous()` 后送入；位于与其他输入相同的 NPU 设备 | (B, M, C) |
| `idx` | 每个目标点的 k 近邻下标 | Tensor（输入） | int32 / int64 | 值域 [0, M)；越界为非法输入；与 `weight` 形状完全一致，k∈[1,8] | (B, N, k) |
| `weight` | 归一化插值权重 | Tensor（输入） | 与 `features` 一致 | 与 `idx` 形状完全一致 (B, N, k)；沿 k 维之和为 1 时输出落在近邻特征凸包内 | (B, N, k) |
| `out` | 上采样后的特征 | Tensor（返回值） | 与 `features` 一致 | dtype、device 与 `features` 一致；独立分配，不回写任何输入 | (B, N, C) |

非法值行为（任务书 §1 Python/Host 层逻辑表）：

- 空输入边界：按数学定义返回对应形状的空张量（N=0 或 B=0 时返回 numel=0 张量），不触发内存越界。
- 非连续张量：自动 `.contiguous()` 后再送入底层 Kernel。
- 设备与类型检查：输入不在同一 NPU 设备、或 dtype 不满足约束，抛 `RuntimeError` 或 `ValueError`。

### 数学公式

与精度判定 golden 同一形态：对每个 (b, n, c)，按 k 近邻做加权求和，k 次乘加在 fp32 中累加，末端单次舍入回输入 dtype（任务书 §3、§4.6）。

# 需求分析（required）

## 需求描述

采用 Ascend C Vector（AIV）算子路线实现 `knn_interpolate`：支持 (B,M,C)/(B,N,k) 三维输入，dtype 覆盖 float32/float16/bfloat16（索引 int32/int64），k∈[1,8]，同时适配 arch35 与 arch22；精度满足任务书 §7 分 dtype 容差，性能在 A2/A3 达到标杆的 ≥0.15 倍、Ascend 950 达到 ≥0.35 倍（任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|----------|------------|
| 1 | 数学定义与可白嫖的代数量 | out[b,n,c]=Σ_j w[b,n,j]·features[b,idx[b,n,j],c]；k 维求和顺序固定，无降维代数量可白嫖；但 k≤8 且权重已归一，fp32 累加顺序按 j 升序即可满足 §7 容差 |
| 2 | 接口原型 | `knn_interpolate(features, idx, weight) -> Tensor`，与任务书 §1 逐字一致；Python 层负责 contiguous、设备与 dtype 校验 |
| 3 | 参数规格 | 三输入一输出，见「接口规格」参数规格表；空张量、非对齐 C（如 C=17）、退化规模 B/N/C=1 均须正常执行（§4.3、§5 TC-05/06/07） |
| 4 | 支持数据类型 | 特征 float32/float16/bfloat16，索引 int32/int64（§2、§3）；无兼容级要求 |
| 5 | 目标芯片与 arch 映射 | Ascend 950 系列 → arch35（`op_kernel/arch35/`），Atlas A2/A3 系列 → arch22（`op_kernel/arch22/`），共享 tiling 结构放 `op_kernel/common/`（§4.4、特别注意事项 1） |
| 6 | 精度要求 | fp32：rel≤1e-4 且 abs≤1e-5；fp16：1e-3/1e-3；bf16：5e-3/5e-3；索引/输出整型逐元素一致；权重和为 1 时输出落在凸包内（§7，可溯源） |
| 7 | 性能预期 | A2/A3 ≥0.15 倍标杆、950 ≥0.35 倍标杆（§6）；标杆为 NVIDIA RTX 5880 Ada 48GB 实测最优值（fp32 区间 0.0667ms~5.311ms，见 §6 标杆表）；按 dtype 逐列比对 |
| 8 | 代码架构选型 + 可行性 | AIV-only vector 算子：每核负责若干目标点行，行内对 C 维做向量化加权累加。可行依据：仓内 `csrc/npu/index_select/op_kernel/arch22/index_select.cpp` 已用同型结构（chunk 轮询 + DataCopyPad + 标量 gather）通过合入验证。已排除死路：① SIMT 全核标量遍历（knn arch35 的写法）——本算子是纯访存+短向量 FMA，无搜索树，SIMT 收益为负且 arch22 无 SIMT 路径，不满足双架构要求；② 先 gather 到临时 GM 再整体乘加的两趟方案——多一次全量 GM 往返，标杆在 0.07ms~5ms 量级，两趟方案在 C=256 大测点必然劣化，不做 |
| 9 | 评测来源 | 功能/精度：`test/knn_interpolate/<arch>/golden.py` + `test_knn_interpolate.py`（CPU 参考实现为真值）；性能：`benchmark_knn_interpolate.py`，测试点与任务书 §6 标杆表逐行一致 |

# 详细设计（required）

## 算子分析

### 数学公式

out[b,n,c] = Σ_{j=0}^{k-1} weight[b,n,j] × features[b, idx[b,n,j], c]，其中：

- k∈[1,8]，k=1 时退化为 gather；
- 同一目标点的 k 个近邻允许重复，权重按重复次数叠加（§5 TC-04），公式本身无需去重；
- 中间累加一律 fp32，末端单次舍入到输出 dtype（§4.6）。

### 支持数据类型

| 级别 | 数据/特征 dtype | 索引 dtype | 路径 | 性能考核 |
|------|-----------------|------------|------|----------|
| 主力 | float32, float16, bfloat16 | int32, int64 | Ascend C Kernel（fp32 内部累加） | 是（§3） |

### 支持形状

| 参数 | 形状约束 | 退化处理 |
|------|----------|----------|
| features | (B, M, C)，B,M,C ≥ 0；C 支持 1~256+，含非 32B 对齐（如 C=17） | B=0 或 M=0 或 C=0 → 返回空张量 |
| idx / weight | (B, N, k)，N ≥ 0，k∈[1,8] | N=0 → 空张量；k 由 idx 第三维推断，k>8 报错（§5 TC-10） |
| out | (B, N, C) | 同上 |

quick return：任一规模为 0 时，host 直接返回对应形状空张量，不 launch kernel。

## 算子实现

### 实现方案

#### 总体架构与数据流

kernel 变体划分表：

| 变体 | 触发条件 | 职责 |
|------|----------|------|
| `knn_interpolate_f32/f16/bf16 × i32/i64` | 按 dtype×索引类型编译期生成（共 6 个入口，参照 index_select 的 DEFINE 宏风格） | 通用路径：按目标点行 gather + fp32 累加 |
| 空张量 | host 侧拦截 | 不 launch，直接返回 |

数据流（单核处理一个目标点行的视角）：

```text
GM: features(B,M,C)   GM: idx/weight (B,N,k)
        │  CopyIn(MTE2, idx/weight 块先行)
        ▼
UB: idx/weight 块 (k·TileN 个)
        │ 标量 GetValue 读 idx → 逐行 CopyIn features 对应行片段到 UB
        ▼
UB: features 行片段 (TileC 列) → 向量 FMA(Cast 到 fp32, 乘累加, Cast 回)
        │ CopyOut(MTE3, DataCopyPad 支持非对齐 C)
        ▼
GM: out (B,N,C)
```

- features 的 gather 是「按行随机访问 + 行内连续」，k 次行读都在同一 C 维切片上，行片段用 `DataCopyPad` 搬入，避免 M 为非对齐规模时的越界。
- k 个邻居的累加在 UB 的 fp32 累加器上完成，末端一次 Cast 回输入 dtype，满足「fp32 内部累加、末端单次舍入」（§4.6）。
- 相邻目标点的 idx/weight 行按 TileN 批量搬运（一次拷多个 n），摊薄 MTE2 往返次数；kernel 内不做去重与有序化，重复邻居天然按权重叠加。

#### host 侧设计

- **分核策略**：满核原则。以目标点行（B·N 个行）为切分粒度，均分到 usedBlockNum 个 AIV 核，余数行并入最后一个核（行数 = base + (blockIdx < rem ? 1 : 0)）；行数不足以填满核数时多余核 quick return。C 维较大（如 C=256）时单行工作量足够大，行级切分即可负载均衡；B·N 较小（退化用例）时退化为少核甚至单核，正确性不受影响。
- **数据分块和内存优化策略**：
  - UB 布局：`idx/weight` 缓冲按 k·TileN 分配（TileN=64 为推荐值，兼顾 k=8 时的搬运粒度与 UB 占用）；features 行片段与 fp32 累加器各占 TileC 列；idx/weight 与 features 搬运路径均开 double buffer，MTE2 与向量计算流水。
  - TileC 按 32B 对齐取块（如 fp32 取 8 的倍数列），尾块用 DataCopyPad 收尾，覆盖 C=17 等非对齐用例（§5 TC-05）。
  - int64 索引在 UB 中读取后以标量方式使用，避免冗余的类型转换。
- **tilingkey 规划策略**：tiling key = {dtype(3) × index dtype(2) × C 对齐(2)}，取值表：

| key 位 | 取值 |
|--------|------|
| [2:0] 特征 dtype | 0: fp32, 1: fp16, 2: bf16 |
| [3] 索引 dtype | 0: int32, 1: int64 |
| [4] C 对齐 | 0: C 按 32B 对齐（走对齐快速路径）, 1: 尾块 pad 路径 |

- **数据检测**（host 校验顺序，逐条对齐任务书 §2 参数表与 §4 算子约束）：
  1. 三输入均存在、均为 NPU 张量且 device 一致（§4.1，否则 RuntimeError）；
  2. dtype 校验：features/weight ∈ {fp32, fp16, bf16} 且两者一致，idx ∈ {int32, int64}（§2/§3）；
  3. 维度校验：三者均为 3D，idx.shape == weight.shape，k = idx.size(2) ∈ [1,8]（§4.5，违反 ValueError）；
  4. 非连续输入转 contiguous（§1）；
  5. 规模校验：B/M/N 非负；空规模直接 quick return；
  6. 索引值域 [0, M)：数据在 device 上，host 不做逐点检查，采用与近亲 `index_select` 相同的约定——host 层不重复校验、kernel 做裸读（见近亲实现注释）；越界检测由 §5 TC-10 的 `pytest.raises` 用例在 PyTorch 层覆盖。

#### kernel 侧设计

Init/Process 两阶段，CopyIn/Compute/CopyOut 三级流水（mermaid 流程图）：

```mermaid
flowchart TD
    A[Init: 解析 tiling, 分配 UB buffer, double buffer 初始化] --> B[Process: for chunk in myRows step TileN]
    B --> C[CopyIn: DataCopyPad 搬 idx/weight 块]
    C --> D[Compute: 对每个 n∈chunk, 读 idx 得 src 行号; 逐邻居 CopyIn features 行片段, fp32 乘累加]
    D --> E[CopyOut: Cast 回 dtype, DataCopyPad 写 out 行片段]
    E --> F{还有 chunk?}
    F -- 是 --> C
    F -- 否 --> G[结束]
```

- arch22 分支：AIV-only（`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`），索引读用 MTE2→标量同步（参照 `index_select.cpp` 的 `Sync<HardEvent::MTE2_S>()` 范式）。
- arch35 分支：同一套 vector 写法，按 arch35 平台的 UB/L1 容量调整 TileN/TileC 常量（常量放 `op_kernel/common/`），不引入 SIMT。
- workspace 布局：本算子无需跨核归约与临时大缓冲，workspace 为 0 字节占位（tiling 结构体经 kernel 参数传入），不使用 GM workspace。

#### 性能优化要点（终态）

| 优化项 | 预期效果 | 依据 |
|--------|----------|------|
| idx/weight 批量搬运（TileN 行一次拷入） | 减少 MTE2 往返，k=3/4 时收益最大 | 读码推导，未实测 |
| features gather 按 C 维对齐切片 + double buffer | 访存与 FMA 重叠，掩盖行随机访问延迟 | 读码推导，未实测 |
| fp32 累加器末端单次舍入 | 同时满足 §4.6 与 §7 容差，避免逐次舍入误差 | 算法性质 |
| 未采用：SIMT 全核标量方案 | 排除原因：无搜索型计算，且 arch22 无 SIMT 路径，无法满足双架构适配 | 本设计分析 |
| 未采用：两趟 gather+GEMM 式方案 | 排除原因：多一次全量 GM 往返，与标杆差距无把握 | 本设计分析 |

> 注：本节均为读码与算法推导得到的推荐方案，未含任何 NPU 实测数字；性能数字只引用任务书 §6 标杆表（NVIDIA RTX 5880 实测）。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|----------------|------|
| Atlas A2（arch22） | ✔（本任务目标，§4.4） |
| Atlas A3（arch22） | ✔（本任务目标，§4.4） |
| Ascend 950 系列（arch35，含 950PR） | ✔（本任务目标，§4.4） |

## 算子约束限制

按任务书 §4 逐条：

1. 所有输入 Tensor 必须在同一 NPU 设备上，否则抛异常。
2. 索引张量值域必须合法，越界访问目标维度属于非法输入（用例层拦截，kernel 不做防御式检查）。
3. 支持空张量与非 32B 对齐尾块的正常执行。
4. 同时兼容 arch22 与 arch35。
5. `idx` 与 `weight` 形状必须完全一致 (B,N,k)，k∈[1,8]。
6. 累加必须在 fp32 中进行，输出再舍回输入 dtype。
7. 不支持：非 float32/float16/bfloat16 的特征 dtype、k>8、广播形状；输出不支持原地写回输入。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
|----------|------------------------|----------|
| 精度标准 | fp32：相对误差 ≤1e-4 且绝对误差 ≤1e-5；fp16：≤1e-3/1e-3；bf16：≤5e-3/5e-3；索引/整型输出逐元素一致；权重和为 1 时输出在近邻特征凸包内；容差遵循《生态算子开源精度标准》（mixed_tolerance_standard，[链接](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)） | 任务书 §7 |
| 性能标准 | A2/A3：全用例 ≥0.15 倍标杆性能；950：全用例 ≥0.35 倍标杆性能；标杆为 NVIDIA RTX 5880 Ada 48GB 实测最优值（如 B=32,M=4096,N=16384,C=128,k=3 fp32 标杆 5.311ms），按 dtype 逐列比对 | 任务书 §6 |

## 测试概览

- 用例分类：TC-01~TC-10 共 10 类（§5 表），其中 bf16、k=1/8、重复邻居、非对齐 C、空输入、退化规模、非连续、大规模压力、非法参数为骨架脚本未覆盖、须交付时补齐的条目。
- 性能口径：计时取中位数，冷读口径（图内轮转挤出 L2，§6.1）；测试点与 §6 标杆表逐行一致。
- 复现入口：`test/knn_interpolate/<arch>/` 下按 README 步骤执行 `test_knn_interpolate.py` 与 `benchmark_knn_interpolate.py`。

## 兼容性分析

- 新算子，无下游依赖，无兼容性问题；`csrc/pybind.cpp` 新增绑定、`python/ops_gnn/__init__.py` 新增导出、`docs/{zh,en}/api_reference.md` 与 `README.md` 算子表新增条目，均为追加式改动，不影响已有算子（knn、fps、index_select 等）的编译与行为。
- arch35/arch22 两套实现共享 `common/` 下的 tiling 结构，任一架构的修改需另一架构回归跑 TC-01~TC-10 自测确认。
