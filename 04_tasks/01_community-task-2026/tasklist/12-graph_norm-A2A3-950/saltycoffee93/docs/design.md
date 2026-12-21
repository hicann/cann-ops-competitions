# graph_norm 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12月社区任务 - graph_norm 算子开发。
- 任务概述：参考 [PyG GraphNorm](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.norm.GraphNorm.html)（ICML 2021），在昇腾 NPU 上实现融合算子 `graph_norm()`：以批次图指针 `ptr` 组织连续切片归约，并完成仿射归一化（任务书「任务概述」）。
- 合入目标仓：[cann/ops-gnn](https://gitcode.com/cann/ops-gnn)，算子目录 `csrc/npu/graph_norm/`，设计文档提交目录 `docs/experiment/design/graph_norm/`（需新建）。
- 验收流程：在 [cann-competitions 任务目录](https://gitcode.com/cann/cann-competitions/tree/master/04_tasks/01_community-task-2026/tasklist) 以 PR 形式提交；验收口径：PyTorch 层 `graph_norm()` 的功能、精度、性能为唯一验收基准，aclnn 可选（任务书「任务概述」）。

## 背景介绍

### 算子功能定位

- 一句话定义：对批拼接的节点特征矩阵 `X ∈ R^{N×D}`，按 CSR 指针 `ptr`（长度 B+1）切出每张图的连续节点子集 `V_b = [ptr[b], ptr[b+1])`，在图内统计均值/方差并做仿射归一化（任务书「功能定义」）。
- 数学公式：
  - `μ_b = (1/N_b)·Σ_{i∈V_b} x_i`
  - `x̃_i = x_i − α ⊙ μ_b`（α 为 `mean_scale`，逐特征维）
  - `σ_b² = (1/N_b)·Σ_{i∈V_b} x̃_i²`
  - `y_i = γ ⊙ x̃_i / sqrt(σ_b² + ε) + β`
- 典型场景：分子图分类、图级回归与批量 GNN 训练中的特征归一化；相比多算子拼接，可消除中间特征张量的额外读写（任务书「典型场景」）。

### 业界对标

- 对标接口：PyG `torch_geometric.nn.norm.GraphNorm`（[文档](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.norm.GraphNorm.html)）。
- 语义差异点：
  - 与 BatchNorm 差异：统计量按图（连续切片）而非整批；均值不被完全移除，保留 `α ⊙ μ_b`（GraphNorm 的可学习均值保留系数）。
  - 与 InstanceNorm 差异：方差是对 `x − α·μ_b` 的再统计，两段归约必须串行（先 μ 后 σ²）——这是融合 kernel 的核心价值。
  - PyG 上游是「统计 → 归一化」两段算子拼接；本算子为单 kernel 融合，中间量不落 GM。

### 工程形态

- 工程模式：PyTorch 扩展（pybind 绑定 + Ascend C kernel），`csrc/pybind.cpp` 新增 `m.def("graph_norm", ...)`；Python 层 `python/ops_gnn/graph_norm.py` 签名与任务书 §1 逐字一致。
- 代码落位（任务书「PR 申请合入」）：
  - `csrc/npu/graph_norm/op_host/`（参数校验、tiling 计算、任务下发）
  - `csrc/npu/graph_norm/op_kernel/arch22/`（Atlas A2/A3）、`arch35/`（Ascend 950）、`common/`（两架构共享 tiling 结构与常量）
  - `python/ops_gnn/{__init__.py, graph_norm.py}`
  - `test/graph_norm/{arch22,arch35}/{golden.py, test_graph_norm.py, benchmark_graph_norm.py}`
- 仓内近亲（已合入）：

  | 近亲 | 坐标 | 复用方式 |
  |---|---|---|
  | scatter_std（按段统计 std，直接同构） | `/workspace/opdev/repos/ops-gnn/csrc/npu/scatter_std/op_host/scatter_std.cpp`、`op_kernel/common/scatter_std_kernel.h`、`op_kernel/arch22/scatter_std.cpp`、`op_kernel/arch35/scatter_std.cpp`、`common/grouped_std_shared.h` | 分组（按 ptr 切片）均值/方差归约的分核与 fp32 累加框架直接复用；arch22/arch35 双目录组织方式照搬 |
  | segment_csr（CSR 连续切片归约） | `/workspace/opdev/repos/ops-gnn/csrc/npu/segment_csr/op_host/`、`op_kernel/` | ptr 切片寻址与空段（N_b=0）防护写法 |
  | knn（任务书点名的要点参考） | `/workspace/opdev/repos/ops-gnn/csrc/npu/knn/op_host/`、`op_kernel/` | 任务书交付件条款点名「实现要点与调用示例可参考 csrc/npu/knn」，作为算子接入与 README 组织范本 |

### 接口规格

- PyTorch 层接口（任务书 §1 逐字对齐）：

  ```python
  def graph_norm(
      x: torch.Tensor,
      ptr: torch.Tensor,
      weight: torch.Tensor,
      bias: torch.Tensor,
      mean_scale: torch.Tensor,
      eps: float = 1e-5,
  ) -> torch.Tensor: ...
  ```

- 参数规格表（固定栏目，逐行）：

  | 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
  |---|---|---|---|---|---|
  | `x` | 批拼接节点特征矩阵 | Tensor | float32 / float16 / bfloat16 | 2D；与 `weight/bias/mean_scale` 同 dtype、同 NPU（任务书 §4.1、§4.6）；非连续自动 `.contiguous()` | `[N, D]` |
  | `ptr` | 图边界 CSR 指针 | Tensor | int32 / int64 | 1D，长度 B+1，单调不减，`ptr[-1] == N`（任务书 §4.5） | `[B+1]` |
  | `weight` | 仿射缩放 γ | Tensor | 同 `x` | 长度 D（任务书 §4.6） | `[D]` |
  | `bias` | 仿射偏置 β | Tensor | 同 `x` | 长度 D（任务书 §4.6） | `[D]` |
  | `mean_scale` | 均值保留系数 α | Tensor | 同 `x` | 长度 D（任务书 §4.6） | `[D]` |
  | `eps` | 方差稳定常数 | float 标量 | — | 默认 1e-5；保证 `σ²+eps ≥ 0`（TC-07） | 标量 |
  | `out`（返回值） | 归一化后特征矩阵 | Tensor | 同 `x` | 形状 `[N, D]`，dtype/device 与 `x` 一致 | `[N, D]` |
  | 非法值行为 | `ptr` 非单调、`ptr[-1] != N`、向量长度 ≠ D、设备/dtype 不一致 | — | — | 抛 `RuntimeError` 或 `ValueError`（任务书 §5 TC-10） | — |

### 数学公式

- 见「算子功能定位」；golden 形态：CPU 参考实现按上述四式逐图计算（fp32 内部累加、末端单次舍入，任务书 §3），与 kernel 实现同构。

# 需求分析（required）

## 需求描述

- 用 Ascend C Kernel（arch22 + arch35 双架构）实现融合 GraphNorm：fp32/fp16/bf16 数据 + int32/int64 ptr，图内统计均值/方差、`σ²+eps` 开方、逐维仿射，精度 fp32 rtol≤1e-4/atol≤1e-5（任务书 §7），性能 A2/A3 ≥ 0.15 倍、950 ≥ 0.35 倍标杆（任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 四式（见上）。注意：σ² 是对 `x̃ = x − α⊙μ` 的再统计，α 逐维导致 `σ²` 不能简单写成 `E[x²] − μ²`，但 `Σx` 与 `Σx̃²` 仍可在两遍结构下复用一次 μ；γ/β/α 为长度 D 向量，整向量驻留 UB 全程复用 |
| 2 | 接口原型 | `graph_norm(x, ptr, weight, bias, mean_scale, eps=1e-5) -> Tensor`（任务书 §1） |
| 3 | 参数规格 | 见「接口规格」参数规格表 |
| 4 | 支持数据类型 | 主力：fp32/fp16/bf16 + int32/int64 ptr，fp32 内部累加末端单次舍入，纳入性能考核（任务书 §3） |
| 5 | 目标芯片与 arch 映射 | 双架构：950 → `op_kernel/arch35/`；A2/A3 → `op_kernel/arch22/`；共享 tiling 结构放 `common/`（任务书「PR 申请合入」） |
| 6 | 精度要求 | fp32 rtol≤1e-4/atol≤1e-5；fp16 1e-3/1e-3；bf16 5e-3/5e-3；常量输入输出退化为 `beta`（任务书 §7） |
| 7 | 性能预期 | A2/A3 ≥ 0.15 倍标杆、950 ≥ 0.35 倍；标杆为 NVIDIA RTX 5880 Ada 48GB 实测最优值、冷读口径（任务书 §6 表及 §6.1，如 B=512/N=65536/D=256/fp32 为 0.9337ms） |
| 8 | 代码架构选型 + 可行性（含已排除的死路） | 选型：**严格两遍（Two-Pass）图内归约 + 逐元素归一化**——Pass1 求 μ_b，Pass2 求 σ²_b，Pass3（融合在 Pass2 尾部）逐行归一化。已排除的死路：①**E[x²] 单遍合并式**——`σ² = E[x²] − 2α⊙μ + α²` 型展开因 catastrophic cancellation 在小方差图上放大误差，与「常量输入退化为 β」的精度要求冲突风险高，仍用两遍使误差可溯源；②**scatter 全量索引路径**——`ptr` 是连续切片，直接按段顺序归约即可；③**每图一核**——B=512 可行但 skewed 分布（单图数万节点）负载不均，需图内二级分块 |
| 9 | 评测来源 | 功能/精度：`test_cases/test_graph_norm.py`（TC-01~TC-10，任务书 §5）；性能：`benchmark_graph_norm.py` 的 `SHAPES` 与任务书 §6 表逐行对应 |

# 详细设计（required）

## 算子分析

### 数学公式

- 见「算子功能定位」。kernel 内严格两遍：Pass1 `μ_b = Σx/N_b`；Pass2 `x̃ = x − α⊙μ_b`，`σ²_b = Σx̃²/N_b`，`y = γ⊙x̃/sqrt(σ²+eps)+β`。
- 空图（`N_b=0`）跳过统计且无元素输出，不除零（TC-06）。

### 支持数据类型

- 数据：fp32/fp16/bf16；归约与 `x̃`/`σ²` 计算一律在 fp32 tile 上进行，末端单次舍入写出（任务书 §3）。
- 索引：int32/int64 的 ptr；host 侧统一定址为 int64。

### 支持形状

| 参数 | 形状 | 退化/约束 |
|---|---|---|
| `x` | `[N, D]` | `N=0` 或 `D=0` 返回同形空张量（任务书 §4.3） |
| `ptr` | `[B+1]` | `B=1` 单图（TC-06）；`N_b` 分布 uniform/skewed（TC-04）；`N_b=0` 空图不除零 |
| `weight/bias/mean_scale` | `[D]` | D 非 32B 对齐尾块正常（TC-02） |
| 规模上限 | 压力用例 B=512、N=65536、D=256（TC-09） | — |

## 算子实现

### 实现方案

#### 总体架构与数据流

- kernel 变体划分：

  | 变体 | 触发条件 | 职责 |
  |---|---|---|
  | PerGraphSmall | `N_b ≤ N_PER_CORE_MAX`（单图适配单核 UB） | 一核一图：Pass1 归约 μ、Pass2 归约 σ² 并归一化 |
  | GraphSplit | 单图 `N_b > N_PER_CORE_MAX`（skewed 分布） | 图内按行分块多核协同：块内局部 Σ/Σ² → 跨核归约（workspace）→ 各核归一化本块 |
  | EmptyGraph | `N_b == 0` | 跳过，无输出元素 |

- 数据流：GM(x) → CopyIn（D 为一个 tile 行，fp16/bf16 先转 fp32 tile）→ Compute（Pass1 累加 Σx；Pass2 归一化）→ CopyOut(y)。`weight/bias/mean_scale`（长度 D）整向量驻留 UB 常量区。

#### host 侧设计

- **分核策略**：满核原则。`ptr` 在 device 侧，host 不可直接读，分核由 kernel 按 `ptr` 动态完成：均匀图一核一图；skewed 大图切成多个行块（每块 ≥ 64 行）分给多核。host 侧仅计算块大小参数与核数，切片边界由 kernel 从 GM 读 `ptr` 后自解析。
- **数据分块和内存优化策略**：行 tile = D 向上对齐到 32B（fp32）；x 行双缓冲；D ≤ 256（性能考核最大）时一行 fp32 tile 为 1 KB，UB 可容纳多行流水 + 三个参数向量 + 统计量缓冲，余量充足。
- **tilingkey 规划策略**：

  | tiling key 位 | 含义 | 取值 |
  |---|---|---|
  | bit0-1 | 数据 dtype | 0=fp32，1=fp16，2=bf16 |
  | bit2 | ptr dtype | 0=int32，1=int64 |
  | bit3 | 变体 | 0=PerGraphSmall，1=GraphSplit |

- **数据检测（校验顺序，对齐任务书 §4）**：
  1. 同 NPU 设备（§4.1）；
  2. dtype：x/weight/bias/mean_scale 同 dtype ∈ {fp32,fp16,bf16}，ptr ∈ {int32,int64}（§2，违反抛 RuntimeError/ValueError）；
  3. 形状：x 为 2D，ptr 1D 长度 B+1，三参数向量长度 == D（§4.6，TC-10）；
  4. ptr 单调不减且 `ptr[-1] == N`（§4.5）——ptr 在 device 侧，**校验由 kernel Pass0（只读 ptr 的轻量任务）完成，失败时置错误码到 workspace，host 下发后检查并抛异常**；
  5. 空输入：N=0/B=0 提前返回（§4.3）。

#### kernel 侧设计

- Init：读 tiling data，按 key 分支；GraphSplit 时在 workspace 上初始化跨核归约缓冲。
- Process（PerGraphSmall）：

  ```mermaid
  flowchart LR
    P0[Pass0: 读 ptr 校验单调性与尾部] --> A[Pass1 CopyIn 图内行 → Σx 归约 → μ_b]
    A --> B[Pass2: Σx̃² 归约 → σ² → y=γ·x̃/sqrt(σ²+ε)+β 逐行]
    B --> C[CopyOut: y 行]
    A2[下一图] -.流水.- A
  ```

  - Pass1：逐行 CopyIn，fp32 累加 Σx 得 μ；Pass2 再遍历累加 `Σ(x−α⊙μ)²` 得 σ²。第二遍从 GM 重读（标杆也是冷读口径，L2 命中率差异公平）。
  - Pass2 尾部：逐行 `y = γ⊙(x−α⊙μ)/sqrt(σ²+eps)+β`；常量图 σ²=0 时输出 `β`（TC-07）。
  - GraphSplit：块内局部 Σ/Σ² 写 workspace → 栅栏 → 主核合成 μ/σ² 回写 workspace → 各核读统计量归一化本块。
- workspace 布局（GraphSplit）：

  | 偏移 | 内容 | 大小 |
  |---|---|---|
  | 0 | 错误码（Pass0 校验结果） | 4 B |
  | 8 | 各块局部 Σx, Σx̃² | 2 × 行块数 × 8 B |
  | … | 合成后的 μ_b, σ²_b | B × 2 × 4 B |

#### 性能优化要点（终态）

- 优化项 → 效果（**全部为读码推导，无 NPU 实测数字**）：

  | 优化项 | 预期效果 |
  |---|---|
  | 融合单 kernel 替代 PyG 多算子拼接 | 消除 μ/σ² 中间张量两次 GM 往返（约 N·D·4B×2 次读写），大点（B=512/N=65536/D=256）下访存量减半量级 |
  | 参数向量 UB 常驻 | γ/β/α 每行复用，不重复加载 |
  | skewed 图内二级分块 | 避免单大图独占单核拖尾（标杆 skewed 点 fp32 0.2422ms 与 uniform 0.0906ms 的差距即拖尾风险来源） |

- 未采用的路线及原因：单遍 E[x²] 合并式（cancellation 精度风险，见需求拆解 #8）；scatter 索引路径（ptr 为连续切片，无必要）。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2（arch22） | ✅ 本任务目标（任务书 §4.4） |
| Atlas A3（arch22） | ✅ 本任务目标 |
| 950PR（arch35） | ✅ 本任务目标 |
| 950DT（arch35） | ✅ 与 950PR 同 arch 目录 |

## 算子约束限制

- 所有输入同 NPU 设备，否则抛异常（任务书 §4.1）。
- `ptr` 长度 B+1、单调不减、`ptr[-1]==N`；合法性由 kernel Pass0 校验（任务书 §4.5）。
- `mean_scale`/`weight`/`bias` 长度必须等于 D 且与 x 同 dtype（任务书 §4.6）。
- 均值/方差按图内统计，跨图不得串扰（任务书 §4.7）。
- 支持空张量与非 32B 对齐尾块（任务书 §4.3）；不支持非 2D 输入、不支持参数向量广播、不支持反向传播（本任务仅前向）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
|---|---|---|
| 精度-通用 | 满足《生态算子开源精度标准》（mixed_tolerance_standard） | 任务书 §7，标准见 [opbase 链接](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 精度-fp32 | rtol ≤ 1e-4，atol ≤ 1e-5 | 任务书 §7 表 |
| 精度-fp16 | rtol ≤ 1e-3，atol ≤ 1e-3 | 任务书 §7 表 |
| 精度-bf16 | rtol ≤ 5e-3，atol ≤ 5e-3 | 任务书 §7 表 |
| 精度-整型 | ptr 等整型与 CPU 标杆逐元素一致，不放宽 | 任务书 §7 表 |
| 精度-常量输入 | 常量图 σ²=0，输出退化为 `beta` | 任务书 §7 表 |
| 性能 | A2/A3 ≥ 0.15 倍标杆；950 ≥ 0.35 倍标杆；标杆为 NVIDIA RTX 5880 Ada 48GB 实测最优值、冷读口径（如 B=512/N=65536/D=256/fp32：0.9337ms） | 任务书 §6 表及 §6.1 |
| 性能-比对方式 | 按 dtype 逐列比对，不得用 fp32 标杆卡 bf16 结果 | 任务书 §6 |

## 测试概览

- 功能/精度用例：TC-01~TC-10（任务书 §5），需补项：bf16（TC-03）、参数广播（TC-05）、单图/空图（TC-06）、方差下限/常量输入（TC-07）、非连续（TC-08）、压力（TC-09）、非法参数（TC-10）。
- 性能口径：`benchmark_graph_norm.py` 的 `SHAPES` 与任务书 §6 表逐行对应；CUDA Event 中位数、≥0.25ms 整循环平均、更小点 CUDA Graph 纯 GPU 时间；**冷读口径**（图内轮转独立输入防 L2 常驻，任务书 §6.1）。
- 复现入口：`test/graph_norm/arch22|arch35/{golden.py, test_graph_norm.py, benchmark_graph_norm.py}`；`conftest.py` 按当前芯片型号分派（950→arch35，A2/A3→arch22）（任务书「PR 申请合入」）。

## 兼容性分析

- 新算子无兼容性问题：`csrc/pybind.cpp` 为纯新增绑定；`docs/zh/api_reference.md` 与 `docs/en/api_reference.md` 新增条目；`README.md`「算子支持情况」表新增一行（含平台列与文档链接）。
- 不修改公共 tiling 工具（`csrc/npu/common/`），仅引用；arch22/arch35 各自独立 kernel 文件，无符号冲突。
- 波及面验证：双 arch 分别跑 TC-01~TC-10 与任务书 §6 全部 8 个测试点后合入。

# 附录（required 补充）

## 附录 A：host 校验伪码（顺序即实现顺序，对齐任务书 §4）

```python
def graph_norm(x, ptr, weight, bias, mean_scale, eps=1e-5):
    # 1. 设备一致性（任务书 §4.1）
    check_same_npu_device(x, ptr, weight, bias, mean_scale)   # 违反 -> RuntimeError
    # 2. dtype（任务书 §2、§4.6）
    if x.dtype not in (fp32, fp16, bf16): raise ValueError(...)
    if weight.dtype != x.dtype or bias.dtype != x.dtype \
       or mean_scale.dtype != x.dtype:          raise ValueError(...)
    if ptr.dtype not in (int32, int64):         raise ValueError(...)
    # 3. 形状（TC-10）
    if x.dim() != 2 or ptr.dim() != 1:          raise ValueError(...)
    D = x.shape[1]
    if weight.shape[0] != D or bias.shape[0] != D \
       or mean_scale.shape[0] != D:             raise ValueError(...)
    if ptr.shape[0] < 1:                        raise ValueError(...)  # B+1 >= 1
    # 4. 空输入（任务书 §4.3）
    if x.shape[0] == 0 or D == 0: return empty_like(x)
    # 5. 非连续 -> contiguous（任务书 §1 表）
    x, ptr = x.contiguous(), ptr.contiguous()
    # 6. tiling + 下发；ptr 单调性/ptr[-1]==N 由 kernel Pass0 校验后回传错误码
    out = launch_graph_norm(x, ptr, weight, bias, mean_scale, eps, tiling=...)
    return out
```

## 附录 B：tiling data 字段表（新建，放 `common/` 双架构共享）

| 字段 | 类型 | 含义 |
|---|---|---|
| `N` | uint64 | 总节点数（= `ptr[-1]`） |
| `D` | uint32 | 特征维 |
| `rowTile` | uint32 | 每行 tile 对齐后的列宽（fp32） |
| `rowsPerCore` | uint32 | GraphSplit 时每块最少行数 |
| `variant` | uint32 | 0=PerGraphSmall，1=GraphSplit |
| `reserved` | uint32 | 8 字节对齐保留 |

## 附录 C：风险与未确定项

- kernel Pass0 校验 `ptr` 的失败回传依赖「host 下发后读 workspace 错误码」，若仓内 host 框架对 device 错误码有现成机制（如 `csr_lookup_host.h`），以仓内机制为准，本设计读码时未逐行确认。
- 两遍遍历中第二遍从 GM 重读 x：在真机冷读口径下与标杆公平，但若验收实际热读，Pass2 读延迟会被低估——按冷读口径自测（任务书 §6.1）。
- fp16/bf16 的 `mean_scale` 参与均值保留，其自身精度影响 σ² 的统计口径；按任务书 §3 统一 fp32 内部计算，末端舍入，预计满足 §7 容差（读码估计，未实测）。
- `N_b` 极大且 D 极大同时出现（超出 TC-09 压力点）时 GraphSplit 的 workspace 量级为 O(N·D) 以外的 O(块数)，安全；但性能未测。
