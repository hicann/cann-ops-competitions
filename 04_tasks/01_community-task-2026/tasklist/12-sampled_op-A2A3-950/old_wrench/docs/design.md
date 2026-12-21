# sampled_op 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务 - sampled_op 算子开发。
- 合入目标仓：[ops-gnn](https://gitcode.com/cann/ops-gnn)，设计文档提交目录 `docs/experiment/design/sampled_op/`（需新建），代码合入目录 `csrc/npu/sampled_op/`、`python/ops_gnn/sampled_op.py`、`test/sampled_op/{arch22,arch35}/`（任务书「PR 申请合入」节）。
- 验收流程：在 [cann-competitions 社区任务目录](https://gitcode.com/cann/cann-competitions/tree/master/04_tasks/01_community-task-2026/tasklist) 以 PR 形式提交设计文档，评审通过后合入；详细流程见 [README](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/README.md)。
- 验收口径：以 PyTorch 层 `sampled_op()` 的功能、精度、性能为唯一验收基准；aclnn 为可选（任务书「任务概述」节）。

## 背景介绍

### 算子功能定位

`sampled_op` 融合「按索引采样 + 二元逐元素运算」：给定左特征矩阵 left(M,D)、右特征矩阵 right(N,D)、边源/目标节点索引 row/col（长度 E），输出 out(E,D)，out[e,d] = left[row[e],d] ⊙ right[col[e],d]，⊙ ∈ {+,-,×,÷}。是 GATv2 等图消息构建中避免物化 (E,D) 临时张量的融合算子（任务书「典型场景」）。

### 业界对标

- 对标实现：[pyg-lib 的 sampled_op](https://pyg-lib.readthedocs.io/en/latest/modules/ops.html)，上游 kernel 位于 `pyg_lib/csrc/ops/cpu/sampled_op_kernel.cpp` 与 `pyg_lib/csrc/ops/cuda/sampled_op_kernel.cu`（任务书「参考资料」节）。
- 语义差异点：pyg-lib 以模板参数区分四种运算；本算子以字符串 `op` 参数在 host 解析为运算码并写入 tiling key；PyTorch 语义下除零产生 `inf`/`nan` 而非报错（任务书 §5 TC-06、§7 div 模式行）。

### 工程形态

- 工程模式：Host C API（pybind 直调）+ Ascend C Kernel 直调，不走 aclnn 两段式（任务书：aclnn 为可选）。
- 代码落位：`csrc/npu/sampled_op/op_host/`、`csrc/npu/sampled_op/op_kernel/{arch22,arch35,common}/`、`python/ops_gnn/sampled_op.py`、`csrc/pybind.cpp` 新增绑定。
- 仓内近亲（已合入，浅克隆仓按接口符号确认存在）：
  - `csrc/npu/binary_elewise/op_host/binary_elewise.cpp`：host「校验 → contiguous → empty_like → ChooseBlocks 满核均分 → 流上下发」骨架，直接仿写；其字符串 `op` → 运算码的 `ResolveOp()` 写法（未知值 `TORCH_CHECK(false, ...)` 报错）对应本算子 `op` 参数解析。
  - `csrc/npu/binary_elewise/op_kernel/arch22/binary_elewise.cpp` + `binary_elewise_tiling.h`：逐元素 kernel CopyIn/Compute/CopyOut 三段流水与 tiling 结构体。
  - `csrc/npu/index_select/`：按 int32/int64 索引从大表取行的 GM 访问模式——本算子 left[row[e]] / right[col[e]] 的采样取行与它同构。
  - `csrc/npu/gather_coo/`：COO 边（row/col 索引对）语义的仓内参照。
  - `csrc/npu/knn/`：任务书交付件节点名的参考算子。

### 接口规格

Python 层签名（与任务书 §1 逐字一致）：

```python
def sampled_op(
    left: torch.Tensor,
    right: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    op: str = "add",
) -> torch.Tensor: ...
```

参数规格固定表（官方栏目；约束来源任务书 §2、§4）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|------|----------|----------|--------------|------|------|
| `left` | 左特征矩阵 | Tensor | float32 / float16 / bfloat16 | NPU tensor；非连续时 host 自动 `.contiguous()` | (M, D) |
| `right` | 右特征矩阵 | Tensor | 与 `left` 一致 | 第二维 D 必须与 left 相同（§4 条 6） | (N, D) |
| `row` | 边源节点索引 | Tensor | int32 / int64 | 长度 = E，值域 [0, M)，越界属非法（§4 条 2/5） | (E,) |
| `col` | 边目标节点索引 | Tensor | 与 `row` 一致 | 长度 = E，值域 [0, N) | (E,) |
| `op` | 运算类型 | Python str | — | 仅 `'add'/'sub'/'mul'/'div'`，其他值抛 `ValueError`（§4 条 7） | 标量 |
| `out`（返回值） | 边消息张量 | Tensor | dtype/device 与 `left` 一致 | 形状 (E, D)；E=0 时返回 (0, D) 空张量 | (E, D) |

非法值行为汇总：设备不一致 → 异常；row/col 长度不等 → 异常（§4 条 5）；D 不一致 → 异常（§4 条 6）；op 非法 → `ValueError`（§4 条 7）；索引越界 → 非法，不得越界访问（§4 条 2）。

### 数学公式

$\text{out}[e,d] = \text{left}[\text{row}[e],d] \odot \text{right}[\text{col}[e],d]$，⊙ ∈ {+,-,×,÷}。与精度判定同一形态：CPU 参考实现按索引配对后逐元素四则运算（任务书 §7「真值生成方式」）；主力级要求 fp32 内部计算、末端单次舍入（任务书 §3）。

# 需求分析（required）

## 需求描述

采用 Ascend C 向量化 Kernel（gather 采样 + 逐元素四则运算，fp32 内部计算）同时适配 Atlas A2/A3（arch22）与 Ascend 950（arch35），支持 float32/float16/bfloat16 × int32/int64 索引 × 四种运算的全组合，精度达到任务书 §7 容差，性能达到 A2/A3 ≥ 0.15 倍标杆、A5 ≥ 0.35 倍标杆（任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|----------|------------|
| 1 | 数学定义与可白嫖的代数量 | out[e,d]=left[row[e],d]⊙right[col[e],d]。可白嫖的代数量：无累加结构，纯 gather+逐元素；每条边 row[e]/col[e] 各读一次、对 D 维整行复用（一次取行、D 路共用），不逐元素重复读索引 |
| 2 | 接口原型 | 任务书 §1 五参签名（`left, right, row, col, op`），Python/Host 层逻辑表（空输入/零边、contiguous、设备与类型检查）逐条落实 |
| 3 | 参数规格 | 见「接口规格」固定表：left(M,D)、right(N,D) 同 dtype 同 D；row/col 长度 E 值域合法；op 四选一；out(E,D) |
| 4 | 支持数据类型 | 主力：数据 float32/float16/bfloat16，索引 int32/int64（任务书 §3）；内部升 fp32 计算、末端单次舍入 |
| 5 | 目标芯片与 arch 映射 | Atlas A2/A3 → `op_kernel/arch22/`；Ascend 950 → `op_kernel/arch35/`；共享 tiling 放 `op_kernel/common/`（任务书 §4 条 4、目录结构） |
| 6 | 精度要求 | fp32 rel≤1e-4/abs≤1e-5；fp16 1e-3；bf16 5e-3；div 分母 0 时两侧同为 inf/nan、比对前统一 nan 语义；整型索引输出逐元素一致（任务书 §7 表） |
| 7 | 性能预期 | A2/A3 ≥ 0.15×标杆、A5 ≥ 0.35×标杆；标杆为 NVIDIA RTX 5880 Ada 48GB 实测（任务书 §6 表，如 200,000×200,000×2,000,000×128 add fp32 = 9.532ms）；按 dtype 逐列比对；注意任务书 §6.1 基线修正说明：mul/sub/div 行按声明的 op 计时 |
| 8 | 代码架构选型 + 可行性（含死路） | 选型：host 满核按边均分 + kernel 内每核「CopyIn 索引块 → 逐边取行 → 逐元素运算 → CopyOut」。死路已排除：(a) host 侧先 gather 出 (E,D) 左/右临时张量再调二元 kernel——两次额外读写 (E,D)，带宽翻三倍，正是本算子要消灭的形态，放弃；(b) 逐边单独下发 kernel——E=2e6 时派发开销灾难，放弃；(c) 索引排序后分段 gather——改变输出顺序需 scatter 回，反而更慢，放弃 |
| 9 | 评测来源 | 功能/精度：`test/sampled_op/{arch22,arch35}/test_sampled_op.py` + `golden.py`；性能：`benchmark_sampled_op.py`，SHAPES 与任务书 §6 表逐行一致 |

# 详细设计（required）

## 算子分析

### 数学公式

见「需求背景-数学公式」。实现要点：div 的除零语义须与 IEEE/PyTorch 一致——x/0 → ±inf、0/0 → nan，kernel 侧使用向量 Div 指令的默认 IEEE 行为，不做显式判零分支（对齐任务书 §5 TC-06、§7「div 模式」行）。

### 支持数据类型

| 级别 | 数据 dtype | 索引 dtype | 路径 | 性能考核 |
|------|-----------|------------|------|----------|
| 主力 | float32 / float16 / bfloat16 | int32 / int64 | Ascend C Kernel（fp32 内部计算，末端单次舍入） | 是（任务书 §3） |

### 支持形状

| 输入 | 形状约束 | 退化行为 |
|------|----------|----------|
| left / right | (M,D) / (N,D)，M,N ≥ 1，D ≥ 1 | D 不一致报异常（§4 条 6） |
| row / col | (E,)，E ≥ 0，长度相等（§4 条 5） | E=0：返回 (0,D) 空张量，host 早退不启动 kernel（§5 TC-07） |
| 退化规模 | E=1 或 D=1 | 正常走 kernel，单核覆盖（§5 TC-08） |
| 尾块 | D 非 32B 对齐（GENERAL_SHAPES 覆盖） | 尾块逐元素搬运补齐（见 kernel 侧设计） |

## 算子实现

### 实现方案

#### 总体架构与数据流

kernel 变体划分表：

| 变体 | 触发条件 | 职责 |
|------|----------|------|
| fp32 × {add,sub,mul,div} | tiling key 组合 | fp32 直读直写 |
| fp16 × {…} | 同上 | 升 fp32 计算，写回前 Cast |
| bf16 × {…} | 同上 | 同 fp16 路径 |
| 索引 int32 / int64 | 独立 key 位 | int64 索引在 UB 内 Cast 为 int32 后参与地址计算（E ≤ 2e6、M,N ≤ 2e5，int32 值域足够；任务书 §6 最大 E=2×10⁶） |

数据流：GM(row 块、col 块) → UB；GM(left 行 / right 行) → UB → Cast(fp32) → Compute（⊙）→ Cast(目标 dtype) → GM(out)。

- 索引流：每核分到连续一段边 [e0,e1)，按 TILE_E 条边 CopyIn，double buffer；行地址 = base + row[e]·D·dtypeSize，地址计算在核内完成。
- 特征行流：每条边两次取行（left 行 D 个元素、right 行 D 个元素），D≤128（任务书 §6 最大 D=128），一次 CopyIn 覆盖整行，行间不连续属随机访存——与 `index_select` 近亲的取行模式一致。
- 输出流：out 行 = e·D·dtypeSize，连续写，带宽友好。

#### host 侧设计

**分核策略**：仿 `binary_elewise.cpp` 的 `ChooseBlocks()`——按边数均分：每核 `kEdgesPerCore = ceil(8192 / D)` 条边（使每核处理量与逐元素算子相当），`blockNum = min(ceil(E/kEdgesPerCore), GetCoreNumAiv())`，余块归末核；E=0 早退。

**数据分块和内存优化策略**：

- UB 预算：每级 TILE_E 条边 × D 个元素；D=128、TILE_E=64 时 left/right 行块各 32KB(fp32)，out 块 32KB，double buffer 后约 128KB，arch22 每核 UB 可容纳。
- 索引块（TILE_E × 4/8B）与特征行块共用流水级；int64 索引块在 UB 内 Cast 为 int32。
- 随机取行不排序不合并（保持输出顺序确定），依赖 L2 对热点节点行的自然缓存。

**tilingkey 规划策略**：

| 分支 | key 取值 | 说明 |
|------|----------|------|
| 数据 dtype | bit[2:0]：0=fp32, 1=fp16, 2=bf16 | 决定 Cast 路径 |
| op | bit[4:3]：0=add, 1=sub, 2=mul, 3=div | 决定 Compute 主体 |
| 索引 dtype | bit[5]：0=int32, 1=int64 | 决定索引 CopyIn 宽度与 Cast |

共 24 个组合，kernel 入口按 `TILING_KEY_IS` 分发（与近亲逐元素 kernel 的 key 分发写法一致）。

**数据检测**（host 校验顺序，对齐任务书 §4 条 1~7）：

1. left/right/row/col 均 defined 且为 NPU tensor（异常）；
2. 四者同设备（§4 条 1）；
3. 数据 dtype 三选一、索引 dtype int32/int64 且 row/col 一致（§2）；
4. `left.dim()==2 && right.dim()==2`、D 相等（§4 条 6）；
5. `row.numel() == col.numel()`（§4 条 5）；
6. op ∈ {add,sub,mul,div}，非法抛 `ValueError`（§4 条 7，仿 `ResolveOp()` 的 TORCH_CHECK 报错）；
7. 非连续输入 `.contiguous()`（§1 表）；
8. E=0 或规模 0 早退（§4 条 3）。

索引值域校验：host 侧不做同步回读（E 最大 2e6，回读代价过高）；越界检测在自测用例层覆盖（§5 TC-11 pytest.raises 侧针对 op 非法/长度不匹配等 host 可判项；设备侧越界值域由 golden 与文档约束声明）。

#### kernel 侧设计

Init 阶段：解析 tiling（eBegin/eEnd、D、M、N、ldLeft/ldRight 连续 stride），分配 UB buffer。

Process 流水（每核）：

```text
Init: CopyIn row/col tile (TILE_E)               ← double buffer
for e in [eBegin, eEnd):                          ← Compute
    l = CopyIn left[row[e], 0..D)   → UB
    r = CopyIn right[col[e], 0..D)  → UB
    c = l ⊙ r            (fp32, 向量 Div/Sub/Mul/Add)
    Cast(c → dtype) → CopyOut GM out[e, 0..D)     ← CopyOut
```

流水组织上以"边"为粒度做三级重叠：第 e 条边的 CopyOut 与第 e+1 条边的 CopyIn 并行（double buffer 的行块与 out 块各双份）。

- 尾块：D 非 32B 对齐时行内 CopyIn/Out 用逐元素通路；E 尾块不足 TILE_E 时按实际条数。
- workspace 布局：无跨核归约、无中间物化，workspace 大小为 0；tiling struct 经 `GET_TILING_DATA` 传入（近亲同款）。

#### 性能优化要点（终态）

以下为设计期优化项与预期机理（**均为读码推导，无上板实测数据**）：

| 优化项 | 预期效果 |
|--------|----------|
| 融合 gather 与运算，不物化 (E,D) 临时张量 | 相比"gather→binary→"省 2 次 (E,D) 读写；对最大规模（E=2e6、D=128、fp32）约省 2×1GB 级流量 |
| 索引块预取 + double buffer | 随机取行延迟被流水掩盖 |
| int64→int32 UB 内 Cast | 索引搬运带宽减半 |
| fp32 内部计算单次舍入 | 一套 Compute 同时满足三档数据 dtype 精度 |

未采用路线：host 侧物化临时张量、逐边下发、排序 gather（见需求拆解 #8）。最大规模标杆点（200,000×200,000×2,000,000×128 add fp32 = 9.532ms）为访存受限负载，实测值须冷读口径（任务书 §6.1）后回填。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|----------------|------|
| Atlas A2/A3 系列（arch22） | ✅（本任务目标，任务书 §4 条 4） |
| Ascend 950 系列（arch35） | ✅（本任务目标，950 用模拟器验证，任务书「特别注意事项」1） |
| 其他芯片版本 | ❌ |

## 算子约束限制

- 仅支持 (M,D)/(N,D) 二维特征 + 1D 索引，不支持广播、不支持标量 op 变体（任务书 §2）。
- 不支持 CPU 输入/多设备混布（§4 条 1）；不支持索引越界（§4 条 2）。
- div 的 inf/nan 为合法输出，不做判零报错（§5 TC-06）。
- 不支持整型数据 dtype（§3 主力级之外无要求）；无 aclnn 接口（可选，不实现）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|----------|------|----------|
| 精度-功能 | TEST_SHAPES 四组规模 × op × dtype，配对正确性（行/列交叉验证） | 任务书 §5 TC-01/TC-04/TC-05 |
| 精度-容差 | fp32 rel≤1e-4/abs≤1e-5；fp16 1e-3；bf16 5e-3；div 分母 0 同为 inf/nan 并统一 nan 语义 | 任务书 §7 表、§5 TC-06 |
| 精度-容差标准名 | 《生态算子开源精度标准》单标杆精度 | [mixed_tolerance_standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 性能 | A2/A3 全用例 ≥ 0.15×标杆；A5 ≥ 0.35×标杆；按 dtype 逐列比对 | 任务书 §6（标杆：NVIDIA RTX 5880 Ada 实测，如 100,000×100,000×1,000,000×64 add fp32 = 2.187ms） |
| 精度基准 | 真值 = CPU 参考实现；NPU 结果经 PyTorch 层 `sampled_op()` 获取 | 任务书 §7「真值生成方式」 |

## 测试概览

- 用例分类：功能/精度（TC-01~05）、边界（TC-06 div 特殊值、TC-07 空输入、TC-08 退化、TC-09 非连续）、压力（TC-10：E=2×10⁶、D=128）、非法参数（TC-11，pytest.raises）；骨架脚本未覆盖的"需补"项全部须交付。
- 性能口径：与 `benchmark_sampled_op.py` SHAPES 逐行一致，冷读口径、按 dtype 分别对比（任务书 §6.1，含基线修正说明）。
- 复现入口：`test/sampled_op/{arch22,arch35}/` 下 golden.py / test_sampled_op.py / benchmark_sampled_op.py，conftest.py 按芯片型号分派架构目录。

## 兼容性分析

- 新算子为独立新增目录 `csrc/npu/sampled_op/`，不修改已有算子头文件与公共头，无兼容性波及。
- `csrc/pybind.cpp` 新增一条绑定、`python/ops_gnn/__init__.py` 新增导出，均为追加式改动。
- `docs/zh/api_reference.md`、`docs/en/api_reference.md` 与 `README.md` 算子表各新增一行（任务书交付件 4）。
- arch22 与 arch35 双套 kernel 均须通过编译与模拟器/上板测试（任务书「特别注意事项」1）。
