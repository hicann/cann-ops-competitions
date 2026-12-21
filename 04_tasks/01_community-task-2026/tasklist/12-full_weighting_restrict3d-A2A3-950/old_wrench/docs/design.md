# full_weighting_restrict3d 算子设计文档

# 需求背景（required）

## 需求来源

- 任务名称/批次：12月社区任务 - full_weighting_restrict3d 算子开发。
- 需求价值：面向中石油 AIFWI（AI 全波形反演）地震波反演项目，围绕地震数据预处理、频谱分析、信号特征提取及小波变换等场景，补齐昇腾侧的核心算子能力（任务书「需求价值」）。
- 任务来源：PyWavelets（Python 开源小波变换库）与 PETSc [`src/dm/impls/da/dainterp.c`](https://github.com/petsc/petsc/blob/main/src/dm/impls/da/dainterp.c) 的三维全加权限制算子。
- 合入目标仓：[cann/oil-gas-ops-prospect](https://gitcode.com/cann/oil-gas-ops-prospect)，算子目录 `ascendc/operators/full_weighting_restrict3d/`，设计文档提交目录 `docs/experiment/design/full_weighting_restrict3d/`。
- 验收口径：PyTorch 层 `full_weighting_restrict3d()` 为准（任务书「任务概述」）。

## 背景介绍

### 算子功能定位

- 一句话定义：三维多重网格（Multigrid）限制算子——用 3³=27 点全加权模板将细网格 `fine[B,2D,2H,2W]` 沿三个空间轴各缩小 2 倍，得到粗网格 `coarse[B,D,H,W]`，周期边界（任务书「功能定义」）。
- 数学公式（粗网格中心对应细网格偶数索引，ω₋₁=1, ω₀=2, ω₁=1）：

  $$C_{b,d,h,w}=\frac1{64}\sum_{\alpha,\beta,\gamma=-1}^{1}\omega_\alpha\omega_\beta\omega_\gamma\,F_{b,(2d+\alpha)\bmod 2D,(2h+\beta)\bmod 2H,(2w+\gamma)\bmod 2W}$$

- 典型场景：AIFWI 多重网格 V-cycle 中的粗细网格信息传递，将细网格残差限制到粗网格。

### 业界对标

- 对标实现：PETSc `dainterp.c` 的 full weighting restriction；PyWavelets 生态中的多分辨率网格工具。
- 语义差异点：
  - 权重和恒为 `(1+2+1)³/64 = 1`（任务书 §7 补充检查），故常量场限制后保持不变（常量保持性）。
  - 边界为**周期回绕**（`(2d+α) mod 2D`），而非零填充或截断——与常规 3D 池化（zero-padding）语义不同。
  - 尺寸为 2 的轴上，`(2d+α) mod 2` 会将 α=±1 两个邻点映射到同一细格点，此时该点权重按出现次数累计（2+2+1+1+…），任务书 §4.2 明确要求按各自权重累计，不可去重。

### 工程形态

- 工程模式：Ascend C 算子 + pybind Python 层封装（`from oil_gas_ops_prospect.full_weighting_restrict3d import full_weighting_restrict3d`），`ascendc/operators/manifest.tsv` 注册算子、`tests/suites.json` 登记测试入口（任务书「PR 申请合入」）。
- 代码落位：
  - `ascendc/operators/full_weighting_restrict3d/op_host/`（参数校验、tiling、下发）
  - `ascendc/operators/full_weighting_restrict3d/op_kernel/`（Ascend C 核函数）
  - `ascendc/pybind/full_weighting_restrict3d.py` + `ascendc/pybind/csrc/full_weighting_restrict3d/bindings.cpp`
  - `tests/ascendc/full_weighting_restrict3d/{golden.py, test_full_weighting_restrict3d.py, benchmark_full_weighting_restrict3d.py}`
  - `docs/experiment/design/full_weighting_restrict3d/full_weighting_restrict3d算子设计文档.md`
- 仓内近亲（oil-gas 仓内**没有**已合入的 seismic/信号处理类算子——现有算子为 complex_mul、conv3d_gelu、custom_gru_v2、fused_bias_softmax、roi_align_rotated、swap_align2nat 等，无网格/小波类。故取仓内结构最接近的实现作工程范本，并与跨仓同类实现对照，在此说明）：

  | 近亲 | 坐标 | 复用方式 |
  |---|---|---|
  | conv3d_gelu（3D 张量分块 + tiling key 范本） | `/workspace/opdev/repos/oil-gas-ops-prospect/ascendc/operators/conv3d_gelu/op_host/conv3d_gelu.cpp`、`op_kernel/conv3d_gelu.cpp`、`op_kernel/conv3d_gelu_tiling_data.h`、`op_kernel/conv3d_gelu_tiling_key.h`、`op_kernel/conv3d_gelu_vec.h` | 3D ND 布局逐轴分块的 tiling 结构、tiling key 分支、manifest 注册方式 |
  | swap_align2nat（gather 型读写参考） | `/workspace/opdev/repos/oil-gas-ops-prospect/ascendc/operators/swap_align2nat/op_kernel/` | 非规则下标（回绕索引）读取的实现思路 |
  | 跨仓结构参考（按段归约 + fp32 累加） | `/workspace/opdev/repos/ops-gnn/csrc/npu/scatter_std/op_kernel/arch22/scatter_std.cpp` | 分组归约与 fp32 累加的 kernel 组织方式 |

### 接口规格

- PyTorch 层接口（任务书 §1 逐字对齐）：

  ```python
  def full_weighting_restrict3d(fine: torch.Tensor) -> torch.Tensor: ...
  ```

- 参数规格表（固定栏目，逐行）：

  | 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
  |---|---|---|---|---|---|
  | `fine` | 细网格输入 | Tensor | float32（L1，任务书 §3） | B,D,H,W ≥ 1；三空间轴均为偶数（奇数/0 报错，TC-08）；有限且 abs ≤ 1e6；连续 ND 布局、同 NPU（任务书 §2、§4.3） | `[B,2D,2H,2W]` |
  | `coarse`（返回值） | 粗网格输出 | Tensor | float32 | 三轴各二倍粗化 `[B,D,H,W]`；周期边界；独立分配、不修改输入（任务书 §2、§4.3） | `[B,D,H,W]` |
  | 非法值行为 | 不支持的 shape、dtype 或标量属性 | — | — | 发射前明确报错（任务书 §4.4、TC-08） | — |

### 数学公式

- 见「算子功能定位」。golden 形态：CPU float64 显式 27 项求和后转 float32（任务书 §7）；与 kernel 的 fp32 累加路径（27 次乘加）同构。

# 需求分析（required）

## 需求描述

- 用 Ascend C Kernel 实现 3D 全加权限制：仅 float32，输入 `[B,2D,2H,2W]` → 输出 `[B,D,H,W]`，周期边界、27 点加权、权重和为 1，精度按 CPU float64 golden 逐元素 abs ≤ 2e-5 + 1e-5·Σabs(加权项)（任务书 §7），性能 ≥ 0.3 倍 H100 标杆（任务书 §6）。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 27 点全加权、权重和恒为 1。可白嫖：①可分离性——27 项模板 = 三轴 [1,2,1] 加权的分离形式，可按轴三遍 3 点加权，计算量从 27 次乘加/点降到约 9 次加 + 3 次缩放；②常量保持性直接成为自测用例（TC-02）；③输出点间无依赖，完全并行 |
| 2 | 接口原型 | `full_weighting_restrict3d(fine) -> Tensor`，单参数、无标量属性 |
| 3 | 参数规格 | 见「接口规格」参数规格表；仅 4D 输入 |
| 4 | 支持数据类型 | L1：float32，唯一 dtype，参与功能与 NPU 性能验收（任务书 §3） |
| 5 | 目标芯片与 arch 映射 | 任务书标注「Ascend 910系列」（§核心开发要求）；按 910 单一架构开发，不建 arch22/arch35 双目录；若任务书刷新为双架构，再按 arch 子目录规则扩展 |
| 6 | 精度要求 | CPU float64 显式 27 项求和后转 float32；每元素 abs 误差 ≤ 2e-5 + 1e-5·Σabs(加权项)（任务书 §7）；补充检查：常量保持、输出在 27 点最小/最大值之间、权重和为 1、周期平移两个细格点对应一个粗格点 |
| 7 | 性能预期 | 所有用例 ≥ 0.3 倍标杆；标杆为 NVIDIA H100 80GB 上自编 PyTorch 参考实现 CUDA Event 中位数（任务书 §6 表，最大点 [1,100,100,100] 为 1343.776 μs；该表含大量固定开销，对 NPU 是有利口径） |
| 8 | 代码架构选型 + 可行性（含已排除的死路） | 选型：Direct27（每粗格点 27 次直接加权）与 Separable3Pass（分离三遍）两档按规模选路。已排除的死路：①**avg_pool3d/Conv3D 等价拼接**——周期回绕边界与偶数映射无法用标准池化表达，边界语义错；②**整卷进 UB**——最大点 [1,200,200,200] 约 32 MB 超单核 UB，必须按块；③**标量 mod 逐点取数**——GM 乱序小读粒度过碎，回绕应在条带/UB 层面解决 |
| 9 | 评测来源 | 功能/精度：TC-01~TC-08（任务书 §5 表）；性能：任务书 §6 表 20 个测试点 |

# 详细设计（required）

## 算子分析

### 数学公式

- 直接式：`C[b,d,h,w] = (1/64)·Σ ωαωβωγ·F[b, mod(2d+α,2D), mod(2h+β,2H), mod(2w+γ,2W)]`，ω = [1,2,1]（α=-1,0,1）。
- 分离式（实现用）：先沿 w 轴算 `G1[b,2d,2h,w] = (F[w-1] + 2F[w] + F[w+1])/4`（回绕），再沿 h 轴得 `G2[b,2d,h,w]`，最后沿 d 轴得 `C`。三遍后与直接式逐项等价（乘加可重排；float64 golden 下差异远小于容差）。

### 支持数据类型

- float32 唯一（L1，任务书 §3）；内部累加用 fp32（与 golden 的 float64 27 项求和相比，27 项和的 fp32 累加相对舍入约 1e-7 量级，远小于容差预算 2e-5+1e-5·Σabs；读码估计，未上板）。

### 支持形状

| 参数 | 形状 | 退化/约束 |
|---|---|---|
| `fine` | `[B,2D,2H,2W]` | 最小 `[1,2,2,2]`（TC-01：尺寸为 2 的轴上重复映射邻点按各自权重累计，任务书 §4.2） |
| `coarse` | `[B,D,H,W]` | 非立方轴独立处理（TC-05 `[2,6,10,14]`） |
| 非法 | 任一空间轴（2D/2H/2W）为奇数或 0 | 发射前报错（TC-08） |

## 算子实现

### 实现方案

#### 总体架构与数据流

- kernel 变体划分：

  | 变体 | 触发条件 | 职责 |
  |---|---|---|
  | Direct27 | 小网格（粗格总数 ≤ 阈值，如 B·D·H·W ≤ 4096） | 每粗格点直接 27 次回绕读+加权，无中间张量 |
  | Separable3Pass | 较大网格 | 三遍分离降维：w→h→d，中间张量走 workspace（GM） |

- 数据流（Direct27 为主路径）：GM(fine) → CopyIn（以粗格行条带为单位搬入细格数据）→ UB 内列副本回绕 → 27 项加权累加（fp32）→ ×1/64 → CopyOut(coarse)。

#### host 侧设计

- **分核策略**：满核原则——把粗网格按 `b×d` 行切给各核（每核处理若干 `(b,d)` 平面内整行 `h×w`），保证每核有连续的细网格读窗口；`B·D` 不足以填满核数时降维到按块切。余块（H/W 非 tile 倍数、尾块）由 DataCopyPad 处理。
- **数据分块和内存优化策略**：
  - Direct27：每粗格行读细格 `[2, 2, W+2]` 条带（含 w 向左右各 1 回绕列）；条带一次搬入、回绕在 UB 内做列副本（避免 GM 乱序读）。
  - Separable3Pass：workspace 持中间体 `[B,2D,2H,W]`（约输入 1/2）与 `[B,2D,H,W]`（1/4），两遍间按块流水，double buffer 掩盖。
- **tilingkey 规划策略**：

  | tiling key | 含义 | 取值 |
  |---|---|---|
  | bit0 | 路径 | 0=Direct27，1=Separable3Pass |
  | bit1 | 小轴退化 | 0=正常回绕，1=某轴长度为 2（重复映射特殊展开，TC-01） |

- **数据检测（校验顺序，对齐任务书 §4）**：
  1. dtype/形状：`fine` 必须为 float32、4D（违反报错，任务书 §4.4）；
  2. 空间轴偶数：2D/2H/2W 均为偶数且 ≥ 2（奇数/0 发射前拒绝，TC-08）；
  3. 数值范围：abs ≤ 1e6 为输入数据约定（任务书 §2），kernel 不做逐元素检查，golden 侧校验；
  4. 连续性与设备：连续 ND 布局、同 NPU；非连续自动 `.contiguous()`；输入只读、输出独立分配（任务书 §4.3）。

#### kernel 侧设计

- Init：解析 tiling data（粗格各维、每核起始块、路径标志），置双缓冲。
- Process（Direct27，CopyIn/Compute/CopyOut 流水）：

  ```mermaid
  flowchart LR
    A[CopyIn: 细格条带 +2 回绕列] --> B[Compute: UB 列副本回绕 → 27 点加权 fp32 累加 → ×1/64]
    B --> C[CopyOut: coarse 行]
    A2[下一行条带] -.double buffer.- B
  ```

  - 回绕实现：条带 CopyIn 后，UB 内把 `w=0` 与 `w=W-1` 列各复制一份贴到对侧（向量化 UB 内搬运，不打 GM），得逻辑周期延拓；d/h 轴的 mod 在索引侧以 `(2d±1+2D) mod 2D` 预计算，仍是整行 CopyIn。
  - Compute：ω=[1,2,1] 三轴展开，向量 Add/Mul 实现 `F(a)+2F(b)+F(c)`；27 项融合为 9 次向量加 + 缩放（×4 与 ×1/64 合并为常数乘）。
  - Separable3Pass：三遍之间由 host 串接下发（或单 kernel 三阶段 + 栅栏，按 manifest 内同类算子惯用法）。
- workspace 布局（Separable3Pass）：

  | 偏移 | 内容 | 大小 |
  |---|---|---|
  | 0 | 中间体 G1 `[B,2D,2H,W]` fp32 | B·2D·2H·W·4 B |
  | G1 末尾 | 中间体 G2 `[B,2D,H,W]` fp32 | B·2D·H·W·4 B |

#### 性能优化要点（终态）

- 优化项 → 效果（**均无 NPU 实测数据**，为读码/标杆口径推导；上板后补）：

  | 优化项 | 预期效果 |
  |---|---|
  | 分离两遍替代直接 27 项 | 乘加次数 27→约 11/输出点（读码推导），访存不变时算力裕度更大 |
  | UB 内列副本实现回绕 | 消除 GM 乱序读，读侧全部连续行拷贝 |
  | H100 标杆含大量固定开销（小点 ~1317 μs） | 小规模点差距主因是 launch 开销，0.3 倍线易达成；大点 [1,100,100,100] 需实测确认（未测） |

- 未采用的路线及原因：Conv3D/avg_pool3d 拼接（周期边界语义不可表达）；每粗格点独立 GM gather 27 次（乱序小读粒度过碎）。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Ascend 910 系列 | ✅ 本任务目标（任务书「核心开发要求」标注 Ascend 910系列） |

- 说明：任务书单列 910 口径；沿用仓内单目录算子结构；若后续任务书刷新为双架构，再按 op_kernel 下 arch 子目录规则扩展。

## 算子约束限制

- 细网格三空间轴必须为偶数长度，周期边界（任务书 §4.1）；奇数/0 直接报错。
- 尺寸为 2 的轴上重复映射邻点按各自权重累计，不做去重（任务书 §4.2）。
- 输入连续 ND 布局且位于同一 NPU；不修改输入、输出独立分配（任务书 §4.3）。
- 仅 float32；不支持 bf16/fp16、不支持批内变长多网格、不支持非周期边界。
- 输入值域约定有限且 abs ≤ 1e6（任务书 §2）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
|---|---|---|
| 精度-通用 | 满足《生态算子开源精度标准》（mixed_tolerance_standard） | 任务书 §7，标准见 [opbase 链接](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 精度-float32 | CPU float64 显式 27 项求和后转 float32；每元素 abs ≤ 2e-5 + 1e-5·Σabs(加权项) | 任务书 §7 表 |
| 精度-补充检查 | 常量保持；输出在 27 点最小/最大值之间；所有权重和为 1；周期平移两个细格点对应一个粗格点 | 任务书 §7 表 |
| 性能 | 所有用例 ≥ 0.3 倍标杆；标杆为 NVIDIA H100 80GB 自编 PyTorch 参考实现 CUDA Event 中位数（预热 10、测量 30；如 [1,100,100,100] 为 1343.776 μs） | 任务书 §6 表 |

## 测试概览

- 功能/精度用例：TC-01~TC-08（任务书 §5 表）：最小网格/常量保持/内部冲激/角点冲激（周期跨界）/非立方/较大网格/符号混合（加权抵消）/非法轴。
- 性能口径：任务书 §6 表 20 个测试点；CUDA Event 完整调用耗时中位数（预热 10 次、测量 30 次），验收取最优实现。
- 复现入口：`tests/ascendc/full_weighting_restrict3d/golden.py`（float64 参考实现）、`test_full_weighting_restrict3d.py`、`benchmark_full_weighting_restrict3d.py`；在 `tests/suites.json` 登记测试入口（任务书「PR 申请合入」）。

## 兼容性分析

- 新算子纯新增目录 `ascendc/operators/full_weighting_restrict3d/`，`manifest.tsv` 注册一行，pybind 层独立模块文件，无公共头修改，无兼容性问题。
- README 导航同步更新（任务书「PR 申请合入」）；不波及其他算子与产品线。

# 附录（required 补充）

## 附录 A：host 校验伪码（顺序即实现顺序，对齐任务书 §4）

```python
def full_weighting_restrict3d(fine):
    # 1. dtype（任务书 §4.4）
    if fine.dtype != torch.float32: raise ValueError("only fp32")
    # 2. 形状与偶数轴（任务书 §4.1，TC-08 发射前拒绝）
    if fine.dim() != 4: raise ValueError("expect [B,2D,2H,2W]")
    B, D2, H2, W2 = fine.shape
    if any(s % 2 != 0 or s == 0 for s in (D2, H2, W2)):
        raise ValueError("odd/zero spatial axis")
    if B < 1: raise ValueError("B >= 1")
    # 3. 连续性与设备（任务书 §4.3）
    if not fine.is_contiguous(): fine = fine.contiguous()
    check_same_npu_device(fine)
    # 4. tiling + 下发；输出独立分配，不修改输入
    coarse = alloc_empty(B, D2//2, H2//2, W2//2, fp32)
    launch_restrict3d(fine, coarse, tiling=calc_tiling(B, D2//2, H2//2, W2//2))
    return coarse
```

## 附录 B：tiling data 字段表（新建，风格对齐 conv3d_gelu_tiling_data.h）

| 字段 | 类型 | 含义 |
|---|---|---|
| `coarseB`, `coarseD`, `coarseH`, `coarseW` | uint32 | 粗网格各维 |
| `blocksPerCore` | uint32 | 每核处理的 `(b,d)` 行数或粗格块数 |
| `pathFlag` | uint32 | 0=Direct27，1=Separable3Pass |
| `reserved` | uint32 | 8 字节对齐保留 |

## 附录 C：风险与未确定项

- Separable3Pass 的中间体 GM 换手（两次整型量级读写）是否比 Direct27 的连续条带读更快，取决于带宽与算力配比，**未实测**；初版建议先交付 Direct27（正确性等价、实现简单），Separable 作为性能冲刺项。
- 大点 [1,100,100,100]（细格 200³）H100 标杆 1343.776 μs；NPU 侧 0.3 倍线对应约 448 μs 等效耗时，能否达成需上板数据。
- 尺寸为 2 的轴的权重展开（TC-01）建议先以逐点 golden 对拍单元用例锁死，再进入向量化优化，避免 UB 分拣边界错误。

## 附录 D：golden 参考实现（float64，与任务书 §7 同形态）

```python
def golden(fine: torch.Tensor) -> torch.Tensor:     # fine: [B,2D,2H,2W] float32
    f = fine.double()
    B, D2, H2, W2 = f.shape
    D, H, W = D2 // 2, H2 // 2, W2 // 2
    w = torch.tensor([1.0, 2.0, 1.0])                # omega[-1], omega[0], omega[1]
    out = torch.zeros(B, D, H, W, dtype=torch.float64)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                dd = (torch.arange(D) * 2 + a) % D2  # 周期回绕
                hh = (torch.arange(H) * 2 + b) % H2
                ww = (torch.arange(W) * 2 + c) % W2
                out += (w[a + 1] * w[b + 1] * w[c + 1]) * f[:, dd[:, None, None], hh[None, :, None], ww[None, None, :]]
    return (out / 64.0).float()
```

## 附录 E：验收用例与设计点对照

| 编号 | 场景 | 设计落点 |
|---|---|---|
| TC-01 | [1,2,2,2] 重复映射 | tiling key bit1；权重按出现次数累计（任务书 §4.2） |
| TC-02 | 常量 [2,16,16,16] | 权重和为 1 → 常量保持（§7 补充检查） |
| TC-03/04 | 冲激 + 角点 | 周期回绕的 27 点分布与跨界 |
| TC-05 | 非立方 [2,6,10,14] | 三轴独立 mod 与分块 |
| TC-06 | [1,64,64,64]/[1,128,128,128] | Direct27/Separable 选路与尾块 |
| TC-07 | ±棋盘格 | 加权抵消（fp32 累加次序不敏感） |
| TC-08 | 奇数/0 轴 | host 发射前拒绝（附录 A 步骤 2） |
