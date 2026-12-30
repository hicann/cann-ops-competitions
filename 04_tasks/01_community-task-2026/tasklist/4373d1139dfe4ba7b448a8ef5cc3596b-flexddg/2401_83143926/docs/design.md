# 需求背景（required）

## 需求来源

本设计对应 CANN 社区任务 **“11月社区任务-生命科学flexddg ΔΔG 计算加速（24核CPU+950）”**，
任务标识 `4373d1139dfe4ba7b448a8ef5cc3596b`，任务页面：
<https://www.hiascend.com/activities/task-center/details/4373d1139dfe4ba7b448a8ef5cc3596b>。

参考基线：

| 项 | 版本/链接 |
| --- | --- |
| Rosetta | `RosettaCommons/rosetta`，`2026.29` / `80a0635615` |
| Flex ddG 协议 | `Kortemme-Lab/flex_ddG_tutorial`，官方 `ddG-backrub.xml` |
| 评测输入 | BD-623（PDB `7E7Y`，420 残基，50 个抗原侧单突变） |
| 参考输出 | `test_cases/bd623_reference.csv`（48 核 Xeon 8360Y，35 轨迹/突变） |
| 验收脚本 | `test_cases/verify_bd623.py` |

## 背景介绍

Rosetta Flex ddG 是蛋白-蛋白结合界面单点突变 ΔΔG 预测的蒙特卡洛系综协议。
BD-623 的 50 个突变、每突变 35 条轨迹、每条 35,000 步 Backrub/Sidechain 采样，
共 1,750 条轨迹、6,125 万步 MC；48 核开源基线累计约 742.05 CPU·h，
墙钟 55,653.4 s（15.46 h）。任务目标是在 **24 核 CPU + 单卡 Ascend 950PR** 上
做到 ≤ 5,565.3 s（1.55 h，10×），同时保持 `talaris2014` 与官方协议语义不变。

核心红线：

1. 力场必须保持 `talaris2014`（`-corrections::restore_talaris_behavior true`），不得换 REF2015 或删项；
2. 采样/收敛预算不得调低：`nstruct=35`、`trials=35000`、8 Å `cb8`、`max_minimization_iter=5000`、`abs_score_convergence_thresh=1.0`；
3. 不得删减初始最小化、Backrub/Sidechain MC、WT repack、MUT pack、约束最小化、四态打分；
4. 不得对离群轨迹筛选或换种重采；`--seed` 可复现。

# 需求分析（required）

## 需求描述

交付一个端到端入口 `run_flexddg_npu.py`，按任务书 §2.3 的 CLI 接收
`--selected/--pdb-dir/--xml/--out/--summary/--work/--move-chain/--nstruct/--trials/--cpu-cores/--device-id/--seed`，
完成：

- 输入校验（CSV/PDB/XML/参数/负向用例）；
- 24 核轨迹级并行与确定性 seed；
- 官方 `ddG-backrub.xml` + `talaris2014` 协议执行；
- 四态 ΔΔG、7 项分子间能量、ZEMU GAM、22 列 `results.csv`、`run_summary.json`；
- Ascend 950PR 设备校验、自检与可选的 8 Å 邻域 pre-flight kernel；
- 断点续跑与失败重试（同 seed，不换种重采）。

## 需求拆解

| 编号 | 需求 | 设计对应 |
| --- | --- | --- |
| R1 | 官方协议/力场严格等价 | PyRosetta + 官方 XML；不改 mover/力场 |
| R2 | 24 核轨迹并行 | `multiprocessing` 进程池，1 轨迹/worker，`maxtasksperchild=1` |
| R3 | 确定性 seed | `splitmix64(base_seed, mutation_index, traj_index)` + `-constant_seed -jran` |
| R4 | 四态/GAM/22 列 | `ddG_from_db3` + `summarize_mutation`；与官方 `flexddg_lib.py` 对拍 |
| R5 | 断点续跑 | 每轨迹 JSON 缓存 + `run_meta.json` 参数校验 |
| R6 | NPU 设备/预检 | `npu_backend.py` + `neighbor_kernel.py`；设备不可用非零退出 |
| R7 | 负向用例 | 31 项单元/CLI/XML/邻域测试 |
| R8 | 性能 10× | **当前未达成**；CPU 路径约 20–23 h，NPU 热路径尚未移植 |

# 详细设计（required）

## 总体架构

```text
run_flexddg_npu.py main()
  ├─ validate_args / load_mutations / validate_mutations_against_pdb / validate_xml
  ├─ pin_cpu_cores（taskset 或 sched_setaffinity，最多 24 核）
  ├─ setup_device（torch_npu / ACL 探测 + vector/dot 自检）
  ├─ preflight_check（8 Å 邻域几何，torch_npu / CPU）
  ├─ write_resfile + 构建 (mutation, trajectory) 任务
  ├─ multiprocessing.Pool(spawn, maxtasksperchild=1)
  │    └─ run_trajectory:
  │         _init_pyrosetta(seed) → _load_pose → build_protocol_xml
  │         → XmlObjects.create_from_string → ParsedProtocol.apply
  │         → ddG_from_db3
  ├─ 每轨迹 JSON 缓存（resume）
  ├─ summarize_mutation（35 条：mean/std/7 项/GAM/residual）
  └─ write_results_csv + write_json
```

当前 **Host/Device 分工**：

- Host（24 核 CPU）：Rosetta C++ 协议执行（Backrub、talaris2014 打分、L-BFGS、MultiCool packing、四态打分）；
- Device（950PR）：设备自检 + 8 Å 邻域 pre-flight；`kernels/ascend_c/neighbor_mask.asc` 是可选参考 kernel；
- **尚未实现**：Backrub/能量/L-BFGS/Packing 的 NPU 移植（见 §5 与设计文档）。

## 协议与数值一致性

- 官方 XML 原样使用，仅替换 6 个 `%%...%%` 占位符与 `ddG.db3`/`struct.db3` 路径；
- `talaris2014` + `-corrections::restore_talaris_behavior true`；
- 关键常量：`nstruct=35`、`trials=35000`、`mc_kt=1.2`、`Neighborhood distance=8.0`、
  `PrimarySequenceNeighborhood lower=1 upper=1`、`max_minimization_iter=5000`、
  `abs_score_convergence_thresh=1.0`、`UseMultiCoolAnnealer states=6`、`chainstomove=A`；
- 四态：`ΔΔG = (E_bound_mut + E_unbound_wt) − (E_bound_wt + E_unbound_mut)`；
- 7 项：`fa_atr, fa_rep, fa_sol, fa_elec, hbond_sc, hbond_bb_sc, hbond_lr_bb`；
- GAM：`gam(x,t) = -exp(a) + 2*exp(a)/(1+exp(-x*exp(b)))`，参数取官方 `flexddg_lib.py`；
- `ddG_residual = ddG_mean − Σ(7 项均值)`，验收要求 `|residual| ≤ 0.01`。

## Host 侧设计

- **输入校验**：CSV 6 列/非空/合法氨基酸；PDB 位点与 `wt_aa` 一致；`move-chain` 存在；XML 力场/占位符/核心 mover；
  `--cpu-cores ≤ 24`、`--nstruct/--trials > 0`、`--device-id ≥ 0`、输出目录可写；
- **调度**：一条轨迹一个任务；`Pool` worker 数 = `min(--cpu-cores, 可用核数)`；`maxtasksperchild=1`；
- **seed**：`splitmix64` 派生，映射到 `[1, 2^31−1]`，每轨迹 `-constant_seed -jran <seed>`；
- **续跑**：`run_meta.json` 校验 seed/nstruct/trials/XML SHA/selected SHA/PDB SHA/move_chain；
  每轨迹 JSON 缓存校验 seed/trials；
- **失败处理**：`--max-retries` 默认 2，同 seed 重试；失败/缺轨迹/残差超限返回非零；
- **输出**：22 列 CSV + summary（必含 `wall_time_s, mutations_completed, cpu_cores_limit, npu_device,
  cann_version, seed, git_commit, command`）。

## NPU 侧设计（当前边界）

- `npu_backend.py`：torch_npu/ACL 探测、device id 范围检查、`torch.npu.set_device`、vector+dot 自检；
  无 NPU 且未 `--allow-cpu-fallback` 时非零退出；
- `neighbor_kernel.py`：以突变位点 neighbor atom（CB，缺 CB 用 CA）为中心，算 8 Å bubble，
  再沿同一链前后各扩 1 残基；A:Y369C 与 Rosetta `neighbor_shell`（18 个残基）对拍一致；
- `kernels/ascend_c/neighbor_mask.asc`：Ascend C SIMT 参考 kernel（dav-3510），独立 demo，
  未接入主流程，需 CANN + asc-devkit 编译；
- **未实现**：`BackrubMover`/`ScoreFunction`/`MinMover`/`PackRotamersMover` 的 NPU 等价实现。
  因此当前 NPU 只承担 O(50) 的 pre-flight，不承担 O(6,125 万) 的热路径。

# 支持硬件

| 硬件 | 约束 |
| --- | --- |
| CPU | 24 核（`taskset -c 0-23` 或 cgroup cpuset） |
| NPU | 单卡 Ascend 950PR（dav-3510），CANN ≥ 9.0.0，匹配驱动/固件，`torch_npu` 或 ACL |
| 内存 | 任务书未规定；本地验证环境 15.5 GB，24 worker 需按实际内存调整 |

# 约束限制

1. 输入 PDB 为全原子蛋白结构；突变位点 `(chain, position, icode, wt_aa)` 必须与 PDB 一致；
2. 正式验收必须 24 核 + 950PR；不得超核/跨机；不得降低采样预算；
3. 当前版本 Rosetta 热路径在 CPU；`--allow-cpu-fallback` 仅用于本地自测，正式验收不得使用；
4. 当前仅完成单突变 A:Y369C 的 35×35,000 本地全量验证，**50 突变全量与 10× 性能目标尚未完成**；
5. 不重新分发 PyRosetta 二进制；PyRosetta 仅限非商业/学术用途。

# 可维可测分析

## 精度标准/性能标准

| 维度 | 标准 | 当前状态 |
| --- | --- | --- |
| 格式/完整性 | 50/50 突变；22 列；35 个有限值；`nstruct_done=35`；`backrub_trials=35000`；`|residual| ≤ 0.01` | 单突变格式通过；50 突变未跑 |
| 大效应组 | 15 个 `|ddG_ref|>1.0`，中位相对误差 < 5% | 未验证 |
| 小效应组 | 35 个 `|ddG_ref|≤1.0`，全部 `σ < 1.0` | A:Y369C `σ=0.108` 通过 |
| 性能 | 50 突变全量 ≤ 5,565.3 s | **未达成**；24 核 CPU 估算 20–23 h |

## 验证计划

1. 单元/负向：`tests/run_tests.sh`（31 项）；
2. 本地 CPU smoke：1 突变 × 2 轨迹 × 50 步；
3. 单突变全量：A:Y369C × 35 轨迹 × 35,000 步（已完成，18 worker，4,443.2 s）；
4. 950PR 全量：`bash run_full.sh ./out_bd623`，再用 `test_cases/verify_bd623.py`；
5. NPU 热路径：按 `kernels/design_npu_offload.md` 从 7 项分子间能量 kernel 开始，逐项与 Rosetta 对拍。

## 当前完成度（必须如实说明）

- 已完成：协议等价 CPU 实现、24 核调度、确定性 seed、断点续跑、输入校验、四态/GAM 聚合、
  31 项测试、单突变全量验证、性能剖析、NPU 设备自检与 8 Å 邻域 pre-flight；
- 未完成：50 突变全量精度、950PR 实机 NPU 热路径、10× 性能；
- 本文提交的是**设计文档 PR**，不代表性能验收已通过；正式验收前需补齐 950PR 全量结果并更新报告。

# 附录

- 代码仓：<https://github.com/lychee-garden/rosetta-flexddg-ascend>（私有，`main`）
- 当前代码 commit：`57ee4bce26bd08e70e9ab2b8fb59995341cc8516`
- 设计/性能/自测文档：`docs/design.md`、`docs/profiling.md`、`docs/self_test_report.md`
- 交付件：`task_submission/`（5 个文件）、`task_submission.zip`
- 调用图/步骤/算子 PDF：任务目录下的 `调用图.pdf`、`计算步骤与意义.pdf`、`算子使用.pdf`
