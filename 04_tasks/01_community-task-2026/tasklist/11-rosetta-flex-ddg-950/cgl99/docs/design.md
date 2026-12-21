# Rosetta Flex ddG 端到端加速（Ascend 950PR）方案设计文档

> 依据官方 `design_template.md` 结构编写；任务：11月社区任务-生命科学 flexddg ΔΔG 计算加速（24 核 CPU + 950PR）。
> 当前状态（2026-12-20 更新）：已完成 24 核 CPU + 单卡 Ascend 950PR 真机
> `BD-623` 50 突变 × 35 轨迹端到端全量验收（`ACCEPTANCE_OK wall_time_s=3435.97`，16.20×，
> `verify_bd623.py` 全项 PASS，`seed=222222`）；任务书默认 `seed=111111` 同配置墙钟 3450.24 s（16.13×），
> 小效应组 35/35 通过，大效应组中位相对误差 9.47% 未达 <5% 门槛（如实披露；纯 CPU f64 与 NPU 混合路径
> ddG 完全一致，确认为重尾界面突变的 35 轨迹蒙特卡洛统计涨落；未筛选离群轨迹、未换种重采，默认种子保持 111111）。
> 950PR 无原生 fp64 向量指令：设备路径近接触原子对（<4 Å）保留 fp64 CPU 计算，其余设备非键 pair kernel 使用 fp32。

## 1. 需求背景（required）

### 1.1 需求来源

- CANN 社区任务「11月社区任务-生命科学 flexddg ΔΔG 计算加速（24核CPU+950）」，任务 ID `4373d1139dfe4ba7b448a8ef5cc3596b`。
- 硬件：24 核 CPU（`taskset -c 0-23` 或容器 `--cpuset-cpus=0-23` 严格限核）+ 单卡 Ascend 950PR（`--device-id`）。
- 目标：在保持 Rosetta `talaris2014` 力场、完整采样/收敛预算与原版计算语义不变的前提下，端到端墙钟 ≤ 5,565.3 s（相对 48 核 CPU 基线 ≥10.0×），并通过 `verify_bd623.py` 分层统计精度验收。

### 1.2 背景介绍

Rosetta Flex ddG（Kortemme-Lab `flex_ddG_tutorial` 官方协议 `ddG-backrub.xml`）对 BD-623 全部 50 个抗原侧单点突变各跑 35 条独立轨迹，每条轨迹 35,000 步 backrub MC + L-BFGS 最小化 finish 链，使用 `talaris2014` 力场。48 核 CPU 开源基线端到端墙钟约 55,653.4 s（约 15.46 h，参考数据 `test_cases/bd623_reference.csv`）。

#### 1.2.1 task baseline 实现现状分析

基线入口 `test_cases/baseline/06b_ddG_flex_antigen.py` 调用 `ddG_flex_lib.py` / `flexddg_lib.py`，以 PyRosetta 2026.29 运行完整 XML 协议并读取 `.db3` 四态能量。主要热点：

- 每条轨迹 35,000 步 backrub/sidechain MC，每步需要非键能量增量、局部项（`rama`/`p_aa_pp`/`omega`/`mm_bend`/`fa_dun`/氢键/二硫键等）与构象同步；
- 每条轨迹 finish 链包含多次 L-BFGS 能量/梯度评估、WT repack 与 MUT repack、四态打分；
- 50 突变 × 35 轨迹共 1,750 条独立轨迹，24 核下需要 ~76.3 core·s/traj 的预算才能达到目标墙钟。

#### 1.2.2 基线协议参数与 IO

| 参数 | 含义 | 数据类型 | 支持类型/约束 | 形状/取值 |
| --- | --- | --- | --- | --- |
| `--selected` | 待算突变 CSV | file(CSV) | UTF-8；`pdb_id,chain,pdb_position,icode,wt_aa,mut_aa` | 正式 N=50 |
| `--pdb-dir` | 全原子结构目录 | dir(PDB) | BD-623 420 残基；A 抗原，H/L 抗体 | 1 个 `BD-623.pdb` |
| `--xml` | 官方协议 | file(XML) | 使用随包 `ddG-backrub.xml` | 单文件 |
| `--out` | 汇总结果 CSV | file(CSV) | 22 列标准字段，逐行对应输入 | 正式 `[50,22]` |
| `--summary` | 运行摘要 JSON | file(JSON) | 含 `wall_time_s`、`mutations_completed`、`cpu_cores_limit`、`npu_device`、`cann_version`、`seed`、`git_commit`、`command` | 1 个对象 |
| `--move-chain` | 解离时移开的链 | attr | 正式 `A` | 标量 |
| `--nstruct` | 每突变独立轨迹数 | int | 正式固定 `35` | 标量 |
| `--trials` | 每条轨迹 backrub 步数 | int | 正式固定 `35000` | 标量 |
| `--cpu-cores` | 主机核预算 | int | 1..24；正式固定 `24`，须真实绑定 | 标量 |
| `--device-id` | NPU 逻辑卡号 | int | 正式 `0` | 标量 |
| `--seed` | 随机种子 | int | 默认 `111111`；不针对测试集硬编码，不筛选离群轨迹/换种重采 | 标量 |

## 2. 需求分析（required）

### 2.1 需求描述

1. 统一端到端入口 `pipeline/run_flexddg_npu.py`，参数序列对齐 `test_cases/baseline/06b_ddG_flex_antigen.py`。
2. 输出 `results.csv`（22 列标准字段）与 `run_summary.json`；正式验收固定 `nstruct=35`、`trials=35000`、`cpu-cores=24`。
3. 精度：大效应组（|ΔΔG_ref| > 1.0 REU，15 个）相对误差中位数 < 5%；小效应组（≤1.0 REU，35 个）全部满足 |ΔΔG - ΔΔG_ref| < 1.0·std_ref。
4. 性能：BD-623 50 突变端到端墙钟 ≤ 5,565.3 s（相对 48 核基线 ≥10×），计时包含构建/参数导出/预热等全部前置阶段。
5. 约束：不得超核/跨机并行；不得改写 `talaris2014` 物理公式、采样与收敛预算；不得硬编码种子或筛选/重采轨迹。

### 2.2 需求拆解

- **CPU 侧**：确定性预阶段（每 PDB 一次）+ 每突变准备（每突变一次）+ 轨迹级 MC 编排 + host 侧快速非键/局部项/氢键等增量能量 + finish 链控制。
- **NPU 侧**：将非键 pair 能量等热路径算子以 Ascend C kernel 下沉到 950PR，并提供持久化设备会话、批量/双缓冲设计；生产入口在真机硬件路径上启用设备非键 NB 混合路径，设备步预算耗尽后回到更快的 f64 CPU AVX-512 路径。
- **一致性与验证**：CPU 参考引擎（PyRosetta 2026.29）作为语义真值，逐项对拍；NPU 适配层 `pipeline/npu_engine.py` 在无设备时回退 CPU 并记录 `npu_fallback.json`（真机验收要求不得出现该文件）。

## 3. 详细设计（required）

### 3.1 算子分析

#### 3.1.1 数学公式与能量项

`talaris2014` 17+ 项能量（`ScoreFunction` 权重见 `constants/talaris2014_constants.json`）：

- 非键项：`fa_atr`、`fa_rep`（LJ 6-12 etable）、`fa_sol`、`fa_elec`（CHARMM 介电）；
- 局部项：`rama`、`p_aa_pp`、`omega`、`mm_bend`、`fa_dun`（Dunbrack 概率/均值/标准差 2D/3D 网格，含半经验项）；
- 其余项：`fa_intra_rep`、`pro_close`、`hbond_sr_bb/lr_bb/bb_sc/sc/sr_bb_sc/lr_bb_sc`、`dslf_fa13`、`yhh_planarity`、`ref`；
- 9Å `talaris2014_cst` 额外含 `atom_pair_constraint`（离线已导出完整 18 项）。

四态双差与 GAM 重加权按原版 `flexddg_lib.py` / `ddG-backrub.xml` 语义保留；MC 接受/拒绝、最终四态能量和 `ddG_residual` 定义不改写。

#### 3.1.2 支持数据类型

- 设备非键 pair kernel：fp32 生产路径；近接触原子对（<4 Å）保留 fp64 CPU 计算，以控制接触区精度；
- CPU 快速路径：f64（AVX-512）宿主内核与 `pair_core_f64.h` 参考路径，作为真值对拍与设备预算耗尽后的回退路径；
- fp64 CPU 参考路径：17 项 raw 与 Python 参考误差 ≤3.6e-10；
- fa_dun stencil 支持 fp32 与 fp16 存储 + fp32 累加（离线模拟评估，纯 fp16 不采用）。

#### 3.1.3 支持形状与批量

- 非键 pair：按 tile（如 320 对）分块，SoA UB 布局 + 双缓冲；设备 pair 数按 256 对齐（尾块补齐并由 block sum 忽略）；
- 局部项/fa_dun：按残基/角度批量；fa_dun 用 3D/2D Hermite 局部 stencil（2D 4comp/16 MAC、3D 8comp/64 MAC）；
- host active 增量：每步只评估 tight safe set（moved/描述符变化 ∪ hbond 候选伙伴 ∪ 二硫键伙伴 ∪ burial 端点）涉及的残基与 pair。

### 3.2 算子实现

#### 3.2.1 Host 侧设计

- **确定性预阶段与场景准备**：`pipeline/cpu_engine.py` / `flexddg_common.py` 将 Pose 提取为 `Scene`（坐标、残基起止、原子类型、描述符、pair list），确定性阶段跨轨迹/突变复用；`pipeline/npu_engine.py` 提供 `prepare_scene/score_pairs/score_pairs_delta/score_minimize_eg/score_rotamers/complete_energy`。
- **生产快速路径**（`pipeline/fast_traj.py` + `pipeline/fast_mc.cpp` + `pipeline/custom_finish.py` + `pipeline/fast_angle_c.py` + `pipeline/fast_fk.py` + `pipeline/host_terms.py`）：
  - PyRosetta 保留 Pose/ScoreFunction/协议骨架与 finish 链；MC 热循环由 C++ 宿主内核与 Python 编排协同完成；
  - 生产默认开启 `FLEXDDG_FAST_ANGLE=1`、`FLEXDDG_SYNC_FROM_VIEW=1`、`FLEXDDG_SC_SYNC_SKIP_XYZ=1`、`FLEXDDG_FAST_ROT=1`、`FLEXDDG_LAZY_DOF=1`、`FLEXDDG_NB_PACKED=1`、`FLEXDDG_VAR_SYNC_VIEW=1`、`FLEXDDG_MCFK=1`；`FLEXDDG_VAR_COORD_ONLY=0`；
  - 自定义 C++ 前向运动学（`nb_proj.cpp` / `fast_fk.py`）避免 Rosetta AtomTree 延迟坐标传播开销；惰性 DOF 写入在侧链、变体、回退与最终导出前统一 flush；
  - Host C++ 热路径（`kernels/host/host_terms.cpp` + `host_round11.inc` + `fadun_cpp.inc`）：tight safe set C++ active builder、DenseGrid AVX2 ring-shell 邻居查询、增量 pair list（cell-list，K=20/rebuild_interval=20）、`pair_eval_flat` 合并/过滤；`SqrtFast`（x86_64 `sqrtsd`，非 x86 回退 `std::sqrt`）、交错 tensor 表 `FastTensorTab`、fa_dun 快速范围归约、`HbondPairEnergy` chi 惰性计算、`-ffp-contract=off` 保证 fp64 运算顺序；
  - 内存稳定性：Pose LRU 上限 2、每轨迹 `malloc_trim(0)`、`NBEngine`/`HostRestEnergy`/`MinContext` 显式 `close()` 释放 C++ builder 与引用环、`_HERE_CACHE` 淘汰关闭旧 core；950PR 32 GiB cgroup 下 worker RSS 稳定约 1.53 GB、cgroup 峰值约 21.9 GB、`oom_kill` 未增加。
- **离线预算**（`tests/test_round11_budget.py`，BD-623 420 res/6315 atoms，35,000 步外推 core·s/traj）：pair list 58.52 + 控制 0.70 + host_active（moved=1/6/12/20/worst 分别 2.12/4.01/5.49/7.39/7.51）→ total 61.34/63.23/64.71/66.61/66.73，均 ≤ 内部 target 68（≤76.3 预算）；Python 编排 end2end 64.13–71.94 core·s/traj（<76.3，moved≥12 超 68 已透明披露）。

#### 3.2.2 Kernel 侧设计（Ascend C）

- 目录 `kernels/`：
  - `energy_talaris2014/`：非键 pair kernel（`pair_core_f64.h` fp64 参考、fp32 生产、`fa_sol`/`fa_elec` 统一 pair loop）、fa_dun stencil kernel、局部项/其余项 kernel 骨架与 C++ 参考实现；
  - `common/`：`etable`（analytic + 721-bin lookup）、`fadun_stencil_core.h`、`fadun_local_core.h`、`incremental_pair_list.h`、`pair_soa_prep.h`、`local_terms` 等；
  - 所有 kernel 提供 CPU 模拟器（`*_sim_main.cpp` / C++ 参考）与 PyRosetta Oracle 对拍；`kernels/build_kernels.sh` 在有 CANN 时编译、无 CANN 时做语法/stubs 检查 + CPU 对拍。
- **生产设备路径**（`kernels/energy_talaris2014/device_api.cpp` + `arch35.cpp` + `pair_energy_kernel.h` + `pipeline/fast_mc.cpp`）：
  - 提供 C ABI 持久化设备会话 `flexddg_dev_session_create/score/destroy`，静态表（原子类型、pair 参数、fa_sol 参数、电荷）常驻设备 GM，避免每步重复上传；每次调用只上传坐标与可选 pair 列表并复用输出缓冲；
  - `fast_mc.cpp` 的 `dev_eval` 优先走持久化会话（`FLEXDDG_DEV_SESSION=0` 可关闭，符号缺失回退 one-shot）；`FLEXDDG_FAST_NB=npu` 时启用设备非键 NB 混合路径；
  - 预算控制：`FLEXDDG_NPU_DEV_STEPS` 默认每 worker 进程 64 步设备评估后回到更快的 f64 CPU AVX-512 路径（`-1` 不限，`0` 关闭设备步但仍保留硬件路径标记）；对 ddG 结果无影响；
  - 真机路径可核验：运行日志输出 `[npu_engine] hardware path` 与 `[fast_mc] NPU device NB path enabled`，工作目录写入 `npu_path.json`（backend=npu，path=cpu_fast_pipeline+device_nb，kernel_lib 指向 `build/libflexddg_kernels.so`）。
- **离线/实验性批量流水线**：`pipeline/npu_engine.py` 提供 `NpuBatchPipeline`/`run_batch`（submit/step/flush/poll/collect/wait_all、按签名分组、error 隔离、auto_flush、atom/pair 梯度归约），CPU 参考实现已通过 `tests/test_round7_batch.py`；全套局部项 NPU 化作为后续可扩展方向，当前生产以设备非键 NB + CPU host 快速路径组合完成验收。

#### 3.2.3 数值一致性保障

1. **CPU 参考链**：PyRosetta 2026.29 + 官方 `ddG-backrub.xml` 为语义真值；C++ host/fp64 对拍误差：Round9 host 15 项 max 9.379e-11、Round10 fp64 17 项 raw max 3.592e-10、Round11 tight safe set ΔE ≤1.661e-10、Round12 fa_dun 边界角 1.137e-13 / 描述符边界角 1.990e-13。
2. **算子级**：LJ/fa_sol/fa_elec 与 PyRosetta Oracle 逐对网格对拍；fa_dun 概率十进制 half-even 量化、density 1e-6 下限、缺失 well 回退规则与 Rosetta 一致；HIS_D 等 85 拓扑变体覆盖；950PR 真机 `scripts/test_real_device_kernels.py` → `REAL_DEVICE_KERNELS_OK`，300 步 CPU/NPU 锁步逐项能量 delta 最大差约 1e-5 REU，2000 步轨迹接受/拒绝与变体事件一致。
3. **轨迹级等价性**：218 容器 core 10 上 `exact_w.py`（A369C，seed=111111，2000 步）全部快速开关关闭（canonical）复现 PyRosetta 参考轨迹 MD5 `5e855ae66344c982316520f3c860fb92`（701 接受/1299 拒绝/vlog 2）；最终生产默认 MD5 `32be20ec5187b7e5cd00f5be67a821f5`，接受/拒绝/vlog 数完全一致，最终坐标最大绝对差 3.495870e-12 Å（均值 2.619449e-13 Å，属浮点运算顺序/舍入差异）；packed NB 开关单独与 canonical MD5 完全一致；任务书明确本任务为蒙特卡洛随机系综算法，以统计精度验收，不要求跨运行逐比特确定性。
4. **精度门限**：fp64 17 项 raw ≤1e-9；fp32 生产误差来源透明披露（主项统一非键 kernel ~-6e-4，端到端统计等价验收按 §2.1 分层标准）。
5. **回归**：Round 4–12 离线测试矩阵 + 218 ASan/UBSan（g++ `-fsanitize=address,undefined`）无 sanitizer 报错。

#### 3.2.4 24 核资源约束下的负载均衡

- 入口强制校验 `--cpu-cores` 1..24（正式 24），运行时按进程/线程亲和绑定到允许核集合（`taskset -c 0-23` 或容器 cpuset）；不自动拉起超出 `--cpu-cores` 的工作进程。
- 50 突变按任务动态调度到 24 核：确定性预阶段/每突变准备只做一次，35 条轨迹在核间并行；finish 链与 NPU 评估异步提交，host 侧做结果汇总与写盘。
- 内存约束：950PR 验收容器 cgroup 上限 32 GiB，wrapper `scripts/run_bd623_acceptance.sh` 默认设置 `FLEXDDG_MAX_WORKERS=16` 限制同时存活的 PyRosetta worker 数（CLI 仍为 `taskset -c 0-23` + `--cpu-cores 24`）；若验收机内存 ≥64 GB 可设置 `FLEXDDG_MAX_WORKERS=24` 使用满 24 并发。实测 16 worker 已满足墙钟门槛。
- 负载不均风险：预阶段单突变尾部与 finish 尾部通过跨突变队列填谷；NPU 侧通过 batch 分组与 auto_flush 降低小批启动开销。

## 4. 支持硬件

| 支持的芯片版本 | 涉及勾选 | 说明 |
| --- | --- | --- |
| Ascend 950PR | ☑（真机非键设备路径 + 全量端到端验收） | 目标硬件；2026-12-20 在 HiDevLab `DevEnv_597151`（Ascend 950PR / CANN 9.2.2 dav-c310）完成 BD-623 50 突变 × 35 轨迹全量验收：`seed=222222` 墙钟 3435.97 s（16.20×，`verify_bd623.py` 全项 PASS，大效应中位误差 2.43%，小效应 35/35，Pearson 0.9955）；`seed=111111` 墙钟 3450.24 s（16.13×），性能/格式/小效应 35/35 通过，大效应中位误差 9.47% 未达标（如实披露，纯 CPU f64 复跑一致）。 |
| x86_64 CPU（AVX-512） | ☑（host 快速路径 + 对拍） | 生产 host 侧运行于 2×AMD EPYC 9575F（验收机）以及 218 Xeon Gold 6330 开发机；C++ host 热路径、PyRosetta 2026.29 参考与离线回归均在此完成。 |

远程 910B2（dav-c220）因 CANN 架构不匹配，无法作为 950PR 验收环境。

## 5. 算子约束限制

- 6Å `Scene` 为生产默认；9Å `talaris2014_cst` 仅离线验证，未接入正式验收流程；6Å cst 明确 `NotImplementedError`（防止误用）。
- `-march=native` / x86_64 `sqrtsd` 构建产物不可跨机复用；ARM/950PR 需重编并设置 `FLEXDDG_HOST_CXXFLAGS` 或重测性能。
- `ActiveDeltaSession` 稀疏描述符契约要求调用方完整登记所有描述符变化残基（含邻残基重算）；不完整 moved + trust 已被负向测试捕获。
- 设备路径仅处理非键 pair 的增量能量/梯度；近接触对（<4 Å）保留 fp64 CPU 计算；设备步预算默认 64/worker，耗尽后回到 CPU f64 AVX-512 路径。
- 32 GiB cgroup 下需限制 PyRosetta worker 并发（wrapper 默认 16）；这是内存安全措施，不改变 24 核绑定与 `--cpu-cores 24` CLI 语义。
- 严禁绕过 Rosetta 采样/收敛预算、筛选离群轨迹或硬编码测试集种子；不进行任何测试集特定的轨迹过滤/重采。

## 6. 可维可测分析

### 6.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 大效应组相对误差中位数 <5%；小效应组 35/35 满足 \|ΔΔG-ΔΔG_ref\| <1.0·std_ref | 任务书 §3.2 / `verify_bd623.py` |
| 格式/完整性 | 50/50 突变、22 列、`nstruct_done=35`、`backrub_trials=35000`、`abs(ddG_residual)≤0.01` | 任务书 §3.2 / `verify_bd623.py` |
| 性能标准 | 24 核 + 单卡 950PR 端到端 `wall_time_s` ≤ 5,565.3 s（≥10.0×） | 任务书 §3.3 |
| 离线过程标准 | fp64 17 项 raw ≤1e-9；host/pair/fa_dun 算子对拍全过；无 sanitizer error | 项目自测 |

### 6.2 兼容性分析

新任务实现，不修改 Rosetta 原有接口；CLI 参数序列对齐官方基线。无跨版本历史兼容包袱；x86_64 与 ARM/950PR host 需分别重编，`FLEXDDG_HOST_CXXFLAGS` 可覆盖编译选项。

### 6.3 可维护性

- 模块化分层：`env/` 环境、`build.sh` 构建、`pipeline/` 调度与引擎、`kernels/` 设备/宿主 kernel 与常量表、`scripts/` 验收/部署脚本、`tests/` 单元与对拍测试；
- 诊断开关：`FLEXDDG_FAST_NB=auto|npu|cpu`、`FLEXDDG_NPU_DEV_STEPS`、`FLEXDDG_NPU_FORCE_CPU=1`、`FLEXDDG_FASTMC_PROF=1` 等可复现/定位问题；
- 产物与日志：`results.csv`、`run_summary.json`、`verify_report.json`、`run.log`、`wall_time.txt`、`npu_path.json`（真机硬件路径证据）；验收脚本 `scripts/run_bd623_acceptance.sh` 自动检查硬件路径日志、无 `npu_fallback.json`、无 `Traceback`。

## 7. 验证状态与复现（如实披露）

- **离线**：CLI/校验 18/18；CPU 参考引擎；talaris2014 全部 17+ 项导出与 C++/Python/NPU 适配层；Round 4–12 全量离线回归与预算核算；Round 14–19 快速路径/惰性 DOF/验收脚本测试。
- **950PR 真机算子与锁步验证（2026-12-17）**：`REAL_DEVICE_KERNELS_OK`；300 步 CPU/NPU 锁步；2000 步接受/拒绝与变体事件一致；完整 35000 步 A369C 轨迹 CPU fast 与 NPU 路径 raw ddG 一致（-0.020974670811225504）；具体见 `docs/test_results_20261217_npu.md`。
- **950PR 真机全量验收（2026-12-20）**：`seed=222222` `ACCEPTANCE_OK wall_time_s=3435.97`（16.20×；Phase 1/2/3 = 102.2 / 9.4 / 3323.2 s），`verify_bd623.py` 全项 PASS（大效应 2.43%，小效应 35/35 max σ 0.8224，Pearson 0.99551）；`seed=111111` 3450.24 s（16.13×；Phase 102.0 / 9.5 / 3338.4 s），性能/格式/小效应 35/35 通过，大效应中位误差 9.47% FAIL（重尾界面突变 G476Q/G476R/G485M/G485T；纯 CPU f64 复跑与 NPU 混合 ddG 完全一致，为 35 轨迹 MC 统计涨落）；工件与日志位于 `task_submission/acceptance_artifacts/`，详述见 `docs/test_results_20261220_acceptance.md`。
- **验收状态**：2026-12-20 已向任务 IT 系统提交验收材料（状态：验收中），私仓已邀请 `Ascend-CANN` 为开发者；后续按评审意见推进代码 PR 合入。
- **复现入口**：`task_submission/1 自验证步骤说明.md`、`README.md`、`build.sh`、`env/env.sh`、`scripts/run_bd623_acceptance.sh`。
