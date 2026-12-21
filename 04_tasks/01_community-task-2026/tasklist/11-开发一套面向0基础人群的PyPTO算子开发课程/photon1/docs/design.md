# 面向 0 基础人群的 PyPTO 算子开发课程设计

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11 月社区任务：开发一套面向 0 基础人群的 PyPTO 算子开发课程 |
| 贡献者 | photon1 |
| 设计提交位置 | `cann/cann-ops-competitions` 的 `04_tasks/01_community-task-2026/tasklist/11-开发一套面向0基础人群的PyPTO算子开发课程/photon1/docs/design.md` |
| 课程最终合入位置 | `cann/cann-learning-hub/contrib/tutorials/pypto_zero_to_ai/` |
| 目标硬件 | Atlas A2 系列；当前正式验证为 Atlas A2 910B3 |
| 目标软件 | CANN 9.1.0、Python 3.11、随 CANN 提供的 PyPTO 0.2.1 |
| 文档状态 | 设计评审稿；本 PR 只提交设计文档，课程代码在课程实现 PR 中提交 |

## 一、需求背景（required）

### 1.1 需求来源

本课程对应 2026 年 11 月社区任务《开发一套面向 0 基础人群的 PyPTO 算子开发课程》：

- [任务页面](https://www.hiascend.com/activities/task-center/details/1073bd69ad9f48f7848f2d940a5b2918?menu=guide)
- [任务书原始附件](https://www.hiascend.com/p/resource/202611/0ea229424699443abbe1f3f4b3720d1a.zip)
- [任务讨论帖 #71](https://gitcode.com/cann/cann-learning-hub/discussions/71)
- [课程准入标准](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/course_submission_criteria.md)
- [CANNLab 课程开发指南](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_course_development_guide.md)
- [PyPTO 官方文档](https://pypto.gitcode.com/index.html)

任务要求以 Jupyter Notebook 承载课程，从数学基础逐步讲到线性神经网络、卷积神经网络、循环神经网络、注意力机制与 Transformer，让只会基础 Python 的学习者能够理解神经网络中的数据流，并用 PyPTO 编写、运行和验证算子。

### 1.2 背景介绍

PyPTO 提供面向昇腾 NPU 的算子编程接口。零基础学习者既需要理解“为什么需要这个计算”，也需要看到形状、数据类型、内存写回、设备同步和数值误差怎样落实到代码。本课程把这两部分放在同一个小节中：先用小数字或小张量解释问题，再给出 PyPTO 实现，最后用独立参考结果检查正确性。

课程不依赖大型数据集、预训练权重或联网下载。全部示例使用规模小、可手算、可重复运行的 FP32/FP16 数据，便于初学者逐行观察结果，也便于在 CANNLab 中快速运行。

### 1.3 设计范围

- 任务书的最低结构要求是至少 5 个大章。本设计采用 5 章、35 个 Notebook，完整覆盖任务书列出的全部主题。
- 每章包括 1 个章节概述、5 个实际教学小节和 1 个章节实践，共 7 个 Notebook。
- 每个教学小节有概述、知识讲解、可执行示例、练习和答案；章节概述与章节实践提供客观题、编程实践和独立答案。
- 任务书要求至少在一个 CANNLab 环境开箱即用。本设计以实际可创建的 CANN 9.1.0 Atlas A2 CANNLab 环境为正式目标。
- Atlas A3 是任务书推荐硬件之一，当前只保留兼容设计，不列入已验证平台。
- GitCode 在线 Notebook 入口的状态单独核实，不与 CANNLab 验证结论混写。

## 二、需求分析（required）

### 2.1 学习者画像

| 项目 | 设计取值 |
| --- | --- |
| 主要受众 | 学生、软件开发工程师、软件测试工程师及其他行业从业者 |
| 前置知识 | 变量、列表、函数、循环等基础 Python |
| 不要求的前置知识 | 线性代数、微积分、概率论、深度学习、CANN 或算子开发经验 |
| 学习方式 | 在 Notebook 中按章节顺序阅读、运行、修改参数并完成练习 |
| 运行方式 | 打开任意 Notebook，从第一个代码单元运行到末尾；不依赖其他 Notebook 的内存变量 |

### 2.2 可检验的学习目标

| 层次 | 章节 | 学完能够完成的任务 | 主要考核方式 |
| --- | --- | --- | --- |
| 基础 | 第 1 章 | 解释标量、向量、矩阵、张量、归约、点积、矩阵乘法、概率、梯度与链式法则；写出并验证最小 PyPTO Kernel | 形状预测、公式推演、数值断言、基础 Kernel 练习 |
| 中层 | 第 2 章 | 解释线性回归、MLP、激活函数、损失、反向传播、初始化、数值稳定性、欠拟合/过拟合与正则化 | 逐节练习、训练闭环、三档章节实践 |
| 应用 | 第 3、4 章 | 解释卷积、通道、池化、现代 CNN、RNN、BPTT、GRU、LSTM、双向/深层 RNN、嵌入、掩码与 seq2seq | 形状与计算量推导、门控状态核对、独立答案运行 |
| 综合 | 第 5 章 | 解释缩放点积注意力、多头注意力、Transformer、自回归生成、Top-k 与 KV Cache，并实现关键子层 | 注意力数值对拍、掩码检查、综合章节实践 |

### 2.3 任务书条款与设计响应

| 任务书要求 | 设计响应 |
| --- | --- |
| 至少 5 个大章 | 5 章分别为数学与 PyPTO 入门、线性神经网络与 MLP、CNN、RNN、Attention 与 Transformer |
| 数学包含标量、向量、矩阵、张量、降维、点积、矩阵乘法 | 第 1 章的 01.02、01.03 覆盖形状、广播、归约、点积、矩阵乘与概率 |
| 微积分包含导数、偏导数、梯度、链式法则 | 01.04、01.05 给出解析梯度、链式法则、有限差分与多维梯度 Kernel |
| 数值稳定性与参数初始化 | 01.06 与 02.04 讲稳定 Softmax、按最大值平移、数值范围、初始化、权重衰减、Dropout |
| 线性回归到多层感知机 | 02.02 至 02.06 覆盖训练循环、MLP、激活函数、层数与宽度、损失、反向传播和计算图 |
| CNN、局部连接、权重共享、池化、多通道、AlexNet/VGG/ResNet/DenseNet | 03.02 至 03.06 覆盖卷积、填充、步幅、池化、感受野、参数量、乘加量、现代结构与迁移学习 |
| RNN、文本预处理、语言模型、梯度消失/爆炸、GRU、LSTM、深度/双向 RNN、seq2seq | 04.02 至 04.06 覆盖语言模型、BPTT、门控、长期依赖、嵌入、批处理、掩码、训练与解码 |
| Attention、Transformer 全部组成、大语言模型 | 05.02 至 05.06 覆盖 Q/K/V、缩放点积、因果掩码、多头注意力、位置编码、FFN、残差、归一化、交叉注意力、LM Head、Top-k、KV Cache |
| 所有课程文件使用 Jupyter Notebook，每章有 README | 共 35 个 `.ipynb`，5 个章节目录和 1 个课程根 README；README 链接到全部小节 |
| 每节有练习和答案 | 35 份答案文件；25 个教学小节各有独立 `exercise.py`，章节实践另有 5 个工作文件 |
| 正文代码与实践题解耦 | 每个 `src/<小节号>/exercise.py` 使用独立函数名、独立输入和自查断言；答案位于 `answer/` |
| 至少一个 CANNLab 环境开箱即用 | Notebook 自动定位课程根目录和 CANN `set_env.sh`，固定小形状，不下载外部数据；在 CANN 9.1.0 Atlas A2 CANNLab 环境验证 |

### 2.4 验收口径

本设计只采用任务书、课程标准和维护者明确答复能够支持的验收条件：

- 任务书未规定性能倍率或显存阈值。运行耗时和峰值内存作为复现证据记录，不额外设置通过门槛。
- 精度由每节独立参考计算与显式容差判断；不同 dtype 和计算链长度使用与数值范围相匹配的容差，不将 FP16 与 FP32 强套同一阈值。
- `03.05` 是网络结构级的静态分析工具，不依赖 NPU Kernel；其练习和答案明确说明这是编码前的参数量、感受野和乘加量核算。
- 公开课程源码按照仓库要求清空代码单元输出；保存真实执行结果的验收快照放在私仓与交付包中。

## 三、详细设计（required）

### 3.1 总体路线

课程围绕一条连续的能力升级链组织：

1. 数据先表示为张量，矩阵乘法完成线性变换，Softmax 把分数变成概率，梯度说明参数如何更新。
2. 线性回归把前向、损失、反向和参数更新连成训练闭环，多层感知机通过隐藏层和非线性拟合更复杂的关系。
3. CNN 用局部连接、权重共享和池化处理图像的空间结构，并把计算量落实到卷积和池化 Kernel。
4. RNN 用跨时间步共享的参数处理序列，GRU 和 LSTM 用门控保留长期信息，编码器—解码器与 seq2seq 完成序列到序列的映射。
5. Attention 允许每个位置直接访问上下文，Transformer 将多头注意力、位置编码、残差、归一化和 FFN 组合成可堆叠的模块，语言模型据此训练和自回归生成。

### 3.2 章节与 Notebook 规划

每章的 `01` 是概述，`02` 至 `06` 是 5 个实际教学小节，`07` 是章节实践。

| 章节 | Notebook 目录 | 5 个实际教学小节 | 章节实践 |
| --- | --- | --- | --- |
| 第 1 章 数学直觉与 PyPTO 入门 | `01_math_and_pypto_foundations` | 01.02 张量与基本运算；01.03 点积、矩阵乘与概率；01.04 导数、梯度与链式法则；01.05 多元梯度与有限差分；01.06 数值稳定与浮点精度 | 01.07 张量变换、归一化、梯度与稳定 Softmax 综合实践 |
| 第 2 章 从线性回归到多层感知机 | `02_linear_neural_networks` | 02.02 线性回归与训练循环；02.03 MLP、激活与超参数；02.04 稳定性、初始化与正则化；02.05 数据、损失与评估；02.06 反向传播与计算图 | 02.07 训练闭环、归一化与梯度诊断综合实践 |
| 第 3 章 卷积神经网络 | `03_convolutional_neural_networks` | 03.02 卷积、填充与步幅；03.03 通道与池化；03.04 现代 CNN；03.05 感受野、参数量与计算量；03.06 CNN 训练与迁移学习 | 03.07 卷积、池化、残差与分类器综合实践 |
| 第 4 章 循环神经网络与序列建模 | `04_recurrent_neural_networks` | 04.02 文本、语言模型与 RNN；04.03 BPTT 与 GRU；04.04 LSTM、深度/双向与 seq2seq；04.05 嵌入、批处理与掩码；04.06 seq2seq 训练与解码 | 04.07 RNN、门控、嵌入与序列预测综合实践 |
| 第 5 章 注意力、Transformer 与大语言模型 | `05_attention_transformers_and_llm` | 05.02 缩放点积注意力；05.03 Transformer 组件；05.04 编解码器与交叉注意力；05.05 LLM 训练与推理；05.06 KV Cache 与增量解码 | 05.07 因果注意力、位置编码、FFN 与 Top-k 综合实践 |

每个章节概述说明前置知识、学习目标、概念依赖和本章问题链；每个教学小节按“承接问题—概念解释—小数字手算—PyPTO 实现—参考结果—练习—自查”组织；每个章节实践包含客观题以及简单、中等、困难各一道编程题。

### 3.3 Notebook 教学单元

每个教学小节由以下部分组成：

1. **小节信息**：所属章节、小节类型、学习目标和前置关系。
2. **概念引入**：先指出上一方案遇到的具体限制，再引出新概念，不直接堆砌术语。
3. **必要公式与手算**：公式中的变量说明物理含义和形状；示例使用可手算的小矩阵或小向量。行内公式采用 `\(...\)`，块级公式采用 `$$...$$`。
4. **结构与数据流图**：学习路径、前向/反向传播、卷积、池化、RNN、门控、注意力、Transformer 和 KV Cache 使用本地 PNG 配图。
5. **可执行 PyPTO 示例**：同一代码单元中准备输入、分配输出、运行 Kernel、同步、与独立参考比较并打印可观察结果。
6. **常见错误与排错**：说明形状不匹配、广播方向错误、未设置 Tile、数值上溢、掩码方向相反或未同步等问题的表现与修正方法。
7. **课后练习**：给出独立输入、任务说明、函数入口和自查条件，引导修改或补全对应算子。
8. **参考答案**：在 `answer/` 中保存完整实现或文字解析，Notebook 通过相对路径读取。

### 3.4 课程目录与文件组织

```text
contrib/tutorials/pypto_zero_to_ai/
├── README.md
├── DESIGN.md
├── VALIDATION.md
├── 01_math_and_pypto_foundations/
│   ├── README.md
│   ├── 01.01_chapter_intro.ipynb
│   ├── 01.02_*.ipynb ... 01.07_chapter_practice.ipynb
│   ├── answer/                 # 7 个小节的答案
│   ├── images/                 # 本章 PNG 教学图
│   └── src/
│       ├── chapter_reference.py
│       └── 01.02/exercise.py ... 01.07/exercise.py
├── 02_linear_neural_networks/
├── 03_convolutional_neural_networks/
├── 04_recurrent_neural_networks/
└── 05_attention_transformers_and_llm/
```

课程共有 35 个 Notebook、35 份答案、30 个练习工作文件、5 个章节参考模块、共 60 个 Python 文件和 16 张本地教学图。所有图片、答案和练习路径相对 Notebook 解析；Notebook 会在运行时自动定位课程根目录，学习者无需手动执行 `cd`。

### 3.5 PyPTO 计算设计

#### 3.5.1 Host 与 Kernel 边界

- Host 侧使用 PyTorch 或 CPU 数组构造小规模输入、生成独立参考结果、分配输出并在执行后比较结果。
- 设备侧核心计算使用 `@pypto.frontend.jit(runtime_options={"run_mode": RUN_MODE})` 定义 Kernel。
- Kernel 参数使用 `pypto.Tensor(shape, dtype)` 明确写出静态形状和数据类型；输出通过 `out[:]`、`out.move(...)` 或 `pypto.assemble` 写回。
- Vec 运算设置 `pypto.set_vec_tile_shapes`；矩阵乘和注意力投影设置 `pypto.set_cube_tile_shapes`；卷积设置 `pypto.set_conv_tile_shapes`。
- PyTorch 自动求导、CPU 数值差分和可视化只作为参考链路，不替代正文要求的 PyPTO 算子实现。

#### 3.5.2 API 与数据范围

课程实际使用 `pypto.Tensor`、`DT_FP32`、`DT_FP16`、`DT_INT32`、`frontend.jit`、`RunMode`、`set_vec_tile_shapes`、`set_cube_tile_shapes`、`set_conv_tile_shapes`、`matmul`、`conv`、`softmax`、`sum`、`maximum`、`sigmoid`、`tanh`、`view`、`reshape`、`transpose`、`assemble`、`loop`、`amax`、`topk`、`sin`、`cos`、`sqrt` 等接口。具体选择以 CANN 9.1.0 配套的 PyPTO 0.2.1 为准。

教学示例以 FP32 为主；卷积、残差与部分注意力示例使用 FP16 输入并和 PyTorch 的对应 dtype 比较。每个示例只声明一个明确的静态 shape，不在课程中承诺任意动态形状覆盖。

#### 3.5.3 各章代表性 Kernel

| 章节 | 代表性 PyPTO Kernel | 计算与检验重点 |
| --- | --- | --- |
| 第 1 章 | `add_two_kernel`、`scale_shift_kernel`、`row_sum_kernel`、`dot_kernel`、`matmul_kernel`、`softmax_kernel`、`sigmoid_grad_kernel`、`xy_gradient_kernel`、`stable_softmax_kernel` | 逐元素、广播、归约、点积、矩阵乘、概率归一化、解析梯度与上溢防护 |
| 第 2 章 | `linear_forward_kernel`、`linear_backward_kernel`、`mlp_kernel`、`activation_kernel`、`layer_norm_kernel`、`dropout_kernel`、`top1_indices_kernel`、`softmax_ce_grad_kernel` | 线性层前向与反向、隐藏层组合、Sigmoid/Tanh/ReLU、归一化、Dropout 缩放、分类指标与交叉熵梯度 |
| 第 3 章 | `conv2d_kernel`、`avg_pool2x2_kernel`、`max_pool2x2_kernel`、`residual_conv_kernel`、`cnn_classifier_kernel` | NCHW 卷积、填充与步幅、通道汇总、池化、残差相加、参数共享分类头；`03.05` 用纯 Python 核算感受野、参数量和 MACs |
| 第 4 章 | `rnn_forward_kernel`、`gru_cell_kernel`、`lstm_cell_kernel`、`lstm_hidden_kernel`、`rnn_step4_kernel`、`onehot_embedding_kernel`、`decoder_projection_kernel` | 隐状态递推、门值范围、LSTM 记忆单元、多步展开、嵌入查找、掩码与输出投影 |
| 第 5 章 | `attention_kernel`、`transformer_ffn_kernel`、`token_embedding_kernel`、`multi_head_attention_kernel`、`cross_attention_kernel`、`lm_head_kernel`、`cached_decode_attention_kernel` | Q/K/V 缩放点积、因果掩码、多头拆分与拼接、位置编码、FFN、交叉注意力、语言模型输出头与增量解码 |

#### 3.5.4 数值语义

- Softmax 使用减去每行最大值后的稳定形式，并在对数概率或交叉熵场景使用稳定写法。
- 方差和归一化显式加入小量，避免零方差时除零；Dropout 在推理阶段不缩放，训练阶段按保留概率补偿。
- Sigmoid、Tanh 和 ReLU 的激活 Kernel 与 PyTorch 对应函数比较；多层计算链同时检查中间量和最终输出。
- 分类索引类输出采用精确整数比较；浮点输出使用 `atol + rtol × |reference|` 形式的逐元素判定。
- FP32 单步运算主要使用 \(10^{-5}\) 量级容差，多阶段线性层、RNN、注意力或三角函数主要使用 \(10^{-4}\) 至 \(10^{-3}\) 量级容差；FP16 卷积、FFN 和残差计算使用 \(10^{-2}\) 量级容差。具体阈值写在对应 Notebook 中，并由该算子的输入范围、dtype 和参考结果确定。

### 3.6 环境与复现设计

- 正式目标环境为 CANNLab Atlas A2 910B3，CANN 9.1.0，Python 3.11，PyPTO 0.2.1。
- Notebook 初始化单元按显式 `CANN_SET_ENV`、`ASCEND_HOME_PATH`、常见安装路径和 `/opt/conda/Ascend/cann-*` 查找 `set_env.sh`，只加载可读路径。
- 设备号从 `TILE_FWK_DEVICE_ID` 读取，CANNLab 单卡实例默认使用逻辑设备 0；共享机器由使用者指定空闲逻辑设备。
- 所有依赖和导入均写在 Notebook 内；课程数据由固定随机种子在本地生成，不依赖外网和大文件。
- 章节概述、正文、练习与答案可分别用新内核运行，答案不依赖正文执行留下的变量。

### 3.7 验证与证据设计

| 层次 | 验证内容 | 证据形式 |
| --- | --- | --- |
| 结构 | 5 章、每章 7 Notebook、首节概述、末节实践、每节练习与答案、README 链接、图片相对路径 | 结构检查脚本与结构化清单 |
| 语法与格式 | `nbformat.validate`、Python AST、HTML 表格对齐、公式分隔符、失效链接与伪造输出检查 | 静态审计结果 |
| 算子正确性 | 每节独立参考、形状与 dtype 检查、逐元素容差、概率和为 1、门值边界、掩码因果性 | Notebook 输出、精度日志与答案运行记录 |
| Notebook 执行 | 每本从第一个代码单元执行到末尾，统计失败单元、执行耗时与峰值 NPU 内存 | 执行日志、精度/性能/内存报告 |
| 答案独立运行 | 25 个教学小节答案分别用独立 Python 进程运行，检查断言和退出码 | 独立答案日志 |
| 提交一致性 | 公开 PR 清空输出；私仓与交付包保留真实 `cell.outputs` 和 `execution_count`；校验文件数、体积和解压一致性 | 提交 SHA、输出清扫记录与归档校验结果 |

当前实现已在 CANN 9.1.0、PyPTO 0.2.1 的 Atlas A2 910B3 环境完成正式运行：35/35 Notebook 顺序执行通过，143/143 个代码单元有真实输出，25/25 Python 答案通过；逐本耗时累计 734.892 秒，整轮墙钟 735.170 秒，最大峰值 NPU 内存 32.022 MiB。上述性能与内存数字是观测结果，任务书没有设置对应通过阈值。

## 四、可维可测分析

### 4.1 精度与可测性

每个示例至少包含输入范围、shape、dtype、独立参考、实际输出与误差断言。逐元素运算直接与高中数学或 PyTorch 同表达式比较；归约、点积和矩阵乘同时检查形状；Softmax 同时检查输出值与行和；梯度示例与解析导数和有限差分交叉核对；卷积和池化比较空间位置、通道顺序和边界；RNN/GRU/LSTM 检查状态与门值范围；Attention 检查确定性测试中的因果掩码与输出。

### 4.2 性能与内存

课程目的是建立概念、实现算子和验证正确性，不进行生产级性能优化。运行脚本记录每本 Notebook 的墙钟耗时和 NPU 峰值内存，用于确认资源需求与发现异常膨胀。任务书没有性能倍率、吞吐或显存上限，因此这些指标只作为观测记录，不增加新的通过条件。

### 4.3 可维护性

- 编号和目录一一对应，章节 README、课程 README 与练习文件名保持一致。
- 每章共享的验证算子集中在 `src/chapter_reference.py`，正文示例保持短小并直接展示核心 API。
- 练习工作文件只包含待填函数骨架与自查，答案放在独立目录，修改故事例时不会意外覆盖参考答案。
- 课程文本声明实际验证的平台与版本；新增平台或 CANN 版本时先运行全量 Notebook，再更新支持范围。
- 公开 PR 与验收快照使用相同的可执行代码；公开 PR 只清空输出元数据，避免“展示源码”和“验收证据”互相冲突。

### 4.4 兼容性

| 项目 | 当前结论 |
| --- | --- |
| CANNLab Atlas A2 910B3 / CANN 9.1.0 / PyPTO 0.2.1 | 正式验证通过 |
| Atlas A3 | 目标任务平台之一，当前不作为已通过平台声明 |
| CANN 9.0.0 在线 Notebook 默认环境 | 与 CANN 9.1.0 的 PyPTO API 和运行栈不同，不混入本次通过结论 |
| 任意 dtype、任意动态 shape | 不在课程当前承诺范围；每个章节明确实际示例的 shape 和 dtype |

### 4.5 风险与处理

| 风险 | 影响 | 处理方案 |
| --- | --- | --- |
| PyPTO API 随 CANN 版本变化 | 示例可能在旧版环境缺少 `pypto.tanh` 等接口 | 固定 CANN 9.1.0 / PyPTO 0.2.1 验证；README 写明实际版本；升级时先执行全量 Notebook |
| 浮点误差随计算链变长 | 过严容差会误报失败，过宽容差会漏掉错误 | 按 dtype、归约长度和组合层数设置容差，并同时检查形状、边界值与中间量 |
| Tile、shape 或 dtype 不匹配 | Kernel 编译失败或写回错误 | 每个接口集中讲清 Tile、形状和 dtype；示例使用小静态形状并显式断言 |
| 学习者环境路径不同 | 初始化找不到 CANN 或工作目录 | Notebook 自动定位课程根目录，按候选路径探测 `set_env.sh`，并支持 `CANN_SET_ENV` 覆盖 |
| 课程内容多导致覆盖遗漏 | 某知识点只在概述中出现，缺少练习 | 知识点—小节—练习—证据建立对应表，由结构检查脚本防止章节或缺项回退 |
| 公开源码与验收输出冲突 | 清理输出后看不到执行结果 | 使用公开 PR 清空输出、私仓与交付包保留真实输出的双形态，并对同一代码快照验证一致性 |

### 4.6 维护与扩展入口

- 新增章节时沿用 `NN_topic/README.md`、`NN.xx_*.ipynb`、`answer/`、`images/`、`src/` 的结构。
- 新增教学小节时同时补概述、正文、至少一个独立输入练习、参考答案和章节 README 链接。
- 新增平台时记录硬件型号、CANN、PyPTO、Python 和 torch/torch_npu 版本，并提供逐本 Notebook 执行证据。
- 课程实现、运行证据和在线环境入口分别归档；任务书未规定的新门槛需维护者明确确认后再进入验收判断。
