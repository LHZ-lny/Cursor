# Paper Daily - 2026-12-09

## 检索与去重记录

- 已强制读取根目录下全部已发现的日期版 `paper_daily_*.md`：`paper_daily_2026-06-12.md`、`paper_daily_2026-06-25.md`、`paper_daily_2026-06-26.md`、`paper_daily_2026-07-13.md`、`paper_daily_2026-07-19.md`、`paper_daily_2026-07-26.md`、`paper_daily_2026-07-27.md`、`paper_daily_2026-08-02.md`、`paper_daily_2026-08-22.md`、`paper_daily_2026-08-23.md`、`paper_daily_2026-08-24.md`、`paper_daily_2026-08-25.md`、`paper_daily_2026-09-11.md`、`paper_daily_2026-09-13.md`、`paper_daily_2026-09-14.md`、`paper_daily_2026-09-15.md`、`paper_daily_2026-09-16.md`、`paper_daily_2026-09-17.md`、`paper_daily_2026-09-18.md`、`paper_daily_2026-09-21.md`、`paper_daily_2026-09-22.md`、`paper_daily_2026-09-24.md`、`paper_daily_2026-09-25.md`、`paper_daily_2026-09-26.md`、`paper_daily_2026-09-27.md`、`paper_daily_2026-09-29.md`、`paper_daily_2026-10-13.md`、`paper_daily_2026-10-14.md`、`paper_daily_2026-12-08.md`；同时用标题级检索读取兼容入口 `paper_daily.md`，并参考自动化记忆中的补充黑名单。
- 本次黑名单覆盖历史已总结标题，包括但不限于：`Adaptive Time Encoding for Irregular Multivariate Time-Series Classification`、`FlowPath: Learning Data-Driven Manifolds with Invertible Flows for Robust Irregularly-sampled Time Series Classification`、`One-Step Graph-Structured Neural Flows for Irregular Multivariate Time Series Classification`、`PYRREGULAR: A Unified Framework for Irregular Time Series, with Classification Benchmarks`、`MILM: Large Language Models for Multimodal Irregular Time Series with Informative Sampling`、`Rotary Masked Autoencoders are Versatile Learners`、`TimeCHEAT: A Channel Harmony Strategy for Irregularly Sampled Multivariate Time Series Analysis`、`INTERVenE: Temporal-Abstraction-Interval Based Transformers for Short-Horizon Medical Event Prediction`、`Structured Linear CDEs: Maximally Expressive and Parallel-in-Time Sequence Models`、`ReTAMamba: Reliability-Aware Temporal Aggregation with Mamba for Irregular Clinical Time Series Prediction`、`TANDEM: Temporal Attention-guided Neural Differential Equations for Missingness in Time Series Classification`、`Domain Generalization under Sampling Pattern Shifts in Irregular Time Series`、`A Time-Aware Bag-of-Receptive-Fields for Interpretable Irregular Time Series Classification`、`ChronoFlow: Hierarchical Flow Matching for Irregular Time Series Generation`、`MASCIT: A Mask-Aware State Space Classifier for Naturally Irregular Time Series` 与 `ALPHABET: A Laplace-Pole History Aggregator with Banked Exponential Transport` 等全部已总结论文；同时排除自动化记忆中记录但未单独成日期文件的 `LERD`、`WIPSNet`、`NOAH`、`Auditing Black-Box Trends`、`Pretraining EHR Foundation Models with Patient-Aware Sampling`、`TreeText-CTS` 等已覆盖工作。
- 检索范围：近 3-7 个月内围绕 irregular sampled / asynchronous / irregular clinical time series classification / sparse longitudinal clinical prediction / sampling-pattern shift 的 NeurIPS 2026 页面、OpenReview、arXiv、代码页和论文索引。
- 已排除全部黑名单论文；同时排除 `MASCIT`、`i-borf`、`ChronoFlow`、`PRISM`、`CVTA`、`MR-SIB`、`ReDiTT`、`DynaMamba`、`SOTS` 等重复、主任务偏 forecasting/generation/coreset selection 或尚无足够分类主任务证据的候选。严格的“近月顶会正会 + 直接 IMTS 分类”新增命中仍稀缺；本次保留 2 篇未在黑名单中的新跟踪对象：`LogSig-SSM` 是 NeurIPS 2026 Poster，覆盖长序列分类和 PhysioNet Sepsis 不规则临床预测；`Measurement-Triggered Channel Memories` 是 2026-11/12 arXiv 预印本，非顶会论文，但直接面向临床与可穿戴 irregularly sampled multivariate time series classification，且对测量触发、通道记忆与采样政策泄漏有很强新增参考价值。

## 1. LogSig-SSM: Time-Series Modelling with Multi-Scale Log-Signature Compression for State-Space Models

- 会议：NeurIPS 2026 Poster
- 作者：Felix Oury, Nicolas Calvo Peiro, Reiko J. Tanaka
- 官方页：https://neurips.cc/virtual/2026/loc/sydney/poster/149042
- 论文：https://arxiv.org/abs/2610.05051
- 关键词：irregular sampling, log-signature, state-space model, Mamba, long-sequence classification, PhysioNet Sepsis

### 场景、任务与核心难点

LogSig-SSM 面向长序列、多变量且可能不规则采样的时序建模。论文不是只服务于医疗 IMTS，而是把长序列 UEA 分类、高频生理信号回归、天气预测和 PhysioNet 2019 early sepsis prediction 放在同一框架中评估。其中与我们最相关的是两类任务：一是 UEA 长序列分类，检验模型能否在长程多变量轨迹上提取类别相关几何结构；二是 PhysioNet Sepsis 中 40,335 条 ICU stay、34 个变量、仅约 10.3% 值被观测的极稀疏不规则临床预测，检验模型在非规则采样下的连续时间鲁棒性。

核心难点在于，NCDE/NRDE 这类连续时间模型天然适合不规则采样，却在长序列上成本高；Mamba/SSM 线性复杂度高效，但单个对角 SSM block 对跨通道高阶交互表达不足。LogSig-SSM 的折中是先用多尺度 windowed log-signature 把原始多变量轨迹压缩成较短 token 序列，显式捕捉窗口内的高阶跨通道几何，再交给 selective SSM 处理长程依赖。log-signature 对单调时间重参数化具有不变性，因此在固定插值下更关注路径几何而非采样密度本身。论文报告在 UEA 长序列分类中平均 accuracy/rank 最优，并在 PhysioNet Sepsis 上达到 90.4/87.4 AUROC（有/无 observation indicators），同时相对 Mamba 在最长序列上最高节省约 30 倍训练时间和 37 倍 GPU 内存。

### 审稿人视角：价值与不足

最有价值的思想是把“不规则长序列的高效表示”拆成两个层次：log-signature tokenization 负责把连续路径的局部几何和跨通道交互编码进短 token，SSM 负责在线性复杂度下做长程传播。对审稿人而言，这比单纯把 Mamba 套到 IMTS 上更有说服力，因为论文明确指出对角 SSM 缺少 Lévy area 等高阶路径函数，而 log-signature 正好补上这部分输入级表达力。它也为不规则采样分类提供了一个实用路线：不必在昂贵的 Log-NCDE/NRDE 和表达力有限的普通 SSM 之间二选一，可以用多尺度 signature 压缩降低序列长度，同时保留连续时间路径结构。

不足在于，LogSig-SSM 的不规则鲁棒性主要来自路径几何的重参数化不变性，而不是对 observation policy 的因果分解。log-signature 能减少对采样速度的局部敏感性，但如果训练环境中某些变量的测量触发、联测结构或缺失模式与标签相关，窗口内的路径几何仍可能混合真实状态与采样政策。PhysioNet Sepsis 的 OI 对比说明 observation indicators 对性能有明显影响，但论文没有系统评估跨医院、跨测量协议或反事实采样策略下 signature token、SSM hidden state 和 logits 是否保持稳定。另一个限制是 log-signature token 的维度会随通道数和截断阶数增长，高维 EHR vocab 或文本/事件混合模态下需要更强的稀疏化和变量语义共享。

### 对 Sampling-Policy Shift 的启发

LogSig-SSM 对 Sampling-Policy Shift 的横向启发是：采样策略偏移可以在“路径几何压缩层”被放大或缓解。若不同医院只是以不同速度观察同一连续状态，log-signature 的时间重参数化不变性有助于获得更稳定的 state token；但若采样策略改变了哪些变量被观测、哪些窗口出现高阶跨通道几何，signature token 仍会携带 policy trace。因此，我们可以把 log-signature token 当作策略偏移诊断对象：比较同一潜在轨迹在不同 observation policy 下的 signature distance、SSM hidden drift 和分类 logit drift。

纵向深化上，可以设计 policy-factorized LogSig-SSM。state log-signature 只在跨策略可比的观测值和病程窗口上计算，用于分类主路径；policy log-signature 则专门编码 mask、delta-t、变量联测、观测密度和窗口可见性，用于偏移告警和校准。训练时对同一潜在轨迹生成多种采样策略视图，约束 state signature token、SSM state 和 logits 保持一致，同时允许 policy signature 预测采样制度。这样能把 LogSig-SSM 的“高效连续时间几何压缩”推进到“区分病程几何与采样政策几何”的非规则采样分类主干。

## 2. Measurement-Triggered Channel Memories for Irregularly Sampled Clinical and Wearable Time Series

- 会议/状态：arXiv 2026-11/12 预印本，尚未确认顶会录用
- 作者：Tero Keski-Valkama
- 论文：https://arxiv.org/abs/2611.36001
- 代码：https://github.com/Hypersleep-ai/channel-memories
- 关键词：irregularly sampled multivariate time series, measurement-triggered channel slots, channel memory, elapsed-time temporal state, P19 sepsis, P12 mortality, PAMAP2 activity classification

### 场景、任务与核心难点

这篇工作直接面向临床与可穿戴 irregularly sampled multivariate time series classification。输入不是 dense grid，而是按真实测量事件到达的序列：每个通道有自己的测量时间，长时间沉默、突然复测、变量是否曾被测量、距离上次测量多久都可能携带信息。实验使用 Raindrop 发布的 P19 sepsis、P12 mortality 和 PAMAP2 activity 五折协议：P19 是 34 个临床变量的 sepsis 二分类，P12 是 ICU 前 48 小时死亡预测，PAM 是 17 个可穿戴传感器的 8 类活动识别。

核心难点是，很多 IMTS 分类器先把记录变成时间网格、mask 图像或 dense token，再让模型从 mask 和时间编码里重新学习测量机制；这样计算成本随网格增长，也容易混淆未观测、零值和 padding。该论文反过来保留事件形态：每个 channel 有一个 slot，只有该 channel 被测量时才写入；slot 维护精确 running statistics、last measurement time、presence indicator，以及一个随时间指数衰减的 value vector。每次测量先经过 channel-specific learned thresholds，在自己的单位系统内比较数值，再做跨通道混合；共享 temporal state 则用衰减/旋转复数 modes 按真实 elapsed time 传输。模型很小，P19 上 62,681 参数、单 CPU thread 训练，报告五折 test AUPRC 63.9 +/- 3.9、AUROC 91.6 +/- 2.2；去掉 temporal state 和 decaying value vectors 平均损失 6.7 AUPRC 点。

### 审稿人视角：价值与不足

最有价值的思想是把“测量事件触发记忆更新”作为模型结构，而不是把缺失值补成输入或把 mask 当作普通特征。channel slot 让每个变量只在真实观测到达时更新，保留了从未测量、刚测过、很久没测、数值统计摘要和通道特异阈值这些临床上可解释的信息；elapsed-time temporal state 又避免把事件序列退化成无时间顺序的 summary。作为审稿人，我尤其看重它把强 summary-statistics baseline 摆到台面上：gradient-boosted trees on raw channel summaries 已能在 P19 达到 91.4 AUROC / 61.8 AUPRC，说明很多公开 IMTS benchmark 中的可预测性来自通道统计和测量模式，深度模型必须证明自己确实添加了时间动态信息。

不足首先是论文状态：它目前是 arXiv 预印本，不能按顶会正会结论看待。其次，它显式利用“何时测、测了哪个通道、多久没测”作为核心证据，这在同分布 benchmark 上非常合理，但在跨医院、跨设备或跨主动采样策略时风险也最大。某变量长时间未测可能表示病情稳定，也可能只是医院协议不同；某个 lab 被下单可能反映真实恶化，也可能反映科室流程或资源可及性。论文强调 benchmark results 不是临床验证，也尚未系统评估跨机构 sampling-policy shift、value-pending、变量联测协议变化或反事实采样下 channel slots 和 temporal modes 的稳定性。

### 对 Sampling-Policy Shift 的启发

这篇工作对 Sampling-Policy Shift 的启发非常直接：采样政策可以被建模为“哪些 channel slot 被触发写入、何时触发、写入后记忆衰减多久”。这比静态 missingness ratio 更贴近现实 ICU 和可穿戴设备：医生下单、设备 duty cycle、患者佩戴行为和告警后复测都会改变 slot update pattern。若一个小模型仅凭 channel summaries、slot ages 和 decaying vectors 就能获得强 AUPRC，就说明我们必须把 measurement-triggered memory 当作 policy leakage 的主要通道来审计。

纵向深化上，可以把该模型扩展为 state-policy dual channel memory。state slots 只保存跨采样政策稳定的生理数值、趋势和通道特异阈值证据，进入分类主路径；policy slots 保存测量触发、slot age、presence pattern、联测强度和设备/医院节律，用于偏移检测、校准和拒识。训练时对同一潜在病程生成多套 measurement policy 事件序列，要求 state slots、temporal state 和风险 logits 保持一致，同时允许 policy slots 预测采样策略和观测制度。评估时可以报告 slot-age policy predictability、measurement-trigger-only AUPRC、state-logit counterfactual consistency 和 policy-slot attribution。这样能把“测量触发记忆”从强同分布分类器推进为解决 Sampling-Policy Shift 的显式状态-政策解耦框架。
