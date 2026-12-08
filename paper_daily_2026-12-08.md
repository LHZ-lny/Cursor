# Paper Daily - 2026-12-08

## 检索与去重记录

- 已强制读取根目录下全部已发现的日期版 `paper_daily_*.md`：`paper_daily_2026-06-12.md`、`paper_daily_2026-06-25.md`、`paper_daily_2026-06-26.md`、`paper_daily_2026-07-13.md`、`paper_daily_2026-07-19.md`、`paper_daily_2026-07-26.md`、`paper_daily_2026-07-27.md`、`paper_daily_2026-08-02.md`、`paper_daily_2026-08-22.md`、`paper_daily_2026-08-23.md`、`paper_daily_2026-08-24.md`、`paper_daily_2026-08-25.md`、`paper_daily_2026-09-11.md`、`paper_daily_2026-09-13.md`、`paper_daily_2026-09-14.md`、`paper_daily_2026-09-15.md`、`paper_daily_2026-09-16.md`、`paper_daily_2026-09-17.md`、`paper_daily_2026-09-18.md`、`paper_daily_2026-09-21.md`、`paper_daily_2026-09-22.md`、`paper_daily_2026-09-24.md`、`paper_daily_2026-09-25.md`、`paper_daily_2026-09-26.md`、`paper_daily_2026-09-27.md`、`paper_daily_2026-09-29.md`、`paper_daily_2026-10-13.md`、`paper_daily_2026-10-14.md`；同时用标题级检索读取兼容入口 `paper_daily.md`，并参考自动化记忆中的补充黑名单。
- 本次黑名单覆盖兼容入口中的 58 个已总结标题，包括但不限于：`Adaptive Time Encoding for Irregular Multivariate Time-Series Classification`、`FlowPath: Learning Data-Driven Manifolds with Invertible Flows for Robust Irregularly-sampled Time Series Classification`、`One-Step Graph-Structured Neural Flows for Irregular Multivariate Time Series Classification`、`PYRREGULAR: A Unified Framework for Irregular Time Series, with Classification Benchmarks`、`DBGL: Decay-aware Bipartite Graph Learning for Irregular Medical Time Series Classification`、`MILM: Large Language Models for Multimodal Irregular Time Series with Informative Sampling`、`Rotary Masked Autoencoders are Versatile Learners`、`TimeCHEAT: A Channel Harmony Strategy for Irregularly Sampled Multivariate Time Series Analysis`、`INTERVenE: Temporal-Abstraction-Interval Based Transformers for Short-Horizon Medical Event Prediction`、`Structured Linear CDEs: Maximally Expressive and Parallel-in-Time Sequence Models`、`ReTAMamba: Reliability-Aware Temporal Aggregation with Mamba for Irregular Clinical Time Series Prediction`、`TANDEM: Temporal Attention-guided Neural Differential Equations for Missingness in Time Series Classification`、`Domain Generalization under Sampling Pattern Shifts in Irregular Time Series`、`A Time-Aware Bag-of-Receptive-Fields for Interpretable Irregular Time Series Classification` 与 `ChronoFlow: Hierarchical Flow Matching for Irregular Time Series Generation` 等全部已总结论文；同时排除自动化记忆中记录但未单独成日期文件的 `LERD`、`WIPSNet`、`NOAH`、`Auditing Black-Box Trends`、`Pretraining EHR Foundation Models with Patient-Aware Sampling`、`TreeText-CTS` 等已覆盖工作。
- 检索范围：近 3-7 个月内围绕 irregular sampled / asynchronous / naturally irregular time series classification / clinical irregular time series / sampling-pattern shift 的 OpenReview、ICLR/ICML/NeurIPS/CIKM/AAAI 页面、arXiv、代码页和论文索引。
- 已排除全部黑名单论文；同时排除 `QuITE`、`GSNF`、`DBGL`、`PRISM`、`ChronoFlow`、`i-borf`、`TRIAGE`、`TreeText-CTS/STEP-CTS` 等重复或实质重叠条目，排除 `ReIMTS`、`R2R`、`UniShape` 等主任务偏 forecasting、规则时序或非原生不规则采样的候选。严格的“近月顶会正会 + 直接 IMTS 分类”新增命中基本已被历史记录覆盖；本次保留 2 篇未在黑名单中的新跟踪对象：`MASCIT` 是 2026-09 新预印本，直接面向 naturally irregular time series classification；`ALPHABET` 是 2026-08 新预印本，虽不是 IMTS 专用架构，但其 interval-aware Laplace-pole recurrence 和可审计 modal readout 对不规则采样分类和 Sampling-Policy Shift 诊断有新增价值。

## 1. MASCIT: A Mask-Aware State Space Classifier for Naturally Irregular Time Series

- 会议/状态：arXiv 2026-09 预印本，尚未确认顶会录用
- 作者：Jay Hoon Jung, DaeHwa Ko, JaeHyeon Kim, Oh Seong Kwon
- 论文：https://arxiv.org/abs/2609.34409
- 关键词：naturally irregular time series classification, mask-aware state-space model, Mamba, PYRREGULAR, dense irregular representation, valid-step pooling

### 场景、任务与核心难点

MASCIT 面向 naturally irregular time series classification。论文沿用并细化 PYRREGULAR 对不规则性的定义，把不规则来源拆成 uneven sampling、partial observation、variable length、unequal channel length、shift 和 ragged sampling 等多种互相重叠的形态。输入经过 dense adapter 后成为按全局事件顺序压缩的值矩阵 `X` 与观测掩码 `M`：真实观测被保留，未观测位置置零，样本之间再按长度 padding。任务是在 34 个 PYRREGULAR 不规则分类数据集上做序列级分类，评价 macro-F1。

核心难点在于，很多通用序列模型在接入 dense irregular representation 后会忽视 mask geometry：padding 位置可能污染时序聚合，未观测的零值可能被误当作真实数值，变量之间不同观测支持也很难被简单 SSM 读取。MASCIT 的做法很直接：把观测值与 channel-wise mask 拼接后送入单层 partially selective SSM/Mamba backbone，并在 gated temporal aggregation 中继续使用 valid-step mask 排除 padding。它不额外输入 elapsed time，也不做显式插补或双向编码，主要让模型从观测顺序、变量可见性和 mask 几何中学习分类证据。论文报告在 34 个 PYRREGULAR 数据集上平均 macro-F1 约 69.20%，作为一个浅层、低复杂度 SSM baseline 显示出较强竞争力。

### 审稿人视角：价值与不足

最有价值的思想是把不规则分类中的“mask 是否是一等输入”做得非常干净。许多 IMTS 模型把 mask、delta-t 和 value 混在复杂 encoder 中，很难判断性能来自连续时间建模、插补质量还是缺失模式 shortcut；MASCIT 反而提供了一个低复杂度对照：仅用值、mask、有效步聚合和选择性状态更新，就能在自然不规则分类基准上取得强结果。对审稿人而言，这类 baseline 很重要，因为它提醒我们：在 PYRREGULAR 这类 dense irregular representation 中，mask geometry 本身已经携带大量可判别结构，复杂模型必须证明自己超越了“读 mask”的能力。

不足也很明显。第一，它当前是预印本，不是已确认顶会正会结论。第二，模型刻意不输入 elapsed time，把真实时间间隔压缩成事件顺序；这让它适合检验 mask/order signal，却可能丢失采样间隔中的临床或物理语义。第三，也正因为它显式吃进 mask，如果训练集的变量可见性、padding 长度或通道支持与标签相关，模型很容易学习 sampling-policy shortcut。论文主要在 PYRREGULAR 的标准划分上报告平均表现，尚未系统评估跨医院、跨设备、跨采样协议或反事实 observation policy 下 mask-aware SSM 的稳定性。

### 对 Sampling-Policy Shift 的启发

MASCIT 对 Sampling-Policy Shift 的横向启发是：我们需要把“mask-only / order-only baseline”作为策略泄漏诊断的下限实验。若一个不输入真实 elapsed time、只依赖观测值与 mask geometry 的浅层 SSM 已经能取得很强分类性能，就说明任务中可能存在显著的采样模式可预测性。对医疗 IMTS，可以训练 MASCIT 式 policy-only 或 mask-heavy classifier，检查变量可见性、有效长度、padding 分布和通道支持是否单独就能预测风险标签。

纵向深化上，可以把 MASCIT 改造成 state-policy dual SSM。state SSM 接收观测值、跨策略稳定的时间特征和生理变量语义，进入分类主路径；policy SSM 接收 mask、valid-step pattern、padding、变量可见性和观测顺序，用于偏移告警、校准和拒识。训练时对同一潜在轨迹构造多种 sampling policy 视图，约束 state hidden state 与 logits 稳定，同时允许 policy hidden state 预测采样制度。这样能把 MASCIT 的“mask-aware 分类能力”转化为 Sampling-Policy Shift 下的“mask-aware 泄漏检测与策略分支隔离”。

## 2. ALPHABET: A Laplace-Pole History Aggregator with Banked Exponential Transport

- 会议/状态：arXiv 2026-08 预印本，尚未确认顶会录用
- 作者：Jay Hoon Jung, DaeHwa Ko, JaeHyeon Kim, Oh Seong Kwon
- 论文：https://arxiv.org/abs/2608.24051
- 关键词：time series classification, irregular sampling, interval-aware recurrence, Laplace poles, modal energies, auditable sequence model, linear-time classifier

### 场景、任务与核心难点

ALPHABET 面向大规模公共时序任务上的分类、多标签和预测统一评估，其中包含 regular 与 irregular observations。它提出的不是 EHR/ICU 专用 IMTS 架构，而是一个极小参数、线性时间、可审计的序列模型：把时间历史压缩进稳定复数 Laplace pole modes，再用 modal energies 与 lag moments 作为显式描述符，由仿射分类头读出类别。论文的固定 82-task registry 覆盖 UCR、UEA、多变量振动/故障、ECG、临床/活动和 forecasting 任务；在 10 类模型家族比较中，ALPHABET 报告平均 rank 约 3.97，并在 `D=64` anchor 下只有约 6,437 参数，推理和训练步都明显快于多种 baseline。

核心难点在于，普通深度时序模型很难同时做到低参数、可解释、支持不规则间隔且保持强分类表现。ALPHABET 的关键是 interval-aware recurrence：每个模式的离散 pole 为 `p_{m,t}=exp(lambda_m h_t)`，其中 `h_t` 是相邻观测的 elapsed time。规则采样时 pole 固定；不规则采样时 pole 随 `h_t` 改变，但因为衰减率为正，稳定性仍可保持。模型用 direct bank 与 cascaded bank 分别编码输入轨迹与变换后轨迹，再读取每个模式的能量和相位敏感 lag moments。与黑箱 attention 不同，modal readout 可以解释为不同时间尺度/频率局部的历史测量。

### 审稿人视角：价值与不足

最有价值的思想是把不规则采样下的“时间间隔如何进入状态更新”写成显式、稳定、可审计的解析结构。对审稿人而言，这与许多端到端 IMTS 模型形成互补：ALPHABET 不追求大模型容量，而是把分类依据压缩到 modal energies、lag moments 和 pole dynamics 中，使我们可以检查哪些时间尺度、哪些滞后矩在驱动决策。它还提醒我们，处理不规则采样并不总是需要复杂插值、ODE solver 或 Transformer；有时一个 interval-aware 的稳定传输算子已经能给出强 baseline，并带来更清晰的归因接口。

不足在于，ALPHABET 的理论桥接主要针对 stationary、fully observed、equal-step feature process 下的二阶谱识别；论文也承认在不规则网格、非平稳和非高斯差异下，理论更多是稳定性与描述符边界，而不是完整可分性保证。经验上，它是覆盖广泛 registry 的通用序列模型，不是专门为临床 MNAR missingness、变量级异步和医生下单式 observation process 设计。其 modal energies 仍可能吸收采样策略：某个环境下更密集的观测会改变能量估计、lag moment 可用性和 pole 激发频率，从而在分类头中形成 policy shortcut。

### 对 Sampling-Policy Shift 的启发

ALPHABET 对 Sampling-Policy Shift 的横向启发是：策略偏移可以在频域/模态层面被审计，而不只是看 mask ratio 或 AUROC drop。不同采样政策会改变 `h_t` 分布、pole transport、modal energy 和 lag moments；如果模型的分类 logit 对某些 policy-sensitive modes 极度依赖，就说明它可能把观测制度当成状态证据。相比普通深度模型，ALPHABET 的显式 modal descriptor 为这种审计提供了低成本接口。

纵向深化上，可以设计 policy-factorized modal classifier。state bank 学习跨采样政策稳定的低频/病程模态和关键 lag moments，进入主分类头；policy bank 学习采样间隔分布、观测密度、缺测块和设备/医院节律诱导的 modal residual，用于偏移检测和不确定性校准。训练时对同一潜在轨迹施加不同 observation policy，约束 state modal descriptor 与 logits 稳定，同时允许 policy modal descriptor 预测采样制度。这样能把 ALPHABET 的“可审计 interval-aware 分类器”推进到“可分解地审计哪些模态来自病程、哪些模态来自采样政策”的 Sampling-Policy Shift 研究工具。
